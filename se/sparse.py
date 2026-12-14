"""Stages 1 and 2: sparse retrieval on Lucene inverted indexes.

BM25   : the index stores raw term frequencies; BM25 turns tf, df and passage
         length into a score at query time.
SPLADE++: a BERT model was run over every passage *ahead of time*. For each
         passage it wrote out a weighted bag of vocabulary terms, including
         terms that are not in the text ("car" may also get "automobile",
         "vehicle"). Those weights ("impacts") are stored in the same kind of
         inverted index. At query time the same model expands the query, and
         the score is a dot product of the two weight vectors.

Usage:
    python -m se.sparse bm25
    python -m se.sparse splade
"""
import sys
import time

from se.common import (BM25_INDEX, SPLADE_INDEX, load_queries, report,
                       run_path, write_run)

SPLADE_ENCODER = 'naver/splade-cocondenser-ensembledistil'


def make_searcher(system):
    if system == 'bm25':
        from pyserini.search.lucene import LuceneSearcher
        s = LuceneSearcher(BM25_INDEX)
        s.set_bm25(k1=0.9, b=0.4)  # Anserini's defaults for MS MARCO passage
        return s
    if system == 'splade':
        from pyserini.encode import SpladeQueryEncoder
        from pyserini.search.lucene import LuceneImpactSearcher
        enc = SpladeQueryEncoder(SPLADE_ENCODER, device='cuda')
        return LuceneImpactSearcher(SPLADE_INDEX, query_encoder=enc)
    raise ValueError(system)


def retrieve(searcher, queries, k=1000):
    run, times = {}, {}
    for qid, q in queries.items():
        t0 = time.perf_counter()
        hits = searcher.search(q, k=k)
        times[qid] = time.perf_counter() - t0
        run[qid] = {h.docid: float(h.score) for h in hits}
    return run, times


def main():
    system = sys.argv[1]
    searcher = make_searcher(system)
    searcher.search('warm up', k=10)
    for name in ('dl19', 'dl20'):
        queries = load_queries(name)
        run, times = retrieve(searcher, queries)
        write_run(run, run_path(system, name), tag=system)
        report(system, name)
        print(f'   latency {1000 * sum(times.values()) / len(times):.0f} ms/query (single thread)')


if __name__ == '__main__':
    main()

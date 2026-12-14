"""Per-query latency of each pipeline stage, one query at a time (no batching
across queries), on the RTX 3050 laptop GPU. Writes results/latency.json.

Dense *search* is not timed: our BGE vectors are streamed from a 25 GB file
(an offline batch job). In a real deployment the vectors would sit in an
ANN index (HNSW / IVF-PQ) with ~10 ms search; we only time query encoding.

Usage:
    python -m se.latency
"""
import json
import os
import statistics
import time

import torch

from se.common import RESULTS, load_queries, read_run, run_path
from se.dense import BGEEncoder
from se.fusion import rrf
from se.rerank import CrossEncoder, PassageStore
from se.sparse import make_searcher


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, 1000 * (time.perf_counter() - t0)


def summary(xs):
    xs = sorted(xs)
    return {'mean_ms': round(statistics.mean(xs), 1), 'p50_ms': round(xs[len(xs) // 2], 1),
            'p95_ms': round(xs[int(0.95 * (len(xs) - 1))], 1)}


def main():
    queries = {**load_queries('dl19'), **load_queries('dl20')}
    bm25, splade = make_searcher('bm25'), make_searcher('splade')
    bge = BGEEncoder('cuda')
    ce, store = CrossEncoder(device='cuda'), PassageStore()
    bge_run = {**read_run(run_path('bge', 'dl19')), **read_run(run_path('bge', 'dl20'))}
    # warm up every component once
    bm25.search('warm up'); splade.search('warm up'); bge.encode(['warm up'])
    ce.score('warm up', ['warm up'])

    t = {k: [] for k in ('bm25', 'splade', 'bge_encode', 'rrf', 'passage_fetch', 'ce100', 'total_no_llm')}
    for qid, q in queries.items():
        r1, a = timed(lambda: {h.docid: h.score for h in bm25.search(q, k=1000)})
        r2, b = timed(lambda: {h.docid: h.score for h in splade.search(q, k=1000)})
        _, c = timed(lambda: bge.encode([q]))
        fused, d = timed(lambda: rrf([{qid: r1}, {qid: r2}, {qid: bge_run[qid]}])[qid])
        top = [x for x, _ in sorted(fused.items(), key=lambda x: -x[1])[:100]]
        texts, e = timed(lambda: [store.get(x) for x in top])
        _, f = timed(lambda: ce.score(q, texts))
        for k, v in zip(t, (a, b, c, d, e, f, a + b + c + d + e + f)):
            t[k].append(v)
    out = {k: summary(v) for k, v in t.items()}

    # LLM expansion, one query alone (batch 1) and 8 at a time, uncached.
    from se.llm import Expander
    ex = Expander()
    ex._generate(['warm up'])
    qs = list(queries.values())[:16]
    one = []
    for q in qs[:8]:
        _, ms = timed(lambda: ex._generate([q]))
        one.append(ms)
    _, ms8 = timed(lambda: ex._generate(qs[8:16]))
    out['llm_batch1'] = summary(one)
    out['llm_batch8_per_query_ms'] = round(ms8 / 8, 1)
    out['llm_cached_ms'] = 0.0
    out['note'] = ('RTX 3050 Laptop 4 GB, WSL2, one query at a time. Dense search excluded '
                   '(offline streaming); BGE query encoding included.')
    with open(os.path.join(RESULTS, 'latency.json'), 'w') as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()

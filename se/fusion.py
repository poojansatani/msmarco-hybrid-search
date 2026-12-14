"""Stage 4: reciprocal rank fusion (RRF).

BM25, SPLADE and BGE give scores on completely different scales (BM25 ~ 10,
SPLADE ~ 20, BGE cosine ~ 0.8), so we cannot just add scores. RRF ignores the
scores and uses only the *rank* each system gives a passage:

    RRF(d) = sum over systems s of  1 / (k + rank_s(d))

k = 60 (from the original RRF paper) damps the gap between rank 1 and rank 2.
A passage that all three systems put near the top wins; a passage only one
system likes still gets some credit, which is why fusion raises recall.

Usage:
    python -m se.fusion bm25 splade bge --out rrf
"""
import argparse

from se.common import read_run, report, run_path, write_run


def rrf(runs, k=60, depth=1000):
    fused = {}
    for qid in set().union(*runs):
        scores = {}
        for run in runs:
            ranked = sorted(run.get(qid, {}).items(), key=lambda x: -x[1])[:depth]
            for rank, (docid, _) in enumerate(ranked, 1):
                scores[docid] = scores.get(docid, 0.0) + 1.0 / (k + rank)
        fused[qid] = scores
    return fused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('systems', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--k', type=int, default=60)
    args = ap.parse_args()
    for name in ('dl19', 'dl20'):
        fused = rrf([read_run(run_path(s, name)) for s in args.systems], k=args.k)
        write_run(fused, run_path(args.out, name), tag=args.out)
        report(args.out, name)


if __name__ == '__main__':
    main()

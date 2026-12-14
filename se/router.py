"""Stage 8: a per-query router.

LLM expansion helps some queries a lot and hurts others (it can drift onto a
wrong meaning: "jaguar" the car vs the cat). Instead of one fixed choice for
every query, the router looks at each query and picks a pipeline:

    A = fusion(bm25, splade, bge)           -> cross-encoder
    B = fusion(same three, LLM-expanded)    -> cross-encoder

It may only use signals available *before* calling the LLM (that is the
point: the LLM costs ~2-3 s per query, so we want to skip it when it will not
help), and never the relevance judgements:
  * query length, mean/max IDF of its words (rare words = specific query)
  * how confident BM25 is: top score and the gap to the 10th score
  * how much BM25, SPLADE and BGE agree: overlap of their top 10
    (when all three agree, the query is probably easy already)
  * the cross-encoder's top score and top1-top2 margin under A

Training: a logistic regression learns "does B beat A on this query?".
We train on DL19 and test on DL20, then the other way round, so the router
is never scored on queries it was trained on.

Usage:
    python -m se.router --a rrf3+ce100 --b rrf3q2d+ce100 --out router
"""
import argparse
import json
import math

import numpy as np
from pyserini.index.lucene import LuceneIndexReader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from se.common import (BM25_INDEX, RESULTS, evaluate, load_queries, read_run,
                       run_path, write_run)

FEATURES = ['n_terms', 'idf_mean', 'idf_max', 'bm25_top', 'bm25_gap',
            'agree_bm25_splade', 'agree_bm25_bge', 'agree_splade_bge',
            'ce_top', 'ce_margin']


def top(run, k):
    return [d for d, _ in sorted(run.items(), key=lambda x: -x[1])[:k]]


def features(name, ce_run, reader):
    queries = load_queries(name)
    bm25 = read_run(run_path('bm25', name))
    splade = read_run(run_path('splade', name))
    bge = read_run(run_path('bge', name))
    n_docs = reader.stats()['documents']
    rows = {}
    for qid, q in queries.items():
        terms = reader.analyze(q)
        idfs = []
        for t in terms:
            df, _ = reader.get_term_counts(t, analyzer=None)
            idfs.append(math.log(n_docs / max(df, 1)))
        s = sorted(bm25.get(qid, {}).values(), reverse=True)
        t1, t2, t3 = (set(top(r.get(qid, {}), 10)) for r in (bm25, splade, bge))
        ce = sorted(ce_run[qid].values(), reverse=True)
        rows[qid] = [len(terms), np.mean(idfs) if idfs else 0, max(idfs, default=0),
                     s[0] if s else 0, (s[0] - s[9]) if len(s) > 9 else 0,
                     len(t1 & t2) / 10, len(t1 & t3) / 10, len(t2 & t3) / 10,
                     ce[0], ce[0] - ce[1]]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--ce', required=True, help='cross-encoder run of pipeline A (for features)')
    ap.add_argument('--out', default='router')
    args = ap.parse_args()

    reader = LuceneIndexReader(BM25_INDEX)
    data = {}
    for name in ('dl19', 'dl20'):
        a, b = read_run(run_path(args.a, name)), read_run(run_path(args.b, name))
        na = evaluate(run_path(args.a, name), name, per_query=True)['ndcg_cut_10']
        nb = evaluate(run_path(args.b, name), name, per_query=True)['ndcg_cut_10']
        X = features(name, read_run(run_path(args.ce, name)), reader)
        qids = sorted(X, key=int)
        data[name] = dict(a=a, b=b, qids=qids, X=np.array([X[q] for q in qids]),
                          gain=np.array([nb.get(q, 0) - na.get(q, 0) for q in qids]))

    summary = {}
    for train, test in (('dl19', 'dl20'), ('dl20', 'dl19')):
        tr, te = data[train], data[test]
        keep = tr['gain'] != 0  # ties teach nothing about which is better
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
        clf.fit(tr['X'][keep], (tr['gain'][keep] > 0).astype(int))
        pick_b = clf.predict_proba(te['X'])[:, 1] > 0.5
        routed = {q: (te['b'][q] if pb else te['a'][q]) for q, pb in zip(te['qids'], pick_b)}
        write_run(routed, run_path(args.out, test), tag=args.out)
        oracle = {q: (te['b'][q] if g > 0 else te['a'][q]) for q, g in zip(te['qids'], te['gain'])}
        write_run(oracle, run_path(args.out + '-oracle', test), tag='oracle')
        coefs = dict(zip(FEATURES, clf[-1].coef_[0].round(3).tolist()))
        summary[test] = {'trained_on': train, 'picked_b': int(pick_b.sum()),
                         'picked_b_qids': [q for q, pb in zip(te['qids'], pick_b) if pb],
                         'queries': len(pick_b), 'coefficients': coefs,
                         'router': evaluate(run_path(args.out, test), test)['ndcg_cut_10'],
                         'oracle': evaluate(run_path(args.out + '-oracle', test), test)['ndcg_cut_10'],
                         'always_a': evaluate(run_path(args.a, test), test)['ndcg_cut_10'],
                         'always_b': evaluate(run_path(args.b, test), test)['ndcg_cut_10']}
        s = summary[test]
        print(f'{test} (trained on {train}): router {s["router"]:.4f}  A {s["always_a"]:.4f}  '
              f'B {s["always_b"]:.4f}  oracle {s["oracle"]:.4f}  picked B for {s["picked_b"]}/{s["queries"]}')
    with open(f'{RESULTS}/router.json', 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()

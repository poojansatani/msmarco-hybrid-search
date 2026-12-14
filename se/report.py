"""Builds results/results.md: the main table and the significance tests.

Usage:
    python -m se.report
"""
import json
import os

from se.common import RESULTS, evaluate, run_path
from se.stats import compare

ROWS = [
    ('bm25', 'BM25'),
    ('splade', 'SPLADE++ (ED)'),
    ('bge', 'BGE-base (dense)'),
    ('rrf3', 'RRF(BM25, SPLADE, BGE)'),
    ('bm25-q2d', 'BM25 + Qwen3-4B expansion'),
    ('bm25-q2d-lora', 'BM25 + Qwen3-4B QLoRA expansion'),
    ('splade-q2d', 'SPLADE + Qwen3-4B expansion'),
    ('bge-q2d', 'BGE + Qwen3-4B expansion'),
    ('rrf6', 'RRF(3 plain + 3 expanded)'),
    ('bm25+ce100', 'BM25 >> CE@100'),
    ('rrf3+ce100', 'RRF3 >> CE@100'),
    ('rrf6+ce100', 'RRF6 >> CE@100'),
    ('rrf3+ce100+rrf', 'A: RRF(RRF3, RRF3 >> CE@100)  [no LLM]'),
    ('rrf6+ce100+rrf', 'B: RRF(RRF6, RRF6 >> CE@100)  [LLM always]'),
    ('router', 'Router: A or B per query'),
    ('router-oracle', '(oracle: best of A/B per query, upper bound)'),
]

TESTS = [
    ('rrf3+ce100+rrf', 'bm25', 'A vs BM25'),
    ('rrf6+ce100+rrf', 'bm25', 'B vs BM25'),
    ('rrf6+ce100+rrf', 'rrf3+ce100+rrf', 'B vs A (does the LLM help?)'),
    ('router', 'rrf3+ce100+rrf', 'Router vs A'),
    ('router', 'rrf6+ce100+rrf', 'Router vs B'),
    ('bm25-q2d', 'bm25', 'BM25+expansion vs BM25'),
    ('bm25-q2d-lora', 'bm25-q2d', 'QLoRA expansion vs base expansion (BM25)'),
    ('rrf6', 'rrf3', 'RRF6 vs RRF3'),
]


def main():
    lines = ['# Results (TREC DL19: 43 queries, DL20: 54 judged queries)', '',
             '| System | DL19 nDCG@10 | DL20 nDCG@10 | Avg | DL19 R@1k | DL20 R@1k |',
             '|---|---|---|---|---|---|']
    table = {}
    for system, label in ROWS:
        s = {n: evaluate(run_path(system, n), n) for n in ('dl19', 'dl20')}
        table[system] = s
        avg = (s['dl19']['ndcg_cut_10'] + s['dl20']['ndcg_cut_10']) / 2
        lines.append(f'| {label} | {s["dl19"]["ndcg_cut_10"]:.4f} | {s["dl20"]["ndcg_cut_10"]:.4f} | '
                     f'{avg:.4f} | {s["dl19"]["recall_1000"]:.4f} | {s["dl20"]["recall_1000"]:.4f} |')

    per_q = {}
    for system in {x for t in TESTS for x in t[:2]}:
        per_q[system] = {}
        for n in ('dl19', 'dl20'):
            pq = evaluate(run_path(system, n), n, per_query=True)['ndcg_cut_10']
            per_q[system].update({f'{n}:{q}': v for q, v in pq.items()})

    m = len(TESTS)
    lines += ['', '## Significance (nDCG@10, DL19 + DL20 pooled, 97 queries)', '',
              f'Paired t-test and paired randomization test (100k trials). Bonferroni: '
              f'p x {m} tests; significant if corrected p < 0.05.', '',
              '| Comparison | Mean diff | Wins / losses | t-test p | randomization p | Bonferroni p | Significant? |',
              '|---|---|---|---|---|---|---|']
    sig = {}
    for a, b, label in TESTS:
        r = compare(per_q[a], per_q[b])
        bonf = min(1.0, r['rand_p'] * m)
        sig[label] = {**r, 'bonferroni_p': bonf}
        lines.append(f'| {label} | {r["diff"]:+.4f} | {r["wins"]} / {r["losses"]} | {r["t_p"]:.4f} | '
                     f'{r["rand_p"]:.4f} | {bonf:.4f} | {"yes" if bonf < 0.05 else "no"} |')

    with open(os.path.join(RESULTS, 'results.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(RESULTS, 'results.json'), 'w') as f:
        json.dump({'table': table, 'significance': sig}, f, indent=2, default=float)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

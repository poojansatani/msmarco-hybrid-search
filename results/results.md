# Results (TREC DL19: 43 queries, DL20: 54 judged queries)

| System | DL19 nDCG@10 | DL20 nDCG@10 | Avg | DL19 R@1k | DL20 R@1k |
|---|---|---|---|---|---|
| BM25 | 0.5058 | 0.4796 | 0.4927 | 0.7501 | 0.7863 |
| SPLADE++ (ED) | 0.7308 | 0.7197 | 0.7252 | 0.8728 | 0.8998 |
| BGE-base (dense) | 0.7016 | 0.6768 | 0.6892 | 0.8427 | 0.8547 |
| RRF(BM25, SPLADE, BGE) | 0.7364 | 0.7048 | 0.7206 | 0.9008 | 0.9034 |
| BM25 + Qwen3-4B expansion | 0.6589 | 0.5636 | 0.6113 | 0.8469 | 0.8685 |
| BM25 + Qwen3-4B QLoRA expansion | 0.5807 | 0.4968 | 0.5388 | 0.8589 | 0.8470 |
| SPLADE + Qwen3-4B expansion | 0.6177 | 0.6036 | 0.6107 | 0.8842 | 0.9054 |
| BGE + Qwen3-4B expansion | 0.6984 | 0.6814 | 0.6899 | 0.8632 | 0.8720 |
| RRF(3 plain + 3 expanded) | 0.7688 | 0.7531 | 0.7610 | 0.9252 | 0.9293 |
| BM25 >> CE@100 | 0.7304 | 0.6710 | 0.7007 | 0.7501 | 0.7863 |
| RRF3 >> CE@100 | 0.7533 | 0.7413 | 0.7473 | 0.9008 | 0.9034 |
| RRF6 >> CE@100 | 0.7580 | 0.7421 | 0.7500 | 0.9252 | 0.9293 |
| A: RRF(RRF3, RRF3 >> CE@100)  [no LLM] | 0.7643 | 0.7458 | 0.7550 | 0.9008 | 0.9034 |
| B: RRF(RRF6, RRF6 >> CE@100)  [LLM always] | 0.7814 | 0.7699 | 0.7756 | 0.9252 | 0.9293 |
| Router: A or B per query | 0.7803 | 0.7630 | 0.7716 | 0.9241 | 0.9127 |
| (oracle: best of A/B per query, upper bound) | 0.7922 | 0.7830 | 0.7876 | 0.9097 | 0.9287 |

## Significance (nDCG@10, DL19 + DL20 pooled, 97 queries)

Paired t-test and paired randomization test (100k trials). Bonferroni: p x 8 tests; significant if corrected p < 0.05.

| Comparison | Mean diff | Wins / losses | t-test p | randomization p | Bonferroni p | Significant? |
|---|---|---|---|---|---|---|
| A vs BM25 | +0.2627 | 86 / 10 | 0.0000 | 0.0000 | 0.0001 | yes |
| B vs BM25 | +0.2838 | 89 / 8 | 0.0000 | 0.0000 | 0.0001 | yes |
| B vs A (does the LLM help?) | +0.0210 | 57 / 29 | 0.0012 | 0.0010 | 0.0084 | yes |
| Router vs A | +0.0167 | 42 / 24 | 0.0029 | 0.0021 | 0.0168 | yes |
| Router vs B | -0.0044 | 5 / 15 | 0.1972 | 0.2078 | 1.0000 | no |
| BM25+expansion vs BM25 | +0.1146 | 75 / 18 | 0.0000 | 0.0000 | 0.0001 | yes |
| QLoRA expansion vs base expansion (BM25) | -0.0718 | 34 / 59 | 0.0005 | 0.0003 | 0.0027 | yes |
| RRF6 vs RRF3 | +0.0412 | 58 / 29 | 0.0005 | 0.0003 | 0.0026 | yes |

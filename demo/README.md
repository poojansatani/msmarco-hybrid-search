---
title: MS MARCO Hybrid Search
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: BM25 + SPLADE++ + BGE + RRF + cross-encoder on MS MARCO
---

# MS MARCO hybrid search: live demo

Multi-stage passage search over 8.8M MS MARCO passages. Full pipeline:
0.7814 / 0.7699 nDCG@10 on TREC DL19 / DL20 (+0.28 over BM25).

* **Live search**: BM25 and SPLADE++ over all 8.8M passages, reciprocal rank
  fusion, and a MiniLM-L-12 cross-encoder on the top 30, on this free 2-CPU Space.
* **Explorer**: every system's top 10 for each DL19/DL20 query, coloured by the
  human relevance grade, including dense BGE and Qwen3-4B query expansion
  (precomputed on a GPU).
* **Results**: the result table, significance tests and latency.

Code: https://github.com/poojansatani/msmarco-hybrid-search

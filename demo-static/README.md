---
title: MS MARCO Hybrid Search
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
short_description: BM25 + SPLADE++ + BGE + RRF + cross-encoder on MS MARCO
---

# MS MARCO hybrid search: results explorer

Multi-stage passage search over 8.8M MS MARCO passages. Full pipeline:
0.7814 / 0.7699 nDCG@10 on TREC DL19 / DL20 (+0.28 over BM25).

* **Example searches**: real runs of the full pipeline recorded on the laptop
  (BM25, SPLADE++, Qwen3-4B expansion, RRF, cross-encoder), with timings.
* **Explorer**: every system's top 10 for each of the 97 judged DL19/DL20
  queries, coloured by the human relevance grade, with per-query nDCG@10,
  the LLM expansions and the router's choice.
* **Results**: the result table, significance tests and latency.

This is a static page (free hosting). To search live, run the code:
https://github.com/poojansatani/msmarco-hybrid-search

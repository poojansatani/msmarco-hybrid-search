# Query-Adaptive Hybrid Search on MS MARCO

A multi-stage passage search engine over the 8.8M-passage MS MARCO collection,
evaluated on TREC Deep Learning 2019 and 2020. It combines lexical, learned-sparse
and dense retrieval, fuses them, reranks with a cross-encoder, and uses an LLM
for query expansion, with a per-query router that decides when the LLM is worth
calling. Everything ran on one laptop (RTX 3050, 4 GB VRAM, 7 GB RAM in WSL2).

## Headline numbers (measured here)

| | DL19 nDCG@10 | DL20 nDCG@10 | Avg |
|---|---|---|---|
| BM25 | 0.5058 | 0.4796 | 0.4927 |
| **Full pipeline (B)** | **0.7814** | **0.7699** | **0.7756** (+0.28 over BM25, p < 0.001) |
| Pipeline without LLM (A) | 0.7643 | 0.7458 | 0.7550 |
| Router (A or B per query) | 0.7803 | 0.7630 | 0.7716 (skips the LLM on 25% of queries) |

Per-query latency without the LLM: **~686 ms mean** (one query at a time, sequential stages).
Full table, significance tests and latency: [`results/results.md`](results/results.md),
[`results/latency.json`](results/latency.json), [`results/router.json`](results/router.json).

## Pipeline

```
                 ┌─ BM25 (Lucene inverted index) ──────────────┐
query ───────────┼─ SPLADE++ ED (Lucene impact index) ─────────┤
                 ├─ BGE-base-en-v1.5 (dense, exact search) ────┤
   Qwen3-4B ─► expanded query ─► the same three retrievers ───┤
   (4-bit, batched, cached)                                    ▼
                                    RRF (k=60) over 6 ranked lists, top 1000
                                                               ▼
                          cross-encoder (MiniLM-L-12) reranks top 100
                                                               ▼
                     final = RRF(first-stage ranking, cross-encoder ranking)
```

Pipeline A is the same without the three expanded lists. The router picks A or B
for each query *before* calling the LLM, from query length, IDF, BM25 score
shape, agreement between the three retrievers, and the cross-encoder's
confidence under A (logistic regression; trained on DL19 and tested on DL20,
and the other way round).

## Results

| System | DL19 | DL20 | DL19 R@1k | DL20 R@1k |
|---|---|---|---|---|
| BM25 (k1=0.9, b=0.4) | 0.5058 | 0.4796 | 0.7501 | 0.7863 |
| SPLADE++ ED | 0.7308 | 0.7197 | 0.8728 | 0.8998 |
| BGE-base | 0.7016 | 0.6768 | 0.8427 | 0.8547 |
| RRF(BM25, SPLADE, BGE) | 0.7364 | 0.7048 | 0.9008 | 0.9034 |
| BM25 + Qwen3-4B expansion | 0.6589 | 0.5636 | 0.8469 | 0.8685 |
| RRF of all six lists | 0.7688 | 0.7531 | 0.9252 | 0.9293 |
| BM25 >> CE@100 | 0.7304 | 0.6710 | | |
| RRF6 >> CE@100 | 0.7580 | 0.7421 | | |
| A (no LLM) | 0.7643 | 0.7458 | | |
| B (LLM always) | 0.7814 | 0.7699 | | |
| Router | 0.7803 | 0.7630 | | |
| Oracle router (upper bound) | 0.7922 | 0.7830 | | |

BM25, SPLADE++ and BGE match Pyserini's published reproductions exactly, which
checks the evaluation setup.

### Significance (97 queries, paired randomization test, Bonferroni over 8 tests)

| Comparison | Diff | Significant |
|---|---|---|
| B vs BM25 | +0.284 | yes |
| B vs A (does the LLM help?) | +0.021 | yes (p_bonf = 0.008) |
| Router vs A | +0.017 | yes (p_bonf = 0.017) |
| Router vs B | -0.004 | no |
| QLoRA expansion vs base expansion | -0.072 | yes (worse) |

### Latency (RTX 3050 Laptop, per query)

| Stage | Mean ms |
|---|---|
| BM25 top-1000 | 119 |
| SPLADE++ (query encode + impact search) | 397 |
| BGE query encoding | 15 |
| RRF | 1 |
| Passage fetch (100) | 15 |
| Cross-encoder, 100 pairs, fp16 | 139 |
| **Total without LLM** | **686** |
| Qwen3-4B expansion, batch 1 / batch 8 / cached | 12,405 / 2,189 / 0 |

## What did not work (and why it is reported)

* **QLoRA fine-tuning hurt.** Qwen3-4B was fine-tuned with QLoRA (r=16, all
  attention and MLP projections, 1,500 MS MARCO dev queries with a relevant
  passage as the target, 2 h on the 4 GB GPU, loss 2.75 → 2.04). Greedy
  decoding then looped on one sentence; with a repetition penalty it stopped
  looping but hallucinated more confidently, and BM25-with-expansion fell from
  0.611 to 0.539 average nDCG@10 (significant). Likely causes: too little data,
  a single relevant passage per query as the target, and 4-bit training that
  spilled past 4 GB. The base model's expansions are used in the final system.
* **The router does not beat "always use the LLM".** It is 0.004 below B (not
  significant) while skipping the LLM on 24 of 97 queries. Its value is cost,
  not quality; the oracle (0.7876) shows there is room for a better router.
* **Selection bias.** The fusion/reranking combinations were compared on
  DL19/DL20 themselves (no separate dev set was used for those choices), so the
  best numbers may be slightly optimistic. The router itself is cross-evaluated.

## Engineering notes

* **Dense search without RAM.** The prebuilt FAISS flat index is 25 GB; WSL
  gets 7 GB. `se/dense.py` streams the vectors straight out of the `.tar.gz`
  in 100k-vector chunks, scores all queries per chunk with one matrix
  multiply and keeps a running top-1000. Exact search in constant memory;
  all query sets go through one pass (~17 min on CPU).
* **LLM cost.** NF4 4-bit weights (fits 4 GB), left-padded batched generation
  (5.7x faster per query at batch 8), and a content-addressed cache keyed by
  model, adapter, prompt version and query.
* **Flaky campus network.** Pyserini's downloads are wrapped in retries and
  topics/qrels are read from the local cache, so runs never need the network.

## Online demo

**https://huggingface.co/spaces/poojansatani/msmarco-hybrid-search**: the
DL19/DL20 explorer, the results, and example searches recorded with the full
pipeline. It is a static page (`demo-static/`, made by `se/export_demo.py`),
because free hosting cannot hold 5 GB of indexes, Java and a GPU. `demo/` has a
Docker version that runs BM25 + SPLADE++ + the cross-encoder live on a CPU
Space, for a host that allows Docker.

## Web UI (local, everything live)

```bash
bash run_app.sh        # then open http://localhost:8000
```

* **Live search**: any query through BM25 + SPLADE++ (+ optional Qwen3-4B
  expansion), RRF and the cross-encoder, with per-stage timings. Dense BGE is
  not live (its vectors are an offline 25 GB stream).
* **DL19 / DL20 explorer**: every saved run side by side for one query, each
  passage coloured by its human grade (0-3), per-query nDCG@10, the base and
  QLoRA expansions, and the router's choice. Sort by "LLM effect" to see where
  expansion helped or hurt.
* **Results**: the result table, significance tests and latency.

## Layout

```
se/common.py         topics, qrels, run files, trec_eval wrapper
se/sparse.py         BM25 and SPLADE++ retrieval
se/dense.py          BGE query encoder + streaming exact search
se/encode_corpus.py  (plan B, unused) encode all passages locally
se/fusion.py         reciprocal rank fusion
se/rerank.py         cross-encoder reranking
se/llm.py            Qwen3-4B query expansion (4-bit, batched, cached)
se/expand_runs.py    retrieval with expanded queries
se/lora.py           QLoRA fine-tuning of the expansion model
se/router.py         per-query router (A vs B)
se/stats.py          paired t-test, randomization test
se/report.py         results table + significance
se/latency.py        per-stage latency
se/app.py            FastAPI backend of the web UI
se/static/index.html the web UI
```

## Reproduce

```bash
python -m se.sparse bm25
python -m se.sparse splade
python -m se.dense                      # needs the BGE flat index tarball
python -m se.llm                        # Qwen3-4B expansions -> cache/
python -m se.expand_runs bm25 splade bge
python -m se.fusion bm25 splade bge --out rrf3
python -m se.fusion bm25 splade bge bm25-q2d splade-q2d bge-q2d --out rrf6
python -m se.rerank --input rrf3 --depth 100
python -m se.rerank --input rrf6 --depth 100
python -m se.fusion rrf3 rrf3+ce100 --out rrf3+ce100+rrf
python -m se.fusion rrf6 rrf6+ce100 --out rrf6+ce100+rrf
python -m se.router --a rrf3+ce100+rrf --b rrf6+ce100+rrf --ce rrf3+ce100
python -m se.report
python -m se.latency
```

Environment: Python 3.14, Pyserini 2.5, torch 2.15 (CUDA), transformers 5,
bitsandbytes, peft, Java 21. Set `USE_HUB_KERNELS=NO` for Qwen3 on this setup.

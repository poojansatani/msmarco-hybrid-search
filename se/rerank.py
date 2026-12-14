"""Stage 5: cross-encoder reranking.

A first-stage retriever (BM25, SPLADE, dense) scores the query and the passage
*separately* and is fast enough for 8.8M passages. A cross-encoder reads
"[CLS] query [SEP] passage [SEP]" together through one transformer, so every
query word can attend to every passage word. That is far more accurate but
far slower, so we only run it on the top-k candidates of the first stage.

Usage:
    python -m se.rerank --input rrf --depth 100
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from se.common import (BM25_INDEX, evaluate, load_queries, read_run, run_path,
                       write_run)

DEFAULT_MODEL = 'cross-encoder/ms-marco-MiniLM-L-12-v2'


class PassageStore:
    """Looks up passage text by docid from the BM25 Lucene index (.fdt files)."""

    def __init__(self):
        from pyserini.search.lucene import LuceneSearcher
        self.searcher = LuceneSearcher(BM25_INDEX)
        self.cache = {}

    def get(self, docid):
        if docid not in self.cache:
            self.cache[docid] = json.loads(self.searcher.doc(docid).raw())['contents']
        return self.cache[docid]


class CrossEncoder:
    def __init__(self, model=DEFAULT_MODEL, device='cuda', batch_size=50):
        self.tok = AutoTokenizer.from_pretrained(model)
        dt = torch.float16 if device == 'cuda' else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model, dtype=dt).to(device).eval()
        self.device = device
        self.batch_size = batch_size

    @torch.inference_mode()
    def score(self, query, passages):
        scores = []
        for i in range(0, len(passages), self.batch_size):
            chunk = passages[i:i + self.batch_size]
            enc = self.tok([query] * len(chunk), chunk, padding=True,
                           truncation=True, max_length=256, return_tensors='pt').to(self.device)
            logits = self.model(**enc).logits
            # Some rerankers output 1 logit (relevance), some 2 (not-rel, rel).
            s = logits[:, -1] if logits.shape[-1] > 1 else logits.squeeze(-1)
            scores.extend(s.float().tolist())
        return scores


def rerank_run(run, queries, ce, store, depth):
    """Returns (reranked run, per-query seconds). Passages below `depth` keep
    their first-stage order, placed under the reranked ones."""
    out, times = {}, {}
    for qid, q in queries.items():
        ranked = sorted(run.get(qid, {}).items(), key=lambda x: -x[1])
        head, tail = ranked[:depth], ranked[depth:]
        texts = [store.get(d) for d, _ in head]
        if ce.device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        scores = ce.score(q, texts)
        if ce.device == 'cuda':
            torch.cuda.synchronize()
        times[qid] = time.perf_counter() - t0
        top = min(scores) if scores else 0.0
        out[qid] = {d: s for (d, _), s in zip(head, scores)}
        for i, (d, _) in enumerate(tail):
            out[qid][d] = top - 1 - i * 1e-3
    return out, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, help='system name of the run to rerank')
    ap.add_argument('--depth', type=int, default=100)
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    tag = args.tag or f'{args.input}+ce{args.depth}'

    ce = CrossEncoder(args.model, device=args.device)
    store = PassageStore()
    ce.score('warm up', ['the gpu needs one call before timing'])
    for name in ('dl19', 'dl20'):
        queries = load_queries(name)
        run = read_run(run_path(args.input, name))
        out, times = rerank_run(run, queries, ce, store, args.depth)
        write_run(out, run_path(tag, name), tag=tag)
        s = evaluate(run_path(tag, name), name)
        ms = 1000 * sum(times.values()) / len(times)
        print(f'{tag:28s} {name}  nDCG@10={s["ndcg_cut_10"]:.4f}  '
              f'R@1k={s["recall_1000"]:.4f}  rerank={ms:.0f} ms/query')


if __name__ == '__main__':
    main()

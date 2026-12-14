"""Stage 3 (plan B): build the dense index ourselves.

The prebuilt 25 GB BGE index downloads too slowly on the campus network, so we
encode all 8,841,823 passages with BGE on our own GPU. This is the "offline"
half of dense retrieval: done once, then every query reuses the vectors.

  * Passage text comes from the BM25 Lucene index (its stored fields).
  * Work is split into shards of 100k passages, saved as float16 .npy files
    (8.8M x 768 x 2 bytes = 13.6 GB) on D:. Finished shards are skipped, so
    the job can be stopped and resumed.
  * Inside a shard we sort passages by length before batching, so each batch
    has similar lengths and little padding (padding is wasted GPU work).
  * Passages get NO prefix; only queries get BGE's instruction prefix.

Usage:
    python -m se.encode_corpus
"""
import json
import os
import sys
import time

import numpy as np
import torch

from se.common import BM25_INDEX
from se.dense import BGEEncoder

OUT = os.environ.get('BGE_SHARDS', '/mnt/d/search-engine-data/bge-shards')
SHARD = 100_000


def main():
    from pyserini.search.lucene import LuceneSearcher
    os.makedirs(OUT, exist_ok=True)
    searcher = LuceneSearcher(BM25_INDEX)
    n = searcher.num_docs
    enc = BGEEncoder()
    t_start, done_now = time.time(), 0
    for s, start in enumerate(range(0, n, SHARD)):
        vec_path = os.path.join(OUT, f'shard_{s:03d}.npy')
        if os.path.exists(vec_path):
            continue
        end = min(start + SHARD, n)
        ids, texts = [], []
        for i in range(start, end):
            doc = searcher.doc(i)  # internal Lucene number -> stored passage
            ids.append(doc.docid())
            texts.append(json.loads(doc.raw())['contents'])
        order = np.argsort([len(t) for t in texts])
        vecs = np.empty((len(texts), 768), dtype=np.float16)
        for b in range(0, len(order), 256):
            idx = order[b:b + 256]
            v = enc.encode([texts[i] for i in idx], prefix='', max_length=256, batch_size=256)
            vecs[idx] = v.half().cpu().numpy()
        np.save(vec_path + '.tmp.npy', vecs)
        os.replace(vec_path + '.tmp.npy', vec_path)
        with open(os.path.join(OUT, f'shard_{s:03d}.ids'), 'w') as f:
            f.write('\n'.join(ids))
        done_now += end - start
        rate = done_now / (time.time() - t_start)
        print(f'shard {s} done: {end:,}/{n:,}  {rate:.0f} passages/s  '
              f'eta {(n - end) / rate / 60:.0f} min', flush=True, file=sys.stderr)


if __name__ == '__main__':
    main()

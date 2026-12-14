"""Stage 3: dense retrieval with BGE-base embeddings.

Every passage was turned into a 768-number vector by BAAI/bge-base-en-v1.5
(Pyserini ships those 8.8M vectors as a FAISS "flat" index, 25 GB). A query is
turned into a vector by the same model, and the score of a passage is the dot
product of the two vectors (they are unit length, so this is cosine
similarity). Meaning, not exact words, decides the score.

Our machine gives WSL 7 GB of RAM, so the 25 GB of vectors cannot be loaded.
Instead we *stream* them out of the .tar.gz in chunks of 100k vectors, push
each chunk to the GPU, score every query against it with one matrix multiply,
and keep a running top-1000 per query. That is an exact (brute-force) search,
the same answer FAISS's flat index gives, with constant memory.

Usage:
    python -m se.dense            # dl19 + dl20 with the plain queries
"""
import os
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from se.common import (BGE_TARBALL, CACHE, load_queries, report, run_path,
                       write_run)

MODEL = 'BAAI/bge-base-en-v1.5'
# BGE was trained to put this before a *query* (not before passages).
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '
CHUNK = 100_000


class BGEEncoder:
    def __init__(self, device='cuda'):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        dt = torch.float16 if device == 'cuda' else torch.float32
        self.model = AutoModel.from_pretrained(MODEL, dtype=dt).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, texts, prefix=QUERY_PREFIX, max_length=512, batch_size=32):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok([prefix + t for t in texts[i:i + batch_size]], padding=True,
                           truncation=True, max_length=max_length,
                           return_tensors='pt').to(self.device)
            cls = self.model(**enc).last_hidden_state[:, 0]  # [CLS] pooling
            out.append(F.normalize(cls.float(), dim=-1))
        return torch.cat(out)


def _tar_stream(member_glob):
    return subprocess.Popen(['tar', '-xzOf', BGE_TARBALL, '--wildcards', member_glob],
                            stdout=subprocess.PIPE, bufsize=1 << 24)


def _read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        b = f.read(n - len(buf))
        if not b:
            raise EOFError
        buf += b
    return bytes(buf)


def load_docids():
    """Row number -> MS MARCO passage id. Cached, since getting it out of the
    tarball means decompressing the whole 25 GB once more."""
    cached = os.path.join(CACHE, 'bge_docids.txt')
    if os.path.exists(cached):
        with open(cached) as f:
            return f.read().split()
    p = _tar_stream('*/docid')
    ids = p.stdout.read().decode().split()
    p.wait()
    with open(cached, 'w') as f:
        f.write('\n'.join(ids))
    return ids


def search(query_vecs, k=1000, log=True):
    """Exact top-k over all 8.8M passage vectors.
    query_vecs: float tensor [n_queries, 768] on the GPU.
    Returns (scores [n, k], row numbers [n, k]) as numpy arrays."""
    p = _tar_stream('*/index')
    f = p.stdout
    # FAISS IndexFlatIP file layout: "IxFI", d:int32, ntotal:int64,
    # 2 x int64 unused, is_trained:uint8, metric:int32, then the vectors.
    assert _read_exact(f, 4) == b'IxFI'
    d, ntotal = struct.unpack('<iq', _read_exact(f, 12))
    _read_exact(f, 16 + 1 + 4)
    (size,) = struct.unpack('<Q', _read_exact(f, 8))
    assert size in (ntotal * d, ntotal * d * 4), (size, ntotal, d)

    # fp16 on the GPU; plain float32 on the CPU (CPUs are slow at fp16 math).
    dt = torch.float16 if query_vecs.is_cuda else torch.float32
    q = query_vecs.to(dt)
    best_s = torch.full((q.shape[0], k), -1e4, device=q.device)
    best_i = torch.zeros((q.shape[0], k), dtype=torch.long, device=q.device)
    done, t0 = 0, time.time()
    while done < ntotal:
        n = min(CHUNK, ntotal - done)
        block = np.frombuffer(_read_exact(f, n * d * 4), dtype=np.float32).reshape(n, d)
        x = torch.from_numpy(block.copy()).to(q.device, dt)
        s = (q @ x.T).float()                                    # [n_q, n]
        top_s, top_i = s.topk(min(k, n), dim=1)
        cand_s = torch.cat([best_s, top_s], 1)
        cand_i = torch.cat([best_i, top_i + done], 1)
        best_s, pos = cand_s.topk(k, dim=1)
        best_i = cand_i.gather(1, pos)
        done += n
        if log and (done // CHUNK) % 10 == 0:
            print(f'  {done:,}/{ntotal:,} vectors  {time.time() - t0:.0f}s', file=sys.stderr)
    p.stdout.close()
    p.wait()
    return best_s.cpu().numpy(), best_i.cpu().numpy()


SHARDS = os.environ.get('BGE_SHARDS', '/mnt/d/search-engine-data/bge-shards')
N_SHARDS = 89  # ceil(8,841,823 / 100,000)


def shards_ready():
    return all(os.path.exists(os.path.join(SHARDS, f'shard_{s:03d}.ids')) for s in range(N_SHARDS))


def search_shards(query_vecs, k=1000):
    """Same exact top-k, over the vectors we encoded ourselves (se.encode_corpus).
    Returns (scores [n, k], docids [n][k])."""
    q = query_vecs.half()
    best_s = torch.full((q.shape[0], k), -1e4, device=q.device)
    best_i = torch.zeros((q.shape[0], k), dtype=torch.long, device=q.device)
    docids, offset = [], 0
    for s in range(N_SHARDS):
        x = torch.from_numpy(np.load(os.path.join(SHARDS, f'shard_{s:03d}.npy'))).to(q.device)
        with open(os.path.join(SHARDS, f'shard_{s:03d}.ids')) as f:
            docids.extend(f.read().split())
        sc = (q @ x.T).float()
        top_s, top_i = sc.topk(min(k, x.shape[0]), dim=1)
        cand_s = torch.cat([best_s, top_s], 1)
        cand_i = torch.cat([best_i, top_i + offset], 1)
        best_s, pos = cand_s.topk(k, dim=1)
        best_i = cand_i.gather(1, pos)
        offset += x.shape[0]
    rows = best_i.cpu().numpy()
    return best_s.cpu().numpy(), [[docids[i] for i in r] for r in rows]


def search_sets(named_queries, encoder=None, k=1000):
    """named_queries: {set_name: {qid: text}} -> {set_name: run}.
    All sets go through ONE pass over the 25 GB file."""
    enc = encoder or BGEEncoder(os.environ.get('DENSE_DEVICE', 'cuda'))
    order, texts = [], []
    for name, qs in named_queries.items():
        for qid, t in qs.items():
            order.append((name, qid))
            texts.append(t)
    t0 = time.perf_counter()
    vecs = enc.encode(texts)
    enc_ms = 1000 * (time.perf_counter() - t0) / len(texts)
    runs = {name: {} for name in named_queries}
    if shards_ready():
        scores, ids = search_shards(vecs, k)
    else:
        scores, rows = search(vecs, k)
        docids = load_docids()
        ids = [[docids[i] for i in r] for r in rows]
    for (name, qid), s_row, id_row in zip(order, scores, ids):
        runs[name][qid] = {d: float(s) for s, d in zip(s_row, id_row)}
    return runs, enc_ms


def main():
    named = {name: load_queries(name) for name in ('dl19', 'dl20')}
    runs, enc_ms = search_sets(named)
    for name, run in runs.items():
        write_run(run, run_path('bge', name), tag='bge')
        report('bge', name)
    print(f'query encoding {enc_ms:.1f} ms/query')


if __name__ == '__main__':
    main()

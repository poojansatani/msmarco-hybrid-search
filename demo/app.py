"""The online demo (Hugging Face Space, free CPU: 2 vCPU, 16 GB RAM).

What is live here, on every request:
  * BM25 and SPLADE++ over all 8.8M MS MARCO passages (Pyserini prebuilt
    Lucene indexes, downloaded when the Space image is built)
  * reciprocal rank fusion
  * the MiniLM-L-12 cross-encoder on the top 30 (top 100 on the laptop GPU;
    a CPU is ~20x slower, so the depth is cut to keep a search at a few seconds)

What comes from files made on the laptop (demo/data/, by se.export_demo):
  * the DL19/DL20 explorer (all 10 systems, including dense BGE and the
    LLM pipelines), the results table, significance tests and latency
  * Qwen3-4B expansions, for the 97 DL queries only (no GPU here for the LLM)
"""
import json
import os
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
CE_MODEL = 'cross-encoder/ms-marco-MiniLM-L-12-v2'
SPLADE_ENCODER = 'naver/splade-cocondenser-ensembledistil'
CE_DEPTH = int(os.environ.get('CE_DEPTH', 30))

app = FastAPI(title='MS MARCO hybrid search demo')
_lock = threading.Lock()
_state = {}

EXPLORER = json.load(open(os.path.join(DATA, 'explorer.json')))
QUERIES = {(q['set'], q['qid']): q for q in EXPLORER['queries']}
EXPANSIONS = json.load(open(os.path.join(DATA, 'expansions.json')))
LABELS = {s['id']: s['label'] for s in EXPLORER['systems']}


def rrf(runs, k=60):
    scores = {}
    for run in runs:
        for rank, (d, _) in enumerate(sorted(run.items(), key=lambda x: -x[1])[:1000], 1):
            scores[d] = scores.get(d, 0.0) + 1.0 / (k + rank)
    return scores


def models():
    if 'bm25' in _state:
        return _state
    import torch
    from pyserini.encode import SpladeQueryEncoder
    from pyserini.search.lucene import LuceneImpactSearcher, LuceneSearcher
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(os.cpu_count() or 2)
    encoder = SpladeQueryEncoder(SPLADE_ENCODER, device='cpu')
    # On the Space the prebuilt indexes are baked into the image; for a local
    # test, point these two variables at already-extracted index folders.
    if os.environ.get('BM25_INDEX_DIR'):
        bm25 = LuceneSearcher(os.environ['BM25_INDEX_DIR'])
        splade = LuceneImpactSearcher(os.environ['SPLADE_INDEX_DIR'], encoder)
    else:
        bm25 = LuceneSearcher.from_prebuilt_index('msmarco-v1-passage')
        splade = LuceneImpactSearcher.from_prebuilt_index('msmarco-v1-passage.splade-pp-ed', encoder)
    bm25.set_bm25(0.9, 0.4)
    tok = AutoTokenizer.from_pretrained(CE_MODEL)
    ce = AutoModelForSequenceClassification.from_pretrained(CE_MODEL).eval()
    _state.update(bm25=bm25, splade=splade, tok=tok, ce=ce, cache={})
    return _state


def passage(docid):
    if docid in EXPLORER['passages']:
        return EXPLORER['passages'][docid]
    m = models()
    if docid not in m['cache']:
        m['cache'][docid] = json.loads(m['bm25'].doc(docid).raw())['contents']
    return m['cache'][docid]


def ce_scores(query, texts):
    import torch
    m = models()
    with torch.inference_mode():
        enc = m['tok']([query] * len(texts), texts, padding=True, truncation=True,
                       max_length=256, return_tensors='pt')
        return m['ce'](**enc).logits.squeeze(-1).tolist()


@app.on_event('startup')
def warm():
    # load indexes and models in the background so the first search is not 30 s
    threading.Thread(target=lambda: (models(), _state.setdefault('ready', True)), daemon=True).start()


@app.get('/')
def index():
    return FileResponse(os.path.join(HERE, 'static', 'index.html'))


@app.get('/api/health')
def health():
    return {'ready': bool(_state.get('ready'))}


@app.get('/api/summary')
def summary():
    return {f.split('.')[0]: json.load(open(os.path.join(DATA, f)))
            for f in ('results.json', 'latency.json', 'router.json')}


@app.get('/api/queries')
def queries():
    return {'systems': EXPLORER['systems'],
            'queries': [{k: q[k] for k in ('set', 'qid', 'query', 'ndcg', 'router')}
                        for q in EXPLORER['queries']]}


@app.get('/api/query/{name}/{qid}')
def query_detail(name: str, qid: str):
    q = QUERIES.get((name, qid))
    if not q:
        raise HTTPException(404, 'unknown query')
    P = EXPLORER['passages']
    systems = [{'id': s['id'], 'label': s['label'], 'ndcg': q['ndcg'][s['id']],
                'hits': [{'rank': i + 1, 'docid': d, 'score': sc, 'grade': g, 'text': P[d]}
                         for i, (d, sc, g) in enumerate(q['systems'][s['id']])]}
               for s in EXPLORER['systems']]
    return {'set': name, 'qid': qid, 'query': q['query'], 'systems': systems,
            'expansion': q['expansion'], 'router': q['router'],
            'qrels_counts': q['qrels_counts'],
            'best_judged': [{'docid': d, 'grade': g, 'text': P[d]} for d, g in q['best_judged']]}


class SearchRequest(BaseModel):
    query: str
    use_llm: bool = False
    k: int = 10


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, round(1000 * (time.perf_counter() - t0), 1)


@app.post('/api/search')
def search(req: SearchRequest):
    q = req.query.strip()
    if not q or len(q) > 300:
        raise HTTPException(400, 'query must be 1-300 characters')
    with _lock:
        m = models()
        times, lists = {}, {}
        lists['bm25'], times['bm25'] = _timed(lambda: {h.docid: h.score for h in m['bm25'].search(q, k=1000)})
        lists['splade'], times['splade'] = _timed(lambda: {h.docid: h.score for h in m['splade'].search(q, k=1000)})
        expansion = None
        if req.use_llm:
            text = EXPANSIONS.get(q)
            if text:
                expansion = {'text': text, 'cached': True}
                times['llm (cache)'] = 0.0
                qb = ' '.join([q] * 5) + ' ' + text
                lists['bm25-q2d'], times['bm25-q2d'] = _timed(lambda: {h.docid: h.score for h in m['bm25'].search(qb, k=1000)})
                lists['splade-q2d'], times['splade-q2d'] = _timed(lambda: {h.docid: h.score for h in m['splade'].search(q + ' ' + text, k=1000)})
            else:
                expansion = {'text': 'No GPU in this demo, so Qwen3-4B cannot run live. Expansions exist '
                                     'only for the 97 DL19/DL20 queries: pick one in the explorer and '
                                     'type it here exactly.', 'cached': False}
        fused, times['rrf'] = _timed(lambda: rrf(lists.values()))
        top = [d for d, _ in sorted(fused.items(), key=lambda x: -x[1])[:CE_DEPTH]]
        texts, times['passage fetch'] = _timed(lambda: [passage(d) for d in top])
        scores, times['cross-encoder'] = _timed(lambda: ce_scores(q, texts))
        reranked = dict(zip(top, scores))
        final = rrf([{d: fused[d] for d in top}, reranked])

        def show(run):
            ranked = sorted(run.items(), key=lambda x: -x[1])[:req.k]
            return [{'rank': i + 1, 'docid': d, 'score': round(s, 4), 'text': passage(d)}
                    for i, (d, s) in enumerate(ranked)]

        columns = [{'id': s, 'label': s, 'hits': show(r)} for s, r in lists.items()]
        columns += [{'id': 'rrf', 'label': f'RRF of {len(lists)} lists', 'hits': show(fused)},
                    {'id': 'ce', 'label': f'cross-encoder (top {CE_DEPTH})', 'hits': show(reranked)},
                    {'id': 'final', 'label': 'final: RRF(fusion, cross-encoder)', 'hits': show(final)}]
    times['total'] = round(sum(times.values()), 1)
    return {'query': q, 'times_ms': times, 'expansion': expansion, 'columns': columns}

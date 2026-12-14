"""A small web UI to check the whole system by hand.

Two pages in one:
  * Live search: type any query, see what BM25, SPLADE++, their RRF fusion and
    the cross-encoder return, with the time each stage took. Optionally add the
    Qwen3-4B expansion (slow the first time, then cached).
    Dense BGE is not live: its vectors are a 25 GB file streamed in ~17 min.
  * Explorer: pick a DL19/DL20 query and compare every saved run side by side,
    with the human relevance grade (0-3) next to each passage, per-query
    nDCG@10, the LLM expansion text and what the router chose.

Run (from ~/search-engine, inside the venv):
    USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 uvicorn se.app:app --port 8000
then open http://localhost:8000
"""
import json
import os
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from se.common import RESULTS, evaluate, load_qrels, load_queries, read_run, run_path

STATIC = os.path.join(os.path.dirname(__file__), 'static')

SYSTEMS = [  # (run name, label) shown in the explorer
    ('bm25', 'BM25'),
    ('splade', 'SPLADE++'),
    ('bge', 'BGE dense'),
    ('bm25-q2d', 'BM25 + LLM expansion'),
    ('rrf3', 'RRF(BM25, SPLADE, BGE)'),
    ('rrf6', 'RRF of 6 lists'),
    ('rrf6+ce100', 'RRF6 >> cross-encoder'),
    ('rrf3+ce100+rrf', 'A (no LLM)'),
    ('rrf6+ce100+rrf', 'B (LLM)'),
    ('router', 'Router'),
]

app = FastAPI(title='MS MARCO hybrid search')
# Endpoints are async on purpose: they then all run on the one event-loop
# thread. Lucene (Java, via pyjnius) is much slower when every request comes
# from a different worker thread. One user at a time is fine for a demo.
_lock = threading.Lock()
_state = {}


# ---------- shared, lazily loaded pieces ----------

def store():
    if 'store' not in _state:
        from se.rerank import PassageStore
        _state['store'] = PassageStore()
    return _state['store']


def passage(docid):
    return store().get(docid)


def explorer_data():
    """Queries, qrels, runs and per-query nDCG, loaded once (~1 min)."""
    if 'explorer' in _state:
        return _state['explorer']
    data = {}
    router = json.load(open(os.path.join(RESULTS, 'router.json')))
    for name in ('dl19', 'dl20'):
        runs, ndcg = {}, {}
        for system, _ in SYSTEMS:
            runs[system] = read_run(run_path(system, name))
            ndcg[system] = evaluate(run_path(system, name), name, per_query=True)['ndcg_cut_10']
        data[name] = {'queries': load_queries(name), 'qrels': load_qrels(name),
                      'runs': runs, 'ndcg': ndcg,
                      'router_b': set(router[name].get('picked_b_qids', []))}
    _state['explorer'] = data
    return data


def expansions():
    from se.llm import Expander
    if 'expanders' not in _state:
        _state['expanders'] = {'base': Expander(),
                               'lora': Expander('lora/qwen3-4b-q2d', rep_penalty=1.2)}
    return _state['expanders']


# ---------- API ----------

@app.get('/')
def index():
    return FileResponse(os.path.join(STATIC, 'index.html'))


@app.get('/api/summary')
def summary():
    out = {}
    for f in ('results.json', 'latency.json', 'router.json'):
        p = os.path.join(RESULTS, f)
        if os.path.exists(p):
            out[f.split('.')[0]] = json.load(open(p))
    return out


@app.get('/api/queries')
async def queries():
    with _lock:
        d = explorer_data()
    out = []
    for name in ('dl19', 'dl20'):
        for qid, q in d[name]['queries'].items():
            out.append({'set': name, 'qid': qid, 'query': q,
                        'ndcg': {s: round(d[name]['ndcg'][s].get(qid, 0.0), 4) for s, _ in SYSTEMS},
                        'router': 'B' if qid in d[name]['router_b'] else 'A'})
    return {'systems': [{'id': s, 'label': l} for s, l in SYSTEMS], 'queries': out}


@app.get('/api/query/{name}/{qid}')
async def query_detail(name: str, qid: str, k: int = 10):
    with _lock:
        d = explorer_data()
        if name not in d or qid not in d[name]['queries']:
            raise HTTPException(404, 'unknown query')
        q = d[name]['queries'][qid]
        qrels = d[name]['qrels'].get(qid, {})
        systems = []
        for s, label in SYSTEMS:
            ranked = sorted(d[name]['runs'][s].get(qid, {}).items(), key=lambda x: -x[1])[:k]
            systems.append({'id': s, 'label': label,
                            'ndcg': round(d[name]['ndcg'][s].get(qid, 0.0), 4),
                            'hits': [{'rank': i + 1, 'docid': doc, 'score': round(sc, 4),
                                      'grade': qrels.get(doc), 'text': passage(doc)}
                                     for i, (doc, sc) in enumerate(ranked)]})
        ex = expansions()
        exp = {k2: e.cache.get(e.key(q)) for k2, e in ex.items()}
        best = sorted(qrels.items(), key=lambda x: -x[1])[:3]
        judged = [{'docid': doc, 'grade': g, 'text': passage(doc)} for doc, g in best]
    grades = {}
    for g in qrels.values():
        grades[g] = grades.get(g, 0) + 1
    return {'set': name, 'qid': qid, 'query': q, 'systems': systems, 'expansion': exp,
            'router': 'B' if qid in d[name]['router_b'] else 'A',
            'qrels_counts': grades, 'best_judged': judged}


class SearchRequest(BaseModel):
    query: str
    use_llm: bool = False
    k: int = 10
    depth: int = 100


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, round(1000 * (time.perf_counter() - t0), 1)


@app.post('/api/search')
async def search(req: SearchRequest):
    q = req.query.strip()
    if not q:
        raise HTTPException(400, 'empty query')
    from se.fusion import rrf
    with _lock:
        if 'bm25' not in _state:
            from se.sparse import make_searcher
            from se.rerank import CrossEncoder
            _state['bm25'] = make_searcher('bm25')
            _state['splade'] = make_searcher('splade')
            _state['ce'] = CrossEncoder()
        bm25, splade, ce = _state['bm25'], _state['splade'], _state['ce']
        times, lists = {}, {}
        lists['bm25'], times['bm25'] = _timed(lambda: {h.docid: h.score for h in bm25.search(q, k=1000)})
        lists['splade'], times['splade'] = _timed(lambda: {h.docid: h.score for h in splade.search(q, k=1000)})
        expansion = None
        if req.use_llm:
            from se.llm import expanded_queries
            ex = expansions()['base']
            cached = ex.key(q) in ex.cache
            out, ms = _timed(lambda: ex.expand({'q': q})['q'])
            expansion = {'text': out, 'cached': cached}
            times['llm' + (' (cache)' if cached else '')] = ms
            qb = expanded_queries({'q': q}, {'q': out}, 'bm25')['q']
            qs = expanded_queries({'q': q}, {'q': out}, 'splade')['q']
            lists['bm25-q2d'], times['bm25-q2d'] = _timed(lambda: {h.docid: h.score for h in bm25.search(qb, k=1000)})
            lists['splade-q2d'], times['splade-q2d'] = _timed(lambda: {h.docid: h.score for h in splade.search(qs, k=1000)})
        fused, times['rrf'] = _timed(lambda: rrf([{'q': r} for r in lists.values()])['q'])
        top = [d for d, _ in sorted(fused.items(), key=lambda x: -x[1])[:req.depth]]
        texts, times['passage fetch'] = _timed(lambda: [passage(d) for d in top])
        scores, times['cross-encoder'] = _timed(lambda: ce.score(q, texts))
        reranked = {d: s for d, s in zip(top, scores)}
        final = rrf([{'q': {d: fused[d] for d in top}}, {'q': reranked}])['q']

        def show(run, n=req.k):
            ranked = sorted(run.items(), key=lambda x: -x[1])[:n]
            return [{'rank': i + 1, 'docid': d, 'score': round(s, 4), 'text': passage(d)}
                    for i, (d, s) in enumerate(ranked)]

        columns = [{'id': s, 'label': s, 'hits': show(r)} for s, r in lists.items()]
        columns += [{'id': 'rrf', 'label': f'RRF of {len(lists)} lists', 'hits': show(fused)},
                    {'id': 'ce', 'label': f'cross-encoder (top {req.depth})', 'hits': show(reranked)},
                    {'id': 'final', 'label': 'final: RRF(fusion, cross-encoder)', 'hits': show(final)}]
    times['total'] = round(sum(v for v in times.values()), 1)
    return {'query': q, 'times_ms': times, 'expansion': expansion, 'columns': columns}

"""Packs everything the explorer and results pages need into demo/data/,
so the online demo needs neither the 89 MB of run files nor the GPU.

    demo/data/explorer.json : per query: top-10 of each system with grades,
                              per-query nDCG, expansions, router choice,
                              best judged passages; plus all passage texts.
    demo/data/results.json, latency.json, router.json : copied
    demo/data/expansions.json : cached LLM expansions of the DL queries

Usage:
    python -m se.export_demo
"""
import json
import os
import shutil

from se.app import SYSTEMS
from se.common import RESULTS, ROOT, evaluate, load_qrels, load_queries, read_run, run_path
from se.llm import Expander
from se.rerank import PassageStore

OUT = os.path.join(ROOT, 'demo', 'data')


def main():
    os.makedirs(OUT, exist_ok=True)
    store = PassageStore()
    base, lora = Expander(), Expander('lora/qwen3-4b-q2d', rep_penalty=1.2)
    router = json.load(open(os.path.join(RESULTS, 'router.json')))
    passages, queries = {}, []
    for name in ('dl19', 'dl20'):
        qs, qrels = load_queries(name), load_qrels(name)
        runs = {s: read_run(run_path(s, name)) for s, _ in SYSTEMS}
        ndcg = {s: evaluate(run_path(s, name), name, per_query=True)['ndcg_cut_10'] for s, _ in SYSTEMS}
        picked_b = set(router[name].get('picked_b_qids', []))
        for qid, q in qs.items():
            rel = qrels.get(qid, {})
            systems = {}
            for s, _ in SYSTEMS:
                ranked = sorted(runs[s].get(qid, {}).items(), key=lambda x: -x[1])[:10]
                systems[s] = [[d, round(sc, 4), rel.get(d)] for d, sc in ranked]
                for d, _ in ranked:
                    passages.setdefault(d, store.get(d))
            best = sorted(rel.items(), key=lambda x: -x[1])[:3]
            for d, _ in best:
                passages.setdefault(d, store.get(d))
            counts = {}
            for g in rel.values():
                counts[g] = counts.get(g, 0) + 1
            queries.append({'set': name, 'qid': qid, 'query': q, 'systems': systems,
                            'ndcg': {s: round(ndcg[s].get(qid, 0.0), 4) for s, _ in SYSTEMS},
                            'router': 'B' if qid in picked_b else 'A',
                            'expansion': {'base': base.cache.get(base.key(q)),
                                          'lora': lora.cache.get(lora.key(q))},
                            'best_judged': [[d, g] for d, g in best],
                            'qrels_counts': counts})
    with open(os.path.join(OUT, 'explorer.json'), 'w') as f:
        json.dump({'systems': [{'id': s, 'label': l} for s, l in SYSTEMS],
                   'queries': queries, 'passages': passages}, f)
    for fn in ('results.json', 'latency.json', 'router.json'):
        shutil.copy(os.path.join(RESULTS, fn), OUT)
    # only the expansions of the 97 DL queries (base model), for the live page
    exp = {q['query']: q['expansion']['base'] for q in queries if q['expansion']['base']}
    with open(os.path.join(OUT, 'expansions.json'), 'w') as f:
        json.dump(exp, f)
    size = sum(os.path.getsize(os.path.join(OUT, x)) for x in os.listdir(OUT))
    print(f'{len(queries)} queries, {len(passages)} passages, {size / 1e6:.1f} MB in {OUT}')


if __name__ == '__main__':
    main()

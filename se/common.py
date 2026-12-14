"""Shared helpers: topics, qrels, run files and evaluation.

A "run" is the ranked list a system returns for every query. We keep it as
    {qid: {docid: score}}
and save it in the standard TREC format, one line per (query, passage):
    qid Q0 docid rank score tag
"""
import os
import re
import subprocess
import sys
from collections import defaultdict

from pyserini.search import get_qrels_file, get_topics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'runs')
RESULTS = os.path.join(ROOT, 'results')
CACHE = os.path.join(ROOT, 'cache')
INDEXES = os.path.join(ROOT, 'indexes')

BM25_INDEX = os.path.join(INDEXES, 'lucene-inverted.msmarco-v1-passage.20221004.252b5e')
SPLADE_INDEX = os.path.join(INDEXES, 'lucene-inverted.msmarco-v1-passage.splade-pp-ed.20230524.a59610')
# 25 GB, kept on the Windows D: drive because C: (which holds WSL) is short on space.
BGE_TARBALL = os.environ.get(
    'BGE_TARBALL',
    '/mnt/d/search-engine-data/faiss-flat.msmarco-v1-passage.bge-base-en-v1.5.20240107.tar.gz')

# Topic set name in Pyserini -> qrels name in Pyserini
SETS = {'dl19': ('dl19-passage', 'dl19-passage'),
        'dl20': ('dl20', 'dl20-passage')}

for d in (RUNS, RESULTS, CACHE):
    os.makedirs(d, exist_ok=True)


PYSERINI_CACHE = os.path.expanduser('~/.cache/pyserini')
# Local copies Pyserini already downloaded once. Reading them directly means a
# run never touches the network (the campus network sometimes breaks TLS).
LOCAL_TOPICS = {'dl19': 'topics.dl19-passage.txt', 'dl20': 'topics.dl20.txt',
                'msmarco-dev': 'topics.msmarco-passage.dev-subset.txt'}
LOCAL_QRELS = {'dl19': 'qrels.dl19-passage.txt', 'dl20': 'qrels.dl20-passage.txt',
               'msmarco-dev': 'qrels.msmarco-passage.dev-subset.txt'}
SETS['msmarco-dev'] = ('msmarco-passage-dev-subset', 'msmarco-passage-dev-subset')


def qrels_file(name):
    local = os.path.join(PYSERINI_CACHE, 'qrels', LOCAL_QRELS[name])
    return local if os.path.exists(local) else get_qrels_file(SETS[name][1])


def load_qrels(name):
    """{qid: {docid: grade}} for a topic set ('dl19', 'dl20' or 'msmarco-dev')."""
    path = qrels_file(name)
    qrels = defaultdict(dict)
    with open(path) as f:
        for line in f:
            qid, _, docid, grade = line.split()
            qrels[qid][docid] = int(grade)
    return dict(qrels)


def load_queries(name, judged_only=True):
    """{qid: query text}. DL20 has 200 topics but only 54 were judged;
    unjudged ones cannot be scored, so we skip them by default."""
    local = os.path.join(PYSERINI_CACHE, 'topics', LOCAL_TOPICS[name])
    if os.path.exists(local):
        with open(local) as f:
            queries = dict(line.rstrip('\n').split('\t', 1) for line in f if line.strip())
    else:
        topics = get_topics(SETS[name][0])
        queries = {str(q): t['title'] for q, t in topics.items()}
    if judged_only:
        judged = load_qrels(name)
        queries = {q: t for q, t in queries.items() if q in judged}
    return queries


def write_run(run, path, tag='run', depth=1000):
    with open(path, 'w') as f:
        for qid in sorted(run, key=lambda x: int(x)):
            ranked = sorted(run[qid].items(), key=lambda x: -x[1])[:depth]
            for rank, (docid, score) in enumerate(ranked, 1):
                f.write(f'{qid} Q0 {docid} {rank} {score:.6f} {tag}\n')


def read_run(path):
    run = defaultdict(dict)
    with open(path) as f:
        for line in f:
            qid, _, docid, _, score, _ = line.split()
            run[qid][docid] = float(score)
    return dict(run)


def run_path(system, name):
    return os.path.join(RUNS, f'{system}.{name}.txt')


def evaluate(path, name, per_query=False):
    """Score a run file with trec_eval (the official TREC tool).

    -l 2: on DL, a grade of 2 or more counts as "relevant" for recall/MAP.
    -c:   average over every judged query, even ones the run missed.
    Returns {'ndcg_cut_10': x, 'recall_1000': y, 'map': z}, or with
    per_query=True, {metric: {qid: value}}.
    """
    cmd = [sys.executable, '-m', 'pyserini.eval.trec_eval', '-c', '-l', '2',
           '-m', 'ndcg_cut.10', '-m', 'recall.1000', '-m', 'map']
    if per_query:
        cmd.append('-q')
    cmd += [qrels_file(name), path]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    scores = defaultdict(dict)
    for line in out.splitlines():
        m = re.match(r'^(\S+)\s+(\S+)\s+([\d.]+)$', line.strip())
        if m:
            metric, qid, value = m.groups()
            scores[metric][qid] = float(value)
    if per_query:
        return {m: {q: v for q, v in d.items() if q != 'all'} for m, d in scores.items()}
    return {m: d['all'] for m, d in scores.items()}


def report(system, name):
    s = evaluate(run_path(system, name), name)
    print(f'{system:28s} {name}  nDCG@10={s["ndcg_cut_10"]:.4f}  '
          f'R@1k={s["recall_1000"]:.4f}  MAP={s["map"]:.4f}')
    return s

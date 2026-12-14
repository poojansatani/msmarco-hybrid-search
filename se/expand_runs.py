"""Stage 6b: retrieve with LLM-expanded queries.

Reads the cached expansions (se.llm must have run first, with the same
adapter) and writes runs named <system>-q2d[-lora].

Usage:
    python -m se.expand_runs bm25 splade            # base model expansions
    python -m se.expand_runs bm25 splade bge --adapter lora/qwen3-4b-q2d
"""
import argparse

from se.common import load_queries, report, run_path, write_run
from se.llm import Expander, expanded_queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('systems', nargs='+')
    ap.add_argument('--adapter', default=None)
    ap.add_argument('--rep-penalty', type=float, default=None)
    args = ap.parse_args()
    suffix = '-q2d-lora' if args.adapter else '-q2d'

    ex = Expander(args.adapter, rep_penalty=args.rep_penalty)
    # Anything not in the cache yet gets generated here; the rest is instant.
    passages = {name: ex.expand(load_queries(name)) for name in ('dl19', 'dl20')}
    del ex  # frees nothing if all came from cache; otherwise releases the LLM

    sparse = [s for s in args.systems if s in ('bm25', 'splade')]
    for system in sparse:
        from se.sparse import make_searcher, retrieve
        searcher = make_searcher(system)
        for name in ('dl19', 'dl20'):
            qs = expanded_queries(load_queries(name), passages[name], system)
            run, _ = retrieve(searcher, qs)
            write_run(run, run_path(system + suffix, name), tag=system + suffix)
            report(system + suffix, name)
        del searcher

    if 'bge' in args.systems:
        from se.dense import search_sets
        named = {name: expanded_queries(load_queries(name), passages[name], 'bge')
                 for name in ('dl19', 'dl20')}
        runs, _ = search_sets(named)
        for name, run in runs.items():
            write_run(run, run_path('bge' + suffix, name), tag='bge' + suffix)
            report('bge' + suffix, name)


if __name__ == '__main__':
    main()

"""Significance tests on per-query scores.

DL19 has 43 queries and DL20 has 54. With so few queries, a gain of 0.01 could
be luck: a couple of queries going up by chance. A significance test asks:
"if the two systems were really equally good, how often would we see a
difference this big?" That probability is the p-value.

Both tests below are *paired*: they compare system A and B on the same query,
because some queries are just harder than others for every system.

  * paired t-test: assumes the per-query differences are roughly normal.
  * randomization (permutation) test: makes no such assumption. For each
    query we randomly swap A's and B's score (if they were equally good,
    the labels would not matter), recompute the mean difference, repeat
    100,000 times, and see how often it is as extreme as the real one.

When we run many tests at once, some will look "significant" by luck, so we
also apply the Bonferroni correction (p x number of tests).
"""
import numpy as np
from scipy import stats


def paired_t(a, b):
    return float(stats.ttest_rel(a, b).pvalue)


def randomization(a, b, trials=100_000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    observed = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(trials, len(d)))
    fake = np.abs((signs * d).mean(axis=1))
    return float((np.sum(fake >= observed - 1e-12) + 1) / (trials + 1))


def compare(per_query_a, per_query_b):
    """per_query_*: {qid: score}. Uses only queries both have."""
    qids = sorted(set(per_query_a) & set(per_query_b))
    a = np.array([per_query_a[q] for q in qids])
    b = np.array([per_query_b[q] for q in qids])
    return {'n': len(qids), 'mean_a': a.mean(), 'mean_b': b.mean(),
            'diff': a.mean() - b.mean(), 'wins': int((a > b).sum()),
            'losses': int((a < b).sum()), 't_p': paired_t(a, b),
            'rand_p': randomization(a, b)}

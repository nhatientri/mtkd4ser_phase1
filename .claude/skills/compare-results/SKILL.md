---
name: compare-results
description: Decide whether one model, config or experiment really beats another, accounting for seed noise and small evaluation sets, and report results honestly. Use when comparing runs, deciding whether to keep or discard a change, choosing between configurations, or writing up numbers for a report or paper.
---

# Compare results

Use the project's own comparison tools and thresholds if its CLAUDE.md or docs define them. Otherwise follow this method. Either way, report in the format below.

## Method
1. **Measure the noise first.**
   - The baseline's seed-to-seed spread (std over seeds).
   - The size of the eval set, and how much one example moves the metric, both overall and in the smallest class or group. On a small dev set one example can be worth several points.
   - A difference smaller than this noise is not evidence of anything.
2. **Several seeds per side.** Three is a typical minimum. Never decide from one run vs one run, and never compare a best-of-N against a single run. If there aren't enough runs, say so and say how many more are needed instead of giving a verdict.
3. **Paired bootstrap** over the same eval examples (snippet below).
   - First check that both sides were evaluated on identical examples in the same order.
   - Resample eval examples with replacement, within each group if the metric averages over groups.
   - On each resample, compute the metric for every seed, average the seeds on each side, and take the difference.
   - Report the mean gain, its 95% CI and P(gain > 0).
4. **Decision.** If the CI's lower bound is above 0, the gain is real. Otherwise it's "not significant": say so plainly and keep the simpler option.
5. **Break it down by group** (language, class, domain). Did one group improve at another's expense? An average gain can hide a loss that matters.
6. **Confirm before keeping.** After many attempts, some will pass by chance. A single-seed screen that passes needs fresh seeds before the change is kept.
7. **Decide on dev; test is for final reporting.** Choosing anything (epochs, configs, ideas) by test results makes the test score optimistic.

## Reporting
- mean ± std over seeds or folds, or the gain with its 95% CI
- the number of seeds and folds, and the eval-set size
- per-group numbers next to the average
- "not significant" when the CI includes 0, never "slightly better"

## Paired bootstrap snippet
For repos without their own script:

```python
import numpy as np

def unweighted_recall(y, p, g=None):
    return np.mean([(p[y == c] == c).mean() for c in np.unique(y)])

def group_mean_ur(y, p, g):
    """Mean over groups (e.g. languages) of each group's unweighted recall."""
    return np.mean([unweighted_recall(y[g == k], p[g == k]) for k in np.unique(g)])

def paired_bootstrap(y, base_preds, cand_preds, metric=unweighted_recall,
                     groups=None, n_boot=2000, seed=0):
    """y: (N,) labels. base_preds / cand_preds: lists of (N,) predictions, one per seed.
    groups: (N,) group ids or None. Returns (gain, (ci_lo, ci_hi), P(gain > 0))."""
    y = np.asarray(y)
    g = np.zeros(len(y), int) if groups is None else np.asarray(groups)
    base, cand = [np.asarray(p) for p in base_preds], [np.asarray(p) for p in cand_preds]
    strata = [np.flatnonzero(g == k) for k in np.unique(g)]  # resample within each group

    def gain(idx):
        side = lambda preds: np.mean([metric(y[idx], p[idx], g[idx]) for p in preds])
        return side(cand) - side(base)

    rng = np.random.default_rng(seed)
    boots = np.array([gain(np.concatenate([rng.choice(s, len(s)) for s in strata]))
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return gain(np.arange(len(y))), (lo, hi), float((boots > 0).mean())
```

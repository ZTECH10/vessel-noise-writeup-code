"""R9 Is the 8-model disagreement an uncertainty interval? On the held-out mixtures (where the truth is known): rank correlation
of the 8-model spread (standard deviation of the share) with the ensemble's absolute error, and how often the truth lies inside
the 8-model range [min, max] and inside mean ± 2 sd; overall and by true-share bin.

Pre-registered (CHANGELOG.md, R9): coverage < 80% → the paper does not call the spread an uncertainty interval.
Usage: python scripts/17_disagreement.py      Output: results/disagreement.json
"""
import json
import numpy as np
from scipy.stats import spearmanr

P = np.load('results/heldout_preds.npz'); S = np.clip(P['share'].astype(np.float64), 0, 1); y = P['y'].astype(np.float64)
ens = S.mean(0); err = np.abs(ens - y); sd = S.std(0); lo, hi = S.min(0), S.max(0)
inside = (y >= lo) & (y <= hi); inside2 = np.abs(y - ens) <= 2 * sd


def block(k):
    r = spearmanr(sd[k], err[k])
    return dict(n=int(k.sum()), spearman_spread_vs_abs_error=float(r.statistic), coverage_min_max=float(inside[k].mean()),
                coverage_mean_pm_2sd=float(inside2[k].mean()), median_spread=float(np.median(sd[k])), median_abs_error=float(np.median(err[k])),
                top10pct_spread_share_of_sq_error=float((err[k] ** 2)[sd[k] >= np.quantile(sd[k], .9)].sum() / (err[k] ** 2).sum()))


bins = {'none': y == 0, '0-0.05': (y > 0) & (y <= .05), '0.05-0.2': (y > .05) & (y <= .2), '0.2-0.5': (y > .2) & (y <= .5), '0.5-1': y > .5}
out = dict(models=int(S.shape[0]), overall=block(np.ones_like(y, bool)), by_share_bin={k: block(v) for k, v in bins.items()})
json.dump(out, open('results/disagreement.json', 'w'), indent=1); print(json.dumps(out, indent=1))

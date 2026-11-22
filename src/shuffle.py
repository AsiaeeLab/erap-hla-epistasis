"""Amino-acid weight permutation tests under raw and scale-invariant statistics.

Because permuting a 20-residue weight vector across peptides alters predictor dispersion
sd(D), each permutation run evaluates three statistics in parallel on identical draws:

    beta      raw OLS slope on P1 specificity weight D
    t         beta / SE(beta), invariant to predictor scaling
    beta_sd   beta * sd(D), standardized effect size
"""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm

STATISTICS = ("beta", "t", "beta_sd")


def _statistics(y, X, D, cov_type):
    fit = sm.OLS(y, X).fit(cov_type=cov_type)
    beta = float(fit.params[1])
    se = float(fit.bse[1])
    return {
        "beta": beta,
        "t": beta / se if se > 0 else float("nan"),
        "beta_sd": beta * float(np.std(D)),
    }


def weight_shuffle(y, p1, wmap, design, rng, n_draws=1000, cov_type="HC1", keep_draws=False):
    """Permute weight vector across 20 amino acids and compute empirical one- and two-sided p-values."""
    residues = sorted(wmap)
    p1 = list(p1)
    y = np.asarray(y, dtype=float)

    d_obs = np.array([wmap[a] for a in p1], dtype=float)
    observed = _statistics(y, design(d_obs), d_obs, cov_type)

    draws = {k: np.empty(n_draws) for k in STATISTICS}
    sd_d = np.empty(n_draws)
    for i in range(n_draws):
        vals = [wmap[a] for a in residues]
        rng.shuffle(vals)
        permuted = dict(zip(residues, vals))
        d = np.array([permuted[a] for a in p1], dtype=float)
        s = _statistics(y, design(d), d, cov_type)
        for k in STATISTICS:
            draws[k][i] = s[k]
        sd_d[i] = float(np.std(d))

    out = {
        "n_draws": n_draws,
        "cov_type": cov_type,
        "sd_D_observed": float(np.std(d_obs)),
        "observed": observed,
        "null": {},
    }
    for k in STATISTICS:
        a = draws[k]
        o = observed[k]
        entry = {
            "p_right": float((np.sum(a >= o) + 1) / (n_draws + 1)),
            "p_left": float((np.sum(a <= o) + 1) / (n_draws + 1)),
            "p_two_sided_abs": float((np.sum(np.abs(a) >= abs(o)) + 1) / (n_draws + 1)),
            "null_mean": float(a.mean()),
            "null_sd": float(a.std()),
            "null_median": float(np.median(a)),
            "null_min": float(a.min()),
            "null_max": float(a.max()),
            "n_distinct_draws": int(len(np.unique(np.round(a, 10)))),
        }
        if keep_draws:
            entry["draws"] = a.tolist()
        out["null"][k] = entry
        if not (entry["null_sd"] > 0 and entry["n_distinct_draws"] > 1):
            raise ValueError(
                f"degenerate shuffle null for statistic {k}: sd {entry['null_sd']}, "
                f"{entry['n_distinct_draws']} distinct draws in {n_draws}"
            )
    out["sd_D_permuted_median"] = float(np.median(sd_d))
    out["sd_D_permuted_min"] = float(sd_d.min())
    out["sd_D_permuted_max"] = float(sd_d.max())
    return out


def design_from_columns(other_columns):
    """Build design matrix callback placing weight vector D in column 1 after intercept."""

    def design(d):
        return sm.add_constant(np.column_stack([d] + list(other_columns)))

    return design

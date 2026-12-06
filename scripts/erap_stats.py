"""Shared estimators for the 11-erap ledger.

All functions are deterministic given their inputs; permutation draws use a seeded
random.Random passed by the caller.
"""
from __future__ import annotations

import numpy as np
import statsmodels.api as sm


def design(D, Z):
    """[1, D, Z] with Z an (n, k) array (k may be 0)."""
    D = np.asarray(D, dtype=float).reshape(-1, 1)
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    if Z.size == 0:
        Z = np.zeros((len(D), 0))
    return np.column_stack([np.ones(len(D)), D, Z])


def residualize(v, Z):
    """M_Z v, where M_Z projects off [1, Z]."""
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    A = np.column_stack([np.ones(len(v)), Z]) if Z.size else np.ones((len(v), 1))
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ coef


def fit_with_information(y, D, Z):
    """OLS with HC1 SE plus incremental fit and residualized design information for D.

    delta_r2   = R2(full) - R2(without D)
    partial_r2 = delta_r2 / (1 - R2(without D))
    info_DMD   = D' M_Z D (Frisch-Waugh-Lovell denominator), reported with sd(D) and
                 sd(M_Z D) so that marginal and residual spread can be compared.
    """
    y = np.asarray(y, dtype=float)
    D = np.asarray(D, dtype=float)
    X = design(D, Z)
    full = sm.OLS(y, X).fit(cov_type="HC1")
    X0 = np.delete(X, 1, axis=1)
    red = sm.OLS(y, X0).fit()
    rD = residualize(D, Z)
    ry = residualize(y, Z)
    info = float(rD @ rD)
    beta_fwl = float(rD @ ry / info) if info > 0 else float("nan")
    r2, r20 = float(full.rsquared), float(red.rsquared)
    return {
        "n": int(len(y)),
        "beta_D": float(full.params[1]),
        "se_D": float(full.bse[1]),
        "t_D": float(full.tvalues[1]),
        "p_wald_two_sided": float(full.pvalues[1]),
        "r2_full": r2,
        "r2_without_D": r20,
        "delta_r2": r2 - r20,
        "partial_r2": (r2 - r20) / (1 - r20) if r20 < 1 else float("nan"),
        "sd_D": float(np.std(D)),
        "sd_D_residualized": float(np.sqrt(info / len(D))),
        "info_DtMzD": info,
        "info_ratio_residual_to_marginal": info / float(((D - D.mean()) ** 2).sum())
        if np.var(D) > 0 else float("nan"),
        "beta_D_fwl_check": beta_fwl,
        "params": full.params.tolist(),
        "bse": full.bse.tolist(),
    }


def residue_permutation(y, p1, wmap, Z, seed, n_draws=1000):
    """Residue-label benchmark on identical draws for beta, HC1 t and beta*sd(D).

    Returns right-tail (directional) and two-sided (|statistic|) plus-one Monte Carlo
    probabilities for each statistic. Uses shuffle.weight_shuffle so the draw stream is the
    one used throughout the project.
    """
    import random
    import shuffle as SH

    Z = np.asarray(Z, dtype=float)
    cols = [Z[:, j] for j in range(Z.shape[1])] if Z.size else []
    res = SH.weight_shuffle(y, p1, wmap, SH.design_from_columns(cols),
                            random.Random(seed), n_draws=n_draws)
    return res


def quantile_type6(x, q):
    """Hyndman-Fan type 6 (Weibull) quantile, the convention of Python statistics.quantiles."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    h = (n + 1) * q
    lo = int(np.floor(h))
    if lo < 1:
        return float(x[0])
    if lo >= n:
        return float(x[-1])
    return float(x[lo - 1] + (h - lo) * (x[lo] - x[lo - 1]))


def robust_z_type6(values):
    """(v - median) / IQR with type-6 quartiles."""
    v = np.asarray(values, dtype=float)
    med = float(np.median(v))
    iqr = quantile_type6(v, 0.75) - quantile_type6(v, 0.25)
    return (v - med) / iqr


def kitagawa_oaxaca(share_a, mean_a, share_b, mean_b):
    """Symmetric (two-fold, midpoint-weighted) Kitagawa decomposition over groups g.

    total = sum_g s_a m_a - sum_g s_b m_b
          = sum_g (s_a + s_b)/2 (m_a - m_b)     within-group (rate) component
          + sum_g (m_a + m_b)/2 (s_a - s_b)     composition component
    Inputs are dicts keyed by group; shares within each arm must sum to 1.
    """
    groups = sorted(set(share_a) | set(share_b))
    within, comp, by_group = 0.0, 0.0, {}
    for g in groups:
        sa, sb = share_a.get(g, 0.0), share_b.get(g, 0.0)
        ma, mb = mean_a.get(g, 0.0), mean_b.get(g, 0.0)
        w = 0.5 * (sa + sb) * (ma - mb)
        c = 0.5 * (ma + mb) * (sa - sb)
        within += w
        comp += c
        by_group[g] = {"within": w, "composition": c, "share_a": sa, "share_b": sb,
                       "mean_a": ma, "mean_b": mb}
    total = sum(share_a.get(g, 0) * mean_a.get(g, 0) for g in groups) - \
        sum(share_b.get(g, 0) * mean_b.get(g, 0) for g in groups)
    return {"total": total, "within": within, "composition": comp, "by_group": by_group}


def tobit(y, X, left=None, right=None):
    """Two-limit Tobit MLE. left/right are boolean masks of censored observations whose
    recorded y equals the censoring point. Returns beta, SE (inverse observed information),
    sigma and log-likelihood."""
    from scipy import optimize, stats

    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    left = np.zeros(n, bool) if left is None else np.asarray(left, bool)
    right = np.zeros(n, bool) if right is None else np.asarray(right, bool)
    mid = ~(left | right)

    def nll(theta):
        b, ls = theta[:k], theta[k]
        s = np.exp(ls)
        mu = X @ b
        ll = np.zeros(n)
        ll[mid] = stats.norm.logpdf(y[mid], mu[mid], s)
        ll[left] = stats.norm.logcdf((y[left] - mu[left]) / s)
        ll[right] = stats.norm.logsf((y[right] - mu[right]) / s)
        return -ll.sum()

    def nll_mean(theta):
        return nll(theta) / n

    b0, *_ = np.linalg.lstsq(X, y, rcond=None)
    s0 = np.log(np.std(y - X @ b0))
    opt = optimize.minimize(nll_mean, np.r_[b0, s0], method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 5000})
    from statsmodels.tools.numdiff import approx_hess
    H = approx_hess(opt.x, nll)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    return {"beta": opt.x[:k].tolist(), "se": se[:k].tolist(), "sigma": float(np.exp(opt.x[k])),
            "loglik": float(-opt.fun), "converged": bool(opt.success),
            "n_left": int(left.sum()), "n_right": int(right.sum()), "n": int(n)}

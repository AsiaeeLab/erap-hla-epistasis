"""Two-condition model with a condition-specific slope on D."""
from __future__ import annotations

import numpy as np
import statsmodels.api as sm


def two_condition_fit(y, D, Z, cond, groups):
    """y = a + bD*D + dD*D*cond + c*cond + Z*g + (Z*cond)*h + e, SE clustered on groups."""
    y = np.asarray(y, float)
    D = np.asarray(D, float)
    Z = np.asarray(Z, float)
    c = np.asarray(cond, float)
    X = np.column_stack([np.ones(len(y)), D, D * c, c, Z, Z * c[:, None]])
    keep = X.std(axis=0) > 0
    keep[0] = True
    X = X[:, keep]
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": codes})
    return {
        "n_rows": int(len(y)),
        "n_clusters": int(codes.max() + 1),
        "beta_D_condition0": float(fit.params[1]),
        "se_D_condition0": float(fit.bse[1]),
        "delta_beta_D_condition1": float(fit.params[2]),
        "se_delta": float(fit.bse[2]),
        "p_delta_two_sided": float(fit.pvalues[2]),
        "beta_D_condition1": float(fit.params[1] + fit.params[2]),
        "se_D_condition1": float(np.sqrt(fit.cov_params()[1, 1] + fit.cov_params()[2, 2]
                                         + 2 * fit.cov_params()[1, 2])),
    }

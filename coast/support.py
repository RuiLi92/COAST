"""Support eligibility (propensity floor + cell ESS) and global overlap diagnostics."""
from __future__ import annotations

import numpy as np

from .catalog import IS_REGULAR, N_ACTIONS
from .logging_policy import N_STRATA

EPS = 0.01
ESS_MIN = 0.20


def cell_ess(stratum: np.ndarray, action: np.ndarray, mu: np.ndarray, eps: float = EPS):
    """Normalized ESS/n per (stratum, action) cell; NaN for empty cells."""
    w = 1.0 / np.maximum(mu, eps)
    sw = np.zeros((N_STRATA, N_ACTIONS))
    sw2 = np.zeros((N_STRATA, N_ACTIONS))
    cnt = np.zeros((N_STRATA, N_ACTIONS))
    np.add.at(sw, (stratum, action), w)
    np.add.at(sw2, (stratum, action), w * w)
    np.add.at(cnt, (stratum, action), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = sw ** 2 / (sw2 * cnt)
    ratio[cnt == 0] = np.nan
    return ratio, cnt


class SupportMask:
    """A_sup(x): mu(a|x) >= eps and validation ESS/n_cell >= 0.20 (empty cells fail)."""

    def __init__(self, logging_policy, val_stratum, val_action, val_mu, eps=EPS, ess_min=ESS_MIN):
        self.lp = logging_policy
        self.eps = eps
        self.ratio, self.count = cell_ess(val_stratum, val_action, val_mu, eps)
        self.cell_ok = np.nan_to_num(self.ratio, nan=0.0) >= ess_min

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x2 = np.atleast_2d(x)
        mu = self.lp.propensities(x2)
        s = self.lp.strat.stratum(x2)
        m = (mu >= self.eps) & self.cell_ok[s]
        return m if x.ndim == 2 else m[0]


def global_overlap(pi_logged: np.ndarray, mu: np.ndarray, eps: float = EPS) -> dict:
    """ESS/n with w_i = pi(a_i|x_i)/max(mu_i, eps); n counts every record incl. zero weights."""
    w = pi_logged / np.maximum(mu, eps)
    n = len(w)
    denom = n * np.sum(w * w)
    return {"ess_over_n": float(np.sum(w) ** 2 / denom) if denom > 0 else 0.0,
            "max_weight": float(np.max(w)) if n else 0.0, "n": int(n)}


def execution_shares(actions: np.ndarray) -> dict:
    reg = IS_REGULAR[actions.astype(int)]
    return {"regular": float(reg.mean()), "exploratory": float(1 - reg.mean())}

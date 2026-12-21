"""Serving-time admission gates.

FullGate (COAST): projected 0.95-quantile + validated margin <= budget and
projected calibrated risk <= 0.05. PointGate: LightGBM mean prediction
<= budget (its raw binary score is kept for ECE). UnprojectedGate: FullGate
without the action-order projection. PassGate admits every route.
"""
from __future__ import annotations

import numpy as np

from .catalog import N_ACTIONS, NORET
from .models import LatencyMeanModel, LatencyQuantileModel, RiskModel
from .projection import project_actions

RISK_CUTOFF = 0.05


class PassGate:
    name = "pass"
    has_risk = False

    def assess(self, x):
        return np.ones(N_ACTIONS, bool), None


class FullGate:
    name = "full"
    has_risk = True

    def __init__(self, qmodel: LatencyQuantileModel, risk: RiskModel, margin_ms: float, budget_ms: float,
                 project: bool = True, risk_cutoff: float = RISK_CUTOFF):
        self.qm, self.risk, self.margin, self.budget = qmodel, risk, margin_ms, budget_ms
        self.project, self.cutoff = project, risk_cutoff

    def predict(self, x):
        t = self.qm.predict_all(x)
        p = self.risk.predict_all(x)
        if self.project:
            both = project_actions(np.vstack([t, p]))
            t, p = both[:1], both[1:]
        return t + self.margin, p

    def assess(self, x):
        t, p = self.predict(x)
        safe = (t[0] <= self.budget) & (p[0] <= self.cutoff)
        safe[NORET] = True
        return safe, p[0]

    def safe_matrix(self, x):
        """Vectorized admissible sets for many states (offline margin selection)."""
        t = self.qm.predict_all(x)
        p = self.risk.predict_all(x)
        if self.project:
            t, p = project_actions(t), project_actions(p)
        return t, p


class PointGate:
    name = "point"
    has_risk = True

    def __init__(self, mean_model: LatencyMeanModel, risk: RiskModel, budget_ms: float):
        self.mm, self.risk, self.budget = mean_model, risk, budget_ms

    def assess(self, x):
        mean = self.mm.predict_all(x)[0]
        safe = mean <= self.budget
        safe[NORET] = True
        return safe, self.risk.predict_raw_all(x)[0]


def select_margin(gate: FullGate, x, a, t_ret, mu, proposal, budget_ms, target=0.005, grid_step=0.1,
                  max_margin=40.0, eps=0.01):
    """Smallest margin on a 0.1 ms grid keeping validation retrieval violations below target.

    The violation rate of the executed (gated) policy pi^g is estimated off-policy
    on base-load validation records: mean_i pi^g(a_i|x_i)/max(mu_i,eps) * 1[T_i > budget].
    """
    t, p = gate.safe_matrix(x)
    q = proposal
    viol = (t_ret > budget_ms).astype(float)
    idx = np.arange(len(a))
    w_log = 1.0 / np.maximum(mu, eps)
    rate = float("nan")
    for m in np.arange(0.0, max_margin + 1e-9, grid_step):
        safe = ((t + m) <= budget_ms) & (p <= gate.cutoff)
        safe[:, NORET] = True
        w = q * safe
        z = w.sum(1)
        pi_a = np.where(z > 0, w[idx, a] / np.where(z > 0, z, 1.0), (a == NORET).astype(float))
        rate = float(np.mean(pi_a * w_log * viol))
        if rate < target:
            return round(float(m), 1), rate
    return max_margin, rate

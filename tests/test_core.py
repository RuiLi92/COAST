"""Unit tests for the COAST method components."""
import json
from pathlib import Path

import numpy as np
import pytest

from coast import checks as CK
from coast import metrics as MT
from coast.catalog import ACTIONS, FAMILY_GRIDS, IS_REGULAR, N_ACTIONS, NORET, REGULAR_MIXTURE, find
from coast.drift import DriftMonitor
from coast.gate import PassGate
from coast.logging_policy import LoggingPolicy, Stratifier
from coast.policy import dr_value, masked_softmax, train_policy
from coast.projection import is_monotone, project_actions
from coast.router import FixedProposal, ServingRouter
from coast.support import cell_ess, global_overlap

ROOT = Path(__file__).resolve().parents[1]


def test_catalog():
    assert N_ACTIONS == 25
    assert sum(IS_REGULAR) == 6
    assert abs(sum(REGULAR_MIXTURE.values()) - 1.0) < 1e-12
    assert ACTIONS[NORET].retriever == "noret"
    for grid in FAMILY_GRIDS:
        assert len(set(grid.ravel())) == 8


def test_projection_monotone_and_exact():
    rng = np.random.default_rng(0)
    h = rng.random((200, 25))
    z = project_actions(h)
    assert is_monotone(z)
    # Already-monotone vectors are fixed points.
    assert np.allclose(project_actions(z), z, atol=1e-8)
    # KKT check: projection residual is orthogonal to the projected point within each family.
    for grid in FAMILY_GRIDS:
        r = (h - z)[:, grid].reshape(len(h), -1)
        zz = z[:, grid].reshape(len(h), -1)
        assert np.all(np.abs((r * zz).sum(1)) < 1e-6)


def test_executed_policy_renormalizes_and_defaults_to_noret():
    class Gate:
        has_risk = True

        def __init__(self, safe):
            self.safe = safe

        def assess(self, x):
            return self.safe.copy(), np.zeros(N_ACTIONS)

    class Prop:
        def __call__(self, x):
            q = np.zeros(N_ACTIONS)
            q[[3, 5, 14]] = [0.2, 0.3, 0.5]
            return q

    safe = np.ones(N_ACTIONS, bool)
    safe[14] = False
    r = ServingRouter(Prop(), gate=Gate(safe))
    x = np.zeros(18)
    picks = [r.decide(x, i, u, 0.0, None)["action"] for i, u in enumerate(np.linspace(0.001, 0.999, 1000))]
    share5 = np.mean(np.array(picks) == 5)
    assert 14 not in picks
    assert abs(share5 - 0.3 / 0.5) < 0.01
    dec = r.decide(x, 0, 0.5, 0.0, None)
    assert dec["top"] == 14 and dec["vetoed"]
    none_safe = np.zeros(N_ACTIONS, bool)
    none_safe[NORET] = True
    r2 = ServingRouter(Prop(), gate=Gate(none_safe))
    d2 = r2.decide(x, 0, 0.5, 0.0, None)
    assert d2["action"] == NORET and d2["noret_default"]
    assert ServingRouter(FixedProposal(7), gate=PassGate()).decide(x, 0, 0.3, 0.0, None)["action"] == 7


def test_dr_unbiased_and_clipping_bias():
    rng = np.random.default_rng(1)
    n, k = 200_000, 4
    Q = np.array([0.2, 0.5, 0.6, 0.4])
    mu = np.array([0.4, 0.3, 0.2, 0.1])
    a = rng.choice(k, n, p=mu)
    y = (rng.random(n) < Q[a]).astype(float)
    pi = np.tile([0.0, 0.2, 0.6, 0.2], (n, 1))
    truth = float(pi[0] @ Q)
    qhat_bad = np.tile(Q + np.array([0.1, -0.2, 0.15, 0.3]), (n, 1))
    pad = lambda m: np.hstack([m, np.zeros((n, N_ACTIONS - k))])  # noqa: E731
    v = dr_value(pad(pi), pad(qhat_bad), a, y, mu[a], eps=0.01).mean()
    assert abs(v - truth) < 0.01
    # Floor above the propensity leaves bias pi (1 - mu/c) (Q_hat - Q).
    c = 0.2
    v_c = dr_value(pad(pi), pad(qhat_bad), a, y, mu[a], eps=c).mean()
    bias = sum(pi[0, j] * (1 - mu[j] / max(mu[j], c)) * (qhat_bad[0, j] - Q[j]) for j in range(k))
    assert abs((v_c - truth) - bias) < 0.01


def test_cell_ess_and_global_overlap():
    s = np.array([0, 0, 0, 1])
    a = np.array([2, 2, 2, 3])
    mu = np.array([0.5, 0.5, 0.5, 0.02])
    ratio, cnt = cell_ess(s, a, mu)
    assert ratio[0, 2] == pytest.approx(1.0)
    assert ratio[1, 3] == pytest.approx(1.0)  # singleton cell
    assert np.isnan(ratio[0, 0])
    mu2 = np.array([0.02, 0.5, 0.5, 0.5])
    ratio2, _ = cell_ess(s, a, mu2)
    assert ratio2[0, 2] < 0.6
    g = global_overlap(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.25, 0.5, 0.5, 0.5]))
    assert g["ess_over_n"] == pytest.approx(0.25) and g["max_weight"] == pytest.approx(4.0)


def test_logging_propensities_sum_to_one_and_floor():
    strat = Stratifier(np.array([2.5, 3.0, 3.5, 4.0]), 2.0, np.array([8.0, 14.0]))
    lp = LoggingPolicy(strat)
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (500, 18))
    x[:, 3] = rng.uniform(2, 5, 500)
    x[:, 12] = rng.integers(0, 6, 500)
    x[:, 17] = rng.uniform(0.5, 2.5, 500)
    x[:, 0] = rng.uniform(4, 20, 500)
    mu = lp.propensities(x)
    assert np.allclose(mu.sum(1), 1.0)
    explored = lp.explored[strat.stratum(x)]
    pos = mu[explored][:, ~IS_REGULAR]
    assert np.all((pos == 0) | (pos >= 0.01 - 1e-12))


def test_masked_softmax_and_policy_training_respects_mask():
    rng = np.random.default_rng(3)
    n = 3000
    x = rng.normal(0, 1, (n, 18))
    mask = np.zeros((n, N_ACTIONS), bool)
    mask[:, [0, 5, 13, 14]] = True
    a = rng.choice([0, 5, 13, 14], n)
    mu = np.full(n, 0.25)
    qtrue = np.zeros((n, N_ACTIONS))
    qtrue[:, 13] = 0.7
    qtrue[:, [0, 5, 14]] = [0.3, 0.4, 0.5]
    y = (rng.random(n) < qtrue[np.arange(n), a]).astype(float)
    qhat = qtrue + 0.05
    chat = np.full((n, N_ACTIONS), 1.0)
    d = {"x": x, "mask": mask, "a": a, "y": y, "mu": mu, "qhat": qhat, "chat": chat}
    cfg = {"hidden": 32, "layers": 2, "lr": 3e-3, "batch_size": 256, "max_epochs": 15, "patience": 5}
    pol, info = train_policy(d, d, 1.2, 0.1, 0.0, 1.0, 0, cfg)
    p = pol.probs(x, mask)
    assert np.allclose(p[:, ~mask[0]], 0.0)
    assert p[:, 13].mean() > 0.6
    assert np.allclose(masked_softmax(np.zeros((1, 3)), np.array([[True, False, True]])), [[0.5, 0, 0.5]])


def test_drift_monitor_activation_and_hysteresis():
    rng = np.random.default_rng(4)
    ref = rng.normal(0, 1, (20000, 18))
    mon = DriftMonitor(ref, window=2000, refresh_ms=1.0, dwell_ms=10.0)
    for row in rng.normal(0, 1, (2000, 18)):
        mon.add(row, 10.0)
    mon.refresh(1.0)
    assert not mon.active and mon.kl() < 0.15
    for row in rng.normal(1.5, 1, (2000, 18)):
        mon.add(row, 10.0)
    mon.refresh(3.0)
    assert mon.active
    for row in rng.normal(0, 1, (2000, 18)):
        mon.add(row, 10.0)
    mon.refresh(5.0)
    assert mon.active  # dwell not yet satisfied
    mon.refresh(16.0)
    assert not mon.active


def test_published_table_checks():
    d = json.loads((ROOT / "data" / "published_aggregates.json").read_text())
    t9 = CK.check_table09(d["table09_replay_bins"])
    assert t9["S_max"] == 4861 and t9["timely_vetoes_lower_bound"] == 7754 and t9["all_consistent"]
    assert CK.check_table10(d["table10_controller_bins"])["all_consistent"]
    assert CK.check_table21(d["table21_stackb_320"])["all_consistent"]
    bad = json.loads(json.dumps(d["table21_stackb_320"]))
    bad["rows"][0]["violations"]["count"] += 300
    assert not CK.check_table21(bad)["all_consistent"]
    bad9 = json.loads(json.dumps(d["table09_replay_bins"]))
    bad9["bins"][2]["max_slow"] = 983
    assert not CK.check_table09(bad9)["all_consistent"]


def test_rounding_bound_is_valid_upper_bound():
    rng = np.random.default_rng(5)
    for _ in range(200):
        n = int(rng.integers(1, 50000))
        slow = int(rng.integers(0, n + 1))
        r3 = round(slow / n, 3)
        assert slow <= CK.max_slow_per_bin(n, r3)


def test_noninferiority_decisions():
    def b(lo):
        return {"lo": lo, "boot": np.array([lo, 0.1, 0.2])}
    assert MT.noninferiority(b(-0.2), b(-0.3), 0.5)["decision"] == "pass"
    assert MT.noninferiority(b(-0.6), b(-0.3), 0.5)["decision"] == "fail"
    assert MT.noninferiority(b(-0.5), b(-0.3), 0.5)["decision"] == "inconclusive"


def test_risk_bins_cover_all_proposals():
    rng = np.random.default_rng(6)
    p = rng.random(5000) * 0.3
    rep = rng.exponential(40, 5000)
    rows = MT.risk_bins(p, rep)
    assert sum(r["n"] for r in rows) == 5000
    assert 0 <= MT.ece(rows) <= 1
    assert find("dense", 8, 1) == 14

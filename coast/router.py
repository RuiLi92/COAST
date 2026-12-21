"""Proposal rules and the serving-time selector (Algorithm 1).

A proposal maps the pre-action features to q_t(.|x). The ServingRouter
optionally switches to the drift fallback, screens the proposal with a gate,
renormalizes over supp(q_t) & A_safe(x) and samples with the request seed,
returning NoRet when nothing survives.
"""
from __future__ import annotations

import numpy as np

from .catalog import N_ACTIONS, NORET, find
from .gate import PassGate
from .stack import IDF_MEAN

SPARSE4 = find("sparse", 4, 0)


def _point(a: int) -> np.ndarray:
    q = np.zeros(N_ACTIONS)
    q[a] = 1.0
    return q


class FixedProposal:
    def __init__(self, a: int):
        self.q = _point(a)

    def __call__(self, x):
        return self.q


class MLPProposal:
    def __init__(self, policy, mask_fn):
        self.policy, self.mask_fn = policy, mask_fn

    def __call__(self, x):
        return self.policy.probs(x, self.mask_fn(x))

    def batch(self, X):
        return self.policy.probs(X, self.mask_fn(X))


class ClassProbProposal:
    """Class probabilities of a multiclass model, optionally restricted to A_sup(x)."""

    def __init__(self, model, classes, mask_fn=None, feature_idx=None):
        self.model, self.classes, self.mask_fn, self.fidx = model, np.asarray(classes), mask_fn, feature_idx

    def batch(self, X):
        X2 = np.atleast_2d(X)
        Z = X2 if self.fidx is None else X2[:, self.fidx]
        pr = self.model.predict(Z, num_threads=1)
        pr = pr.reshape(len(X2), -1)
        q = np.zeros((len(X2), N_ACTIONS))
        q[:, self.classes] = pr
        if self.mask_fn is not None:
            m = self.mask_fn(X2)
            q = np.where(m, q, 0.0)
            z = q.sum(1, keepdims=True)
            q = np.where(z > 0, q / np.where(z > 0, z, 1), m / np.maximum(m.sum(1, keepdims=True), 1))
        return q

    def __call__(self, x):
        return self.batch(x)[0]


class HeuristicProposal:
    """Thresholds on lexical rarity, reranker queue and load."""

    def __init__(self, th: dict):
        self.th = th
        self.dense_rr, self.sparse8 = find("dense", 8, 1), find("sparse", 8, 0)

    def action(self, X):
        X2 = np.atleast_2d(X)
        idf, qr, load = X2[:, IDF_MEAN], X2[:, 12], X2[:, 17]
        th = self.th
        a = np.full(len(X2), NORET)
        a = np.where(idf >= th["rare_lo"], SPARSE4, a)
        a = np.where(idf >= th["rare_hi"], self.sparse8, a)
        a = np.where((qr <= th["queue"]) & (load <= th["load"]) & (idf < th["dense_below"]), self.dense_rr, a)
        return a

    def batch(self, X):
        a = self.action(X)
        q = np.zeros((len(a), N_ACTIONS))
        q[np.arange(len(a)), a] = 1.0
        return q

    def __call__(self, x):
        return self.batch(x)[0]


class GroupProposal:
    """Complexity classifier (group probs) or retrieval-utility (retrieve prob) controls."""

    def __init__(self, group_model, group_of, within, mask_fn, fidx, sup_prop=None, mode="complexity"):
        self.gm, self.group_of, self.within, self.mask_fn, self.fidx = group_model, group_of, within, mask_fn, fidx
        self.sup_prop, self.mode = sup_prop, mode

    def batch(self, X):
        X2 = np.atleast_2d(X)
        m = self.mask_fn(X2)
        pg = self.gm.predict(X2[:, self.fidx], num_threads=1).reshape(len(X2), -1)
        if self.mode == "complexity":
            q = np.zeros((len(X2), N_ACTIONS))
            for g in range(pg.shape[1]):
                w = np.where(m & (self.group_of == g), self.within[None, :], 0.0)
                z = w.sum(1, keepdims=True)
                q += pg[:, [g]] * np.where(z > 0, w / np.where(z > 0, z, 1), 0.0)
        else:
            p_ret = pg[:, 0] if pg.shape[1] == 1 else pg[:, 1]
            cond = self.sup_prop.batch(X2)
            cond[:, NORET] = 0.0
            cond = np.where(m, cond, 0.0)
            z = cond.sum(1, keepdims=True)
            cond = np.where(z > 0, cond / np.where(z > 0, z, 1), 0.0)
            q = p_ret[:, None] * cond
            q[:, NORET] += 1 - p_ret
            q[:, NORET] += np.where(z[:, 0] > 0, 0.0, p_ret)
        s = q.sum(1, keepdims=True)
        return q / s

    def __call__(self, x):
        return self.batch(x)[0]


class ScoreProposal:
    """Controller-only: rank supported routes by Q_hat - lambda_C * C_hat."""

    ranked = True

    def __init__(self, qmodel, cmodel, lam_c, mask_fn):
        self.qm, self.cm, self.lam, self.mask_fn = qmodel, cmodel, lam_c, mask_fn

    def scores(self, x):
        s = self.qm.predict_all(x)[0] - self.lam * self.cm.predict_all(x)[0]
        return np.where(self.mask_fn(x), s, -np.inf)

    def __call__(self, x):
        m = self.mask_fn(x).astype(float)
        return m / m.sum()


class ServingRouter:
    def __init__(self, proposal, gate=None, monitor=None, rarity_p90=None, mask_fn=None, record_ordinary=True):
        self.proposal = proposal
        self.gate = gate or PassGate()
        self.monitor = monitor
        self.rarity_p90 = rarity_p90
        self.mask_fn = mask_fn
        self.record_ordinary = record_ordinary
        self.probe_every = 0
        self.probes = []

    def _select(self, q, safe, u, scores=None):
        exec_set = (q > 0) & safe
        if not exec_set.any():
            return NORET, True
        if scores is not None:
            return int(np.argmax(np.where(exec_set, scores, -np.inf))), False
        w = np.where(exec_set, q, 0.0)
        c = np.cumsum(w / w.sum())
        return int(min(np.searchsorted(c, u, side="right"), N_ACTIONS - 1)), False

    def decide(self, x, i, u, now, sim):
        mon = self.monitor
        if mon is not None:
            mon.refresh(now)
        fallback = bool(mon is not None and mon.active)
        ranked = getattr(self.proposal, "ranked", False)
        scores = self.proposal.scores(x) if ranked else None
        if fallback:
            a_f = SPARSE4 if x[IDF_MEAN] > self.rarity_p90 else NORET
            q = _point(a_f)
            q_scores = None
        else:
            q = self.proposal(x)
            q_scores = scores
        top = int(np.argmax(q)) if q_scores is None else int(np.argmax(q_scores))
        safe_gate, p = self.gate.assess(x)
        safe = safe_gate
        if self.mask_fn is not None and fallback:
            safe = safe & self.mask_fn(x)  # the fallback route must pass the support check
        a, noret_default = self._select(q, safe, u, q_scores)
        out = {"action": a, "top": top, "vetoed": bool(not safe[top]), "fallback": fallback,
               "noret_default": noret_default, "top_p": None if p is None else float(p[top])}
        if self.probe_every and i % self.probe_every == 0 and hasattr(self.gate, "predict"):
            t_hat, _ = self.gate.predict(x)
            self.probes.append((t_hat[0], [sim.replay_ret_ms(b, i, now) for b in range(N_ACTIONS)]))
        if fallback and self.record_ordinary:
            out["ordinary_action"] = self._select(self.proposal(x), safe_gate, u, scores)[0]
        return out

    def on_complete(self, i, now, sim):
        if self.monitor is not None:
            self.monitor.add(sim.rec["x"][i], sim.rec["t_ret"][i])

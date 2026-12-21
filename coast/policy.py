"""Support-masked MLP proposal trained on the clipped doubly robust objective.

    min_theta  -V_DR(pi) + lambda_C [E_pi C_hat - B_C]_+ + lambda_H E[H(pi)]

V_DR(pi) = mean_i [ sum_a pi(a|x_i) Q_hat(x_i,a) + pi(a_i|x_i)/max(mu_i,eps) (y_i - Q_hat(x_i,a_i)) ]
The plug-in variant drops the residual term. Unsupported logits are masked
before normalization, so no probability leaves A_sup(x).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .catalog import N_ACTIONS
from .support import EPS


def masked_softmax(s: np.ndarray, mask: np.ndarray) -> np.ndarray:
    s = np.where(mask, s, -np.inf)
    s = s - np.max(s, axis=-1, keepdims=True)
    e = np.where(mask, np.exp(s), 0.0)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class MLPPolicy:
    W: list
    b: list
    mean: np.ndarray
    std: np.ndarray
    temperature: float
    hparams: dict = field(default_factory=dict)

    def logits(self, x: np.ndarray) -> np.ndarray:
        h = (np.atleast_2d(x) - self.mean) / self.std
        for i in range(len(self.W) - 1):
            h = np.maximum(h @ self.W[i] + self.b[i], 0.0)
        return h @ self.W[-1] + self.b[-1]

    def probs(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        p = masked_softmax(self.logits(x) / self.temperature, np.atleast_2d(mask))
        return p if np.ndim(x) == 2 else p[0]


def dr_value(pi, qhat, a, y, mu, eps=EPS, residual=True):
    """Per-record DR (or plug-in) value contributions."""
    n = len(a)
    v = np.sum(pi * qhat, axis=1)
    if residual:
        v = v + pi[np.arange(n), a] / np.maximum(mu, eps) * (y - qhat[np.arange(n), a])
    return v


def _init(sizes, rng):
    W, b = [], []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        W.append(rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
        b.append(np.zeros(fan_out))
    W[-1] *= 0.1
    return W, b


def train_policy(train: dict, val: dict, budget: float, lam_c: float, lam_h: float, temperature: float,
                 seed: int, cfg: dict, residual: bool = True) -> tuple[MLPPolicy | None, dict]:
    """Train one checkpoint sequence; return the best feasible checkpoint by validation DR value.

    train/val dicts hold x, mask, a, y, mu, qhat (n,25), chat (n,25).
    """
    rng = np.random.default_rng(seed)
    hidden, layers = cfg["hidden"], cfg["layers"]
    sizes = [train["x"].shape[1]] + [hidden] * layers + [N_ACTIONS]
    W, b = _init(sizes, rng)
    mean = train["x"].mean(0)
    std = train["x"].std(0) + 1e-6
    pol = MLPPolicy(W, b, mean, std, temperature)
    lr, b1, b2 = cfg["lr"], 0.9, 0.999
    mW = [np.zeros_like(w) for w in W]
    vW = [np.zeros_like(w) for w in W]
    mb = [np.zeros_like(x) for x in b]
    vb = [np.zeros_like(x) for x in b]
    step = 0
    n = len(train["a"])
    bs = cfg["batch_size"]
    xs = (train["x"] - mean) / std
    # Value vector per record: Q_hat plus the importance-weighted residual on the logged action.
    v_vec = train["qhat"].copy()
    if residual:
        idx = np.arange(n)
        v_vec[idx, train["a"]] += (train["y"] - train["qhat"][idx, train["a"]]) / np.maximum(train["mu"], EPS)
    best, best_val, history = None, -np.inf, []
    cheapest, cheapest_c = None, np.inf
    patience, bad = cfg["patience"], 0
    best_obj = np.inf
    for epoch in range(cfg["max_epochs"]):
        perm = rng.permutation(n)
        for start in range(0, n, bs):
            j = perm[start:start + bs]
            m = len(j)
            hs = [xs[j]]
            for i in range(len(W) - 1):
                hs.append(np.maximum(hs[-1] @ W[i] + b[i], 0.0))
            z = hs[-1] @ W[-1] + b[-1]
            pi = masked_softmax(z / temperature, train["mask"][j])
            v = v_vec[j]
            c = train["chat"][j]
            g = -pi * (v - np.sum(pi * v, 1, keepdims=True)) / m
            cbar = np.mean(np.sum(pi * c, 1))
            if cbar > budget:
                g += lam_c * pi * (c - np.sum(pi * c, 1, keepdims=True)) / m
            if lam_h > 0:
                logp = np.log(np.where(pi > 0, pi, 1.0))
                H = -np.sum(pi * logp, 1, keepdims=True)
                g += lam_h * (-pi * (logp + H)) / m
            gz = g / temperature
            grads_W, grads_b = [None] * len(W), [None] * len(W)
            delta = gz
            for i in range(len(W) - 1, -1, -1):
                grads_W[i] = hs[i].T @ delta
                grads_b[i] = delta.sum(0)
                if i > 0:
                    delta = (delta @ W[i].T) * (hs[i] > 0)
            step += 1
            for i in range(len(W)):
                for P, G, M, V in ((W, grads_W, mW, vW), (b, grads_b, mb, vb)):
                    M[i] = b1 * M[i] + (1 - b1) * G[i]
                    V[i] = b2 * V[i] + (1 - b2) * G[i] ** 2
                    mhat = M[i] / (1 - b1 ** step)
                    vhat = V[i] / (1 - b2 ** step)
                    P[i] -= lr * mhat / (np.sqrt(vhat) + 1e-8)
        # Validation checkpoint evaluation.
        pv = pol.probs(val["x"], val["mask"])
        val_dr = float(np.mean(dr_value(pv, val["qhat"], val["a"], val["y"], val["mu"], residual=residual)))
        val_c = float(np.mean(np.sum(pv * val["chat"], 1)))
        ent = float(np.mean(-np.sum(np.where(pv > 0, pv * np.log(np.where(pv > 0, pv, 1)), 0), 1)))
        outside = float(np.max(np.sum(np.where(val["mask"], 0, pv), 1)))
        obj = -val_dr + lam_c * max(0.0, val_c - budget) + lam_h * ent
        history.append({"epoch": epoch, "val_dr": val_dr, "val_charge": val_c, "entropy": ent, "obj": obj})
        feasible = val_c <= budget and outside <= 1e-12
        if val_c < cheapest_c:
            cheapest_c = val_c
            cheapest = MLPPolicy([w.copy() for w in W], [x.copy() for x in b], mean, std, temperature,
                                 {"lambda_c": lam_c, "lambda_h": lam_h, "temperature": temperature, "epoch": epoch,
                                  "val_dr": val_dr, "val_charge": val_c, "entropy": ent, "feasible": False})
        if feasible and val_dr > best_val:
            best_val = val_dr
            best = MLPPolicy([w.copy() for w in W], [x.copy() for x in b], mean, std, temperature,
                             {"lambda_c": lam_c, "lambda_h": lam_h, "temperature": temperature,
                              "epoch": epoch, "val_dr": val_dr, "val_charge": val_c, "entropy": ent,
                              "feasible": True})
        if obj < best_obj - 1e-5:
            best_obj, bad = obj, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best, {"history": history, "best_val_dr": best_val, "cheapest": cheapest}


def search_policy(train, val, budget, seed, cfg, trials: int, entropy: bool, residual: bool = True):
    """Random search over lambda_C, lambda_H, temperature; select by validation DR value."""
    rng = np.random.default_rng(seed + 991)
    best, log, cheapest = None, [], None
    for t in range(trials):
        lam_c = float(np.exp(rng.uniform(np.log(0.03), np.log(3.0))))
        lam_h = float(np.exp(rng.uniform(np.log(0.001), np.log(0.1)))) if entropy else 0.0
        temp = float(rng.uniform(0.5, 1.5))
        pol, info = train_policy(train, val, budget, lam_c, lam_h, temp, seed * 1000 + t, cfg, residual)
        log.append({"trial": t, "lambda_c": lam_c, "lambda_h": lam_h, "temperature": temp,
                    "best_val_dr": info["best_val_dr"], "epochs": len(info["history"]),
                    "feasible": pol is not None})
        if pol is not None and (best is None or pol.hparams["val_dr"] > best.hparams["val_dr"]):
            best = pol
        ch = info["cheapest"]
        if ch is not None and (cheapest is None or ch.hparams["val_charge"] < cheapest.hparams["val_charge"]):
            cheapest = ch
    if best is None:
        # No checkpoint met the budget: keep the lowest-charge checkpoint and flag it as infeasible.
        best = cheapest
    return best, log

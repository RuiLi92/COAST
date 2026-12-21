"""Comparator construction: static grid, HeuristicGate, SupervisedRoute and the
matched routing controls (complexity classifier, retrieval utility, controller-only).

All learned comparators are tuned on the selection partition by validation DR
value subject to the expected-charge budget, with the same trial budget.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .catalog import FAMILY_OF, N_ACTIONS, NORET, find
from .logging_policy import LOAD_EDGES
from .policy import dr_value
from .router import ClassProbProposal, GroupProposal, HeuristicProposal
from .stack import IDF_MEAN, LOAD_REL, Q_RERANK

QUERY_IDX = list(range(10))
GROUP_OF = np.array([0 if a == NORET else (2 if FAMILY_OF[a] == 2 else 1) for a in range(N_ACTIONS)])


def _pick(cands: list, budget: float):
    """Best validation DR value among charge-feasible candidates, else the cheapest."""
    feas = [c for c in cands if c[2] <= budget]
    if feas:
        return max(feas, key=lambda c: c[1])[0]
    return min(cands, key=lambda c: c[2])[0] if cands else None


def offline_eval(pi: np.ndarray, val: dict) -> tuple[float, float]:
    v = float(np.mean(dr_value(pi, val["qhat"], val["a"], val["y"], val["mu"])))
    c = float(np.mean(np.sum(pi * val["chat"], 1)))
    return v, c


def best_static(val: dict, budget: float) -> tuple[int, list]:
    rows = []
    for a in range(N_ACTIONS):
        pi = np.zeros((len(val["a"]), N_ACTIONS))
        pi[:, a] = 1.0
        v, c = offline_eval(pi, val)
        rows.append({"action": a, "val_dr": v, "val_charge": c})
    feas = [r for r in rows if r["val_charge"] <= budget]
    best = max(feas, key=lambda r: r["val_dr"]) if feas else min(rows, key=lambda r: r["val_charge"])
    return best["action"], rows


def tune_heuristic(fit_x, val: dict, budget: float, trials: int, seed: int):
    rng = np.random.default_rng(seed + 17)
    idf_q = np.quantile(fit_x[:, IDF_MEAN], np.linspace(0.05, 0.95, 19))
    qr_q = np.unique(np.quantile(fit_x[:, Q_RERANK], np.linspace(0.1, 0.9, 9)))
    best, best_v, log = None, -np.inf, []
    for t in range(trials):
        lo, hi = np.sort(rng.choice(idf_q, 2, replace=False))
        th = {"rare_lo": float(lo), "rare_hi": float(hi), "queue": float(rng.choice(qr_q)),
              "load": float(rng.choice([LOAD_EDGES[0], LOAD_EDGES[1], 2.0])),
              "dense_below": float(rng.choice(idf_q[8:]))}
        prop = HeuristicProposal(th)
        v, c = offline_eval(prop.batch(val["x"]), val)
        log.append({**th, "val_dr": v, "val_charge": c})
        if c <= budget and v > best_v:
            best, best_v = th, v
    if best is None:
        best = min(log, key=lambda r: r["val_charge"])
        best = {k: best[k] for k in ("rare_lo", "rare_hi", "queue", "load", "dense_below")}
    return HeuristicProposal(best), log


def imitation_labels(fit: dict, lam: float) -> np.ndarray:
    """Per (query hash, load band): observed action with highest mean quality - lam * mean charge."""
    band = np.where(fit["x"][:, LOAD_REL] <= LOAD_EDGES[0], 0, np.where(fit["x"][:, LOAD_REL] <= LOAD_EDGES[1], 1, 2))
    key = fit["qhash"] * 3 + band
    order = np.lexsort((fit["a"], key))
    k_s, a_s = key[order], fit["a"][order]
    y_s, c_s = fit["y"][order], fit["charge"][order]
    # Mean quality and charge per (key, action).
    ka = k_s * N_ACTIONS + a_s
    uniq, start, cnt = np.unique(ka, return_index=True, return_counts=True)
    ysum = np.add.reduceat(y_s, start)
    csum = np.add.reduceat(c_s, start)
    ym, cm = ysum / cnt, csum / cnt
    ukey = uniq // N_ACTIONS
    uact = uniq % N_ACTIONS
    score = ym - lam * cm
    # Winner per key: max score, ties -> lower charge.
    o = np.lexsort((cm, -score, ukey))
    first = np.r_[True, ukey[o][1:] != ukey[o][:-1]]
    win_key, win_act = ukey[o][first], uact[o][first]
    lut = dict(zip(win_key.tolist(), win_act.tolist()))
    return np.array([lut[k] for k in key.tolist()])


def _clf(n_classes, seed, cfg, trees=None):
    obj = "binary" if n_classes == 2 else "multiclass"
    return lgb.LGBMClassifier(objective=obj, n_estimators=trees or cfg["clf_trees"], max_depth=6, num_leaves=31,
                              learning_rate=0.08, min_child_samples=20, subsample=0.8, subsample_freq=1,
                              random_state=seed, verbose=-1, n_jobs=cfg.get("n_jobs", 1))


def tune_supervised(fit: dict, val: dict, budget: float, trials: int, seed: int, cfg: dict):
    rng = np.random.default_rng(seed + 29)
    cands, log = [], []
    lams = np.exp(rng.uniform(np.log(0.01), np.log(0.5), trials))
    for t, lam in enumerate(lams):
        lab = imitation_labels(fit, float(lam))
        classes, yk = np.unique(lab, return_inverse=True)
        m = _clf(max(2, len(classes)), seed + t, cfg)
        m.fit(fit["x"], yk)
        prop = ClassProbProposal(m.booster_, classes)
        v, c = offline_eval(prop.batch(val["x"]), val)
        log.append({"trial": t, "lambda": float(lam), "classes": len(classes), "val_dr": v, "val_charge": c})
        cands.append(((prop, float(lam), lab), v, c))
    return _pick(cands, budget), log


def build_complexity(fit: dict, val: dict, sup_labels: np.ndarray, mask_fn, budget, trials, seed, cfg):
    groups = GROUP_OF[sup_labels]
    present = np.unique(groups)
    m = _clf(max(2, len(present)), seed, cfg)
    yk = np.searchsorted(present, groups)
    m.fit(fit["x"][:, QUERY_IDX], yk)
    rng = np.random.default_rng(seed + 31)
    cands, log = [], []
    for t in range(trials):
        lam = float(np.exp(rng.uniform(np.log(0.01), np.log(0.5))))
        tau = float(np.exp(rng.uniform(np.log(0.003), np.log(0.05))))
        util = np.mean(val["qhat"] - lam * val["chat"], 0)
        within = np.exp((util - util.max()) / tau)
        group_of = np.array([np.searchsorted(present, g) if g in present else -1 for g in GROUP_OF])
        prop = GroupProposal(m.booster_, group_of, within, mask_fn, QUERY_IDX, mode="complexity")
        v, c = offline_eval(prop.batch(val["x"]), val)
        log.append({"trial": t, "lambda": lam, "tau": tau, "val_dr": v, "val_charge": c})
        cands.append((prop, v, c))
    return _pick(cands, budget), log


def build_utility(fit: dict, val: dict, sup_prop, mask_fn, budget, trials, seed, cfg):
    rng = np.random.default_rng(seed + 37)
    cands, log = [], []
    for t in range(trials):
        lam = float(np.exp(rng.uniform(np.log(0.01), np.log(0.5))))
        util = fit["y"] - lam * fit["charge"]
        h = fit["qhash"]
        is_nr = fit["a"] == NORET
        hashes_nr = set(h[is_nr].tolist())
        both = np.array([hh in hashes_nr for hh in h.tolist()]) & ~is_nr
        # Per hash: best retrieval utility vs NoRet utility.
        nr_util = {}
        for hh, u in zip(h[is_nr].tolist(), util[is_nr].tolist()):
            nr_util.setdefault(hh, []).append(u)
        ret_best = {}
        for hh, u in zip(h[both].tolist(), util[both].tolist()):
            ret_best[hh] = max(ret_best.get(hh, -np.inf), u)
        hs = [hh for hh in ret_best]
        if len(hs) < 50:
            break
        first_row = {}
        for i, hh in enumerate(h.tolist()):
            if hh in ret_best and hh not in first_row:
                first_row[hh] = i
        rows = np.array([first_row[hh] for hh in hs])
        lab = np.array([int(ret_best[hh] > np.mean(nr_util[hh])) for hh in hs])
        if lab.min() == lab.max():
            continue
        m = _clf(2, seed + t, cfg)
        m.fit(fit["x"][rows][:, QUERY_IDX], lab)
        prop = GroupProposal(m.booster_, None, None, mask_fn, QUERY_IDX, sup_prop=sup_prop, mode="utility")
        v, c = offline_eval(prop.batch(val["x"]), val)
        log.append({"trial": t, "lambda": lam, "n_hashes": len(hs), "val_dr": v, "val_charge": c})
        cands.append((prop, v, c))
    return _pick(cands, budget), log


def tune_controller_only(val: dict, budget: float, trials: int, seed: int):
    rng = np.random.default_rng(seed + 41)
    best, best_v, log = None, -np.inf, []
    n = len(val["a"])
    for t in range(trials):
        lam = float(np.exp(rng.uniform(np.log(0.03), np.log(3.0))))
        s = np.where(val["mask"], val["qhat"] - lam * val["chat"], -np.inf)
        pi = np.zeros((n, N_ACTIONS))
        pi[np.arange(n), np.argmax(s, 1)] = 1.0
        v, c = offline_eval(pi, val)
        log.append({"trial": t, "lambda_c": lam, "val_dr": v, "val_charge": c})
        if c <= budget and v > best_v:
            best, best_v = lam, v
    if best is None:
        best = max(log, key=lambda r: r["lambda_c"])["lambda_c"]
    return best, log


DENSE_RR = find("dense", 8, 1)

"""Logging policy mu(a|x) = (1-e(x)) b(a) + e(x) u(a|x) and log collection.

Strata cross the training IDF quintile, load bands [0,1], (1,1.5], (1.5,inf)
and reranker queue depth above/below the training median (ties go low).
Exploration is predeclared by stratum; the exploration probability within an
explored stratum varies with the query-length tercile, so propensities vary
inside a cell and the cell ESS check is informative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import N_ACTIONS, REGULAR_MIXTURE, find
from .stack import IDF_MEAN, LOAD_REL, Q_RERANK, ServingSim
from .workload import concat, poisson_arrivals

LOAD_EDGES = (1.0, 1.5)
N_STRATA = 5 * 3 * 2


@dataclass
class Stratifier:
    idf_cuts: np.ndarray       # four IDF quintile cutpoints
    rerank_median: float
    tok_cuts: np.ndarray       # two query-length tercile cutpoints

    def idf_q(self, x):
        return np.searchsorted(self.idf_cuts, x[..., IDF_MEAN], side="left")

    def load_band(self, x):
        load = x[..., LOAD_REL]
        return np.where(load <= LOAD_EDGES[0], 0, np.where(load <= LOAD_EDGES[1], 1, 2))

    def queue_hi(self, x):
        return (x[..., Q_RERANK] > self.rerank_median).astype(int)

    def stratum(self, x):
        return (self.idf_q(x) * 3 + self.load_band(x)) * 2 + self.queue_hi(x)

    def tok_tercile(self, x):
        return np.searchsorted(self.tok_cuts, x[..., 0], side="left")

    def to_dict(self):
        return {"idf_cuts": self.idf_cuts.tolist(), "rerank_median": self.rerank_median,
                "tok_cuts": self.tok_cuts.tolist()}


def fit_stratifier(x: np.ndarray) -> Stratifier:
    return Stratifier(np.quantile(x[:, IDF_MEAN], [0.2, 0.4, 0.6, 0.8]),
                      float(np.median(x[:, Q_RERANK])), np.quantile(x[:, 0], [1 / 3, 2 / 3]))


# Predeclared exploration plan: (idf quintiles, load band, queue_hi) -> safe alternatives.
EXPLORATION_PLAN = [
    {"idf": (0, 1), "band": 2, "queue_hi": 1,
     "alts": [find("sparse", 4, 0), find("dense", 4, 0), find("cascade", 4, 0), find("dense", 4, 1),
              find("sparse", 2, 0)]},
    {"idf": (4,), "band": 0, "queue_hi": 0,
     "alts": [find("sparse", 16, 0), find("sparse", 8, 1), find("sparse", 4, 1), find("cascade", 4, 1),
              find("dense", 16, 0)]},
]
EXPLORE_BY_TERCILE = (0.05, 0.05, 0.08)


class LoggingPolicy:
    def __init__(self, strat: Stratifier):
        self.strat = strat
        self.b = np.zeros(N_ACTIONS)
        for a, share in REGULAR_MIXTURE.items():
            self.b[a] = share
        self.alts = np.zeros((N_STRATA, N_ACTIONS))
        self.explored = np.zeros(N_STRATA, bool)
        for plan in EXPLORATION_PLAN:
            for iq in plan["idf"]:
                s = (iq * 3 + plan["band"]) * 2 + plan["queue_hi"]
                self.explored[s] = True
                self.alts[s, plan["alts"]] = 1.0 / len(plan["alts"])

    def propensities(self, x: np.ndarray) -> np.ndarray:
        """Exact mu(.|x) for one or many feature rows."""
        x2 = np.atleast_2d(x)
        s = self.strat.stratum(x2)
        e = np.where(self.explored[s], np.array(EXPLORE_BY_TERCILE)[self.strat.tok_tercile(x2)], 0.0)
        mu = (1 - e)[:, None] * self.b[None, :] + e[:, None] * self.alts[s]
        return mu if x.ndim == 2 else mu[0]


class LoggingRouter:
    def __init__(self, policy: LoggingPolicy, seed: int):
        self.policy = policy
        self.rng = np.random.default_rng(seed)
        self.mu = []

    def decide(self, x, i, u, now, sim):
        mu = self.policy.propensities(x)
        a = int(np.searchsorted(np.cumsum(mu), u * mu.sum(), side="right"))
        a = min(a, N_ACTIONS - 1)
        return {"action": a, "mu": mu[a], "mu_vec": mu}

    def on_complete(self, i, now, sim):
        pass


class _RegularRouter:
    def __init__(self):
        self.b = np.array([REGULAR_MIXTURE.get(a, 0.0) for a in range(N_ACTIONS)])

    def decide(self, x, i, u, now, sim):
        return {"action": int(np.searchsorted(np.cumsum(self.b), u, side="right"))}

    def on_complete(self, i, now, sim):
        pass


def collect_log(stack: dict, labeled_pool, unlabeled_pool, cfg: dict, seed: int):
    """Run the logging policy through the serving model over training days.

    Returns a dict of per-record arrays and the frozen stratifier.
    """
    rng = np.random.default_rng(seed)
    pool = concat([labeled_pool, unlabeled_pool])
    n_lab = len(labeled_pool)
    days, windows, per_win = cfg["days"], cfg["windows_per_day"], cfg["requests_per_window"]
    loads = cfg["window_loads"]

    def window_queries(n):
        lab = rng.random(n) < cfg["labeled_share"]
        idx = np.where(lab, rng.integers(0, n_lab, n), n_lab + rng.integers(0, len(unlabeled_pool), n))
        return idx

    # Pilot window with the regular mixture fixes the predeclared strata cutpoints.
    pilot_x = []
    for load in (0.8, 1.2, 1.8):
        idx = window_queries(per_win)
        arr = poisson_arrivals(per_win, stack["base_qps"] * load, rng)
        r = ServingSim(stack, pool, idx, arr, _RegularRouter(), seed=int(rng.integers(1 << 31)), replay=False).run()
        pilot_x.append(r["x"])
    strat = fit_stratifier(np.concatenate(pilot_x))
    policy = LoggingPolicy(strat)

    out = {k: [] for k in ("x", "action", "mu", "t_ret", "e2e", "charge", "em", "f1", "labeled", "qhash",
                           "dataset", "day", "window", "req", "gpu_ms", "cpu_core_ms", "reads", "load")}
    req_counter = 0
    for day in range(days):
        for w in range(windows):
            lo, hi = loads[int(rng.integers(len(loads)))]
            load = float(rng.uniform(lo, hi))
            idx = window_queries(per_win)
            arr = poisson_arrivals(per_win, stack["base_qps"] * load, rng)
            router = LoggingRouter(policy, int(rng.integers(1 << 31)))
            sim = ServingSim(stack, pool, idx, arr, router, seed=int(rng.integers(1 << 31)), replay=False)
            r = sim.run()
            a = r["action"].astype(int)
            mu = r["mu"]
            lab = idx < n_lab
            out["x"].append(r["x"])
            out["action"].append(a)
            out["mu"].append(mu)
            for k in ("t_ret", "e2e", "charge", "gpu_ms", "cpu_core_ms", "reads"):
                out[k].append(r[k])
            out["em"].append(np.where(lab, r["em"], np.nan))
            out["f1"].append(np.where(lab, r["f1"], np.nan))
            out["labeled"].append(lab)
            out["qhash"].append(r["qhash"])
            out["dataset"].append(r["dataset"])
            out["day"].append(np.full(len(a), day))
            out["window"].append(np.full(len(a), day * windows + w))
            out["req"].append(np.arange(req_counter, req_counter + len(a)))
            out["load"].append(np.full(len(a), load))
            req_counter += len(a)
    log = {k: np.concatenate(v) for k, v in out.items()}
    log["stratum"] = strat.stratum(log["x"])
    return log, strat, policy

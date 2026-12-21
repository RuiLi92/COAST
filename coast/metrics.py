"""Metrics: macro EM/F1, latency percentiles, run-level t intervals, dataset-
stratified paired hash bootstrap, non-inferiority decisions, risk-bin ECE."""
from __future__ import annotations

import numpy as np
from scipy import stats

RISK_BINS = [(0.0, 0.01), (0.01, 0.025), (0.025, 0.05), (0.05, 0.10), (0.10, 1.0)]


def macro(values: np.ndarray, dataset: np.ndarray, n_datasets: int = 3) -> float:
    return float(np.mean([values[dataset == d].mean() for d in range(n_datasets) if np.any(dataset == d)]))


def t_interval(xs) -> tuple[float, float, float]:
    xs = np.asarray(xs, float)
    m = float(xs.mean())
    if len(xs) < 2:
        return m, m, m
    h = float(stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs)))
    return m, m - h, m + h


def run_summary(r: dict, budget_ms: float = 75.0) -> dict:
    return {
        "em": 100 * macro(r["em"], r["dataset"]), "f1": 100 * macro(r["f1"], r["dataset"]),
        "p95": float(np.percentile(r["e2e"], 95)), "p99": float(np.percentile(r["e2e"], 99)),
        "charge_per_1k": float(1000 * r["charge"].mean()),
        "violations": int(np.sum(r["t_ret"] > budget_ms)), "n": int(len(r["e2e"])),
        "vetoes": int(np.sum(r["vetoed"])), "fallback": int(np.sum(r["fallback"])),
        "regular_share": float(np.mean(r["regular"])), "truncated": int(np.sum(r["truncated"])),
        "timeouts": int(np.sum(r["timeout"])),
        "gpu_h_per_1k": float(r["gpu_ms"].sum() / 3.6e6 / len(r["e2e"]) * 1000),
        "core_h_per_1k": float(r["cpu_core_ms"].sum() / 3.6e6 / len(r["e2e"]) * 1000),
        "m_reads_per_1k": float(r["reads"].sum() / 1e6 / len(r["e2e"]) * 1000),
    }


def aligned(runs: list[dict], key: str) -> np.ndarray:
    """(seeds, n_queries) matrix ordered by evaluation-query index."""
    return np.stack([r[key][np.argsort(r["qidx"], kind="stable")] for r in runs])


def paired_bootstrap(a_runs, b_runs, dataset_sorted, key, reps=10_000, seed=0, chunk=250):
    """Dataset-stratified hash bootstrap of macro difference (a - b) in points.

    Each resampled hash carries both methods and all seed outcomes; datasets get
    equal weight after averaging within seed.
    """
    diff = (aligned(a_runs, key) - aligned(b_runs, key)).mean(0) * 100
    rng = np.random.default_rng(seed)
    ds = np.unique(dataset_sorted)
    point = float(np.mean([diff[dataset_sorted == d].mean() for d in ds]))
    boots = np.zeros(reps)
    for d in ds:
        x = diff[dataset_sorted == d]
        n = len(x)
        out = np.empty(reps)
        for s in range(0, reps, chunk):
            m = min(chunk, reps - s)
            idx = rng.integers(0, n, (m, n))
            out[s:s + m] = x[idx].mean(1)
        boots += out / len(ds)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": point, "lo": float(lo), "hi": float(hi), "boot": boots}


def noninferiority(em_boot: dict, f1_boot: dict, margin: float) -> dict:
    """Intersection-union test: both lower 95% bounds must exceed -margin; equality is inconclusive."""
    lbs = [round(em_boot["lo"], 2), round(f1_boot["lo"], 2)]
    if all(lb > -margin for lb in lbs):
        decision = "pass"
    elif any(lb < -margin for lb in lbs):
        decision = "fail"
    else:
        decision = "inconclusive"
    p = max(float(np.mean(em_boot["boot"] <= -margin)), float(np.mean(f1_boot["boot"] <= -margin)))
    return {"decision": decision, "p_value": p, "lb_em": lbs[0], "lb_f1": lbs[1]}


def violation_bootstrap(runs, budget_ms=75.0, reps=2000, seed=0):
    v = (aligned(runs, "t_ret") > budget_ms).mean(0)
    rng = np.random.default_rng(seed)
    n = len(v)
    boots = np.array([v[rng.integers(0, n, n)].mean() for _ in range(reps)])
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def risk_bins(p: np.ndarray, replay_ms: np.ndarray, budget_ms: float = 75.0) -> list[dict]:
    rows = []
    slow = replay_ms > budget_ms
    for lo, hi in RISK_BINS:
        sel = (p >= lo) & ((p < hi) if hi < 1.0 else (p <= hi))
        n = int(sel.sum())
        r = float(slow[sel].mean()) if n else float("nan")
        se = np.sqrt(r * (1 - r) / n) if n else float("nan")
        rows.append({"bin": f"[{lo:g},{hi:g}{']' if hi == 1.0 else ')'}", "n": n,
                     "p_bar": float(p[sel].mean()) if n else float("nan"), "r": r,
                     "r_lo": r - 1.96 * se, "r_hi": r + 1.96 * se, "slow": int(slow[sel].sum())})
    return rows


def ece(rows: list[dict]) -> float:
    N = sum(r["n"] for r in rows)
    return float(sum(r["n"] / N * abs(r["p_bar"] - r["r"]) for r in rows if r["n"]))

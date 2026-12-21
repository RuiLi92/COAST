"""End-to-end COAST pipeline on the bundled example workload.

1. Generate query populations and collect a logged-propensity trace with the
   logging mixture through the serving model (one log per stack).
2. Per seed: fit LightGBM nuisance models, the support mask and margin, train
   the support-masked DR proposals and all comparators.
3. Per seed: execute every serving condition (load sweep, bursts, later window,
   threshold sensitivity, query-disjoint refit, Stack B) with paired arrivals.
"""
from __future__ import annotations

import copy
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np

from . import baselines as B
from .catalog import FIXED_ROUTES, N_ACTIONS, NORET
from .config import STACKS, later_window
from .drift import ALL_FEATURES, QUERY_FEATURES, AlertTimeline, DriftMonitor
from .gate import FullGate, PassGate, PointGate, select_margin
from .logging_policy import collect_log
from .models import ChargeModel, LatencyMeanModel, LatencyQuantileModel, QualityModel, RiskModel
from .policy import search_policy
from .router import ClassProbProposal, FixedProposal, MLPProposal, ScoreProposal, ServingRouter
from .stack import IDF_MEAN, ServingSim
from .support import SupportMask
from .workload import DATASETS, concat, generate_queries, mmpp_arrivals, poisson_arrivals

KEEP_KEYS = ("action", "top", "top_p", "top_replay_ms", "vetoed", "fallback", "noret_default", "t_ret", "e2e",
             "gpu_ms", "cpu_core_ms", "reads", "truncated", "timeout", "ordinary_action", "qidx", "em", "f1",
             "charge", "regular", "dataset")


# ---------------------------------------------------------------- world
def build_world(cfg: dict, stack_key: str) -> dict:
    stack = STACKS[stack_key]
    w = cfg["world_seed"]
    ev = {d: cfg["eval_counts"][d] for d in DATASETS}
    eval_q = generate_queries(ev, w, stack["quality"], hash_offset=0)
    extra = generate_queries({d: cfg["extra_labeled_counts"][d] for d in DATASETS}, w + 1, stack["quality"],
                             hash_offset=10 ** 9)
    unlab = generate_queries({d: cfg["unlabeled_counts"][d] for d in DATASETS}, w + 2, stack["quality"],
                             labeled_frac=0.0, hash_offset=2 * 10 ** 9)
    later = generate_queries(ev, w + 3, stack["quality"], mix_shift=cfg["later"]["mix_shift"],
                             quality_shift=cfg["later"]["quality_shift"], hash_offset=3 * 10 ** 9)
    drift = generate_queries(ev, w + 4, stack["quality"], mix_shift=cfg["drift_window"]["mix_shift"],
                             quality_shift=cfg["drift_window"]["quality_shift"], hash_offset=4 * 10 ** 9)
    return {"stack": stack, "eval": eval_q, "extra": extra, "unlab": unlab, "later": later, "drift": drift,
            "labeled_pool": concat([eval_q, extra])}


def get_log(cfg, world, stack_key, cache_dir: Path):
    path = cache_dir / f"log_{stack_key}.pkl"
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    t0 = time.time()
    log, strat, policy = collect_log(world["stack"], world["labeled_pool"], world["unlab"], cfg["log"],
                                     seed=cfg["world_seed"] + (11 if stack_key == "A" else 23))
    n = len(log["action"])
    key = (log["req"] * 2654435761 + log["day"] * 97) % 1000 / 1000.0
    log["part"] = np.where(key < 0.70, 0, np.where(key < 0.85, 1, 2))  # fit / select / eval
    log["cal_block"] = ((log["qhash"] * 31 + log["day"]) % 5) == 0
    log["y"] = (log["em"] + log["f1"]) / 2
    log["eval_hash"] = np.isin(log["qhash"], world["eval"].qhash)
    out = {"log": log, "strat": strat, "policy": policy, "seconds": time.time() - t0, "n": n}
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out


# ---------------------------------------------------------------- fitting
def _subset(log, sel):
    return {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(sel) else v) for k, v in log.items()}


def fit_seed(cfg, L, seed, disjoint=False, base=None, budget_ms=None, timings=None):
    """Fit nuisance models, support mask, margin, proposals and comparators for one seed."""
    log, lp = L["log"], L["policy"]
    gcfg = dict(cfg["gbm"])
    budget_ms = budget_ms or cfg["retrieval_budget_ms"]
    B_C = cfg["charge_budget_per_1k"]
    timings = timings if timings is not None else {}
    lab = log["labeled"].copy()
    if disjoint:
        lab &= ~log["eval_hash"]
    fit_all = log["part"] == 0
    sel_all = log["part"] == 1
    lab_fit, lab_sel = fit_all & lab, sel_all & lab
    x, a = log["x"], log["action"]
    t0 = time.time()
    qm = QualityModel.fit(x[lab_fit], a[lab_fit], log["y"][lab_fit], gcfg, seed)
    support = SupportMask(lp, log["stratum"][sel_all], a[sel_all], log["mu"][sel_all])
    timings["quality_and_propensity_audit"] = timings.get("quality_and_propensity_audit", 0) + time.time() - t0
    t0 = time.time()
    if base is None:
        cm = ChargeModel.fit(x[fit_all], a[fit_all], 1000 * log["charge"][fit_all], gcfg, seed + 1)
        tq = LatencyQuantileModel.fit(x[fit_all], a[fit_all], log["t_ret"][fit_all], gcfg, seed + 2)
        rk = RiskModel.fit(x[fit_all], a[fit_all], log["t_ret"][fit_all], budget_ms, log["cal_block"][fit_all],
                           gcfg, seed + 3)
        mm = LatencyMeanModel.fit(x[fit_all], a[fit_all], log["t_ret"][fit_all], gcfg, seed + 4)
    else:
        cm, tq, mm = base["cm"], base["tq"], base["mm"]
        rk = base["rk"] if budget_ms == cfg["retrieval_budget_ms"] else RiskModel.fit(
            x[fit_all], a[fit_all], log["t_ret"][fit_all], budget_ms, log["cal_block"][fit_all], gcfg, seed + 3)
    timings["latency_risk_charge_models"] = timings.get("latency_risk_charge_models", 0) + time.time() - t0

    def pack(sel):
        xs = x[sel]
        return {"x": xs, "mask": support(xs), "a": a[sel], "y": log["y"][sel], "mu": log["mu"][sel],
                "qhat": qm.predict_all(xs), "chat": cm.predict_all(xs), "qhash": log["qhash"][sel],
                "charge": 1000 * log["charge"][sel]}

    t0 = time.time()
    train, val = pack(lab_fit), pack(lab_sel)
    pcfg = cfg["policy"]
    sdr, sdr_log = search_policy(train, val, B_C, seed, pcfg, pcfg["trials"], entropy=False)
    coast, coast_log = search_policy(train, val, B_C, seed + 500, pcfg, pcfg["trials"], entropy=True)
    plug, plug_log = search_policy(train, val, B_C, seed + 700, pcfg, pcfg["trials"], entropy=False, residual=False)
    timings["policy_optimization"] = timings.get("policy_optimization", 0) + time.time() - t0
    # Validated quantile margin for the shared gate, using the COAST proposal on base-load validation states.
    t0 = time.time()
    gate = FullGate(tq, rk, 0.0, budget_ms)
    base_load = sel_all & (np.abs(log["load"] - 1.0) <= 0.2)
    if base is not None and "margin" in base:
        margin, margin_rate = base["margin"], base["margin_val_violation"]
    else:
        xb = x[base_load]
        prop = MLPProposal(coast, support).batch(xb)
        margin, margin_rate = select_margin(gate, xb, a[base_load], log["t_ret"][base_load], log["mu"][base_load],
                                            prop, budget_ms)
    timings["latency_risk_charge_models"] = timings.get("latency_risk_charge_models", 0) + time.time() - t0
    t0 = time.time()
    tr = cfg["trials"]
    static_a, static_rows = B.best_static(val, B_C)
    heur, heur_log = B.tune_heuristic(x[fit_all], val, B_C, tr["heuristic"], seed)
    (sup_prop, sup_lam, sup_labels), sup_log = B.tune_supervised(train, val, B_C, tr["supervised"], seed, gcfg)
    sup_masked = ClassProbProposal(sup_prop.model, sup_prop.classes, mask_fn=support)
    cplx, cplx_log = B.build_complexity(train, val, sup_labels, support, B_C, tr["complexity"], seed, gcfg)
    util, util_log = B.build_utility(train, val, sup_masked, support, B_C, tr["utility"], seed, gcfg)
    ctrl_lam, ctrl_log = B.tune_controller_only(val, B_C, tr["controller_only"], seed)
    timings["comparators"] = timings.get("comparators", 0) + time.time() - t0
    fitp = fit_all
    return {
        "qm": qm, "cm": cm, "tq": tq, "rk": rk, "mm": mm, "support": support, "margin": margin,
        "margin_val_violation": margin_rate, "budget_ms": budget_ms,
        "policies": {"SupportDR": sdr, "COAST": coast, "PlugIn": plug},
        "static_action": static_a, "heuristic": heur, "supervised": sup_prop, "supervised_masked": sup_masked,
        "complexity": cplx, "utility": util, "ctrl_lambda": ctrl_lam,
        "rarity_p90": float(np.quantile(x[fitp][:, IDF_MEAN], 0.9)),
        "idf_p90_train": float(np.quantile(x[fitp][:, IDF_MEAN], 0.9)),
        "ref_x": x[log["day"] == log["day"].max()],
        "search_logs": {"SupportDR": sdr_log, "COAST": coast_log, "PlugIn": plug_log, "static": static_rows,
                        "heuristic": heur_log, "supervised": sup_log, "complexity": cplx_log,
                        "utility": util_log, "controller_only": ctrl_log},
        "n_train_labeled": int(lab_fit.sum()), "n_val_labeled": int(lab_sel.sum()),
        "eval_hash_overlap_train": int((lab_fit & log["eval_hash"]).sum()),
    }


# ---------------------------------------------------------------- methods
TABLE_METHODS = ["NoRet", "Sparse", "Dense", "Dense+RR", "Cascade", "Cascade+RR", "Best Static 25",
                 "HeuristicGate", "SupervisedRoute", "SupportDR", "SupportDR+Ctrl", "COAST w/o controller", "COAST"]
CONTROL_METHODS = ["Controller-only", "Point gate", "SupervisedRoute+Gate", "Complexity classifier",
                   "Retrieval utility", "Plug-in MLP", "SupportDR, unprojected"]


def make_router(name: str, M: dict, cfg: dict, drift_over: dict | None = None, shared_trace=None):
    sup = M["support"]
    budget = M["budget_ms"]
    full = FullGate(M["tq"], M["rk"], M["margin"], budget)
    unproj = FullGate(M["tq"], M["rk"], M["margin"], budget, project=False)
    point = PointGate(M["mm"], M["rk"], budget)
    d = dict(cfg["drift"])
    d.update(drift_over or {})
    feats = QUERY_FEATURES if d.get("features", "query") == "query" else ALL_FEATURES

    def monitor(own=False):
        if shared_trace is not None and not own:
            return AlertTimeline(shared_trace)
        return DriftMonitor(M["ref_x"], features=feats, kl_on=d["kl_on"], kl_off=d["kl_off"], viol_on=d["viol_on"],
                            viol_off=d["viol_off"], window=d["window"], budget_ms=budget,
                            refresh_ms=d.get("refresh_ms", 60_000.0), dwell_ms=d.get("dwell_ms", 1_200_000.0))

    mlp = lambda key: MLPProposal(M["policies"][key], sup)  # noqa: E731
    if name in FIXED_ROUTES:
        return ServingRouter(FixedProposal(FIXED_ROUTES[name]))
    if name == "Best Static 25":
        return ServingRouter(FixedProposal(M["static_action"]))
    if name == "HeuristicGate":
        return ServingRouter(M["heuristic"])
    if name == "SupervisedRoute":
        return ServingRouter(M["supervised"])
    if name == "SupportDR":
        return ServingRouter(mlp("SupportDR"))
    if name == "SupportDR+Ctrl":
        return ServingRouter(mlp("SupportDR"), gate=full)
    if name == "COAST w/o controller":
        return ServingRouter(mlp("COAST"), gate=PassGate(), monitor=monitor(), rarity_p90=M["rarity_p90"], mask_fn=sup)
    if name == "COAST":
        return ServingRouter(mlp("COAST"), gate=full, monitor=monitor(own=True), rarity_p90=M["rarity_p90"], mask_fn=sup)
    if name == "Controller-only":
        return ServingRouter(ScoreProposal(M["qm"], M["cm"], M["ctrl_lambda"], sup), gate=full, monitor=monitor(),
                             rarity_p90=M["rarity_p90"], mask_fn=sup)
    if name == "Point gate":
        return ServingRouter(mlp("COAST"), gate=point, monitor=monitor(), rarity_p90=M["rarity_p90"], mask_fn=sup)
    if name == "SupervisedRoute+Gate":
        return ServingRouter(M["supervised_masked"], gate=full)
    if name == "Complexity classifier":
        return ServingRouter(M["complexity"], gate=full)
    if name == "Retrieval utility":
        return ServingRouter(M["utility"], gate=full)
    if name == "Plug-in MLP":
        return ServingRouter(mlp("PlugIn"), gate=full)
    if name == "SupportDR, unprojected":
        return ServingRouter(mlp("SupportDR"), gate=unproj)
    raise KeyError(name)


# ---------------------------------------------------------------- conditions
def conditions(cfg: dict) -> list[dict]:
    """Serving conditions: (key, stack, fit, load, arrivals, queries, methods, overrides)."""
    allm = TABLE_METHODS + CONTROL_METHODS
    sweep = ["COAST", "COAST w/o controller", "SupportDR", "SupportDR+Ctrl", "SupervisedRoute", "Dense+RR",
             "HeuristicGate", "Point gate"]
    later_m = ["Dense+RR", "Cascade+RR", "HeuristicGate", "SupervisedRoute", "COAST", "COAST w/o controller"]
    stackb_m = ["Dense+RR", "Cascade+RR", "Best Static 25", "HeuristicGate", "SupervisedRoute", "SupportDR",
                "SupportDR+Ctrl", "COAST w/o controller", "COAST"]
    disj_m = ["Best Static 25", "HeuristicGate", "SupervisedRoute", "SupportDR", "SupportDR+Ctrl",
              "COAST w/o controller", "COAST"]
    C = [
        dict(key="A_nominal_1x", stack="A", fit="std", load=1.0, arrivals="poisson", queries="eval", methods=allm),
        dict(key="A_nominal_1.5x", stack="A", fit="std", load=1.5, arrivals="poisson", queries="eval", methods=sweep),
        dict(key="A_nominal_2x", stack="A", fit="std", load=2.0, arrivals="poisson", queries="eval", methods=sweep),
        dict(key="A_nominal_2.5x", stack="A", fit="std", load=2.5, arrivals="poisson", queries="eval",
             methods=["COAST", "COAST w/o controller"]),
        dict(key="A_burst_1x", stack="A", fit="std", load=1.0, arrivals="mmpp", queries="eval",
             methods=["COAST", "COAST w/o controller", "Dense+RR"]),
        dict(key="A_later_1x", stack="A", fit="std", load=1.0, arrivals="poisson", queries="later", methods=later_m),
        dict(key="A_later_2x", stack="A", fit="std", load=2.0, arrivals="poisson", queries="later",
             methods=later_m[:5]),
        dict(key="A_drift_1x", stack="A", fit="std", load=1.0, arrivals="poisson", queries="drift",
             methods=["COAST", "COAST w/o controller", "SupportDR+Ctrl"]),
        dict(key="A_disjoint_1x", stack="A", fit="disjoint", load=1.0, arrivals="poisson", queries="eval",
             methods=disj_m),
        dict(key="B_disjoint_1x", stack="B", fit="disjoint", load=1.0, arrivals="poisson", queries="eval",
             methods=stackb_m),
        dict(key="B_disjoint_2x", stack="B", fit="disjoint", load=2.0, arrivals="poisson", queries="eval",
             methods=stackb_m),
    ]
    for name, over in cfg["sensitivity"].items():
        C.append(dict(key=f"A_sens_{name}", stack="A", fit=f"budget{over['budget_ms']}" if "budget_ms" in over
                      else "std", load=1.0, arrivals="poisson", queries="eval", methods=["COAST"], over=over))
    return C


def run_one(cfg, world, M, method, cond, seed, shared_trace=None):
    stack = world["stack"] if cond["queries"] == "eval" else later_window(world["stack"])
    qset = world[cond["queries"]]
    # Paired arrivals: identical stream for every method within (seed, stack, queries, load, process).
    rng = np.random.default_rng([seed, int(round(cond["load"] * 10)), {"eval": 0, "later": 1, "drift": 2}[cond["queries"]],
                                 int(cond["arrivals"] == "mmpp"), ord(cond["stack"])])
    n_eval = len(qset)
    pre = cfg["preroll"]
    order_eval = rng.permutation(n_eval)
    bg = rng.integers(0, len(world["unlab"]), pre)
    pool = concat([qset, world["unlab"]])
    order = np.concatenate([n_eval + bg, order_eval])
    qps = stack["base_qps"] * cond["load"]
    arr = mmpp_arrivals(pre + n_eval, qps, rng) if cond["arrivals"] == "mmpp" else poisson_arrivals(pre + n_eval, qps, rng)
    over = cond.get("over", {})
    router = make_router(method, M, cfg, drift_over={k: v for k, v in over.items() if k != "budget_ms"},
                         shared_trace=shared_trace)
    if method == "COAST" and cond["queries"] in ("later", "drift"):
        router.probe_every = cfg.get("probe_every", 20)
    sim = ServingSim(stack, pool, order, arr, router, seed=int(rng.integers(1 << 31)), n_scored_from=pre)
    r = sim.run()
    out = {k: r[k] for k in KEEP_KEYS}
    trace = list(router.monitor.trace) if router.monitor is not None else []
    out["monitor_trace"] = np.array(trace, dtype=float) if trace else np.zeros((0, 4))
    out["t_enter"] = r["t_enter"]
    if router.probes:
        out["probe_pred"] = np.array([p[0] for p in router.probes])
        out["probe_replay"] = np.array([p[1] for p in router.probes])
    return out


def worker(args):
    cfg, seed, out_dir = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out_dir = Path(out_dir)
    cache = out_dir / "cache"
    timings = {}
    worlds = {k: build_world(cfg, k) for k in ("A", "B")}
    logs = {k: get_log(cfg, worlds[k], k, cache) for k in ("A", "B")}
    fits = {}
    t0 = time.time()
    fits[("A", "std")] = fit_seed(cfg, logs["A"], seed, timings=timings)
    fits[("A", "disjoint")] = fit_seed(cfg, logs["A"], seed, disjoint=True, base=fits[("A", "std")], timings=timings)
    tb = time.time()
    fits[("B", "disjoint")] = fit_seed(cfg, logs["B"], seed, disjoint=True, timings={})
    timings["stackB_refit"] = time.time() - tb
    for name, over in cfg["sensitivity"].items():
        if "budget_ms" in over:
            M = dict(fits[("A", "std")])
            M["rk"] = RiskModel.fit(logs["A"]["log"]["x"][logs["A"]["log"]["part"] == 0],
                                    logs["A"]["log"]["action"][logs["A"]["log"]["part"] == 0],
                                    logs["A"]["log"]["t_ret"][logs["A"]["log"]["part"] == 0], over["budget_ms"],
                                    logs["A"]["log"]["cal_block"][logs["A"]["log"]["part"] == 0], cfg["gbm"], seed + 3)
            M["budget_ms"] = over["budget_ms"]
            fits[("A", f"budget{over['budget_ms']}")] = M
    timings["fit_total"] = time.time() - t0
    seed_dir = out_dir / "runs" / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seed": seed, "fits": {}}
    for (sk, fk), M in fits.items():
        summary["fits"][f"{sk}_{fk}"] = {
            "margin_ms": M["margin"], "margin_val_violation": M.get("margin_val_violation"),
            "budget_ms": M["budget_ms"],
            "hparams": {k: (p.hparams if p is not None else None) for k, p in M["policies"].items()},
            "static_action": int(M["static_action"]), "ctrl_lambda": M["ctrl_lambda"],
            "n_train_labeled": M.get("n_train_labeled"), "n_val_labeled": M.get("n_val_labeled"),
            "eval_hash_overlap_train": M.get("eval_hash_overlap_train"),
            "supported_cells": int(M["support"].cell_ok.sum()),
        }
    run_t = {}
    for cond in conditions(cfg):
        fk = cond["fit"]
        M = fits[(cond["stack"], fk)]
        world = worlds[cond["stack"]]
        prod_trace = None
        for method in sorted(cond["methods"], key=lambda m: m != "COAST"):
            t1 = time.time()
            r = run_one(cfg, world, M, method, cond, seed, shared_trace=prod_trace)
            if method == "COAST":
                # Alert timeline of the production monitor, replayed for the other fallback-enabled variants.
                prod_trace = [tuple(row) for row in r["monitor_trace"].tolist()] or [(0.0, 0.0, 0.0, 0.0)]
            run_t[cond["key"]] = run_t.get(cond["key"], 0) + time.time() - t1
            fn = seed_dir / f"{cond['key']}__{method.replace('/', '_').replace(' ', '_').replace(',', '')}.npz"
            np.savez_compressed(fn, **r)
    timings["serving_runs"] = run_t
    summary["timings"] = timings
    # Persist the fitted Stack A models needed for offline audits.
    with open(seed_dir / "fit_A_std.pkl", "wb") as fh:
        pickle.dump({k: fits[("A", "std")][k] for k in ("qm", "cm", "tq", "rk", "support", "margin", "policies",
                                                          "heuristic", "supervised", "budget_ms", "search_logs",
                                                          "rarity_p90")}, fh)
    with open(seed_dir / "fit_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    return summary


def run_all(cfg: dict, out_dir: Path, processes: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "cache"
    # Every run regenerates its logs and serving traces from the configured seeds.
    for stale in (cache, out_dir / "runs"):
        if stale.exists():
            shutil.rmtree(stale)
    cache.mkdir(exist_ok=True)
    t0 = time.time()
    for k in ("A", "B"):
        get_log(cfg, build_world(cfg, k), k, cache)
    log_s = time.time() - t0
    seeds = list(range(1, cfg["seeds"] + 1))
    args = [(cfg, s, str(out_dir)) for s in seeds]
    if processes > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(min(processes, len(seeds))) as pool:
            sums = pool.map(worker, args)
    else:
        sums = [worker(a) for a in args]
    with open(out_dir / "run_manifest.json", "w") as fh:
        json.dump({"config": cfg, "log_collection_seconds": log_s, "seeds": seeds,
                   "wall_seconds": time.time() - t0, "fits": sums}, fh, indent=1, default=float)
    return sums

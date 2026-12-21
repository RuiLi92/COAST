"""Build the result package: manuscript-mapped tables, figures, checks and measured contrasts.

Every number written here is computed from the serving runs and fitted models
under results/<config>/; table headers state that provenance.
"""
from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path

import numpy as np
from scipy import stats

from . import checks as CK
from . import metrics as MT
from .catalog import ACTIONS, FIXED_ROUTES, IS_REGULAR, K_OF, N_ACTIONS, NORET, REGULAR_MIXTURE, RHO_OF
from .gate import FullGate
from .pipeline import TABLE_METHODS
from .support import execution_shares, global_overlap

PROV = "measured run on the bundled example workload (simulated two-GPU serving stack)"


class Runs:
    def __init__(self, out: Path, seeds):
        self.out, self.seeds, self.cache = out, seeds, {}

    def get(self, cond, method):
        key = (cond, method)
        if key not in self.cache:
            fn = method.replace("/", "_").replace(" ", "_").replace(",", "")
            rs = []
            for s in self.seeds:
                p = self.out / "runs" / f"seed{s}" / f"{cond}__{fn}.npz"
                if not p.exists():
                    self.cache[key] = None
                    return None
                with np.load(p) as z:
                    rs.append({k: z[k] for k in z.files})
            self.cache[key] = rs
        return self.cache[key]


def _nob(d: dict) -> dict:
    """Drop bootstrap replicate arrays before serialization."""
    return {k: v for k, v in d.items() if k != "boot"}


def _fmt(x, nd=1):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_table(out_dir: Path, name: str, label: str, caption: str, header: list, rows: list, notes: str = ""):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    lines = [f"# {name} ({label})", "", f"{caption}", "", f"Provenance: {PROV}.", ""]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    if notes:
        lines += ["", notes]
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n")


def agg(runs, budget_ms=75.0):
    ss = [MT.run_summary(r, budget_ms) for r in runs]
    out = {}
    for k in ("em", "f1", "charge_per_1k", "p95", "p99", "regular_share", "gpu_h_per_1k", "core_h_per_1k",
              "m_reads_per_1k"):
        m, lo, hi = MT.t_interval([s[k] for s in ss])
        out[k], out[k + "_lo"], out[k + "_hi"] = m, lo, hi
    for k in ("violations", "n", "vetoes", "fallback", "truncated", "timeouts"):
        out[k] = int(sum(s[k] for s in ss))
    out["viol_rate"] = out["violations"] / out["n"]
    out["truncated_per_run"] = out["truncated"] / len(ss)
    return out


def build_report(cfg: dict, out: Path):
    seeds = list(range(1, cfg["seeds"] + 1))
    R = Runs(out, seeds)
    T = out / "tables"
    F = out / "figures"
    C = out / "checks"
    for d in (T, F, C):
        d.mkdir(parents=True, exist_ok=True)
    reps = cfg.get("bootstrap_reps", 10000)
    metrics = {"provenance": PROV, "config": cfg["name"], "seeds": seeds}
    A1 = "A_nominal_1x"
    n_eval = sum(cfg["eval_counts"].values())
    N = n_eval * len(seeds)
    ds_sorted = np.sort(np.concatenate([np.full(cfg["eval_counts"][d], i) for i, d in
                                        enumerate(("NQ", "HotpotQA", "TriviaQA"))]))

    def ds_of(runs):
        r0 = runs[0]
        return r0["dataset"][np.argsort(r0["qidx"], kind="stable")]

    summ = {}

    def S(cond, m):
        if (cond, m) not in summ:
            rs = R.get(cond, m)
            summ[(cond, m)] = None if rs is None else agg(rs)
        return summ[(cond, m)]

    def boot(cond, a, b, key):
        ra, rb = R.get(cond, a), R.get(cond, b)
        return MT.paired_bootstrap(ra, rb, ds_of(ra), key, reps=reps, seed=7)

    # ---------------- Table 14: main results
    rows = []
    for m in TABLE_METHODS:
        s = S(A1, m)
        rows.append([m, f"{s['em']:.1f}/{s['f1']:.1f}", f"{s['p95']:.0f} [{s['p95_lo']:.0f},{s['p95_hi']:.0f}]",
                     f"{s['p99']:.0f} [{s['p99_lo']:.0f},{s['p99_hi']:.0f}]",
                     f"{s['violations']:,}/{100 * s['viol_rate']:.2f}%",
                     f"{s['charge_per_1k']:.2f} [{s['charge_per_1k_lo']:.2f},{s['charge_per_1k_hi']:.2f}]"])
    deltas = {}
    for m in ("COAST", "Point gate"):
        be, bf = boot(A1, m, "Dense+RR", "em"), boot(A1, m, "Dense+RR", "f1")
        deltas[m] = (be, bf)
    note = "\n".join(f"{m} vs. Dense+RR: dEM {be['delta']:+.1f} [{be['lo']:.1f},{be['hi']:.1f}], "
                     f"dF1 {bf['delta']:+.1f} [{bf['lo']:.1f},{bf['hi']:.1f}]" for m, (be, bf) in deltas.items())
    write_table(T, "table14_main", "tab:main",
                f"Stack A at {cfg.get('base_qps', 160):.0f} QPS; {len(seeds)} runs x {n_eval:,} requests. "
                f"Brackets: 95% run t-intervals. Violations pool {N:,} requests.",
                ["Method", "EM/F1", "P95 [CI]", "P99 [CI]", "Viol. count/rate", "Charge/1K [CI]"], rows, note)
    metrics["table14"] = {m: S(A1, m) for m in TABLE_METHODS}
    metrics["paired_vs_dense_rr_1x"] = {m: {"em": _nob(be), "f1": _nob(bf)} for m, (be, bf) in deltas.items()}

    # ---------------- Table 8 / 11: controller summary and variants
    variants = ["SupportDR", "SupportDR+Ctrl", "COAST w/o controller", "COAST", "Sparse", "Controller-only",
                "Point gate"]
    risk_cache = {}

    def ece_of(cond, m):
        rs = R.get(cond, m)
        if rs is None or np.all(np.isnan(rs[0]["top_p"])):
            return None
        p = np.concatenate([r["top_p"] for r in rs])
        rp = np.concatenate([r["top_replay_ms"] for r in rs])
        rows_ = MT.risk_bins(p, rp)
        risk_cache[(cond, m)] = rows_
        return MT.ece(rows_)

    def ece_ci(cond, m):
        rs = R.get(cond, m)
        if rs is None or np.all(np.isnan(rs[0]["top_p"])):
            return None
        return MT.t_interval([MT.ece(MT.risk_bins(r["top_p"], r["top_replay_ms"])) for r in rs])

    rows = []
    for m in variants:
        s = S(A1, m)
        e = ece_of(A1, m)
        rows.append([m, f"{s['em']:.1f}/{s['f1']:.1f}", _fmt(e, 3), f"{100 * s['viol_rate']:.2f}%",
                     f"{s['p95']:.0f}", f"{s['p99']:.0f}"])
    write_table(T, "table08_controller_summary", "tab:controller_summary",
                "Stack A, nominal load. ECE uses top proposals before filtering (replayed on an isolated replica); "
                "violations count executed retrievals above 75 ms; latencies are end-to-end ms.",
                ["Variant", "EM/F1", "ECE", "Viol.", "P95", "P99"], rows)
    rows_a, rows_b = [], []
    for m in ["Sparse", "Controller-only", "Point gate", "COAST w/o controller", "COAST"]:
        s = S(A1, m)
        ec = ece_ci(A1, m)
        v, vlo, vhi = MT.violation_bootstrap(R.get(A1, m), reps=min(reps, 2000))
        rows_a.append([m, f"{s['em']:.1f}/{s['f1']:.1f}",
                       "--" if ec is None else f"{ec[0]:.3f} [{ec[1]:.3f},{ec[2]:.3f}]",
                       f"{100 * v:.2f}% [{100 * vlo:.2f}%,{100 * vhi:.2f}%]"])
        rows_b.append([m, f"{s['p95']:.0f} [{s['p95_lo']:.0f},{s['p95_hi']:.0f}]",
                       f"{s['p99']:.0f} [{s['p99_lo']:.0f},{s['p99_hi']:.0f}]",
                       f"{s['charge_per_1k']:.2f} [{s['charge_per_1k_lo']:.2f},{s['charge_per_1k_hi']:.2f}]"])
    write_table(T, "table11_controller_variants_quality", "tab:controller_variants",
                "Nominal variants. ECE CIs across runs; violation CIs from query bootstrap.",
                ["Variant", "EM/F1", "ECE [CI]", "Final violation [CI]"], rows_a)
    write_table(T, "table11_controller_variants_latency", "tab:controller_variants",
                "Nominal variants (ms, $/1K). Brackets: 95% run t-intervals.",
                ["Variant", "P95 [CI]", "P99 [CI]", "Charge/1K [CI]"], rows_b)

    # ---------------- Table 9: replay risk bins + rounding bound
    ece_of(A1, "COAST")
    bins = risk_cache[(A1, "COAST")]
    vet = S(A1, "COAST")["vetoes"]
    t9_rows = []
    rounded = []
    for b in bins:
        r3 = round(b["r"], 3) if b["n"] else float("nan")
        ms = CK.max_slow_per_bin(b["n"], r3) if b["n"] else 0
        rounded.append({"bin": b["bin"], "n": b["n"], "r": r3, "p_bar": round(b["p_bar"], 3) if b["n"] else 0.0,
                        "max_slow": ms})
        t9_rows.append([b["bin"], _fmt(b["p_bar"], 3), f"{_fmt(r3, 3)} [{_fmt(b['r_lo'], 3)},{_fmt(b['r_hi'], 3)}]",
                        f"{b['n']:,}", f"{ms:,}"])
    chk9 = CK.check_table09({"bins": [x for x in rounded if x["n"]], "vetoes": vet, "N": N})
    exact_slow = sum(b["slow"] for b in bins)
    chk9["bound_holds_against_exact_count"] = bool(exact_slow <= chk9["S_max"])
    chk9["checks"]["bound_holds_against_exact_count"] = chk9["bound_holds_against_exact_count"]
    chk9["all_consistent"] = all(chk9["checks"].values())
    write_table(T, "table09_replay_risk_bins", "tab:controller_risk_bins",
                f"Nominal replay of one top proposal per request across {len(seeds)} runs (COAST). Max. slow is "
                f"the largest count of replays over 75 ms consistent with each rate rounded to three decimals.",
                ["Risk bin", "p_bar", "r [95% CI]", "n_b", "Max. slow"], t9_rows,
                f"Rounding bound: S <= {chk9['S_max']:,}; of {vet:,} vetoes at least "
                f"{chk9['timely_vetoes_lower_bound']:,} blocked a timely proposal "
                f"(lower bound {100 * chk9['timely_veto_share_lower_bound']:.1f}%). "
                f"Pooled ECE {MT.ece(bins):.3f} over N = {sum(b['n'] for b in bins):,}.")
    (C / "table09_rounding_bound.json").write_text(json.dumps({"source": PROV, **chk9}, indent=1))
    metrics["table09"] = {"bins": bins, "bound": chk9}

    # ---------------- Table 10: controller bins across traffic
    traffic = [("Nominal, 1x", "A_nominal_1x"), ("Bursty, 1x", "A_burst_1x"), ("Later, 1x", "A_later_1x"),
               ("Nominal, 1.5x", "A_nominal_1.5x"), ("Nominal, 2x", "A_nominal_2x")]
    rows, chk_rows = [], []
    for name, cond in traffic:
        s = S(cond, "COAST")
        e = ece_of(cond, "COAST")
        vp, fp, viol = 100 * s["vetoes"] / s["n"], 100 * s["fallback"] / s["n"], 100 * s["viol_rate"]
        rows.append([name, _fmt(e, 3), f"{s['vetoes']:,}/{vp:.1f}%", f"{s['fallback']:,}/{fp:.1f}%",
                     f"{viol:.2f}%", f"{s['p99']:.0f}"])
        chk_rows.append({"name": name, "vetoes": {"count": s["vetoes"], "pct": f"{vp:.1f}"},
                         "fallback": {"count": s["fallback"], "pct": f"{fp:.1f}"},
                         "violations": {"count": s["violations"], "pct": f"{viol:.2f}"}, "n": s["n"]})
    write_table(T, "table10_controller_bins", "tab:controller_bins",
                f"Each row covers {N:,} requests ({len(seeds)} runs x {n_eval:,}). Vetoes count rejected top "
                "proposals; fallback counts requests in alert mode; violations and P99 use served requests. "
                "Percentages use the row total.",
                ["Traffic", "ECE", "Vetoes", "Fallback", "Viol.", "P99"], rows)
    chk10 = CK.check_table10({"rows": chk_rows, "N": N, "runs": len(seeds), "requests_per_run": n_eval})
    chk10["row_totals_equal_N"] = all(r["n"] == N for r in chk_rows)
    chk10["all_consistent"] = chk10["all_consistent"] and chk10["row_totals_equal_N"]
    (C / "table10_denominators.json").write_text(json.dumps({"source": PROV, **chk10}, indent=1))

    # ---------------- Table 12: controller quality vs Dense+RR
    rows = []
    slices = [("COAST, nominal", A1, "COAST"), ("COAST, burst", "A_burst_1x", "COAST"),
              ("COAST, later", "A_later_1x", "COAST"), ("COAST, 2x", "A_nominal_2x", "COAST"),
              ("Controller-only, nominal", A1, "Controller-only"), ("Point gate, nominal", A1, "Point gate"),
              ("No controller, nominal", A1, "COAST w/o controller")]
    for name, cond, m in slices:
        be, bf = boot(cond, m, "Dense+RR", "em"), boot(cond, m, "Dense+RR", "f1")
        rows.append([name, f"{be['delta']:+.1f} [{be['lo']:+.1f},{be['hi']:+.1f}]",
                     f"{bf['delta']:+.1f} [{bf['lo']:+.1f},{bf['hi']:+.1f}]"])
    write_table(T, "table12_controller_quality", "tab:controller_variant_quality",
                f"Quality vs. Dense+RR in the same traffic slice. Paired {reps:,}-replicate hash bootstrap "
                "stratified by dataset.", ["Variant/slice", "dEM [CI]", "dF1 [CI]"], rows)

    # ---------------- Table 13: matched gated routers
    rows = []
    for name, m in [("SupportDR+Ctrl", "SupportDR+Ctrl"), ("SupervisedRoute", "SupervisedRoute+Gate"),
                    ("Complexity classifier", "Complexity classifier"), ("Retrieval utility", "Retrieval utility"),
                    ("Plug-in MLP", "Plug-in MLP"), ("SupportDR, unprojected", "SupportDR, unprojected")]:
        s = S(A1, m)
        rows.append([name, f"{s['em']:.1f}/{s['f1']:.1f}", f"{s['p95']:.0f}/{s['p99']:.0f}",
                     f"{s['charge_per_1k']:.2f}", f"{100 * s['viol_rate']:.2f}%"])
    be = boot(A1, "SupportDR+Ctrl", "Plug-in MLP", "em")
    write_table(T, "table13_matched_controls", "tab:matched_controls",
                "Gated routers at nominal load (support mask and the same admission gate; drift disabled).",
                ["Router with gate", "EM/F1", "P95/P99", "Charge", "Viol."], rows,
                f"DR residual vs. gated plug-in MLP: dEM {be['delta']:+.1f} [{be['lo']:.1f},{be['hi']:.1f}].")

    # ---------------- Table 15: per dataset
    rows = []
    for d, dn in enumerate(("NQ", "HotpotQA", "TriviaQA")):
        for m in ("Dense+RR", "COAST"):
            rs = R.get(A1, m)
            em = np.mean([100 * r["em"][r["dataset"] == d].mean() for r in rs])
            f1 = np.mean([100 * r["f1"][r["dataset"] == d].mean() for r in rs])
            p95 = np.mean([np.percentile(r["e2e"][r["dataset"] == d], 95) for r in rs])
            p99 = np.mean([np.percentile(r["e2e"][r["dataset"] == d], 99) for r in rs])
            rows.append([dn, m, f"{em:.1f}", f"{f1:.1f}", f"{p95:.0f}", f"{p99:.0f}"])
    write_table(T, "table15_per_dataset", "tab:perdataset", "Stack A nominal load, per dataset (ms).",
                ["Dataset", "Method", "EM", "F1", "P95", "P99"], rows)

    # ---------------- Tables 16/17: query-disjoint quality and margins
    D1 = "A_disjoint_1x"
    disj_src = {m: (D1 if R.get(D1, m) is not None else A1) for m in TABLE_METHODS}
    rows, rows17, ni = [], [], {}
    base_d = R.get(A1, "Dense+RR")
    for m in TABLE_METHODS:
        rs = R.get(disj_src[m], m)
        s = agg(rs)
        if m == "Dense+RR":
            rows.append([m, f"{s['em']:.1f}", "--", f"{s['f1']:.1f}", "--"])
            continue
        be = MT.paired_bootstrap(rs, base_d, ds_of(rs), "em", reps=reps, seed=11)
        bf = MT.paired_bootstrap(rs, base_d, ds_of(rs), "f1", reps=reps, seed=12)
        rows.append([m, f"{s['em']:.1f}", f"{be['delta']:+.1f} [{be['lo']:+.1f},{be['hi']:+.1f}]",
                     f"{s['f1']:.1f}", f"{bf['delta']:+.1f} [{bf['lo']:+.1f},{bf['hi']:+.1f}]"])
        n25, n50 = MT.noninferiority(be, bf, 0.25), MT.noninferiority(be, bf, 0.5)
        ni[m] = {"0.25": n25, "0.5": n50}
        rows17.append([m, n25["decision"], n50["decision"]])
    write_table(T, "table16_query_disjoint", "tab:disjoint",
                "Query-disjoint refit (evaluation hashes removed from labeled policy/quality fitting and selection; "
                "latency, risk and charge models keep the event-disjoint split). Fixed routes do not depend on "
                "labeled fitting. Paired changes from Dense+RR use dataset-stratified hash bootstrap CIs.",
                ["Method", "EM", "dEM [CI]", "F1", "dF1 [CI]"], rows)
    write_table(T, "table17_margin_sensitivity", "tab:margin_sensitivity",
                "Non-inferiority (intersection-union): both lower 95% bounds must exceed the negative margin; "
                "equality is inconclusive.", ["Method", "0.25-point margin", "0.5-point margin"], rows17,
                "COAST NI p-values (0.5 margin): " + (f"{ni['COAST']['0.5']['p_value']:.4f}" if "COAST" in ni else "--"))
    metrics["noninferiority_disjoint"] = {m: {k: {kk: vv for kk, vv in v.items()} for k, v in d.items()}
                                          for m, d in ni.items()}

    # ---------------- Support audit (Table 7) and Table 18 ESS
    fits = []
    for s in seeds:
        with open(out / "runs" / f"seed{s}" / "fit_A_std.pkl", "rb") as fh:
            fits.append(pickle.load(fh))
    with open(out / "cache" / "log_A.pkl", "rb") as fh:
        LA = pickle.load(fh)
    log = LA["log"]
    ev = log["part"] == 2

    def exec_pi(M, method, X):
        from .router import MLPProposal
        n = len(X)
        if method in FIXED_ROUTES:
            q = np.zeros((n, N_ACTIONS))
            q[:, FIXED_ROUTES[method]] = 1.0
            return q
        if method == "HeuristicGate":
            return M["heuristic"].batch(X)
        if method == "SupervisedRoute":
            return M["supervised"].batch(X)
        key = "COAST" if method == "COAST" else "SupportDR"
        q = MLPProposal(M["policies"][key], M["support"]).batch(X)
        if method in ("COAST", "SupportDR+Ctrl"):
            g = FullGate(M["tq"], M["rk"], M["margin"], M["budget_ms"])
            t, p = g.safe_matrix(X)
            safe = ((t + M["margin"]) <= M["budget_ms"]) & (p <= g.cutoff)
            safe[:, NORET] = True
            w = q * safe
            z = w.sum(1, keepdims=True)
            noret = np.zeros_like(q)
            noret[:, NORET] = 1.0
            q = np.where(z > 0, w / np.where(z > 0, z, 1), noret)
        return q

    def overlap(method, load):
        sel = ev & (np.abs(log["load"] - load) <= 0.25)
        X, a, mu = log["x"][sel], log["action"][sel], log["mu"][sel]
        vals = []
        for M in fits:
            pi = exec_pi(M, method, X)[np.arange(len(a)), a]
            vals.append(global_overlap(pi, mu))
        return {"ess_over_n": float(np.mean([v["ess_over_n"] for v in vals])),
                "max_weight": float(np.max([v["max_weight"] for v in vals])), "n": vals[0]["n"]}

    rows = []
    sa = {}
    for m in ("COAST", "HeuristicGate", "SupervisedRoute", "Dense+RR"):
        for load, cond in ((1.0, A1), (2.0, "A_nominal_2x")):
            rs = R.get(cond, m)
            sh = execution_shares(np.concatenate([r["action"] for r in rs]))
            ov = overlap(m, load)
            sa[f"{m}@{load:g}x"] = {**sh, **ov}
            rows.append([f"{m} @ {load:g}x", f"{100 * sh['regular']:.1f}%", f"{100 * sh['exploratory']:.1f}%",
                         f"{ov['ess_over_n']:.2f}", f"{ov['max_weight']:.1f}"])
    expl_rate = float(np.mean(~IS_REGULAR[log["action"]]))
    write_table(T, "table07_support_audit", "tab:support_audit",
                "Stack A execution shares (serving) and logged overlap: w_i = pi_exec(a_i|x_i)/max(mu_i,0.01) on "
                "held-out log records within +/-0.25 of the load multiplier; n counts every record, including "
                "zero weights. Six regular tuples and 19 exploratory tuples.",
                ["Policy / load", "Regular", "Exploratory", "ESS/n", "Max wt."], rows,
                f"Logged exploratory share: {100 * expl_rate:.2f}% of {len(log['action']):,} records; "
                f"bound on exploratory target mass 0.005*max_w uses the realized share.")
    metrics["table07"] = sa

    rows = []
    for m in ("SupportDR", "SupportDR+Ctrl"):
        for load, cond in ((1.0, A1), (1.5, "A_nominal_1.5x"), (2.0, "A_nominal_2x")):
            s = S(cond, m)
            ov = overlap(m, load)
            rows.append([f"{m}, {load:g}x", f"{s['em']:.1f}/{s['f1']:.1f}", f"{s['p95']:.0f}", f"{s['p99']:.0f}",
                         f"{s['charge_per_1k']:.2f}", f"{s['violations']:,}", f"{100 * s['regular_share']:.1f}%",
                         f"{ov['ess_over_n']:.2f}"])
    write_table(T, "table18_fixed_router_load", "tab:strongbaseline_load",
                "Stack A with fixed policy class, features, support mask, objective, split and tuning budget.",
                ["Method/load", "EM/F1", "P95", "P99", "$/1K", "Viol.", "Regular", "ESS/n"], rows)

    # ---------------- Table 19: later window
    rows = []
    rho = {}
    for m in ("Dense+RR", "Cascade+RR", "HeuristicGate", "SupervisedRoute", "COAST"):
        s1, s2 = S("A_later_1x", m), S("A_later_2x", m)
        rows.append([m, f"{s1['em']:.1f}", f"{s1['f1']:.1f}", f"{s1['p95']:.0f}", f"{s2['p95']:.0f}",
                     f"{s1['charge_per_1k']:.2f}", f"{s2['charge_per_1k']:.2f}", f"{s1['p99']:.0f}/{s2['p99']:.0f}"])
    for cond in ("A_later_1x", "A_later_2x"):
        rs = R.get(cond, "COAST")
        pred = np.concatenate([r["probe_pred"] for r in rs if "probe_pred" in r])
        obs = np.concatenate([r["probe_replay"] for r in rs if "probe_replay" in r])
        ret = np.arange(1, N_ACTIONS)
        rho[cond] = float(stats.spearmanr(pred[:, ret].mean(0), np.percentile(obs[:, ret], 95, axis=0)).statistic)
    write_table(T, "table19_later_window", "tab:shadow",
                "Stack A later window (shifted request mix and slower shared services; same interface and budgets). "
                f"Spearman rho between predicted (gate quantile) and replayed P95 rankings of the 24 retrieval "
                f"routes: {rho['A_later_1x']:.2f} at 1x and {rho['A_later_2x']:.2f} at 2x.",
                ["Method", "EM", "F1", "P95 1x", "P95 2x", "$/1K 1x", "$/1K 2x", "P99 1x/2x"], rows)
    metrics["table19_spearman"] = rho

    # ---------------- Tables 20/21: Stack B
    rows = []
    stackb_ni = {}
    metrics["stackb_noninferiority_1x"] = stackb_ni
    bd = R.get("B_disjoint_1x", "Dense+RR")
    for m in ["Cascade+RR", "Best Static 25", "HeuristicGate", "SupervisedRoute", "SupportDR", "SupportDR+Ctrl",
              "COAST w/o controller", "COAST"]:
        rs = R.get("B_disjoint_1x", m)
        be = MT.paired_bootstrap(rs, bd, ds_of(rs), "em", reps=reps, seed=21)
        bf = MT.paired_bootstrap(rs, bd, ds_of(rs), "f1", reps=reps, seed=22)
        nid = MT.noninferiority(be, bf, 0.5)
        stackb_ni[m] = {"em": _nob(be), "f1": _nob(bf), "noninferiority_0.5": _nob(nid)}
        rows.append([m, f"{be['delta']:+.1f} [{be['lo']:+.2f},{be['hi']:+.2f}]",
                     f"{bf['delta']:+.1f} [{bf['lo']:+.2f},{bf['hi']:+.2f}]", nid["decision"]])
    sb_c, sb_d = S("B_disjoint_1x", "COAST"), S("B_disjoint_1x", "Dense+RR")
    write_table(T, "table20_stackb_noninferiority", "tab:stackb_noninf",
                "Stack B base load, query-disjoint refit. Both paired 95% bootstrap lower bounds vs. Dense+RR must "
                "exceed -0.5.", ["Method", "dEM [CI]", "dF1 [CI]", "NI result"], rows,
                f"COAST {sb_c['em']:.1f}/{sb_c['f1']:.1f} EM/F1 vs. Dense+RR {sb_d['em']:.1f}/{sb_d['f1']:.1f}.")
    rows, chk_rows = [], []
    B2 = "B_disjoint_2x"
    for m in ["Dense+RR", "Cascade+RR", "Best Static 25", "HeuristicGate", "SupervisedRoute", "SupportDR",
              "SupportDR+Ctrl", "COAST w/o controller", "COAST"]:
        s = S(B2, m)
        vr = 100 * s["viol_rate"]
        rows.append([m, f"{s['p95']:.0f} [{s['p95_lo']:.0f},{s['p95_hi']:.0f}]",
                     f"{s['p99']:.0f} [{s['p99_lo']:.0f},{s['p99_hi']:.0f}]",
                     f"{s['charge_per_1k']:.2f} [{s['charge_per_1k_lo']:.2f},{s['charge_per_1k_hi']:.2f}]",
                     f"{s['violations']:,}/{vr:.2f}%", f"{100 * s['regular_share']:.1f}%"])
        chk_rows.append({"name": m, "violations": {"count": s["violations"], "pct": f"{vr:.2f}"}, "n": s["n"]})
    red = S(B2, "SupportDR")["violations"] - S(B2, "SupportDR+Ctrl")["violations"]
    write_table(T, "table21_stackb_2x", "tab:stackb_320",
                f"Stack B at 2x load. Brackets: 95% CIs over {len(seeds)} runs. Each policy serves {N:,} requests. "
                "Violations count retrievals exceeding 75 ms; regular share is the percentage of requests served "
                "by one of the six regular routes.",
                ["Method", "P95 [CI]", "P99 [CI]", "$/1K [CI]", "Violations", "Regular share"], rows,
                f"Admission on SupportDR: {red:,} fewer violations over {len(seeds)} runs.")
    chk21 = CK.check_table21({"rows": chk_rows, "N": N, "runs": len(seeds), "requests_per_run": n_eval,
                              "violation_reduction": red})
    chk21["row_totals_equal_N"] = all(r["n"] == N for r in chk_rows)
    chk21["all_consistent"] = chk21["all_consistent"] and chk21["row_totals_equal_N"]
    (C / "table21_denominators.json").write_text(json.dumps({"source": PROV, **chk21}, indent=1))

    # ---------------- Table 22: sensitivity
    rows = []
    sens = [("Reference", A1)] + [(k, f"A_sens_{k}") for k in cfg["sensitivity"]]
    for name, cond in sens:
        s = S(cond, "COAST")
        rows.append([name, f"{s['em']:.1f}/{s['f1']:.1f}", f"{s['p95']:.0f}/{s['p99']:.0f}",
                     f"{s['charge_per_1k']:.2f}", f"{100 * s['fallback'] / s['n']:.2f}%",
                     f"{100 * s['viol_rate']:.2f}%"])
    write_table(T, "table22_sensitivity", "tab:sensitivity",
                "Sensitivity at nominal load: one setting at a time, frozen proposals; alternative budgets refit the "
                "binary risk model against that budget and keep the validated quantile margin. The final column "
                "always counts retrievals over the common 75 ms reference.",
                ["Setting", "EM/F1", "P95/P99 (ms)", "$/1K", "Fallback", ">75 ms"], rows)

    # ---------------- Table 23: under-retrieval and fallback paired loss
    def under(cond, slice_fn):
        full, byp = R.get(cond, "COAST"), R.get(cond, "COAST w/o controller")
        lost, dem, df1 = [], [], []
        for rf, rb in zip(full, byp):
            of, ob = np.argsort(rf["qidx"]), np.argsort(rb["qidx"])
            af, ab = rf["action"][of].astype(int), rb["action"][ob].astype(int)
            sel = slice_fn(rf, of)
            down = (K_OF[af] < K_OF[ab]) | ((RHO_OF[af] < RHO_OF[ab]))
            lostm = down & (rb["em"][ob] == 1) & (rf["em"][of] == 0)
            lost.append(lostm[sel].mean())
            dem.append(100 * (rf["em"][of][sel].mean() - rb["em"][ob][sel].mean()))
            df1.append(100 * (rf["f1"][of][sel].mean() - rb["f1"][ob][sel].mean()))
        return 100 * np.mean(lost), np.mean(dem), np.mean(df1)

    with open(out / "cache" / "log_A.pkl", "rb"):
        pass
    idf_p90 = float(np.quantile(log["x"][log["part"] == 0][:, 3], 0.9))
    from .pipeline import build_world
    world = build_world(cfg, "A")
    idf_eval = world["eval"].qfeat[:, 3]
    noret_runs, drr_runs = R.get(A1, "NoRet"), R.get(A1, "Dense+RR")

    def retrieval_dependent(seed_idx):
        rn, rd = noret_runs[seed_idx], drr_runs[seed_idx]
        on, od = np.argsort(rn["qidx"]), np.argsort(rd["qidx"])
        return (rd["em"][od] == 1) & (rn["em"][on] == 0)

    rows = []
    cnt = {"i": 0}

    def mk_rd():
        cnt["i"] = 0

        def f(rf, of):
            m = retrieval_dependent(cnt["i"])
            cnt["i"] += 1
            return m
        return f

    for name, cond, fn in [("High IDF", A1, lambda rf, of: idf_eval[rf["qidx"][of]] > idf_p90),
                           ("HotpotQA", A1, lambda rf, of: rf["dataset"][of] == 1),
                           ("Retrieval-dependent", A1, mk_rd()),
                           ("Later window", "A_later_1x", lambda rf, of: np.ones(len(of), bool))]:
        lm, de, df = under(cond, fn)
        rows.append([name, f"{lm:.2f}%", f"{de:+.1f}", f"{df:+.1f}"])
    write_table(T, "table23_under_retrieval", "tab:underretrieve",
                "Admission versus bypass (COAST vs. COAST w/o controller) on identical arrivals, matched by query "
                "and seed. Lost matches: downgrade (fewer documents or no reranking) with a lost exact match; net "
                "differences in points. First three rows nominal; last row the later window at 1x.",
                ["Slice", "Lost matches", "dEM", "dF1"], rows)

    fb_rows = []
    for name, cond in (("Nominal", A1), ("Burst", "A_burst_1x"), ("2x", "A_nominal_2x"),
                       ("Drift window", "A_drift_1x")):
        rs = R.get(cond, "COAST")
        q = world["eval"]
        d_em, d_f1, n_fb = [], [], 0
        for r in rs:
            sel = r["fallback"] & (r["ordinary_action"] >= 0)
            n_fb += int(sel.sum())
            if sel.any():
                qi, ao = r["qidx"][sel], r["ordinary_action"][sel].astype(int)
                d_em.append(r["em"][sel] - q.em[qi, ao])
                d_f1.append(r["f1"][sel] - q.f1[qi, ao])
        if d_em:
            e, f = 100 * np.concatenate(d_em).mean(), 100 * np.concatenate(d_f1).mean()
            fb_rows.append([name, f"{n_fb:,}", f"{e:+.1f}/{f:+.1f}"])
        else:
            fb_rows.append([name, "0", "--"])
    write_table(T, "text_fallback_paired_loss", "sec:threshold_checks",
                "Fallback exposure and paired loss: fallback requests replayed with the ordinary proposal under the "
                "same gate, state and sampling seed (EM/F1 difference, fallback minus ordinary).",
                ["Traffic", "Fallback requests", "dEM/dF1"], fb_rows)

    # ---------------- Clipping sensitivity (offline, validation)
    from .policy import dr_value
    sel = (log["part"] == 1) & log["labeled"]
    X, a, y, mu = log["x"][sel], log["action"][sel], log["y"][sel], log["mu"][sel]
    rows = []
    for floor in (0.005, 0.01, 0.02):
        vals = []
        for M in fits:
            from .router import MLPProposal
            pi = MLPProposal(M["policies"]["COAST"], M["support"]).batch(X)
            vals.append(100 * np.mean(dr_value(pi, M["qm"].predict_all(X), a, y, mu, eps=floor)))
        rows.append([f"{floor:g}", f"{np.mean(vals):.2f}"])
    write_table(T, "text_clipping_sensitivity", "sec:noninf",
                "Validation DR value (100y) of the frozen COAST proposal under denominator floors 0.005/0.01/0.02. "
                "The support mask (mu >= 0.01) is unchanged, so the executed policy is identical across floors.",
                ["Floor", "DR value"], rows)

    # ---------------- Extrapolation stress test (withheld exploratory cells)
    ex_rows = extrapolation_stress(cfg, log, LA["policy"], fits, seeds)
    write_table(T, "text_extrapolation_stress", "sec:noninf",
                "Withheld exploratory action-stratum cells: training outcomes removed before refitting the quality "
                "and mean-latency models; a fraction alpha of proposals on eligible held-out records is replaced by "
                "the withheld action. Forecast minus inverse-assignment-weighted held-out observation.",
                ["alpha", "Signed quality error (100y)", "Mean retrieval-latency error (ms)", "Eligible records"],
                ex_rows)

    # ---------------- Table 2 truncations, Table 3 logging mixture, Table 6 cost schedule
    rows = [[m, f"{S(A1, m)['truncated_per_run']:.0f}"] for m in TABLE_METHODS]
    write_table(T, "table02_truncations", "tab:truncation_counts",
                f"Capped answers (192-token cap) per run of {n_eval:,} requests (mean over runs).",
                ["Method", "Count"], rows)
    rows = []
    for aidx, share in REGULAR_MIXTURE.items():
        act = ACTIONS[aidx]
        rows.append([act.retriever, act.k, act.rerank, f"{100 * share:.0f}%",
                     f"{100 * np.mean(log['action'] == aidx):.2f}%"])
    write_table(T, "table03_logging_mixture", "tab:logging_mixture",
                "Regular mixture b (configured) and realized share in the collected log.",
                ["Retriever", "Depth k", "Rerank", "Regular share", "Realized log share"], rows,
                f"Exploratory records: {100 * expl_rate:.2f}% of the log.")
    s = S(A1, "COAST")
    rates = {"gpu": 12.0, "core": 0.176, "read": 0.021}
    g, c, rd = s["gpu_h_per_1k"], s["core_h_per_1k"], s["m_reads_per_1k"]
    rows = [["GPU stage time", "$12.00/GPU-h", f"{g:.4f} GPU-h", f"${g * rates['gpu']:.3f}"],
            ["CPU stage time", "$0.176/core-h", f"{c:.2f} core-h", f"${c * rates['core']:.3f}"],
            ["NVMe physical reads", "$0.021/M reads", f"{rd:.2f} M reads", f"${rd * rates['read']:.3f}"],
            ["Total", "--", "--", f"${g * rates['gpu'] + c * rates['core'] + rd * rates['read']:.3f}"]]
    write_table(T, "table06_cost_schedule", "tab:cost_schedule", "Attributed charges per 1,000 COAST requests.",
                ["Resource", "Fixed rate", "Usage/1K", "Charge/1K"], rows)

    # ---------------- Table 5: measured wall time
    man = json.loads((out / "run_manifest.json").read_text())
    tm = [f["timings"] for f in man["fits"]]
    srv = lambda keys: sum(sum(t["serving_runs"].get(k, 0) for k in keys) for t in tm) / 60  # noqa: E731
    rows = [["Log collection (both stacks)", f"{man['log_collection_seconds'] / 60:.1f} min"],
            ["Quality model and propensity audit", f"{sum(t['quality_and_propensity_audit'] for t in tm) / 60:.1f} min"],
            ["Stack A policy optimization", f"{sum(t['policy_optimization'] for t in tm) / 60:.1f} min"],
            ["Comparator tuning", f"{sum(t['comparators'] for t in tm) / 60:.1f} min"],
            ["Latency, risk, and charge models", f"{sum(t['latency_risk_charge_models'] for t in tm) / 60:.1f} min"],
            ["Stack A nominal execution", f"{srv(['A_nominal_1x']):.1f} min"],
            ["Load, burst, and later-window runs", f"{srv(['A_nominal_1.5x', 'A_nominal_2x', 'A_nominal_2.5x', 'A_burst_1x', 'A_later_1x', 'A_later_2x']):.1f} min"],
            ["Stack B refits and execution", f"{(sum(t['stackB_refit'] for t in tm) / 60 + srv(['B_disjoint_1x', 'B_disjoint_2x'])):.1f} min"],
            ["Total wall clock", f"{man['wall_seconds'] / 60:.1f} min"]]
    write_table(T, "table05_compute", "tab:compute",
                f"Measured wall time of this artifact on the local host, summed over {len(seeds)} seeds "
                "(worker processes run in parallel).", ["Stage", "Wall-clock"], rows)

    # ---------------- figures, contrasts and machine-readable summaries
    from .figures import make_figures
    make_figures(R, S, ece_of, risk_cache, cfg, F)
    metrics["contrasts"] = contrasts(S, A1)
    metrics["runs"] = {}
    for (cond, m), s in sorted(summ.items()):
        if s is not None:
            metrics["runs"].setdefault(cond, {})[m] = s
    metrics["ece"] = {}
    for (cond, m), rows_ in sorted(risk_cache.items()):
        metrics["ece"].setdefault(cond, {})[m] = MT.ece(rows_)
    metrics["checks"] = {"table09": chk9["all_consistent"], "table10": chk10["all_consistent"],
                         "table21": chk21["all_consistent"]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    return metrics


def contrasts(S, A1):
    """Measured differences behind the manuscript's comparisons (left minus right)."""
    keys = ("em", "f1", "p95", "p99", "viol_rate", "charge_per_1k", "regular_share")

    def diff(a, b):
        return {k: float(a[k] - b[k]) for k in keys}

    def ratio(a, b):
        return {k: float(a[k] / b[k]) if b[k] else None for k in ("p95", "p99", "viol_rate", "charge_per_1k")}

    c = {}
    sdr, ctrl, coast, byp, drr = (S(A1, m) for m in ("SupportDR", "SupportDR+Ctrl", "COAST",
                                                       "COAST w/o controller", "Dense+RR"))
    c["admission_supportdr_1x"] = diff(ctrl, sdr)
    c["admission_coast_1x"] = diff(coast, byp)
    c["coast_vs_dense_rr_1x"] = {"diff": diff(coast, drr), "ratio": ratio(coast, drr)}
    for load in ("1.5x", "2x"):
        c[f"admission_supportdr_{load}"] = diff(S(f"A_nominal_{load}", "SupportDR+Ctrl"),
                                                 S(f"A_nominal_{load}", "SupportDR"))
        c[f"admission_coast_{load}"] = diff(S(f"A_nominal_{load}", "COAST"), S(f"A_nominal_{load}", "COAST w/o controller"))
    c2, d2 = S("A_nominal_2x", "COAST"), S("A_nominal_2x", "Dense+RR")
    c["p95_growth_2x"] = {"COAST": float(c2["p95"] / coast["p95"] - 1.0), "Dense+RR": float(d2["p95"] / drr["p95"] - 1.0)}
    b1, b2 = S("B_disjoint_2x", "SupportDR"), S("B_disjoint_2x", "SupportDR+Ctrl")
    c["stackb_admission_supportdr_2x"] = diff(b2, b1)
    c["stackb_admission_supportdr_2x"]["violation_count_reduction"] = int(b1["violations"] - b2["violations"])
    c["stackb_coast_vs_dense_rr_2x"] = diff(S("B_disjoint_2x", "COAST"), S("B_disjoint_2x", "Dense+RR"))
    c["stackb_admission_supportdr_1x"] = diff(S("B_disjoint_1x", "SupportDR+Ctrl"), S("B_disjoint_1x", "SupportDR"))
    burst = S("A_burst_1x", "COAST")
    c["burst_vs_nominal_coast"] = {"viol_rate": float(burst["viol_rate"] - coast["viol_rate"]),
                                   "veto_share": float((burst["vetoes"] - coast["vetoes"]) / coast["n"]),
                                   "fallback_share": float((burst["fallback"] - coast["fallback"]) / coast["n"])}
    dr = S("A_drift_1x", "COAST")
    c["drift_window_coast"] = {"fallback_share": float(dr["fallback"] / dr["n"]), "viol_rate": float(dr["viol_rate"])}
    return c


def extrapolation_stress(cfg, log, lp, fits, seeds, alphas=(0.0, 0.10, 0.20)):
    from .catalog import IS_REGULAR as REG
    from .models import LatencyMeanModel, QualityModel
    from .router import MLPProposal
    gcfg = dict(cfg["gbm"])
    gcfg["n_jobs"] = 4
    fit = log["part"] == 0
    held = (log["part"] == 2) & log["labeled"]
    # Withheld cells: in every explored stratum, the most frequently logged exploratory action.
    withheld = {}
    for st in np.where(lp.explored)[0]:
        sel = (log["stratum"] == st) & ~REG[log["action"]]
        if sel.any():
            withheld[int(st)] = int(np.bincount(log["action"][sel], minlength=N_ACTIONS).argmax())
    in_cell = np.array([withheld.get(int(s_), -1) == int(a_) for s_, a_ in zip(log["stratum"], log["action"])])
    eligible = np.isin(log["stratum"], list(withheld))
    rows_q = {al: [] for al in alphas}
    rows_t = {al: [] for al in alphas}
    hx = log["x"][held & eligible]
    ha, hy, hmu, ht = (log[k][held & eligible] for k in ("action", "y", "mu", "t_ret"))
    hs = log["stratum"][held & eligible]
    wa = np.array([withheld[int(s_)] for s_ in hs])
    for i, M in enumerate(fits):
        keep_q = fit & log["labeled"] & ~in_cell
        keep_t = fit & ~in_cell
        qm = QualityModel.fit(log["x"][keep_q], log["action"][keep_q], log["y"][keep_q], gcfg, 900 + i)
        tm = LatencyMeanModel.fit(log["x"][keep_t], log["action"][keep_t], log["t_ret"][keep_t], gcfg, 950 + i)
        pi0 = MLPProposal(M["policies"]["COAST"], M["support"]).batch(hx)
        qh, th = qm.predict_all(hx), tm.predict_all(hx)
        n = len(ha)
        for al in alphas:
            pi = (1 - al) * pi0
            pi[np.arange(n), wa] += al
            w = pi[np.arange(n), ha] / np.maximum(hmu, 0.01)
            # Self-normalized inverse-assignment weighting of the held-out observations.
            rows_q[al].append(100 * (np.mean(np.sum(pi * qh, 1)) - np.sum(w * hy) / np.sum(w)))
            rows_t[al].append(np.mean(np.sum(pi * th, 1)) - np.sum(w * ht) / np.sum(w))
    return [[f"{al:.2f}", f"{np.mean(rows_q[al]):+.1f}", f"{np.mean(rows_t[al]):+.1f}", f"{len(ha):,}"]
            for al in alphas]

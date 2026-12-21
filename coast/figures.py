"""Figures regenerated from measured runs (calibration, ablation, load sweep,
violations under load and drift, portability)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, GRAY, LIGHT, ACCENT, SECONDARY = "#20242a", "#68737d", "#d8dde2", "#9c3f28", "#2f6473"


def _save(fig, F: Path, name: str):
    fig.tight_layout()
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(F / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def make_figures(R, S, ece_of, risk_cache, cfg, F: Path):
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    A1 = "A_nominal_1x"
    # Controller calibration (fig:controller).
    bins = risk_cache[(A1, "COAST")]
    pb = [b["p_bar"] for b in bins if b["n"]]
    rb = [b["r"] for b in bins if b["n"]]
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    hi = max(0.25, max(rb + pb) * 1.1)
    ax.plot([0, hi], [0, hi], color=GRAY, linestyle="--", linewidth=1, label="Ideal")
    ax.plot(pb, rb, color=ACCENT, marker="D", linewidth=1.5, label="COAST top proposal")
    ax.axvline(0.05, color=SECONDARY, linestyle=":", linewidth=1, label="Risk cutoff 0.05")
    ax.set_xlabel("Predicted violation risk")
    ax.set_ylabel("Replay violation rate")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.grid(True, linestyle=":", color=LIGHT)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, F, "controller_calibration")

    # Ablation (fig:ablation).
    labels = ["COAST", "Controller-only", "COAST w/o controller", "Point gate"]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2))
    colors = [ACCENT, GRAY, INK, SECONDARY]
    for ax, (key, ylabel) in zip(axes, [("em", "EM"), ("p95", "P95 latency (ms)"), ("viol", "Violations (%)")]):
        vals, errs = [], []
        for m in labels:
            rs = R.get(A1, m)
            if key == "viol":
                per = [100 * np.mean(r["t_ret"] > 75) for r in rs]
            elif key == "em":
                per = [100 * np.mean([r["em"][r["dataset"] == d].mean() for d in range(3)]) for r in rs]
            else:
                per = [np.percentile(r["e2e"], 95) for r in rs]
            vals.append(np.mean(per))
            errs.append(np.std(per, ddof=1) if len(per) > 1 else 0.0)
        ax.bar(range(len(labels)), vals, color=colors, edgecolor=INK, linewidth=0.5)
        ax.errorbar(range(len(labels)), vals, yerr=errs, fmt="none", ecolor=INK, capsize=2, linewidth=0.8)
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        if key == "em":
            ax.set_ylim(min(vals) - 2, max(vals) + 1)
        ax.grid(axis="y", linestyle=":", color=LIGHT)
    _save(fig, F, "ablation")

    # Load sweep (fig:load).
    loads = [(1.0, "A_nominal_1x"), (1.5, "A_nominal_1.5x"), (2.0, "A_nominal_2x")]
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    for m, color, marker, ls in [("COAST", ACCENT, "D", "-"), ("SupportDR+Ctrl", SECONDARY, "s", "-."),
                                 ("SupervisedRoute", INK, "^", "--"), ("Dense+RR", GRAY, "o", ":")]:
        ax.plot([l for l, _ in loads], [S(c, m)["p95"] for _, c in loads], label=m, color=color, marker=marker,
                linestyle=ls, linewidth=1.5)
    ax.axhline(200, color=INK, linewidth=1.0, linestyle="--", label="P95 SLO")
    ax.set_xlabel("Load multiplier")
    ax.set_ylabel("P95 latency (ms)")
    ax.set_xticks([1.0, 1.5, 2.0], ["1x", "1.5x", "2x"])
    ax.grid(True, linestyle=":", color=LIGHT)
    ax.legend(frameon=False, ncol=2)
    _save(fig, F, "load_sweep")

    # Violations under load and drift (fig:violations).
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    lv = [(1.0, "A_nominal_1x"), (1.5, "A_nominal_1.5x"), (2.0, "A_nominal_2x"), (2.5, "A_nominal_2.5x")]
    for m, color, marker in [("COAST", ACCENT, "D"), ("COAST w/o controller", INK, "o")]:
        a1.plot([l for l, _ in lv], [100 * S(c, m)["viol_rate"] for _, c in lv], color=color, marker=marker, label=m)
    a1.axhline(1.0, color=GRAY, linestyle="--", linewidth=1, label="1% guide")
    a1.set_xlabel("Load multiplier")
    a1.set_ylabel("Retrieval violations (%)")
    a1.set_title("(a) load")
    a1.legend(frameon=False)
    a1.grid(True, linestyle=":", color=LIGHT)
    for cond, label, color in [("A_burst_1x", "burst", ACCENT), ("A_drift_1x", "drift window", SECONDARY)]:
        for m, ls in [("COAST", "-"), ("COAST w/o controller", ":")]:
            rs = R.get(cond, m)
            r = rs[0]
            o = np.argsort(r["t_enter"])
            v = (r["t_ret"][o] > 75).astype(float)
            w = max(50, len(v) // 40)
            roll = np.convolve(v, np.ones(w) / w, mode="valid") * 100
            tt = (r["t_enter"][o][w - 1:] - r["t_enter"][o][0]) / 1000.0
            a2.plot(tt, roll, color=color, linestyle=ls, linewidth=1.1, label=f"{m}, {label}")
    a2.axhline(1.5, color=GRAY, linestyle="--", linewidth=1, label="1.5% fallback trigger")
    a2.set_xlabel("Time in run (s), seed 1")
    a2.set_ylabel("Rolling violations (%)")
    a2.set_title("(b) drift")
    a2.legend(frameon=False, fontsize=6.5)
    a2.grid(True, linestyle=":", color=LIGHT)
    _save(fig, F, "budget_violations")

    # Portability (fig:portability): base-load F1 vs P99 on both stacks.
    methods = ["Dense+RR", "Cascade+RR", "Best Static 25", "HeuristicGate", "SupervisedRoute", "SupportDR",
               "SupportDR+Ctrl", "COAST w/o controller", "COAST"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, (title, cond) in zip(axes, [("Stack A", "A_nominal_1x"), ("Stack B", "B_disjoint_1x")]):
        for m in methods:
            s = S(cond, m)
            color = ACCENT if m == "COAST" else (SECONDARY if "Ctrl" in m or "controller" in m else GRAY)
            ax.scatter(s["f1"], s["p99"], color=color, edgecolor="white", s=55)
            if m in ("Dense+RR", "SupportDR", "SupportDR+Ctrl", "COAST w/o controller", "COAST"):
                ax.annotate(m, (s["f1"], s["p99"]), xytext=(5, 5), textcoords="offset points", fontsize=7)
        ax.axhline(300, color=INK, linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("F1")
        ax.set_ylabel("P99 latency (ms)")
        ax.grid(True, linestyle=":", color=LIGHT)
    _save(fig, F, "portability")

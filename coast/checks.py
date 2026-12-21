"""Executable consistency checks for the replay-bin rounding bound and the
serving denominators (manuscript Tables 9, 10 and 21).

The same functions are applied to (i) the published aggregates transcribed in
data/published_aggregates.json and (ii) tables measured by this artifact.
"""
from __future__ import annotations

import math


def max_slow_per_bin(n_b: int, r_tilde: float, decimals: int = 3) -> int:
    """Largest count of replays over the budget consistent with a rate rounded to `decimals`."""
    half = 0.5 * 10 ** (-decimals)
    return int(math.floor(n_b * (r_tilde + half) + 1e-9))


def rounding_bound(bins: list[dict], vetoes: int, decimals: int = 3) -> dict:
    """S <= sum_b floor(n_b (r_b + 0.0005)); false vetoes >= vetoes - S."""
    per_bin = [max_slow_per_bin(b["n"], b["r"], decimals) for b in bins]
    s_max = sum(per_bin)
    n_total = sum(b["n"] for b in bins)
    lower = max(0, vetoes - s_max)
    return {"max_slow_per_bin": per_bin, "S_max": s_max, "N": n_total, "vetoes": vetoes,
            "timely_vetoes_lower_bound": lower,
            "timely_veto_share_lower_bound": lower / vetoes if vetoes else 0.0}


def pooled_ece(bins: list[dict]) -> float:
    n = sum(b["n"] for b in bins)
    return sum(b["n"] / n * abs(b["p_bar"] - b["r"]) for b in bins)


def check_share(count: int, denom: int, reported_pct: float, decimals: int) -> dict:
    pct = 100.0 * count / denom
    ok = abs(round(pct, decimals) - reported_pct) <= 0.5 * 10 ** (-decimals) + 1e-9
    return {"count": count, "denominator": denom, "computed_pct": pct, "reported_pct": reported_pct,
            "decimals": decimals, "consistent": bool(ok)}


def pct_decimals(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def check_table09(t9: dict) -> dict:
    bins = t9["bins"]
    res = rounding_bound(bins, t9["vetoes"])
    rows = []
    for b, ms in zip(bins, res["max_slow_per_bin"]):
        rows.append({"bin": b["bin"], "n": b["n"], "r": b["r"], "max_slow": ms,
                     "reported_max_slow": b.get("max_slow"),
                     "consistent": b.get("max_slow") is None or b["max_slow"] == ms})
    out = {"rows": rows, **res, "ece_from_rounded_bins": pooled_ece(bins)}
    checks = {"per_bin_max_slow": all(r["consistent"] for r in rows)}
    if "S_max" in t9:
        checks["S_max"] = res["S_max"] == t9["S_max"]
    if "N" in t9:
        checks["N_equals_runs_times_requests"] = res["N"] == t9["N"]
    if "timely_vetoes_lower_bound" in t9:
        checks["timely_vetoes_lower_bound"] = res["timely_vetoes_lower_bound"] == t9["timely_vetoes_lower_bound"]
    if "timely_veto_share_pct" in t9:
        checks["timely_veto_share"] = abs(100 * res["timely_veto_share_lower_bound"] - t9["timely_veto_share_pct"]) < 0.05
    if "ece" in t9:
        checks["ece_rounded"] = abs(round(out["ece_from_rounded_bins"], 3) - t9["ece"]) < 1e-9
    out["checks"] = checks
    out["all_consistent"] = all(checks.values())
    return out


def check_denominator_rows(rows: list[dict], denom: int, fields: list[str]) -> dict:
    """Each row's count/percentage pairs must agree with a common denominator."""
    results = []
    for row in rows:
        for f in fields:
            if f not in row or row[f] is None:
                continue
            count, pct_text = row[f]["count"], row[f]["pct"]
            res = check_share(count, denom, float(pct_text), pct_decimals(pct_text))
            results.append({"row": row["name"], "field": f, **res})
    return {"denominator": denom, "rows": results, "all_consistent": all(r["consistent"] for r in results)}


def check_table10(t10: dict) -> dict:
    out = check_denominator_rows(t10["rows"], t10["N"], ["vetoes", "fallback", "violations"])
    out["N_equals_runs_times_requests"] = t10["N"] == t10["runs"] * t10["requests_per_run"]
    out["all_consistent"] = out["all_consistent"] and out["N_equals_runs_times_requests"]
    return out


def check_table21(t21: dict) -> dict:
    out = check_denominator_rows(t21["rows"], t21["N"], ["violations"])
    by = {r["name"]: r for r in t21["rows"]}
    extra = {}
    if "SupportDR" in by and "SupportDR+Ctrl" in by and "violation_reduction" in t21:
        diff = by["SupportDR"]["violations"]["count"] - by["SupportDR+Ctrl"]["violations"]["count"]
        extra["violation_reduction"] = {"computed": diff, "reported": t21["violation_reduction"],
                                        "consistent": diff == t21["violation_reduction"]}
    out["derived"] = extra
    out["N_equals_runs_times_requests"] = t21["N"] == t21["runs"] * t21["requests_per_run"]
    out["all_consistent"] = (out["all_consistent"] and out["N_equals_runs_times_requests"]
                             and all(v["consistent"] for v in extra.values()))
    return out

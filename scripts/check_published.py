#!/usr/bin/env python3
"""Arithmetic consistency checks of the published Table 9, 10 and 21 aggregates.

Inputs are the transcribed aggregates in data/published_aggregates.json
(provenance: published aggregate). Output: results/published_checks.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coast.checks import check_table09, check_table10, check_table21  # noqa: E402


def main():
    d = json.loads((ROOT / "data" / "published_aggregates.json").read_text())
    out = {
        "provenance": d["provenance"],
        "table09_rounding_bound": check_table09(d["table09_replay_bins"]),
        "table10_denominators": check_table10(d["table10_controller_bins"]),
        "table21_denominators": check_table21(d["table21_stackb_320"]),
    }
    t21_text = check_table10({"rows": d["table21_stackb_320"]["text_rates"], "N": 111640, "runs": 5,
                              "requests_per_run": 22328})
    out["table21_text_rates"] = t21_text
    ok = all(out[k]["all_consistent"] for k in ("table09_rounding_bound", "table10_denominators",
                                                "table21_denominators", "table21_text_rates"))
    out["all_consistent"] = ok
    dest = ROOT / "results" / "published_checks.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    t9 = out["table09_rounding_bound"]
    print(f"Table 9: S <= {t9['S_max']:,}; timely vetoes >= {t9['timely_vetoes_lower_bound']:,} "
          f"({100 * t9['timely_veto_share_lower_bound']:.1f}%); checks {t9['checks']}")
    print(f"Table 10 denominators consistent: {out['table10_denominators']['all_consistent']}")
    print(f"Table 21 denominators consistent: {out['table21_denominators']['all_consistent']} "
          f"{out['table21_denominators']['derived']}")
    print(f"all consistent: {ok} -> {dest.relative_to(ROOT)}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

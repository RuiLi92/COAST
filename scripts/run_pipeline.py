#!/usr/bin/env python3
"""Run the COAST pipeline (training + serving runs) and build the result package."""
import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coast.config import load_config  # noqa: E402
from coast.pipeline import run_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--skip-report", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out or ROOT / "results" / cfg["name"])
    t0 = time.time()
    run_all(cfg, out, args.processes)
    print(f"pipeline finished in {time.time() - t0:.0f}s -> {out}")
    if not args.skip_report:
        from coast.report import build_report
        build_report(cfg, out)
        print(f"report written to {out / 'tables'} and {out / 'figures'}")


if __name__ == "__main__":
    main()

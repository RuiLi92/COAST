"""Example-stack parameters and run configuration loading.

The stack parameters describe a modeled two-GPU serving stack (Stack A: 8B
generator with a large cross-encoder reranker; Stack B: a different 7B generator
with a smaller cross-encoder). They are example parameters chosen once from
public hardware characteristics, not measurements of a deployment.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

STACK_A = {
    "name": "Stack A",
    "base_qps": 160.0,
    "max_inflight": 512,
    "timeout_ms": 2000.0,
    "router_overhead_ms": 0.19,
    "router_cores": 1,
    "ewma_half_life_ms": 30000.0,
    "ewma_init_ret_ms": 30.0,
    "ewma_init_gen_ms": 110.0,
    "cascade_fuse_ms": 1.0,
    "sparse": {"servers": 12, "base_ms": 5.5, "per_doc_ms": 0.35, "sigma": 0.40, "cores": 16,
               "slow_prob": 0.0008, "slow_depth_coef": 4.0, "slow_k_coef": 0.0, "slow_base_ms": 30.0,
               "slow_mean_ms": 30.0},
    "dense": {"servers": 16, "base_ms": 10.5, "per_doc_ms": 0.30, "sigma": 0.38, "cores": 64,
              "slow_prob": 0.0015, "slow_depth_coef": 12.0, "slow_k_coef": 0.04, "slow_base_ms": 35.0,
              "slow_mean_ms": 35.0},
    "fetch": {"base_ms": 0.6, "per_doc_ms": 0.22, "sigma": 0.30, "cores": 2},
    "rerank": {"servers": 48, "base_ms": 3.0, "per_doc_ms": 3.2, "sigma": 0.22, "contention": 4.0,
               "contention_knee": 0.22, "contention_cap": 0.22, "gpus_stalled": 2},
    "gen": {"servers": 64, "gpus": 2, "host_cores": 8, "ttft_ms": 9.0, "prefill_ms_per_tok": 0.011,
            "tpot_ms": 4.2, "tpot_occ_ms": 3.0, "sigma": 0.16, "max_new_tokens": 192,
            "gpu_overhead_ms": 25.0},
    "gpu0_gen_weight": 0.85,
    "gpu0_rerank_weight": 0.6,
    "reads": {"sparse_base": 320, "sparse_per_doc": 30, "dense_base": 1500, "dense_per_doc": 55,
              "fetch_per_doc": 6},
    # Fixed attribution rates (cost schedule).
    "rates": {"gpu_per_h": 12.0, "core_per_h": 0.176, "read_per_m": 0.021},
    # Quality-side properties of the generator/reranker pair.
    "quality": {"gen_offset": 0.0, "rerank_gain": 0.35, "chunk_tokens": 200},
}

STACK_B = copy.deepcopy(STACK_A)
STACK_B.update({"name": "Stack B"})
STACK_B["rerank"].update({"base_ms": 2.5, "per_doc_ms": 2.6, "sigma": 0.26, "contention": 4.6})
STACK_B["gen"].update({"ttft_ms": 9.5, "prefill_ms_per_tok": 0.0105, "tpot_ms": 4.1, "tpot_occ_ms": 3.1})
STACK_B["quality"] = {"gen_offset": -0.07, "rerank_gain": 0.3, "chunk_tokens": 200}

STACKS = {"A": STACK_A, "B": STACK_B}


def later_window(stack: dict) -> dict:
    """Later shadow window: same interface and budgets, slower shared services."""
    s = copy.deepcopy(stack)
    for st in ("sparse", "dense", "rerank"):
        s[st]["base_ms"] *= 1.06
    s["rerank"]["contention"] *= 1.10
    return s


def load_config(path: str | Path) -> dict:
    with open(path) as fh:
        return json.load(fh)

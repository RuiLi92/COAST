# COAST: From Support-Limited Retrieval Policies to Timely Execution on Shared RAG Stacks

## Overview

COAST trains a retrieval policy from logged requests and checks each proposed route against live queue state.
The pipeline estimates quality and cost, fits the policy, applies admission and drift controls, and compares
routers on paired request streams.

## Components

| Path | Paper element |
|---|---|
| `coast/catalog.py` | 25-route action space, six regular routes, (depth, rerank) partial order (Sec. 3.1) |
| `coast/logging_policy.py` | Mixture b with stratified exploration, mu(a\|x) = (1-e(x)) b(a) + e(x) u(a\|x); IDF-quintile x load-band x reranker-queue strata; log collection |
| `coast/support.py` | Propensity floor 0.01, cell ESS/n >= 0.20 eligibility, global ESS/n and maximum weight |
| `coast/models.py` | LightGBM quality, charge, 0.95-quantile retrieval time (pinball loss), violation risk with isotonic calibration on a hash-and-day blocked split, mean-latency point model |
| `coast/policy.py` | Two-layer 128-unit MLP with support-masked softmax; clipped DR objective with charge hinge and entropy penalty; Adam (3e-4), early stopping, budget-feasible checkpoint selection, random search over lambda_C, lambda_H, temperature |
| `coast/projection.py` | Least-squares isotonic projection on the per-family product order (exact, Dykstra over chain projections) |
| `coast/gate.py` | Admission tests T95 + m <= 75 ms and p_v <= 0.05; margin selected on a 0.1 ms grid from the off-policy violation estimate of the gated policy; point gate; unprojected gate |
| `coast/drift.py` | 32-bin marginal KL monitor with 0.5 pseudocount, 10,000-request window, one-minute refresh, 0.15/1.5% activation, 0.10/1.0% reset with 20-minute dwell |
| `coast/router.py` | Algorithm 1: fallback proposal, screening, renormalization (executed policy pi^g), request-seed sampling, NoRet default; proposal rules for all routers |
| `coast/baselines.py` | Best Static 25, HeuristicGate, SupervisedRoute (hash x load-band imitation labels), complexity classifier, retrieval-utility control, controller-only |
| `coast/stack.py` | Discrete-event simulator for Stacks A and B: BM25, HNSW, NVMe fetch, cross-encoder on a GPU-0 stream contending with tensor-parallel generation, 512 in-flight cap, 2 s timeout, 18 pre-action features, isolated-replica replay, per-request charge C = r_g t_g + r_c t_c + r_s n_s |
| `coast/workload.py` | Seeded synthetic query generator with per-route EM, token F1 and output length, Poisson arrivals and 20 s / 1.8x bursts |
| `coast/pipeline.py` | Per-seed fitting (standard split, query-disjoint refit, Stack B refit, budget refits) and all serving conditions: nominal, 1.5x, 2x, 2.5x load, bursts, later window, drift window, threshold sensitivity, query-disjoint and Stack B; scored arrivals follow a background pre-roll that carries queue, latency and monitor state, and the alert timeline of the full system is shared by the fallback-enabled variants of the same stream |
| `coast/metrics.py` | Macro EM/F1, P95/P99, run t-intervals, dataset-stratified paired hash bootstrap, intersection-union non-inferiority, risk-bin ECE |
| `coast/checks.py` | Table 9 rounding bound S <= sum_b floor(n_b (r_b + 0.0005)) and the timely-veto lower bound; Table 10 and 21 serving denominators |
| `coast/report.py`, `coast/figures.py` | Tables, figures, checks and measured contrasts from the serving runs |

## Setup

Use Python 3.10 or later and four or more CPU cores.

```bash
pip install -r requirements.txt
```

## Reproduce

Run the targets from the repository root. Choose the world seed, request counts, logging schedule
and router search settings in `configs/*.json`. The default run allocates 3,610 requests to the NQ
profile, 7,405 to HotpotQA and 11,313 to TriviaQA.

```bash
make build            # byte-compile the package and scripts
make test             # unit tests (projection exactness, DR unbiasedness, clipping bias, masks, gate, drift, checks)
make check-published  # Table 9/10/21 arithmetic checks on the published aggregates
make smoke            # two-seed pipeline check, about one minute -> results/smoke/
make reproduce        # 5 seeds x 22,328 requests per condition -> results/default/
make paper-trials     # 40 validation trials per learned router
make sanitize         # anonymity scan of the artifact tree (prints its summary)
```

`make reproduce` runs the search in `configs/default.json` with five workers. The pipeline took
about 19 minutes, plus report generation. `make paper-trials` runs the same evaluation with the
search settings in `configs/paper_trials.json`. Both configurations evaluate 111,640 requests
per serving condition.

## Outputs

`results/<config>/tables/*.md|csv`, `results/<config>/figures/*.pdf|png`, `results/<config>/checks/*.json`,
`results/<config>/metrics.json` (per-condition run summaries, ECE, paired bootstrap intervals, Table 9/10/21
checks and the measured contrasts behind each comparison, e.g. admission on SupportDR or COAST vs. Dense+RR) and
`results/<config>/run_manifest.json` (configuration, seeds, selected
hyperparameters, margins, timings).

| Paper | Output |
|---|---|
| Table 2 truncations | `tables/table02_truncations` |
| Table 3 logging mixture | `tables/table03_logging_mixture` (configured and realized shares) |
| Table 5 wall time | `tables/table05_compute` (per-stage wall time of the run) |
| Table 6 cost schedule | `tables/table06_cost_schedule` |
| Table 7 support audit | `tables/table07_support_audit` |
| Table 8 admission effect | `tables/table08_controller_summary` |
| Table 9 replay risk bins and rounding bound | `tables/table09_replay_risk_bins`, `checks/table09_rounding_bound.json` |
| Table 10 vetoes, fallback, violations per traffic slice | `tables/table10_controller_bins`, `checks/table10_denominators.json` |
| Table 11 variant intervals | `tables/table11_controller_variants_quality`, `tables/table11_controller_variants_latency` |
| Table 12 quality vs. Dense+RR | `tables/table12_controller_quality` |
| Table 13 gated routers | `tables/table13_matched_controls` |
| Table 14 main results | `tables/table14_main` |
| Table 15 per dataset | `tables/table15_per_dataset` |
| Tables 16, 17 query-disjoint quality and margins | `tables/table16_query_disjoint`, `tables/table17_margin_sensitivity` |
| Table 18 fixed router under load | `tables/table18_fixed_router_load` |
| Table 19 later window | `tables/table19_later_window` |
| Table 20 Stack B non-inferiority | `tables/table20_stackb_noninferiority` |
| Table 21 Stack B at 2x | `tables/table21_stackb_2x`, `checks/table21_denominators.json` |
| Table 22 threshold sensitivity | `tables/table22_sensitivity` |
| Table 23 under-retrieval | `tables/table23_under_retrieval` |
| Fallback paired loss (nominal, burst, 2x, drift window), clipping, extrapolation (Sec. 6) | `tables/text_fallback_paired_loss`, `tables/text_clipping_sensitivity`, `tables/text_extrapolation_stress` |
| Figures 2-6 | `figures/controller_calibration`, `figures/ablation`, `figures/load_sweep`, `figures/budget_violations`, `figures/portability` |
| Counts and rates in manuscript Tables 9, 10 and 21 | `make check-published` reads `data/published_aggregates.json` and writes `results/published_checks.json` |

Table 9 reports the replay bins, the per-bin maximum slow counts and the lower bound on vetoes of timely
proposals; Tables 10 and 21 report counts together with rates over the pooled denominator of
runs x requests (111,640 at the primary scale), and the checks verify each rate against its count.

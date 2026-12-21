"""Serving-model tests: determinism, replay isolation, accounting."""
import numpy as np

from coast.catalog import FIXED_ROUTES, NORET
from coast.config import STACK_A
from coast.router import FixedProposal, ServingRouter
from coast.stack import ServingSim
from coast.workload import generate_queries, mmpp_arrivals, poisson_arrivals


def _run(action, replay=True, seed=3, n=1500):
    q = generate_queries({"NQ": 200, "HotpotQA": 300, "TriviaQA": 400}, 9, STACK_A["quality"])
    rng = np.random.default_rng(1)
    order = rng.permutation(len(q))[:n]
    arr = poisson_arrivals(len(order), 160.0, rng)
    return ServingSim(STACK_A, q, order, arr, ServingRouter(FixedProposal(action)), seed=seed, replay=replay).run()


def test_deterministic_and_replay_adds_no_load():
    a = FIXED_ROUTES["Dense+RR"]
    r1, r2, r3 = _run(a), _run(a), _run(a, replay=False)
    assert np.array_equal(r1["e2e"], r2["e2e"])
    assert np.array_equal(r1["e2e"], r3["e2e"])
    assert np.array_equal(r1["charge"], r3["charge"])
    assert np.all(np.isfinite(r1["top_replay_ms"]))


def test_noret_has_zero_retrieval_and_lower_charge():
    r0, r1 = _run(NORET), _run(FIXED_ROUTES["Dense+RR"])
    assert np.all(r0["t_ret"] == 0)
    assert r0["charge"].mean() < r1["charge"].mean()
    assert np.all(r1["e2e"] > r1["t_ret"])
    assert np.all(r1["e2e"] <= STACK_A["timeout_ms"])


def test_mmpp_preserves_long_run_rate():
    t = mmpp_arrivals(1_000_000, 160.0, np.random.default_rng(2))
    assert abs(len(t) / (t[-1] / 1000.0) / 160.0 - 1.0) < 0.06

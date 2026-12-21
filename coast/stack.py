"""Discrete-event model of a shared RAG serving stack.

Stages: BM25 search (CPU), dense HNSW search (CPU), context fetch (NVMe),
cross-encoder reranking on a CUDA stream of GPU 0, and tensor-parallel
generation over both GPUs with continuous batching. Reranking slows down while
generation occupies GPU 0. Requests are timed from router queue entry to the
final token; retrieval time covers queueing, search, fetch and reranking.

The model exposes the pre-action service features used by every router and an
isolated-replica replay that computes the retrieval time a route would have had
from the current queue snapshot without adding load or charge.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .catalog import ACTIONS, FAMILY_OF, IS_REGULAR, K_OF, N_ACTIONS, RHO_OF

STAGES = ("sparse", "dense", "rerank", "gen")
N_FEATURES = 18
FEATURE_NAMES = [
    "tok_count", "punct_count", "punct_frac", "idf_mean", "idf_max", "idf_std",
    "pc1", "pc2", "pc3", "pc4",
    "q_sparse", "q_dense", "q_rerank", "q_gen", "ewma_ret_ms", "ewma_gen_ms", "gpu0_util", "load_rel",
]
IDF_MEAN = 3
Q_RERANK = 12
LOAD_REL = 17


@dataclass
class Stage:
    servers: int
    busy_until: list = field(default_factory=list)  # end times of in-service jobs
    waiting: deque = field(default_factory=deque)   # (req, service_ms)

    def depth(self) -> int:
        return len(self.busy_until) + len(self.waiting)

    def replay_start(self, now: float) -> float:
        """Start time of a new job if no further arrivals occurred (FIFO)."""
        free = sorted(t for t in self.busy_until if t > now)
        slots = [now] * (self.servers - len(free)) + free
        heapq.heapify(slots)
        for _, svc in self.waiting:
            t = heapq.heappop(slots)
            heapq.heappush(slots, max(t, now) + svc)
        return max(slots[0], now)


class ServingSim:
    """One serving run over an arrival stream."""

    def __init__(self, params: dict, queries, order: np.ndarray, arrivals: np.ndarray,
                 router, seed: int, n_scored_from: int = 0, replay: bool = True):
        self.p = params
        self.q = queries
        self.order = order
        self.arr = arrivals
        self.router = router
        self.n = len(order)
        self.scored_from = n_scored_from
        self.replay = replay
        rng = np.random.default_rng(seed)
        # Common random numbers per request position and stage (paired across methods).
        self.z = {s: rng.normal(0, 1, self.n) for s in ("sparse", "dense", "rerank", "gen", "fetch")}
        self.slow_u = {s: rng.random(self.n) for s in ("sparse", "dense")}
        self.slow_e = {s: rng.exponential(1.0, self.n) for s in ("sparse", "dense")}
        self.u_sample = rng.random(self.n)
        self.stages = {s: Stage(int(params[s]["servers"])) for s in STAGES}
        self.events: list = []
        self.seq = 0
        self.inflight = 0
        self.pending: deque = deque()
        self.recent_arrivals: deque = deque()
        self.ewma_ret = params["ewma_init_ret_ms"]
        self.ewma_gen = params["ewma_init_gen_ms"]
        self.ewma_t_ret = 0.0
        self.ewma_t_gen = 0.0
        self.gpu_bucket = {}
        self.gen_active = 0
        self._t_first = None
        n = self.n
        self.rec = {
            "action": np.full(n, -1, np.int16), "top": np.full(n, -1, np.int16),
            "top_p": np.full(n, np.nan, np.float32), "top_replay_ms": np.full(n, np.nan, np.float32),
            "vetoed": np.zeros(n, bool), "fallback": np.zeros(n, bool), "noret_default": np.zeros(n, bool),
            "t_enter": np.zeros(n), "t_ret": np.zeros(n, np.float32), "e2e": np.zeros(n, np.float32),
            "gpu_ms": np.zeros(n, np.float32), "cpu_core_ms": np.zeros(n, np.float32),
            "reads": np.zeros(n, np.float32), "truncated": np.zeros(n, bool), "timeout": np.zeros(n, bool),
            "x": np.zeros((n, N_FEATURES)), "mu": np.full(n, np.nan),
            "ordinary_action": np.full(n, -1, np.int16),
        }
        self._join = np.zeros(n, np.int8)
        self._t_routed = np.zeros(n)
        self._t_ret_done = np.zeros(n)

    # ------------------------------------------------------------ helpers
    def _push(self, t, kind, req, stage=None):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, req, stage))

    def _lognorm(self, mean, sigma, z):
        return mean * np.exp(sigma * z - 0.5 * sigma * sigma)

    def search_ms(self, fam: str, k: int, i: int) -> float:
        """Search time: lognormal body plus a cold-page slow path whose rate grows with stage depth."""
        sp = self.p[fam]
        t = self._lognorm(sp["base_ms"] + sp["per_doc_ms"] * k, sp["sigma"], self.z[fam][i])
        depth = self.stages[fam].depth() / sp["servers"]
        p_slow = sp["slow_prob"] * (1.0 + sp["slow_depth_coef"] * depth) * (1.0 + sp["slow_k_coef"] * k)
        if self.slow_u[fam][i] < p_slow:
            t += sp["slow_base_ms"] + sp["slow_mean_ms"] * self.slow_e[fam][i]
        return t

    def fetch_ms(self, k: int, i: int) -> float:
        fp = self.p["fetch"]
        return self._lognorm(fp["base_ms"] + fp["per_doc_ms"] * k, fp["sigma"], self.z["fetch"][i])

    def gen_occ(self) -> float:
        return min(1.0, self.gen_active / self.p["gen"]["servers"])

    def rerank_ms(self, k: int, i: int, occ: float) -> float:
        rp = self.p["rerank"]
        # GPU 0 contention: reranking slows sharply once generation occupancy passes a knee.
        excess = min(rp["contention_cap"], max(0.0, occ - rp["contention_knee"]) / (1.0 - rp["contention_knee"]))
        mean = (rp["base_ms"] + rp["per_doc_ms"] * k) * (1.0 + rp["contention"] * excess)
        return self._lognorm(mean, rp["sigma"], self.z["rerank"][i])

    def gen_ms(self, i: int, a: int, occ: float) -> float:
        gp = self.p["gen"]
        qi = self.order[i]
        prompt = self.q.prompt_tok[qi, a]
        out = min(int(self.q.out_tok[qi, a]), gp["max_new_tokens"])
        prefill = gp["ttft_ms"] + prompt * gp["prefill_ms_per_tok"] * (1 + 0.5 * occ)
        decode = out * (gp["tpot_ms"] + gp["tpot_occ_ms"] * occ)
        return self._lognorm(prefill + decode, gp["sigma"], self.z["gen"][i])

    def _gpu_add(self, t, ms, weight):
        b = int(t // 1000)
        self.gpu_bucket[b] = self.gpu_bucket.get(b, 0.0) + ms * weight

    def gpu_util(self, now) -> float:
        b = int(now // 1000) - 1
        return float(min(1.0, self.gpu_bucket.get(b, 0.0) / 1000.0))

    def state_features(self, now) -> np.ndarray:
        while self.recent_arrivals and self.recent_arrivals[0] < now - 1000.0:
            self.recent_arrivals.popleft()
        st = self.stages
        if self._t_first is None:
            self._t_first = now
        elapsed = min(1000.0, max(now - self._t_first, 100.0))
        return np.array([
            st["sparse"].depth(), st["dense"].depth(), st["rerank"].depth(), st["gen"].depth(),
            self.ewma_ret, self.ewma_gen, self.gpu_util(now),
            len(self.recent_arrivals) / (elapsed / 1000.0) / self.p["base_qps"],
        ])

    def _ewma(self, now, value, which):
        hl = self.p["ewma_half_life_ms"]
        if which == "ret":
            d = 0.5 ** ((now - self.ewma_t_ret) / hl)
            d = min(d, 0.999)
            self.ewma_ret = d * self.ewma_ret + (1 - d) * value
            self.ewma_t_ret = now
        else:
            d = 0.5 ** ((now - self.ewma_t_gen) / hl)
            d = min(d, 0.999)
            self.ewma_gen = d * self.ewma_gen + (1 - d) * value
            self.ewma_t_gen = now

    # ------------------------------------------------------------ replay
    def replay_ret_ms(self, a: int, i: int, now: float) -> float:
        """Isolated-replica retrieval time of route a from the current snapshot."""
        act = ACTIONS[a]
        if act.retriever == "noret":
            return 0.0
        fams = ["sparse", "dense"] if act.retriever == "cascade" else [act.retriever]
        done = now
        for fam in fams:
            start = self.stages[fam].replay_start(now)
            done = max(done, start + self.search_ms(fam, act.k, i))
        if act.retriever == "cascade":
            done += self.p["cascade_fuse_ms"]
        done += self.fetch_ms(act.k, i)
        if act.rerank:
            start = max(done, self.stages["rerank"].replay_start(now))
            done = start + self.rerank_ms(act.k, i, self.gen_occ())
        return done - now

    # ------------------------------------------------------------ stage mechanics
    def _enqueue(self, stage, i, svc, now):
        st = self.stages[stage]
        if len(st.busy_until) < st.servers:
            self._start(stage, i, svc, now)
        else:
            st.waiting.append((i, svc))

    def _start(self, stage, i, svc, now):
        st = self.stages[stage]
        if stage == "gen":
            svc = self.gen_ms(i, int(self.rec["action"][i]), self.gen_occ())
            self.gen_active += 1
            self._gpu_add(now, svc, self.p["gpu0_gen_weight"] / self.p["gen"]["servers"])
            self.rec["gpu_ms"][i] += (svc + self.p["gen"]["gpu_overhead_ms"]) * self.p["gen"]["gpus"]
            self.rec["cpu_core_ms"][i] += svc * self.p["gen"]["host_cores"]
        elif stage == "rerank":
            self._gpu_add(now, svc, self.p["gpu0_rerank_weight"] / self.p["rerank"]["servers"])
            self.rec["gpu_ms"][i] += svc * self.p["rerank"]["gpus_stalled"]
        else:
            self.rec["cpu_core_ms"][i] += svc * self.p[stage]["cores"]
        end = now + svc
        st.busy_until.append(end)
        self._push(end, "done", i, stage)

    def _finish_stage(self, stage, i, now):
        st = self.stages[stage]
        st.busy_until.remove(min(st.busy_until, key=lambda t: abs(t - now)))
        if stage == "gen":
            self.gen_active -= 1
        if st.waiting:
            j, svc = st.waiting.popleft()
            self._start(stage, j, svc, now)

    # ------------------------------------------------------------ request flow
    def _enter(self, i, now):
        self.inflight += 1
        self.rec["t_enter"][i] = now
        self.recent_arrivals.append(now)
        qi = self.order[i]
        x = np.concatenate([self.q.qfeat[qi], self.state_features(now)])
        self.rec["x"][i] = x
        dec = self.router.decide(x, i, self.u_sample[i], now, self)
        a = int(dec["action"])
        self.rec["action"][i] = a
        for key in ("top", "top_p", "vetoed", "fallback", "noret_default", "ordinary_action", "mu"):
            if key in dec and dec[key] is not None:
                self.rec[key][i] = dec[key]
        if self.replay and dec.get("top") is not None:
            self.rec["top_replay_ms"][i] = self.replay_ret_ms(int(dec["top"]), i, now)
        t0 = now + self.p["router_overhead_ms"]
        self._t_routed[i] = t0
        self.rec["cpu_core_ms"][i] += self.p["router_overhead_ms"] * self.p["router_cores"]
        act = ACTIONS[a]
        self.rec["reads"][i] = self._reads(act)
        if act.retriever == "noret":
            self._ret_done(i, t0)
        elif act.retriever == "cascade":
            self._join[i] = 2
            for fam in ("sparse", "dense"):
                self._enqueue(fam, i, self.search_ms(fam, act.k, i), t0)
        else:
            self._join[i] = 1
            self._enqueue(act.retriever, i, self.search_ms(act.retriever, act.k, i), t0)

    def _reads(self, act) -> float:
        r = self.p["reads"]
        if act.retriever == "noret":
            return 0.0
        tot = r["fetch_per_doc"] * act.k
        if act.retriever in ("sparse", "cascade"):
            tot += r["sparse_base"] + r["sparse_per_doc"] * act.k
        if act.retriever in ("dense", "cascade"):
            tot += r["dense_base"] + r["dense_per_doc"] * act.k
        return tot

    def _search_done(self, i, now):
        self._join[i] -= 1
        if self._join[i] > 0:
            return
        act = ACTIONS[int(self.rec["action"][i])]
        extra = self.p["cascade_fuse_ms"] if act.retriever == "cascade" else 0.0
        f = self.fetch_ms(act.k, i)
        self.rec["cpu_core_ms"][i] += f * self.p["fetch"]["cores"]
        self._push(now + extra + f, "fetched", i)

    def _fetched(self, i, now):
        act = ACTIONS[int(self.rec["action"][i])]
        if act.rerank:
            self._enqueue("rerank", i, self.rerank_ms(act.k, i, self.gen_occ()), now)
        else:
            self._ret_done(i, now)

    def _ret_done(self, i, now):
        t_ret = now - self._t_routed[i]
        self.rec["t_ret"][i] = t_ret
        if ACTIONS[int(self.rec["action"][i])].retriever != "noret":
            self._ewma(now, t_ret, "ret")
        self._t_ret_done[i] = now
        self._enqueue("gen", i, 0.0, now)

    def _complete(self, i, now):
        e2e = now - self.rec["t_enter"][i]
        a = int(self.rec["action"][i])
        qi = self.order[i]
        self._ewma(now, now - self._t_ret_done[i], "gen")
        self.rec["truncated"][i] = self.q.out_tok[qi, a] >= self.p["gen"]["max_new_tokens"]
        if e2e > self.p["timeout_ms"]:
            self.rec["timeout"][i] = True
            e2e = self.p["timeout_ms"]
        self.rec["e2e"][i] = e2e
        self.inflight -= 1
        self.router.on_complete(i, now, self)
        if self.pending:
            self._enter(self.pending.popleft(), now)

    # ------------------------------------------------------------ main loop
    def run(self) -> dict:
        for i in range(self.n):
            self._push(self.arr[i], "arrive", i)
        max_inflight = self.p["max_inflight"]
        while self.events:
            t, _, kind, i, stage = heapq.heappop(self.events)
            if kind == "arrive":
                if self.inflight >= max_inflight:
                    self.pending.append(i)
                else:
                    self._enter(i, t)
            elif kind == "done":
                self._finish_stage(stage, i, t)
                if stage in ("sparse", "dense"):
                    self._search_done(i, t)
                elif stage == "rerank":
                    self._ret_done(i, t)
                else:
                    self._complete(i, t)
            elif kind == "fetched":
                self._fetched(i, t)
        return self.results()

    def results(self) -> dict:
        s = slice(self.scored_from, self.n)
        out = {k: v[s] for k, v in self.rec.items()}
        qi = self.order[s]
        a = out["action"].astype(int)
        em = self.q.em[qi, a].astype(float)
        f1 = self.q.f1[qi, a].astype(float)
        em[out["timeout"]] = 0.0
        f1[out["timeout"]] = 0.0
        rates = self.p["rates"]
        charge = (rates["gpu_per_h"] * out["gpu_ms"] / 3.6e6 + rates["core_per_h"] * out["cpu_core_ms"] / 3.6e6
                  + rates["read_per_m"] * out["reads"] / 1e6)
        out.update(qidx=qi, em=em, f1=f1, charge=charge, regular=IS_REGULAR[a],
                   dataset=self.q.dataset[qi], qhash=self.q.qhash[qi])
        return out


def route_family_k_rho(a: np.ndarray):
    return FAMILY_OF[a], K_OF[a], RHO_OF[a]


__all__ = ["ServingSim", "FEATURE_NAMES", "N_FEATURES", "N_ACTIONS"]

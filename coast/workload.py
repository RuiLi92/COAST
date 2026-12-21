"""Deterministic example workload: query populations, potential outcomes and arrivals.

Every quantity here is generated from seeds. Queries carry latent properties
(parametric popularity, lexical rarity, dense affinity, multi-hop need) that the
pre-action features observe only through noisy proxies. For each (query, route)
pair the generator fixes one potential answer (EM, token F1, output tokens),
mimicking greedy decoding over a deterministic retrieval context.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, ndtr

from .catalog import ACTIONS, N_ACTIONS

DATASETS = ("NQ", "HotpotQA", "TriviaQA")

# Latent population parameters per dataset (means of the latent factors).
DATASET_PROFILE = {
    #            tokens  pop   rare  hop   sem   base
    "NQ":       (9.5,   0.10, -0.05, 0.10, 0.25, -0.15),
    "HotpotQA": (18.0, -0.25, 0.35, 0.85, -0.05, -0.05),
    "TriviaQA": (14.0,  0.35, 0.10, 0.20, 0.00, 0.00),
}


@dataclass
class QuerySet:
    qhash: np.ndarray        # int64 query hash
    dataset: np.ndarray      # int dataset index
    labeled: np.ndarray      # bool: carries reference answers (replay slice)
    qfeat: np.ndarray        # (n, 10) query-form and content features
    em: np.ndarray           # (n, 25) potential exact match
    f1: np.ndarray           # (n, 25) potential token F1
    out_tok: np.ndarray      # (n, 25) potential output tokens before the cap
    prompt_tok: np.ndarray   # (n, 25) prompt tokens
    rarity_latent: np.ndarray

    def __len__(self) -> int:
        return len(self.qhash)

    def subset(self, idx: np.ndarray) -> "QuerySet":
        return QuerySet(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))


def _quality_logits(pop, rare, hop, sem, base, stack_q, shift):
    """Answer-correctness logits for all 25 routes given latent query factors."""
    n = len(pop)
    logits = np.zeros((n, N_ACTIONS))
    parametric = -0.12 + base + 0.95 * pop - 0.75 * hop - 0.25 * rare + stack_q["gen_offset"] - shift
    s_sparse = 0.15 + 1.00 * rare - 0.35 * sem - 0.35 * hop
    s_dense = 0.55 + 0.70 * sem + 0.05 * rare - 0.30 * hop
    s_cascade = np.logaddexp(s_sparse, s_dense) - 0.65
    fam_score = {"sparse": s_sparse, "dense": s_dense, "cascade": s_cascade}
    for a in ACTIONS:
        if a.retriever == "noret":
            logits[:, a.idx] = parametric
            continue
        depth = 0.55 * np.log2(a.k / 2.0)
        rr = a.rerank * stack_q["rerank_gain"] * (0.01 + 0.22 * hop) * (0.5 + 0.25 * np.log2(a.k))
        recall = expit(fam_score[a.retriever] + depth - 0.75 + rr)
        # Unreranked deep contexts add distractors; reranking orders evidence.
        distract = (1 - 0.25 * a.rerank) * 0.022 * a.k * (0.4 + hop)
        evidence_gain = (1.05 + 0.75 * hop) * recall
        logits[:, a.idx] = parametric + evidence_gain - distract - 0.30
    return logits


def generate_queries(n_per_dataset: dict[str, int], seed: int, stack_q: dict,
                     labeled_frac: float = 1.0, mix_shift: dict | None = None,
                     quality_shift: float = 0.0, hash_offset: int = 0) -> QuerySet:
    """Generate a query population with fixed potential outcomes for every route."""
    rng = np.random.default_rng(seed)
    mix_shift = mix_shift or {}
    parts = []
    for d_idx, d in enumerate(DATASETS):
        n = int(n_per_dataset.get(d, 0))
        if n == 0:
            continue
        tok_mu, pop_mu, rare_mu, hop_mu, sem_mu, base = DATASET_PROFILE[d]
        rare_mu = rare_mu + mix_shift.get("rarity", 0.0)
        hop_mu = hop_mu + mix_shift.get("hop", 0.0)
        pop = rng.normal(pop_mu, 1.0, n)
        rare = rng.normal(rare_mu, 1.0, n)
        hop = np.clip(rng.normal(hop_mu, 0.25, n), 0.0, 1.0)
        sem = rng.normal(sem_mu, 1.0, n)
        # Query form features.
        tokens = np.maximum(3, np.round(rng.normal(tok_mu + 4.0 * hop, 0.30 * tok_mu, n)))
        punct = rng.poisson(0.8 + 1.2 * hop + 0.05 * tokens)
        pfrac = punct / (tokens + punct)
        # Content features: IDF statistics and four embedding principal components.
        idf_mean = 3.1 + 0.75 * rare + rng.normal(0, 0.35, n)
        idf_max = idf_mean + 2.2 + 0.5 * np.abs(rng.normal(0, 1, n)) + 0.3 * rare
        idf_std = np.abs(0.9 + 0.25 * rare + rng.normal(0, 0.2, n))
        pc = np.stack([
            0.8 * sem + 0.3 * pop + rng.normal(0, 0.6, n),
            0.7 * hop * 2 - 0.4 * pop + rng.normal(0, 0.6, n),
            0.6 * pop + 0.3 * rare + rng.normal(0, 0.7, n),
            0.5 * sem - 0.5 * rare + rng.normal(0, 0.7, n),
        ], axis=1) + 0.4 * (d_idx - 1)
        qfeat = np.column_stack([tokens, punct, pfrac, idf_mean, idf_max, idf_std, pc])
        logits = _quality_logits(pop, rare, hop, sem, base, stack_q, quality_shift)
        p = expit(logits)
        # Coupled potential outcomes: a shared per-query factor plus route noise.
        zq = rng.normal(0, 1, (n, 1))
        zqa = rng.normal(0, 1, (n, N_ACTIONS))
        u = ndtr(0.85 * zq + np.sqrt(1 - 0.85 ** 2) * zqa)
        em = (u < p).astype(np.int8)
        partial = np.clip(rng.beta(1.3, 3.2, (n, N_ACTIONS)) * (0.55 + p), 0, 0.95)
        f1 = np.where(em == 1, 1.0, partial)
        # Output and prompt tokens; a small fraction of answers ramble to the cap.
        out_tok = np.round(rng.lognormal(np.log(14.0 + 4 * hop)[:, None], 0.45, (n, N_ACTIONS)))
        ramble = rng.random((n, N_ACTIONS)) < (0.0012 + 0.00004 * np.array([a.k for a in ACTIONS]))
        out_tok = np.where(ramble, 192 + rng.integers(1, 200, (n, N_ACTIONS)), out_tok)
        ks = np.array([a.k for a in ACTIONS])
        prompt_tok = (70 + tokens[:, None] + ks[None, :] * stack_q["chunk_tokens"]
                      + rng.normal(0, 8, (n, N_ACTIONS))).round()
        labeled = rng.random(n) < labeled_frac
        parts.append(dict(dataset=np.full(n, d_idx), labeled=labeled, qfeat=qfeat, em=em, f1=f1,
                          out_tok=out_tok.astype(np.int32), prompt_tok=prompt_tok.astype(np.int32),
                          rarity_latent=rare))
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n_tot = len(cat["dataset"])
    qhash = hash_offset + rng.permutation(n_tot).astype(np.int64) * 7919 + 1_000_003
    return QuerySet(qhash=qhash, **cat)


def concat(sets: list[QuerySet]) -> QuerySet:
    return QuerySet(*(np.concatenate([getattr(s, f) for s in sets]) for f in QuerySet.__dataclass_fields__))


# ---------------------------------------------------------------- arrivals
def poisson_arrivals(n: int, qps: float, rng: np.random.Generator) -> np.ndarray:
    """Open-loop Poisson arrival times in ms."""
    return np.cumsum(rng.exponential(1000.0 / qps, n))


def mmpp_arrivals(n: int, qps: float, rng: np.random.Generator, burst_s: float = 20.0,
                  burst_mult: float = 1.8, burst_frac: float = 0.25) -> np.ndarray:
    """Modulated arrivals: 20 s bursts at 1.8x rate between exponential calm periods; long-run mean preserved."""
    low_mult = (1.0 - burst_frac * burst_mult) / (1.0 - burst_frac)
    calm_s = burst_s * (1 - burst_frac) / burst_frac
    times = np.empty(n)
    t, i, burst = 0.0, 0, bool(rng.random() < burst_frac)
    seg_end = (burst_s if burst else rng.exponential(calm_s)) * 1000.0
    while i < n:
        rate = qps * (burst_mult if burst else low_mult)
        t_next = t + rng.exponential(1000.0 / rate)
        if t_next > seg_end:
            t = seg_end
            burst = not burst
            seg_end = t + (burst_s if burst else rng.exponential(calm_s)) * 1000.0
            continue
        t = t_next
        times[i] = t
        i += 1
    return times

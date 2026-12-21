"""Operational action space: 25 route tuples a = (retriever, k, rerank)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FAMILIES = ("sparse", "dense", "cascade")
DEPTHS = (2, 4, 8, 16)


@dataclass(frozen=True)
class Action:
    idx: int
    retriever: str  # "noret", "sparse", "dense", "cascade"
    k: int
    rerank: int

    @property
    def name(self) -> str:
        if self.retriever == "noret":
            return "NoRet"
        base = {"sparse": "Sparse", "dense": "Dense", "cascade": "Cascade"}[self.retriever]
        return f"{base}(k={self.k}{',RR' if self.rerank else ''})"


def _build() -> list[Action]:
    acts = [Action(0, "noret", 0, 0)]
    for fam in FAMILIES:
        for k in DEPTHS:
            for rho in (0, 1):
                acts.append(Action(len(acts), fam, k, rho))
    return acts


ACTIONS: list[Action] = _build()
N_ACTIONS = len(ACTIONS)
assert N_ACTIONS == 1 + 3 * 4 * 2 == 25

NORET = 0


def find(retriever: str, k: int = 0, rerank: int = 0) -> int:
    for a in ACTIONS:
        if a.retriever == retriever and a.k == k and a.rerank == rerank:
            return a.idx
    raise KeyError((retriever, k, rerank))


# Six regular routes and the regular mixture b (logging_mixture table).
REGULAR_MIXTURE = {
    find("noret"): 0.05,
    find("sparse", 8, 0): 0.20,
    find("dense", 8, 0): 0.30,
    find("dense", 8, 1): 0.25,
    find("cascade", 8, 0): 0.15,
    find("cascade", 8, 1): 0.05,
}
REGULAR = sorted(REGULAR_MIXTURE)
IS_REGULAR = np.zeros(N_ACTIONS, dtype=bool)
IS_REGULAR[REGULAR] = True

# Named fixed routes used as comparators (k = 8).
FIXED_ROUTES = {
    "NoRet": find("noret"),
    "Sparse": find("sparse", 8, 0),
    "Dense": find("dense", 8, 0),
    "Dense+RR": find("dense", 8, 1),
    "Cascade": find("cascade", 8, 0),
    "Cascade+RR": find("cascade", 8, 1),
}

FAMILY_OF = np.array([-1 if a.retriever == "noret" else FAMILIES.index(a.retriever) for a in ACTIONS])
K_OF = np.array([a.k for a in ACTIONS])
RHO_OF = np.array([a.rerank for a in ACTIONS])


def action_encoding() -> np.ndarray:
    """Per-action covariates appended to x for nuisance models: one-hot family, log2 k, rerank."""
    enc = np.zeros((N_ACTIONS, 5))
    for a in ACTIONS:
        if a.retriever != "noret":
            enc[a.idx, FAMILIES.index(a.retriever)] = 1.0
            enc[a.idx, 3] = np.log2(a.k)
            enc[a.idx, 4] = a.rerank
    return enc


ACTION_ENC = action_encoding()


def family_grid(fam: int) -> np.ndarray:
    """Action indices of one family laid out as a (rerank=2, depth=4) grid."""
    grid = np.zeros((2, 4), dtype=int)
    for a in ACTIONS:
        if FAMILY_OF[a.idx] == fam:
            grid[a.rerank, DEPTHS.index(a.k)] = a.idx
    return grid


FAMILY_GRIDS = [family_grid(f) for f in range(3)]

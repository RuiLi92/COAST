"""Least-squares isotonic projection on the (depth, rerank) partial order.

Within each retrieval family, a <= b when k_a <= k_b and rho_a <= rho_b. The
projection of a vector h of quantiles or probabilities onto vectors z with
z_a <= z_b for a <= b is computed with Dykstra's algorithm alternating exact
chain projections along depth (length-4 chains) and along rerank (length-2).
"""
from __future__ import annotations

import numpy as np

from .catalog import FAMILY_GRIDS


def _iso_chain(y: np.ndarray) -> np.ndarray:
    """Exact L2 isotonic (non-decreasing) fit along the last axis via the max-min formula."""
    n = y.shape[-1]
    cs = np.concatenate([np.zeros(y.shape[:-1] + (1,)), np.cumsum(y, axis=-1)], axis=-1)
    out = np.empty_like(y)
    for i in range(n):
        best = None
        for s in range(i + 1):
            m = None
            for t in range(i, n):
                avg = (cs[..., t + 1] - cs[..., s]) / (t - s + 1)
                m = avg if m is None else np.minimum(m, avg)
            best = m if best is None else np.maximum(best, m)
        out[..., i] = best
    return out


def project_grid(h: np.ndarray, iters: int = 60) -> np.ndarray:
    """Project (..., 2, 4) arrays onto the monotone cone of the 2x4 product order."""
    x = h.astype(float).copy()
    p = np.zeros_like(x)
    q = np.zeros_like(x)
    for _ in range(iters):
        y = _iso_chain(x + p)                       # rows: non-decreasing in depth
        p = x + p - y
        xn = np.swapaxes(_iso_chain(np.swapaxes(y + q, -1, -2)), -1, -2)  # columns: rerank
        q = y + q - xn
        if np.max(np.abs(xn - x)) < 1e-9:
            x = xn
            break
        x = xn
    return x


_ALL_GRIDS = np.stack(FAMILY_GRIDS)  # (3, 2, 4)


def project_actions(v: np.ndarray) -> np.ndarray:
    """Apply the family-wise monotone projection to (n, 25) action vectors."""
    v2 = np.atleast_2d(v).astype(float)
    g = v2[:, _ALL_GRIDS]  # (n, 3, 2, 4)
    if not (np.any(np.diff(g, axis=-1) < 0) or np.any(g[..., 1, :] < g[..., 0, :])):
        return v2 if v.ndim == 2 else v2[0]
    out = v2.copy()
    out[:, _ALL_GRIDS] = project_grid(g)
    return out if v.ndim == 2 else out[0]


def is_monotone(v: np.ndarray, tol: float = 1e-7) -> bool:
    v2 = np.atleast_2d(v)
    for grid in FAMILY_GRIDS:
        g = v2[:, grid]
        if np.any(np.diff(g, axis=-1) < -tol) or np.any(g[:, 1, :] - g[:, 0, :] < -tol):
            return False
    return True

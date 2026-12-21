"""Drift monitor: summed marginal KL against a reference day plus violation rate.

Each monitored scalar feature is discretized into 32 equiprobable reference
bins; a 0.5 pseudocount smooths both histograms. The monitor refreshes once
per simulated minute from the last >= 10,000 completed requests. KL > 0.15 or
violations > 1.5% activate fallback; normal routing resumes only after KL < 0.10
and violations < 1.0% hold for 20 minutes.
"""
from __future__ import annotations

from collections import deque

import numpy as np

QUERY_FEATURES = list(range(10))
ALL_FEATURES = list(range(18))


class DriftMonitor:
    def __init__(self, ref_x: np.ndarray, features=None, bins=32, window=10_000, kl_on=0.15, kl_off=0.10,
                 viol_on=0.015, viol_off=0.010, dwell_ms=20 * 60_000.0, refresh_ms=60_000.0,
                 budget_ms=75.0, pseudocount=0.5):
        self.features = list(features if features is not None else QUERY_FEATURES)
        self.edges = []
        self.nbins = []
        for f in self.features:
            e = np.unique(np.quantile(ref_x[:, f], np.linspace(0, 1, bins + 1)[1:-1]))
            self.edges.append(e)
            self.nbins.append(len(e) + 1)
        self.pc = pseudocount
        ref_bins = self.bin(ref_x)
        self.ref_p = []
        for j, nb in enumerate(self.nbins):
            c = np.bincount(ref_bins[:, j], minlength=nb) + pseudocount
            self.ref_p.append(c / c.sum())
        self.counts = [np.zeros(nb) for nb in self.nbins]
        self.window = window
        self.buf: deque = deque()
        self.viol_count = 0
        self.kl_on, self.kl_off, self.viol_on, self.viol_off = kl_on, kl_off, viol_on, viol_off
        self.dwell, self.refresh_ms, self.budget = dwell_ms, refresh_ms, budget_ms
        self.active = False
        self.calm_since = None
        self.last_refresh = None
        self.trace = []

    def bin(self, x):
        x2 = np.atleast_2d(x)
        return np.stack([np.searchsorted(e, x2[:, f], side="right") for e, f in zip(self.edges, self.features)],
                        axis=1)

    def add(self, x_row, t_ret):
        b = self.bin(x_row)[0]
        v = int(t_ret > self.budget)
        self.buf.append((b, v))
        for j, bj in enumerate(b):
            self.counts[j][bj] += 1
        self.viol_count += v
        while len(self.buf) > self.window:
            ob, ov = self.buf.popleft()
            for j, bj in enumerate(ob):
                self.counts[j][bj] -= 1
            self.viol_count -= ov

    def kl(self) -> float:
        tot = 0.0
        for c, p in zip(self.counts, self.ref_p):
            q = (c + self.pc) / (c.sum() + self.pc * len(c))
            tot += float(np.sum(q * np.log(q / p)))
        return tot

    def viol_rate(self) -> float:
        return self.viol_count / max(1, len(self.buf))

    def refresh(self, now: float):
        if self.last_refresh is not None and now - self.last_refresh < self.refresh_ms:
            return
        self.last_refresh = now
        if len(self.buf) < self.window:
            return  # the rolling window must hold at least `window` completed requests
        kl, vr = self.kl(), self.viol_rate()
        if not self.active:
            if kl > self.kl_on or vr > self.viol_on:
                self.active, self.calm_since = True, None
        else:
            if kl < self.kl_off and vr < self.viol_off:
                if self.calm_since is None:
                    self.calm_since = now
                if now - self.calm_since >= self.dwell:
                    self.active, self.calm_since = False, None
            else:
                self.calm_since = None
        self.trace.append((now, kl, vr, self.active))


class AlertTimeline:
    """Replays the alert state of the production monitor (the full system serving the
    continuous stream) so that a variant's scored requests see the same alert times."""

    def __init__(self, trace):
        tr = np.asarray(trace, dtype=float).reshape(-1, 4)
        self.times, self.states = tr[:, 0], tr[:, 3].astype(bool)
        self.active = False
        self.trace = trace

    def refresh(self, now: float):
        i = int(np.searchsorted(self.times, now, side="right")) - 1
        self.active = bool(self.states[i]) if i >= 0 else False

    def add(self, x_row, t_ret):
        pass

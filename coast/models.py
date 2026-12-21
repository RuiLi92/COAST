"""LightGBM nuisance models: quality Q(x,a), charge C(x,a), retrieval-time
0.95 quantile, calibrated violation risk, and the mean-latency point model."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.isotonic import IsotonicRegression

from .catalog import ACTION_ENC, N_ACTIONS, NORET


def design(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.hstack([x, ACTION_ENC[a]])


def design_all(x: np.ndarray) -> np.ndarray:
    """Rows for every (x_i, a) pair, ordered i-major: shape (n*25, d)."""
    x2 = np.atleast_2d(x)
    n = len(x2)
    return np.hstack([np.repeat(x2, N_ACTIONS, axis=0), np.tile(ACTION_ENC, (n, 1))])


def _params(cfg: dict, seed: int, **extra) -> dict:
    p = dict(n_estimators=cfg["trees"], max_depth=cfg["max_depth"], learning_rate=cfg["learning_rate"],
             num_leaves=cfg["num_leaves"], min_child_samples=20, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.9, random_state=seed, verbose=-1, n_jobs=cfg.get("n_jobs", 1))
    p.update(extra)
    return p


class _Model:
    def __init__(self, booster: lgb.Booster):
        self.b = booster

    def raw_all(self, x):
        out = self.b.predict(design_all(x), num_threads=1)
        return out.reshape(-1, N_ACTIONS)


class QualityModel(_Model):
    """Q(x,a) for y = (EM + F1)/2 on labeled records."""

    @classmethod
    def fit(cls, x, a, y, cfg, seed):
        m = lgb.LGBMRegressor(**_params(cfg, seed))
        m.fit(design(x, a), y)
        return cls(m.booster_)

    def predict_all(self, x):
        return np.clip(self.raw_all(x), 0.0, 1.0)


class ChargeModel(_Model):
    """Per-request attributed charge in $/1K units."""

    @classmethod
    def fit(cls, x, a, charge_per_1k, cfg, seed):
        m = lgb.LGBMRegressor(**_params(cfg, seed))
        m.fit(design(x, a), charge_per_1k)
        return cls(m.booster_)

    def predict_all(self, x):
        return np.maximum(self.raw_all(x), 0.0)


class LatencyQuantileModel(_Model):
    """0.95-quantile of retrieval time (pinball loss), retrieval routes only."""

    @classmethod
    def fit(cls, x, a, t_ret, cfg, seed, alpha=0.95):
        keep = a != NORET
        m = lgb.LGBMRegressor(**_params(cfg, seed, objective="quantile", alpha=alpha))
        m.fit(design(x[keep], a[keep]), t_ret[keep])
        return cls(m.booster_)

    def predict_all(self, x):
        out = self.raw_all(x)
        out[:, NORET] = 0.0
        return out


class LatencyMeanModel(LatencyQuantileModel):
    @classmethod
    def fit(cls, x, a, t_ret, cfg, seed):
        keep = a != NORET
        m = lgb.LGBMRegressor(**_params(cfg, seed))
        m.fit(design(x[keep], a[keep]), t_ret[keep])
        return cls(m.booster_)


class RiskModel(_Model):
    """P(T_ret > budget | x, a) with log loss, calibrated by isotonic regression."""

    def __init__(self, booster, iso: IsotonicRegression | None):
        super().__init__(booster)
        self.iso = iso

    @classmethod
    def fit(cls, x, a, t_ret, budget_ms, cal_mask, cfg, seed):
        keep = a != NORET
        fit_m = keep & ~cal_mask
        cal_m = keep & cal_mask
        y = (t_ret > budget_ms).astype(int)
        m = lgb.LGBMClassifier(**_params(cfg, seed, objective="binary"))
        m.fit(design(x[fit_m], a[fit_m]), y[fit_m])
        raw_cal = m.booster_.predict(design(x[cal_m], a[cal_m]))
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_cal, y[cal_m])
        return cls(m.booster_, iso)

    def predict_raw_all(self, x):
        out = self.raw_all(x)
        out[:, NORET] = 0.0
        return out

    def predict_all(self, x):
        raw = self.predict_raw_all(x)
        cal = self.iso.predict(raw.ravel()).reshape(raw.shape)
        cal[:, NORET] = 0.0
        return cal

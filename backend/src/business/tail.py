"""Generalized Pareto peak-over-threshold model for positive sag excesses.

超量程读数只知道挠度下限 L（真实 X >= L），对阈值 u 以上的尾部而言是
右删失观测：其在 GPD 超额分布中的贡献是生存函数 ``S(L-u)`` 而不是密度。
无标记的到顶读数仍是普通实测值，按精确读数参与拟合。
"""
from dataclasses import dataclass
from math import log

import numpy as np
from scipy.optimize import minimize
from scipy.stats import genpareto

from .censor import observation_parts

QUANTILE = 0.80
SHAPE_MIN, SHAPE_MAX = -0.5, 1.0


@dataclass(frozen=True)
class Tail:
    threshold: float
    rate: float
    shape: float
    scale: float
    exceedances: int
    censored_exceedances: int = 0

    def survival(self, sag):
        if sag < self.threshold:
            return None
        return self.rate * float(genpareto.sf(sag - self.threshold, self.shape, scale=self.scale))

    def level(self, probability):
        return self.threshold + float(genpareto.isf(probability / self.rate, self.shape, scale=self.scale))


def _observations(samples):
    values, censored = [], []
    for item in samples:
        value, is_censored = observation_parts(item)
        values.append(value)
        censored.append(bool(is_censored))
    return np.asarray(values, dtype=float), np.asarray(censored, dtype=bool)


def _gpd_nll(params, exact_excess, censored_bounds):
    """GPD(shape=xi, scale=sigma, loc=0) 负对数似然，含右删失项。"""
    xi, log_sigma = params
    sigma = float(np.exp(log_sigma))
    y = np.asarray(exact_excess, dtype=float)
    c = np.asarray(censored_bounds, dtype=float)
    n_exact = len(y)
    try:
        if abs(xi) < 1e-6:
            return n_exact * log(sigma) + float(np.sum(y) + np.sum(c)) / sigma
        zy = 1.0 + xi * y / sigma
        zc = 1.0 + xi * c / sigma
        if np.any(zy <= 0.0) or np.any(zc <= 0.0):
            return 1e18
        nll = n_exact * log(sigma)
        nll += (1.0 + 1.0 / xi) * float(np.sum(np.log(zy)))
        if len(c):
            # 删失贡献 -log S(c) = (1/xi) log(1 + xi c/sigma)
            nll += (1.0 / xi) * float(np.sum(np.log(zc)))
        if not np.isfinite(nll):
            return 1e18
        return float(nll)
    except (FloatingPointError, OverflowError, ValueError):
        return 1e18


def _fit_censored(exact_excess, censored_bounds, seed_shape, seed_scale):
    starts = [
        (seed_shape, log(max(seed_scale, 1e-6))),
        (0.0, log(max(float(np.median(exact_excess)), 1e-6))),
        (-0.2, log(max(float(np.mean(exact_excess)), 1e-6))),
    ]
    best = None
    for start in starts:
        result = minimize(
            _gpd_nll, start, args=(exact_excess, censored_bounds),
            method="L-BFGS-B",
            bounds=[(-0.99, 2.0), (log(1e-9), log(1e5))],
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if best is None or result.fun < best.fun:
            best = result
    shape = float(best.x[0])
    scale = float(np.exp(best.x[1]))
    return shape, scale


def fit_tail(samples):
    values, censored = _observations(samples)
    if len(values) == 0:
        raise ValueError("没有可用的拟合读数。")
    if not np.isfinite(values).all():
        raise ValueError("拟合读数包含非有限值。")
    threshold = float(np.quantile(values, QUANTILE))
    exact_mask = (~censored) & (values > threshold)
    cens_mask = censored & (values > threshold)
    exact_excess = values[exact_mask] - threshold
    censored_bounds = values[cens_mask] - threshold
    tail_total = len(exact_excess) + len(censored_bounds)
    if tail_total < 30 or len(np.unique(exact_excess)) < 12:
        raise ValueError("峰值超阈样本至少需要 30 条且具有 12 个不同读数，请核对同值堆积和测量分辨率。")
    # 无删失时保持历史的 scipy 极大似然口径，保证旧数据结果逐位一致。
    if len(censored_bounds) == 0:
        shape, _, scale = genpareto.fit(exact_excess, floc=0)
        shape, scale = float(shape), float(scale)
    else:
        try:
            seed_shape, _, seed_scale = genpareto.fit(exact_excess, floc=0)
        except Exception:
            seed_shape, seed_scale = 0.0, float(np.median(exact_excess))
        shape, scale = _fit_censored(exact_excess, censored_bounds, float(seed_shape), float(seed_scale))
    if not np.isfinite([shape, scale]).all() or scale <= 0 or not SHAPE_MIN <= shape <= SHAPE_MAX:
        raise ValueError("尾部拟合形状或尺度超出复验口径，请补采高挠度样本。")
    rate = tail_total / len(values)
    return Tail(threshold, rate, shape, scale, int(len(exact_excess)), int(len(censored_bounds)))

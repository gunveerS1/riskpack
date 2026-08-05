"""
VaR backtesting.

A VaR number is a falsifiable claim. "99% 1-day VaR" says losses should exceed
it on about 1% of days. Backtesting checks whether that held, and it is the
only thing standing between a risk system and confident nonsense.

Three tests, each answering a different question:

  Kupiec POF        - Are there the RIGHT NUMBER of breaches?
                      Likelihood ratio on breach frequency vs expected.

  Christoffersen    - Are breaches INDEPENDENT, or do they cluster?
                      A model with the correct breach count but all breaches in
                      one week is still broken: it fails exactly when it
                      matters, during a volatility regime it did not adapt to.

  Basel traffic     - The supervisory view. Green / Amber / Red zones on breach
    light             count over 250 trading days, which drives the capital
                      multiplier a bank must apply.

Kupiec alone is not enough, and saying so is the point. A model can pass on
count and fail badly on clustering.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

# Basel traffic-light zones for a 99% model over 250 observations.
BASEL_GREEN_MAX = 4
BASEL_AMBER_MAX = 9


@dataclass
class BacktestResult:
    method: str
    confidence: float
    n_observations: int
    n_breaches: int
    expected_breaches: float
    breach_rate: float
    kupiec_stat: float
    kupiec_pvalue: float
    kupiec_verdict: str
    christoffersen_stat: float | None
    christoffersen_pvalue: float | None
    christoffersen_verdict: str
    basel_zone: str
    worst_breach: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def kupiec_pof(n_obs: int, n_breaches: int, confidence: float) -> tuple[float, float]:
    """
    Kupiec proportion-of-failures likelihood ratio test.

        LR = -2 ln[ (1-p)^(n-x) p^x / (1-x/n)^(n-x) (x/n)^x ]

    Asymptotically chi-square with 1 degree of freedom under H0 that the true
    breach probability equals p. Returns (statistic, p-value).

    A small p-value rejects the model - either too many breaches (understating
    risk) or too few (overstating it, which wastes capital).
    """
    p = 1 - confidence
    x, n = n_breaches, n_obs
    if n == 0:
        return float("nan"), float("nan")
    if x == 0:
        lr = -2 * n * np.log(1 - p)
        return float(lr), float(1 - stats.chi2.cdf(lr, df=1))
    if x == n:
        return float("inf"), 0.0

    pi = x / n
    ll_null = (n - x) * np.log(1 - p) + x * np.log(p)
    ll_alt = (n - x) * np.log(1 - pi) + x * np.log(pi)
    lr = -2 * (ll_null - ll_alt)
    return float(lr), float(1 - stats.chi2.cdf(lr, df=1))


def christoffersen_independence(breaches: np.ndarray) -> tuple[float, float]:
    """
    Christoffersen test of breach independence.

    Builds the 2x2 transition matrix of breach/no-breach and tests whether the
    probability of a breach depends on whether yesterday was a breach. Under H0
    (independence) the statistic is chi-square with 1 df.

    This is what catches volatility clustering. A model that breaches five days
    in a row and then never again has the right count and the wrong behaviour.
    """
    b = np.asarray(breaches).astype(int)
    if len(b) < 2:
        return float("nan"), float("nan")

    n00 = int(np.sum((b[:-1] == 0) & (b[1:] == 0)))
    n01 = int(np.sum((b[:-1] == 0) & (b[1:] == 1)))
    n10 = int(np.sum((b[:-1] == 1) & (b[1:] == 0)))
    n11 = int(np.sum((b[:-1] == 1) & (b[1:] == 1)))

    # Undefined when a state is never visited - report as non-rejection.
    if (n00 + n01) == 0 or (n10 + n11) == 0:
        return float("nan"), float("nan")

    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    if pi in (0.0, 1.0) or pi01 in (0.0,) and pi11 in (0.0,):
        return float("nan"), float("nan")

    def _safe_log(x: float) -> float:
        return np.log(x) if x > 0 else 0.0

    ll_null = (n00 + n10) * _safe_log(1 - pi) + (n01 + n11) * _safe_log(pi)
    ll_alt = (
        n00 * _safe_log(1 - pi01) + n01 * _safe_log(pi01)
        + n10 * _safe_log(1 - pi11) + n11 * _safe_log(pi11)
    )
    lr = -2 * (ll_null - ll_alt)
    return float(lr), float(1 - stats.chi2.cdf(lr, df=1))


def basel_zone(n_breaches: int, n_obs: int) -> str:
    """
    Basel traffic light, scaled to the observation window.

    Thresholds are defined for 250 days; we scale proportionally so shorter
    windows are graded on the same footing.
    """
    scale = n_obs / 250.0
    if n_breaches <= BASEL_GREEN_MAX * scale:
        return "GREEN"
    if n_breaches <= BASEL_AMBER_MAX * scale:
        return "AMBER"
    return "RED"


def rolling_backtest(
    port_returns: pd.Series,
    var_function,
    window: int = 250,
    confidence: float = 0.99,
    method_name: str = "model",
) -> BacktestResult:
    """
    Walk-forward backtest.

    At each date the VaR is estimated using ONLY prior observations, then
    compared to the realised next-day return. Using the full sample to estimate
    a VaR you then test against is look-ahead bias, and it makes any model look
    excellent.
    """
    r = port_returns.dropna()
    if len(r) < window + 30:
        raise ValueError(
            f"Need > {window + 30} observations to backtest with window={window}, "
            f"got {len(r)}"
        )

    breaches: list[int] = []
    excesses: list[float] = []

    for i in range(window, len(r)):
        train = r.iloc[i - window:i]
        var = var_function(train, confidence)
        actual = r.iloc[i]
        breached = actual < -var
        breaches.append(int(breached))
        if breached:
            excesses.append(float(actual + var))   # negative = size of overshoot

    b = np.array(breaches)
    n_obs, n_breaches = len(b), int(b.sum())
    expected = n_obs * (1 - confidence)

    k_stat, k_p = kupiec_pof(n_obs, n_breaches, confidence)
    c_stat, c_p = christoffersen_independence(b)

    return BacktestResult(
        method=method_name,
        confidence=confidence,
        n_observations=n_obs,
        n_breaches=n_breaches,
        expected_breaches=round(expected, 2),
        breach_rate=round(n_breaches / n_obs, 5) if n_obs else float("nan"),
        kupiec_stat=round(k_stat, 4) if np.isfinite(k_stat) else k_stat,
        kupiec_pvalue=round(k_p, 4) if np.isfinite(k_p) else k_p,
        kupiec_verdict=(
            "REJECT model (breach count inconsistent)" if np.isfinite(k_p) and k_p < 0.05
            else "Cannot reject model"
        ),
        christoffersen_stat=round(c_stat, 4) if np.isfinite(c_stat) else None,
        christoffersen_pvalue=round(c_p, 4) if np.isfinite(c_p) else None,
        christoffersen_verdict=(
            "REJECT independence (breaches cluster)"
            if np.isfinite(c_p) and c_p < 0.05 else "Cannot reject independence"
        ),
        basel_zone=basel_zone(n_breaches, n_obs),
        worst_breach=round(min(excesses), 5) if excesses else None,
    )

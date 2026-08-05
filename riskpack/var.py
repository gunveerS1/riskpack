"""
Value-at-Risk and Expected Shortfall.

Three VaR methods are implemented deliberately, because they disagree, and the
disagreement is informative rather than a nuisance:

  Historical simulation  - re-plays actual past returns. Makes no distributional
                           assumption, so it keeps whatever fat tails and
                           skew the data actually had. Limited by the fact that
                           it can only produce losses it has already seen.

  Parametric (var-cov)   - assumes returns are normally distributed. Fast,
                           smooth, and systematically understates tail risk,
                           because real returns are leptokurtic. Included
                           precisely so the backtest can demonstrate this.

  Monte Carlo            - simulates from a fitted multivariate normal using a
                           Cholesky factor of the covariance matrix. Shares the
                           parametric distributional assumption but handles
                           non-linear payoffs and larger portfolios gracefully.

**Sign convention:** VaR and ES are returned as POSITIVE numbers representing
losses. A 1-day 99% VaR of 0.021 means "we expect to lose more than 2.1% of
portfolio value on 1 day in 100". Getting this convention wrong is the single
most common source of confusion in risk code, so it is asserted in the tests.

**Why Expected Shortfall matters.** VaR tells you the threshold; it says
nothing about how bad things are beyond it. Two books with identical VaR can
have very different tails. VaR is also not sub-additive - the VaR of a combined
portfolio can exceed the sum of its parts - which means it is not a coherent
risk measure. ES is coherent, and Basel's FRTB moved to ES at 97.5% for exactly
this reason.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

Method = Literal["historical", "parametric", "monte_carlo"]
RANDOM_SEED = 42


@dataclass
class VaRResult:
    method: str
    confidence: float
    horizon_days: int
    var: float                 # positive = loss, as a fraction of portfolio value
    expected_shortfall: float  # positive = loss
    n_observations: int
    portfolio_value: float | None = None

    @property
    def var_amount(self) -> float | None:
        return None if self.portfolio_value is None else self.var * self.portfolio_value

    @property
    def es_amount(self) -> float | None:
        if self.portfolio_value is None:
            return None
        return self.expected_shortfall * self.portfolio_value

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["var_amount"] = self.var_amount
        d["es_amount"] = self.es_amount
        return d


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """
    Weighted portfolio return series.

    Weights are aligned to the return columns explicitly rather than relying on
    positional order - a silent misalignment here would produce a plausible but
    completely wrong risk number, which is the worst kind of bug.
    """
    aligned = weights.reindex(returns.columns)
    if aligned.isna().any():
        missing = aligned[aligned.isna()].index.tolist()
        raise ValueError(f"No weight supplied for: {missing}")
    return (returns * aligned).sum(axis=1)


def _scale_horizon(value: float, horizon_days: int) -> float:
    """
    Square-root-of-time scaling.

    Valid only under i.i.d. returns. Real returns exhibit volatility clustering,
    so this understates multi-day risk in stressed periods. Kept because it is
    the regulatory convention, and flagged in the README as a known limitation.
    """
    return value * np.sqrt(horizon_days)


def historical_var(
    port_returns: pd.Series,
    confidence: float = 0.99,
    horizon_days: int = 1,
    portfolio_value: float | None = None,
) -> VaRResult:
    """Empirical quantile of the loss distribution."""
    r = port_returns.dropna().to_numpy()
    if len(r) < 30:
        raise ValueError(f"Need >= 30 observations, got {len(r)}")

    # Losses are negative returns; work on the left tail directly.
    q = np.quantile(r, 1 - confidence)
    var = -q
    tail = r[r <= q]
    es = -tail.mean() if tail.size else var

    return VaRResult(
        "historical", confidence, horizon_days,
        _scale_horizon(max(var, 0.0), horizon_days),
        _scale_horizon(max(es, 0.0), horizon_days),
        len(r), portfolio_value,
    )


def parametric_var(
    port_returns: pd.Series,
    confidence: float = 0.99,
    horizon_days: int = 1,
    portfolio_value: float | None = None,
) -> VaRResult:
    """
    Variance-covariance VaR under a normality assumption.

    ES for a normal has a closed form:  sigma * phi(z) / (1 - c)  where phi is
    the standard normal pdf. Included so the ES comparison across methods is
    like-for-like rather than one estimated and one simulated.
    """
    r = port_returns.dropna().to_numpy()
    if len(r) < 30:
        raise ValueError(f"Need >= 30 observations, got {len(r)}")

    mu, sigma = float(r.mean()), float(r.std(ddof=1))
    z = stats.norm.ppf(1 - confidence)

    var = -(mu + z * sigma)
    es = -(mu - sigma * stats.norm.pdf(z) / (1 - confidence))

    return VaRResult(
        "parametric", confidence, horizon_days,
        _scale_horizon(max(var, 0.0), horizon_days),
        _scale_horizon(max(es, 0.0), horizon_days),
        len(r), portfolio_value,
    )


def monte_carlo_var(
    returns: pd.DataFrame,
    weights: pd.Series,
    confidence: float = 0.99,
    horizon_days: int = 1,
    n_sims: int = 50_000,
    portfolio_value: float | None = None,
    seed: int = RANDOM_SEED,
) -> VaRResult:
    """
    Monte Carlo VaR from a multivariate normal fitted to the return history.

    Correlation is preserved via a Cholesky factor of the covariance matrix. If
    that matrix is not positive definite - which happens when instruments are
    collinear or history is short relative to instrument count - we fall back to
    an eigenvalue floor rather than crashing, and the adjustment is logged
    because it changes the numbers.
    """
    clean = returns.dropna()
    aligned = weights.reindex(clean.columns)
    if aligned.isna().any():
        raise ValueError("Weights missing for some instruments")

    mu = clean.mean().to_numpy()
    cov = clean.cov().to_numpy()

    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        log.warning("Covariance not positive definite; applying eigenvalue floor")
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 1e-12, None)
        cov = vecs @ np.diag(vals) @ vecs.T
        chol = np.linalg.cholesky(cov)

    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n_sims, len(mu))) @ chol.T + mu
    sims = shocks @ aligned.to_numpy()

    q = np.quantile(sims, 1 - confidence)
    var = -q
    tail = sims[sims <= q]
    es = -tail.mean() if tail.size else var

    return VaRResult(
        "monte_carlo", confidence, horizon_days,
        _scale_horizon(max(var, 0.0), horizon_days),
        _scale_horizon(max(es, 0.0), horizon_days),
        len(clean), portfolio_value,
    )


def compute_all(
    returns: pd.DataFrame,
    weights: pd.Series,
    confidence: float = 0.99,
    horizon_days: int = 1,
    portfolio_value: float | None = None,
) -> dict[str, VaRResult]:
    """All three methods, for side-by-side comparison in the pack."""
    port = portfolio_returns(returns, weights)
    return {
        "historical": historical_var(port, confidence, horizon_days, portfolio_value),
        "parametric": parametric_var(port, confidence, horizon_days, portfolio_value),
        "monte_carlo": monte_carlo_var(
            returns, weights, confidence, horizon_days,
            portfolio_value=portfolio_value,
        ),
    }


def component_var(
    returns: pd.DataFrame,
    weights: pd.Series,
    confidence: float = 0.99,
    portfolio_value: float | None = None,
) -> pd.DataFrame:
    """
    Decompose portfolio VaR by instrument.

    Component VaR uses marginal contribution: the derivative of portfolio
    volatility with respect to each weight, scaled so components sum exactly to
    total VaR. That additivity is what makes it usable for limit attribution -
    it answers "which position is consuming the risk budget", which is the
    question a desk head actually asks.
    """
    clean = returns.dropna()
    aligned = weights.reindex(clean.columns)
    cov = clean.cov().to_numpy()
    w = aligned.to_numpy()

    port_vol = float(np.sqrt(w @ cov @ w))
    if port_vol <= 0:
        raise ValueError("Portfolio volatility is zero - check weights and returns")

    marginal = (cov @ w) / port_vol          # d(sigma_p) / d(w_i)
    contribution = w * marginal              # sums to port_vol
    share = contribution / port_vol

    z = abs(stats.norm.ppf(1 - confidence))
    total_var = z * port_vol

    out = pd.DataFrame({
        "weight": aligned,
        "marginal_var": z * marginal,
        "component_var": share * total_var,
        "pct_of_var": share * 100.0,
    })
    if portfolio_value is not None:
        out["component_var_amount"] = out["component_var"] * portfolio_value
    return out.sort_values("component_var", ascending=False)

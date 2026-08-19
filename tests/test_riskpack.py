"""
Tests for RiskPack.

Weighted toward the failures that would be silent in production: a sign
convention flipping, a control passing when it shouldn't, weights misaligning
to instruments. A risk system that crashes is annoying; one that quietly
returns a plausible wrong number is dangerous.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from riskpack import backtest, data, limits, quality, stress, var  # noqa: E402
from scripts.make_dev_data import generate  # noqa: E402


@pytest.fixture(scope="module")
def prices():
    return generate(800, seed=11)


@pytest.fixture(scope="module")
def returns(prices):
    return data.log_returns(prices)


@pytest.fixture(scope="module")
def weights(prices):
    n = len(prices.columns)
    return pd.Series({c: 1 / n for c in prices.columns})


# --- VaR correctness ------------------------------------------------------

def test_var_is_positive_for_loss():
    """
    Sign convention. VaR must be POSITIVE for a loss.

    Flipping this produces numbers that look reasonable, pass most tests, and
    are exactly backwards - the single most common bug in risk code.
    """
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 1000))
    res = var.historical_var(r, 0.99)
    assert res.var > 0
    assert res.expected_shortfall > 0


def test_es_exceeds_var():
    """ES is the mean loss BEYOND VaR, so it must always be larger."""
    r = pd.Series(np.random.default_rng(1).normal(0, 0.01, 2000))
    for res in (var.historical_var(r, 0.99), var.parametric_var(r, 0.99)):
        assert res.expected_shortfall > res.var, res.method


def test_parametric_var_matches_closed_form():
    """Against the analytic normal quantile on data we control exactly."""
    rng = np.random.default_rng(7)
    sigma, mu, n = 0.02, 0.0005, 200_000
    r = pd.Series(rng.normal(mu, sigma, n))
    res = var.parametric_var(r, 0.99)
    expected = -(r.mean() + sps.norm.ppf(0.01) * r.std(ddof=1))
    assert res.var == pytest.approx(expected, rel=1e-9)


def test_higher_confidence_gives_higher_var(returns, weights):
    port = var.portfolio_returns(returns, weights)
    assert var.historical_var(port, 0.99).var > var.historical_var(port, 0.95).var


def test_horizon_scaling_is_sqrt_time(returns, weights):
    port = var.portfolio_returns(returns, weights)
    one = var.historical_var(port, 0.99, horizon_days=1).var
    ten = var.historical_var(port, 0.99, horizon_days=10).var
    assert ten == pytest.approx(one * np.sqrt(10), rel=1e-9)


def test_historical_var_exceeds_parametric_on_fat_tails(returns, weights):
    """
    The empirical justification for using historical simulation.

    The generator produces Student-t innovations, so the return distribution is
    leptokurtic. A normal assumption must understate the tail.
    """
    port = var.portfolio_returns(returns, weights)
    assert returns.kurtosis().mean() > 1, "fixture should have fat tails"
    h = var.historical_var(port, 0.99)
    p = var.parametric_var(port, 0.99)
    assert h.expected_shortfall > p.expected_shortfall


def test_monte_carlo_close_to_parametric(returns, weights):
    """Both assume normality, so they should broadly agree."""
    port = var.portfolio_returns(returns, weights)
    p = var.parametric_var(port, 0.99).var
    m = var.monte_carlo_var(returns, weights, 0.99, n_sims=100_000).var
    assert m == pytest.approx(p, rel=0.12)


def test_portfolio_returns_rejects_missing_weight(returns):
    bad = pd.Series({returns.columns[0]: 1.0})
    with pytest.raises(ValueError, match="No weight supplied"):
        var.portfolio_returns(returns, bad)


def test_component_var_sums_to_total(returns, weights):
    """Additivity is what makes component VaR usable for attribution."""
    comp = var.component_var(returns, weights, 0.99)
    port = var.portfolio_returns(returns, weights)
    total = abs(sps.norm.ppf(0.01)) * float(port.std(ddof=1))
    assert comp["component_var"].sum() == pytest.approx(total, rel=1e-6)
    assert comp["pct_of_var"].sum() == pytest.approx(100.0, rel=1e-6)


# --- data quality controls ------------------------------------------------

def test_stale_price_control_fires(prices, weights):
    """
    The control that matters most.

    A frozen feed suppresses measured volatility. If this check regresses, the
    system understates risk and nothing else notices.
    """
    bad = prices.copy()
    bad.iloc[-6:, 0] = bad.iloc[-7, 0]
    result = quality.check_stale_prices(bad)
    assert result.status == "FAIL"
    assert bad.columns[0] in result.detail["stale_runs"]


def test_clean_prices_pass_stale_check(prices):
    assert quality.check_stale_prices(prices).status == "PASS"


def test_stale_feed_suppresses_measured_volatility(prices, weights):
    """
    Demonstrates WHY the control exists, rather than just that it fires.

    Freezing part of the feed must reduce EWMA volatility. That is the
    mechanism by which bad data makes a book look safer.
    """
    rets_clean = data.log_returns(prices.tail(251))
    vol_clean = data.ewma_volatility(var.portfolio_returns(rets_clean, weights))

    bad = prices.copy()
    for i in range(4):
        bad.iloc[-10:, i] = bad.iloc[-11, i]
    rets_bad = data.log_returns(bad.tail(251))
    vol_bad = data.ewma_volatility(var.portfolio_returns(rets_bad, weights))

    assert vol_bad < vol_clean, "stale data should suppress measured volatility"


def test_control_failure_blocks_publication(prices, returns, weights):
    bad = prices.copy()
    bad.iloc[-6:, 0] = bad.iloc[-7, 0]
    report = quality.run_all(bad, data.log_returns(bad), weights, date.today())
    assert report.status == "FAIL"
    assert report.publishable is False


def test_weight_reconciliation_catches_drift(prices):
    w = pd.Series({c: 0.1 for c in prices.columns})   # 8 x 0.1 = 0.8
    assert quality.check_weights(w).status == "FAIL"


def test_outliers_warn_not_fail(returns):
    """
    Genuine tail events must not be auto-excluded. A control that deletes the
    observations the model most needs is worse than no control.
    """
    r = returns.copy()
    r.iloc[0, 0] = 0.35
    assert quality.check_return_outliers(r).status == "WARN"


def test_insufficient_history_fails(prices, returns, weights):
    short = prices.tail(100)
    rep = quality.run_all(short, data.log_returns(short), weights, date.today(),
                          min_history=250)
    assert any(r.check == "history_sufficiency" and r.status == "FAIL"
               for r in rep.results)


# --- backtesting ----------------------------------------------------------

def test_kupiec_accepts_correct_breach_count():
    """10 breaches in 1000 days at 99% is exactly expected."""
    _, p = backtest.kupiec_pof(1000, 10, 0.99)
    assert p > 0.9


def test_kupiec_rejects_too_many_breaches():
    _, p = backtest.kupiec_pof(1000, 60, 0.99)
    assert p < 0.01


def test_basel_zones():
    assert backtest.basel_zone(3, 250) == "GREEN"
    assert backtest.basel_zone(7, 250) == "AMBER"
    assert backtest.basel_zone(15, 250) == "RED"


def test_christoffersen_detects_clustering():
    """Same breach count, but consecutive - independence must be rejected."""
    clustered = np.zeros(500, dtype=int)
    clustered[100:120] = 1
    _, p = backtest.christoffersen_independence(clustered)
    assert p < 0.05


def test_christoffersen_accepts_spread_breaches():
    spread = np.zeros(500, dtype=int)
    spread[::25] = 1
    _, p = backtest.christoffersen_independence(spread)
    assert np.isnan(p) or p > 0.05


def test_backtest_breach_rate_near_nominal(returns, weights):
    port = var.portfolio_returns(returns, weights)
    res = backtest.rolling_backtest(
        port, lambda tr, c: var.historical_var(tr, c).var,
        window=250, confidence=0.99, method_name="historical")
    assert 0.0 < res.breach_rate < 0.05


# --- limits ---------------------------------------------------------------

def test_limit_breach_and_escalation():
    lim = limits.Limit("L1", "VaR limit", "var_99_1d", 0.02,
                       escalation="Market Risk Manager")
    c = lim.evaluate(0.025)
    assert c.status == "BREACH"
    assert c.escalation == "Market Risk Manager"
    assert c.headroom < 0


def test_limit_warning_before_breach():
    lim = limits.Limit("L1", "VaR limit", "var_99_1d", 0.02)
    assert lim.evaluate(0.017).status == "WARNING"    # 85% utilised
    assert lim.evaluate(0.010).status == "OK"          # 50%
    assert lim.evaluate(0.021).status == "BREACH"


def test_limit_report_status_is_worst_case():
    ls = [limits.Limit("A", "a", "m", 1.0), limits.Limit("B", "b", "m", 1.0)]
    rep = limits.evaluate_all(ls, {"m": 0.5}, date.today())
    assert rep.status == "OK"
    rep2 = limits.evaluate_all(ls, {"m": 1.5}, date.today())
    assert rep2.status == "BREACH"
    assert len(rep2.breaches) == 2


# --- stress ---------------------------------------------------------------

def test_stress_loss_is_negative(returns, weights):
    res = stress.historical_worst_window(returns, weights, window_days=10)
    assert res.portfolio_pnl_pct < 0


def test_longer_stress_window_is_worse(returns, weights):
    five = stress.historical_worst_window(returns, weights, 5).portfolio_pnl_pct
    twenty = stress.historical_worst_window(returns, weights, 20).portfolio_pnl_pct
    assert twenty <= five


def test_hypothetical_shock_applies_default(weights):
    res = stress.hypothetical_shock("test", {weights.index[0]: -0.5}, weights,
                                    default_shock=-0.10)
    n = len(weights)
    expected = (1 / n) * -0.5 + (n - 1) / n * -0.10
    assert res.portfolio_pnl_pct == pytest.approx(expected, rel=1e-9)


def test_stress_worse_than_var(returns, weights):
    """
    Sanity: a stress scenario should exceed a 1-day 99% VaR. If it doesn't,
    the scenarios are too mild to be informative.
    """
    port = var.portfolio_returns(returns, weights)
    v = var.historical_var(port, 0.99).var
    s = abs(stress.historical_worst_window(returns, weights, 10).portfolio_pnl_pct)
    assert s > v


# --- returns --------------------------------------------------------------

def test_log_returns_reconstruct_prices(prices):
    r = data.log_returns(prices)
    rebuilt = prices.iloc[0] * np.exp(r.cumsum())
    assert np.allclose(rebuilt.iloc[-1], prices.iloc[-1], rtol=1e-9)


def test_ewma_responds_faster_than_simple_vol():
    """EWMA should react to a recent volatility spike more than a flat window."""
    calm = np.random.default_rng(3).normal(0, 0.005, 200)
    spike = np.random.default_rng(4).normal(0, 0.03, 20)
    s = pd.Series(np.concatenate([calm, spike]))
    assert data.ewma_volatility(s) > float(s.std(ddof=1)) * 0.9


# --- data provenance ------------------------------------------------------

def test_provenance_roundtrip(tmp_path, monkeypatch):
    """Provenance is a property of the file, written when the file is written."""
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    data.write_provenance("synthetic", "test fixture")
    p = data.read_provenance()
    assert p["source"] == "synthetic"
    assert p["detail"] == "test fixture"


def test_missing_provenance_is_unknown_not_real(tmp_path, monkeypatch):
    """
    Silence is not evidence. An absent marker must never be read as 'real',
    or the control fails open - which is how synthetic data ends up in a pack
    labelled as market data.
    """
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    assert data.read_provenance()["source"] == "unknown"


def test_fetch_prices_does_not_silently_use_cache(tmp_path, monkeypatch):
    """
    A function named 'fetch' must not quietly return a stale local file.
    This defaulted to True once and produced a pack labelled real from
    generated data.
    """
    import inspect
    sig = inspect.signature(data.fetch_prices)
    assert sig.parameters["use_cache"].default is False

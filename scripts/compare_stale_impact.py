"""
Measure the effect of a frozen price feed on measured risk, head to head.

This is the experiment described in the README ("The result I got wrong")
and docs/WALKTHROUGH.md, made runnable on demand rather than something that
happened once off-script. It generates one clean synthetic dataset, freezes
a subset of feeds on a copy of it, and prints EWMA volatility, parametric
VaR and historical VaR side by side for both.

Default: 6 of 8 feeds frozen for 10 sessions, matching the README. Override
with --symbols / --stale-days to reproduce a different cut, e.g. the
narrower 4-of-8 freeze used in
tests/test_riskpack.py::test_stale_feed_suppresses_measured_volatility.

Usage:
    python scripts/compare_stale_impact.py
    python scripts/compare_stale_impact.py --symbols SPY,QQQ,IWM,EFA --stale-days 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from riskpack import data, var  # noqa: E402
from scripts.make_dev_data import INSTRUMENTS, generate  # noqa: E402

DEFAULT_FREEZE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT"]  # 6 of 8


def freeze(prices: pd.DataFrame, symbols: list[str], stale_days: int) -> pd.DataFrame:
    bad = prices.copy()
    for sym in symbols:
        col = bad.columns.get_loc(sym)
        bad.iloc[-stale_days:, col] = bad[sym].iloc[-(stale_days + 1)]
    return bad


def metrics(prices: pd.DataFrame, weights: pd.Series, lookback: int, confidence: float) -> dict[str, float]:
    rets = data.log_returns(prices).tail(lookback)
    port = var.portfolio_returns(rets, weights)
    return {
        "ewma_vol": data.ewma_volatility(port),
        "parametric_var": var.parametric_var(port, confidence).var,
        "historical_var": var.historical_var(port, confidence).var,
    }


def pct_change(clean: float, bad: float) -> float:
    return (bad - clean) / clean * 100.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lookback", type=int, default=250)
    ap.add_argument("--confidence", type=float, default=0.99)
    ap.add_argument(
        "--symbols", default=",".join(DEFAULT_FREEZE),
        help="Comma-separated symbols to freeze (default: 6 of 8)",
    )
    ap.add_argument("--stale-days", type=int, default=10)
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    all_symbols = [s for s, *_ in INSTRUMENTS]
    unknown = [s for s in symbols if s not in all_symbols]
    if unknown:
        raise SystemExit(f"{unknown} not in {all_symbols}")

    px_clean = generate(args.days, args.seed)
    px_bad = freeze(px_clean, symbols, args.stale_days)
    weights = pd.Series(1.0 / len(all_symbols), index=all_symbols)

    m_clean = metrics(px_clean, weights, args.lookback, args.confidence)
    m_bad = metrics(px_bad, weights, args.lookback, args.confidence)

    print("SYNTHETIC data. Do not quote these numbers as real market results.")
    print(f"Frozen: {symbols} ({len(symbols)} of {len(all_symbols)} instruments), "
          f"last {args.stale_days} sessions.\n")

    rows = [
        ("EWMA volatility", "ewma_vol"),
        ("Parametric VaR", "parametric_var"),
        ("Historical VaR", "historical_var"),
    ]
    print(f"{'Metric':<20}{'Clean':>12}{'Frozen':>12}{'Change':>12}")
    print("-" * 56)
    for label, key in rows:
        c, b = m_clean[key], m_bad[key]
        print(f"{label:<20}{c:>12.5f}{b:>12.5f}{pct_change(c, b):>+11.1f}%")


if __name__ == "__main__":
    main()

"""
Generate a SYNTHETIC market data set for offline development and CI.

This exists so the full pipeline, including the test suite, runs with no
network access and produces identical results on every machine.

It is NOT a substitute for real market data and nothing produced from it should
be quoted as a result. Every report generated from synthetic data carries a
banner saying so.

The generator is not a random walk. It reproduces three properties that matter
for risk testing, because a model that only works on well-behaved data is
untested:

  Fat tails            - Student-t innovations (df=4), not normal. Real equity
                         returns have excess kurtosis; a Gaussian generator
                         would make parametric VaR look correct.
  Volatility clustering - GARCH(1,1)-style variance recursion, so calm and
                         stressed regimes alternate. This is what the
                         Christoffersen independence test needs to be
                         meaningful.
  Correlation          - a common market factor plus idiosyncratic noise, so
                         diversification behaves realistically.

Usage:
    python scripts/make_dev_data.py --days 1500
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# (symbol, annual drift, annual vol, beta to the common factor)
INSTRUMENTS = [
    ("SPY", 0.08, 0.16, 1.00),
    ("QQQ", 0.11, 0.21, 1.18),
    ("IWM", 0.07, 0.22, 1.10),
    ("EFA", 0.05, 0.17, 0.85),
    ("EEM", 0.04, 0.23, 0.95),
    ("TLT", 0.02, 0.14, -0.35),
    ("GLD", 0.05, 0.15, 0.05),
    ("XLE", 0.06, 0.28, 0.80),
]

GARCH_OMEGA = 0.000002
GARCH_ALPHA = 0.09
GARCH_BETA = 0.89          # alpha + beta < 1 keeps variance stationary
T_DOF = 4                  # Student-t degrees of freedom: fat tails


def generate(days: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(INSTRUMENTS)

    # Common market factor with GARCH volatility clustering.
    factor = np.zeros(days)
    var = GARCH_OMEGA / (1 - GARCH_ALPHA - GARCH_BETA)
    for t in range(days):
        shock = rng.standard_t(T_DOF) / np.sqrt(T_DOF / (T_DOF - 2))
        factor[t] = np.sqrt(var) * shock
        var = GARCH_OMEGA + GARCH_ALPHA * factor[t] ** 2 + GARCH_BETA * var

    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    out = {}

    for sym, mu_a, vol_a, beta in INSTRUMENTS:
        mu_d = mu_a / 252
        vol_d = vol_a / np.sqrt(252)
        idio_vol = np.sqrt(max(vol_d**2 - (beta * factor.std()) ** 2, (0.3 * vol_d) ** 2))
        idio = rng.standard_t(T_DOF, days) / np.sqrt(T_DOF / (T_DOF - 2)) * idio_vol
        r = mu_d + beta * factor + idio
        out[sym] = 100.0 * np.exp(np.cumsum(r))

    return pd.DataFrame(out, index=dates).round(4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data" / "prices.csv"))
    ap.add_argument(
        "--inject-stale", metavar="SYMBOL", default=None,
        help="Freeze this symbol's last 5 prices, to demonstrate the stale-price control",
    )
    args = ap.parse_args()

    px = generate(args.days, args.seed)

    if args.inject_stale:
        if args.inject_stale not in px.columns:
            raise SystemExit(f"{args.inject_stale} not in {list(px.columns)}")
        px.iloc[-5:, px.columns.get_loc(args.inject_stale)] = px[args.inject_stale].iloc[-6]
        print(f"Injected a stale price run into {args.inject_stale} (last 5 sessions)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    px.to_csv(out)

    rets = np.log(px / px.shift(1)).dropna()
    print(f"Wrote {len(px)} sessions x {px.shape[1]} instruments -> {out}")
    print(f"  date range: {px.index[0]:%Y-%m-%d} to {px.index[-1]:%Y-%m-%d}")
    print(f"  mean excess kurtosis: {rets.kurtosis().mean():.2f}  (0 = normal)")
    print("  NOTE: SYNTHETIC data. Never quote results from this file.")


if __name__ == "__main__":
    main()

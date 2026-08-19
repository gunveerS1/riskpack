"""
Download real daily market data.

    python scripts/fetch_data.py

Source is Stooq, which serves daily OHLC as plain CSV with no API key and no
registration. Deliberate: a portfolio project that needs a paid key is one
nobody else can run.

Symbols come from config/portfolio.yaml, so the data you fetch always matches
the book you're reporting on.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from riskpack import data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--portfolio", default=str(ROOT / "config" / "portfolio.yaml"))
    ap.add_argument("--use-cache", action="store_true",
                    help="Reuse an existing prices.csv instead of downloading")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")

    cfg = yaml.safe_load(Path(args.portfolio).read_text())
    symbols = list(cfg["portfolio"]["holdings"].keys())

    # Stooq wants a market suffix for US listings.
    stooq_symbols = [f"{s}.US" for s in symbols]
    print(f"Fetching {len(symbols)} instruments: {', '.join(symbols)}")

    prices = data.fetch_prices(stooq_symbols, use_cache=args.use_cache)
    prices.columns = [c.replace(".US", "").upper() for c in prices.columns]
    prices.to_csv(data.DATA_DIR / "prices.csv")
    data.write_provenance("real", f"Stooq daily closes for {len(symbols)} instruments")

    print(f"\nRetrieved {len(prices)} sessions x {prices.shape[1]} instruments")
    print(f"  range: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
    print(f"  saved: {data.DATA_DIR / 'prices.csv'}")
    print("\nNow run:  python scripts/run_daily.py --real-data")


if __name__ == "__main__":
    main()

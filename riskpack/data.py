"""
Market data: retrieval, caching, and returns.

Live source is Stooq, which serves daily OHLC as plain CSV with no API key and
no registration. That choice is deliberate — a portfolio project that needs a
paid key is a project nobody else can run.

If the real feed is unavailable the pipeline falls back to a synthetic
generator (`scripts/make_dev_data.py`) and says so loudly in every output. A
risk number whose provenance is unclear is worse than no number.
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

STOOQ_URL = "https://stooq.com/q/d/l/?s={symbol}&i=d"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TIMEOUT = 30
MAX_RETRIES = 3

# EWMA decay. 0.94 is the RiskMetrics convention for daily data: it puts ~6%
# weight on the newest observation and gives a half-life of roughly 11 days.
EWMA_LAMBDA = 0.94


def _fetch_one(symbol: str) -> pd.Series | None:
    url = STOOQ_URL.format(symbol=symbol.lower())
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text), parse_dates=["Date"])
            if df.empty or "Close" not in df.columns:
                log.warning("No data returned for %s", symbol)
                return None
            return df.set_index("Date")["Close"].rename(symbol).sort_index()
        except Exception as err:  # noqa: BLE001
            log.warning("Fetch failed for %s (%s), retry %d", symbol, err, attempt + 1)
            time.sleep(2 ** attempt)
    return None


# --- data provenance -------------------------------------------------------
# Whether a price file is real or synthetic is a property OF THE FILE, recorded
# when it is written. It is not something the user asserts at run time.
#
# The original design took a --real-data flag on trust. That let a synthetic
# dataset be published in a pack labelled "real market data" - the exact class
# of silent mislabelling this project exists to prevent. Provenance is now
# written alongside the data and verified before publication.

PROVENANCE_FILE = "prices.meta.json"


def write_provenance(source: str, detail: str = "") -> None:
    """Record where a price file came from. Called by whatever wrote it."""
    import json
    from datetime import datetime

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / PROVENANCE_FILE).write_text(json.dumps({
        "source": source,                 # "real" | "synthetic"
        "detail": detail,
        "written_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))


def read_provenance() -> dict[str, str]:
    """
    Provenance of the current price file.

    An absent marker returns "unknown" rather than assuming either way -
    silence is not evidence of being real.
    """
    import json

    p = DATA_DIR / PROVENANCE_FILE
    if not p.exists():
        return {"source": "unknown", "detail": "no provenance marker found"}
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return {"source": "unknown", "detail": "provenance marker unreadable"}


def fetch_prices(symbols: list[str], use_cache: bool = False) -> pd.DataFrame:
    """
    Daily closes for a list of symbols.

    `use_cache` defaults to False. A script named "fetch" that quietly returns
    a stale local file - possibly a synthetic one - is a trap, and it is the
    bug that produced a pack labelled real from generated data.
    """
    cache = DATA_DIR / "prices.csv"
    if use_cache and cache.exists():
        prov = read_provenance()
        log.info("Loading cached prices from %s (source: %s)", cache, prov["source"])
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    series = []
    for s in symbols:
        px = _fetch_one(s)
        if px is not None:
            series.append(px)
            log.info("  %s: %d observations", s, len(px))

    if not series:
        raise RuntimeError(
            "No market data retrieved. Run scripts/make_dev_data.py to generate "
            "a synthetic development set, or check connectivity."
        )

    prices = pd.concat(series, axis=1).dropna(how="all")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache)
    log.info("Cached %d rows x %d instruments", *prices.shape)
    return prices


def load_prices(path: Path | None = None) -> pd.DataFrame:
    """Cache-only read. Used by the daily job so it never blocks on the network."""
    p = path or (DATA_DIR / "prices.csv")
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Run scripts/fetch_data.py for real market data, "
            f"or scripts/make_dev_data.py for a synthetic set."
        )
    return pd.read_csv(p, index_col=0, parse_dates=True)


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Daily log returns.

    Log rather than simple returns because they aggregate additively across
    time, which is what makes square-root-of-time scaling and multi-day
    compounding behave. Over one day the difference is small; over a 10-day
    stress window it is not.
    """
    return np.log(prices / prices.shift(1)).dropna(how="all")


def ewma_volatility(returns: pd.Series, lam: float = EWMA_LAMBDA) -> float:
    """
    Exponentially weighted volatility, RiskMetrics style.

        sigma2_t = lambda * sigma2_{t-1} + (1 - lambda) * r^2_{t-1}

    Preferred over a simple rolling standard deviation because it responds to
    regime change instead of carrying a large shock at constant weight until it
    abruptly drops out of the window — the "ghost feature" that makes rolling
    vol jump for no market reason.
    """
    r = returns.dropna().to_numpy()
    if len(r) < 2:
        return float("nan")
    var = float(np.var(r[:20])) if len(r) >= 20 else float(np.var(r))
    for x in r:
        var = lam * var + (1 - lam) * x * x
    return float(np.sqrt(var))


def annualise(daily_vol: float, trading_days: int = 252) -> float:
    return daily_vol * np.sqrt(trading_days)


def summary_statistics(returns: pd.DataFrame) -> pd.DataFrame:
    """Per-instrument descriptive stats for the pack."""
    out = pd.DataFrame({
        "observations": returns.count(),
        "mean_daily": returns.mean(),
        "vol_daily": returns.std(ddof=1),
        "vol_annual": returns.std(ddof=1) * np.sqrt(252),
        "ewma_vol_daily": [ewma_volatility(returns[c]) for c in returns.columns],
        "skew": returns.skew(),
        "excess_kurtosis": returns.kurtosis(),
        "min": returns.min(),
        "max": returns.max(),
    })
    # Excess kurtosis > 0 means fatter tails than a normal distribution. This
    # column is the empirical justification for preferring historical VaR over
    # parametric, so it belongs in the pack rather than in a footnote.
    return out

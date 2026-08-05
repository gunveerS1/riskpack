"""
Stress testing.

VaR answers "what happens on a bad day drawn from the recent distribution".
Stress testing answers "what happens when the distribution stops applying".
Regulators require both because they fail in different ways: VaR is blind to
events absent from its window, and stress scenarios are arbitrary without it.

Two families implemented:

  Historical replay  - apply the actual worst observed window to today's book.
                       Defensible because it happened; limited to what is in
                       the sample.

  Hypothetical shock - apply a defined shock vector (equity -30%, rates +200bp).
                       Not constrained by history, but every number is a
                       judgment call, so the assumptions are stated in config
                       rather than buried in code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class StressResult:
    scenario: str
    kind: str                    # historical | hypothetical
    portfolio_pnl_pct: float     # negative = loss
    portfolio_pnl_amount: float | None
    worst_instrument: str
    worst_instrument_pnl_pct: float
    description: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def historical_worst_window(
    returns: pd.DataFrame,
    weights: pd.Series,
    window_days: int = 10,
    portfolio_value: float | None = None,
) -> StressResult:
    """
    Worst cumulative loss over any rolling window in the sample.

    Uses cumulative compounded return rather than a sum of daily returns -
    over a 10-day window the difference is material, and summing log returns
    then treating the result as simple is a common and quiet error.
    """
    clean = returns.dropna()
    aligned = weights.reindex(clean.columns)
    port = (clean * aligned).sum(axis=1)

    cum = (1 + port).rolling(window_days).apply(np.prod, raw=True) - 1
    if cum.dropna().empty:
        raise ValueError("Not enough history for the requested stress window")

    worst_end = cum.idxmin()
    worst_val = float(cum.min())
    end_pos = clean.index.get_loc(worst_end)
    start_pos = max(0, end_pos - window_days + 1)
    win = clean.iloc[start_pos:end_pos + 1]

    inst_cum = (1 + win).prod() - 1
    worst_inst = str(inst_cum.idxmin())

    return StressResult(
        scenario=f"Worst {window_days}-day historical window",
        kind="historical",
        portfolio_pnl_pct=worst_val,
        portfolio_pnl_amount=worst_val * portfolio_value if portfolio_value else None,
        worst_instrument=worst_inst,
        worst_instrument_pnl_pct=float(inst_cum.min()),
        description=(
            f"Replay of {win.index[0]:%Y-%m-%d} to {worst_end:%Y-%m-%d}, "
            f"the worst {window_days}-session stretch in the sample."
        ),
    )


def hypothetical_shock(
    name: str,
    shocks: dict[str, float],
    weights: pd.Series,
    default_shock: float = 0.0,
    portfolio_value: float | None = None,
    description: str = "",
) -> StressResult:
    """
    Apply a named shock vector.

    Instruments absent from the shock map receive `default_shock`. Being
    explicit about that default matters: silently treating unshocked positions
    as unchanged understates a broad-based selloff.
    """
    applied = {inst: shocks.get(inst, default_shock) for inst in weights.index}
    s = pd.Series(applied).reindex(weights.index)
    pnl = float((weights * s).sum())
    worst = str(s.idxmin())

    return StressResult(
        scenario=name,
        kind="hypothetical",
        portfolio_pnl_pct=pnl,
        portfolio_pnl_amount=pnl * portfolio_value if portfolio_value else None,
        worst_instrument=worst,
        worst_instrument_pnl_pct=float(s.min()),
        description=description or f"Hypothetical shock: {name}",
    )


def run_suite(
    returns: pd.DataFrame,
    weights: pd.Series,
    scenarios: list[dict[str, Any]],
    portfolio_value: float | None = None,
) -> list[StressResult]:
    """Run every configured scenario and return them worst-first."""
    out: list[StressResult] = []

    for sc in scenarios:
        kind = sc.get("kind", "hypothetical")
        try:
            if kind == "historical":
                out.append(historical_worst_window(
                    returns, weights,
                    window_days=int(sc.get("window_days", 10)),
                    portfolio_value=portfolio_value,
                ))
            else:
                out.append(hypothetical_shock(
                    sc["name"], sc.get("shocks", {}), weights,
                    default_shock=float(sc.get("default_shock", 0.0)),
                    portfolio_value=portfolio_value,
                    description=sc.get("description", ""),
                ))
        except Exception as err:  # noqa: BLE001 - one bad scenario shouldn't kill the pack
            log.error("Scenario %s failed: %s", sc.get("name", kind), err)

    return sorted(out, key=lambda r: r.portfolio_pnl_pct)

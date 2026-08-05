"""
Data quality controls.

This module runs BEFORE any risk number is calculated, and that ordering is the
whole point.

A market risk system consumes a price feed. If that feed degrades — a instrument
stops updating, a price arrives as zero, a decimal point moves — the risk
engine does not fail loudly. It fails *quietly*, and in the most dangerous
possible direction:

    A stale price produces zero return.
    Zero returns reduce measured volatility.
    Lower volatility reduces VaR.
    Lower VaR means no limit breach fires.

So a broken feed makes the book look SAFER. Nothing alerts, the pack publishes,
and the number that reaches the risk committee is wrong in the reassuring
direction. That is why controls run first and why a failed control blocks
publication rather than footnoting it.

Each check returns a QAResult with a pass/fail status and enough detail to
investigate. The full set is written to an attestation log, which is what an
auditor asks for when they want evidence the control actually ran on a given
date rather than a claim that it exists.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# A price that hasn't moved for this many consecutive sessions is treated as
# stale. Three is deliberately tight: for liquid instruments even two identical
# closes is unusual, and the cost of a false positive (someone checks) is far
# lower than the cost of a false negative (understated risk).
STALE_THRESHOLD_DAYS = 3

# Daily log return beyond this is flagged for review rather than dropped.
# 20% moves happen; fat-finger decimal errors also look like 20% moves.
OUTLIER_RETURN_THRESHOLD = 0.20

SEVERITY_ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}


@dataclass
class QAResult:
    check: str
    status: str                      # PASS | WARN | FAIL
    message: str
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_missing_prices(prices: pd.DataFrame) -> QAResult:
    """Any NaN in the price matrix. Gaps break return calculation silently."""
    missing = prices.isna().sum()
    total = int(missing.sum())
    if total == 0:
        return QAResult("missing_prices", "PASS", "No missing prices")
    worst = missing[missing > 0].sort_values(ascending=False)
    return QAResult(
        "missing_prices",
        "FAIL" if total > len(prices) * 0.02 else "WARN",
        f"{total} missing price points across {len(worst)} instruments",
        {"by_instrument": worst.astype(int).to_dict()},
    )


def check_stale_prices(
    prices: pd.DataFrame, threshold: int = STALE_THRESHOLD_DAYS
) -> QAResult:
    """
    Consecutive identical closes.

    The most dangerous failure in the pipeline, because its effect on the risk
    numbers is downward. See the module docstring.
    """
    stale: dict[str, int] = {}
    for col in prices.columns:
        s = prices[col].dropna()
        if s.empty:
            continue
        # Count the length of the final run of identical values.
        unchanged = (s.diff().abs() < 1e-12).astype(int)
        run = 0
        for v in unchanged.iloc[::-1]:
            if v:
                run += 1
            else:
                break
        if run >= threshold:
            stale[col] = int(run)

    if not stale:
        return QAResult("stale_prices", "PASS", "No stale price series")
    return QAResult(
        "stale_prices",
        "FAIL",
        f"{len(stale)} instrument(s) unchanged for >= {threshold} sessions - "
        f"volatility and VaR are understated until resolved",
        {"stale_runs": stale},
    )


def check_zero_or_negative(prices: pd.DataFrame) -> QAResult:
    """Prices must be strictly positive; log returns are undefined otherwise."""
    bad = {c: int((prices[c] <= 0).sum()) for c in prices.columns}
    bad = {c: n for c, n in bad.items() if n}
    if not bad:
        return QAResult("non_positive_prices", "PASS", "All prices positive")
    return QAResult(
        "non_positive_prices", "FAIL",
        f"Non-positive prices in {len(bad)} instrument(s)", {"counts": bad},
    )


def check_return_outliers(
    returns: pd.DataFrame, threshold: float = OUTLIER_RETURN_THRESHOLD
) -> QAResult:
    """
    Extreme daily moves.

    Deliberately a WARN, not a FAIL. Real markets produce 20% days, and a
    control that suppresses genuine tail events is worse than no control -
    it removes exactly the observations the risk model most needs to see.
    Flag for human review; never auto-drop.
    """
    hits: dict[str, list[str]] = {}
    for col in returns.columns:
        s = returns[col].dropna()
        ex = s[s.abs() > threshold]
        if not ex.empty:
            hits[col] = [f"{d:%Y-%m-%d}: {v:+.1%}" for d, v in ex.items()][:5]
    if not hits:
        return QAResult("return_outliers", "PASS", "No returns beyond threshold")
    return QAResult(
        "return_outliers", "WARN",
        f"{sum(len(v) for v in hits.values())} return(s) beyond "
        f"{threshold:.0%} - review, do not auto-exclude",
        {"examples": hits},
    )


def check_history_sufficiency(prices: pd.DataFrame, required: int) -> QAResult:
    """Historical VaR needs enough observations to have a meaningful tail."""
    n = len(prices)
    if n >= required:
        return QAResult(
            "history_sufficiency", "PASS",
            f"{n} sessions available (>= {required} required)",
            {"observations": n},
        )
    return QAResult(
        "history_sufficiency", "FAIL",
        f"Only {n} sessions; historical VaR at this confidence needs {required}",
        {"observations": n, "required": required},
    )


def check_weights(weights: pd.Series) -> QAResult:
    """Portfolio weights must reconcile to 100%. A basic completeness control."""
    total = float(weights.sum())
    if abs(total - 1.0) < 1e-6:
        return QAResult("weight_reconciliation", "PASS", "Weights sum to 100.00%")
    return QAResult(
        "weight_reconciliation",
        "FAIL" if abs(total - 1.0) > 0.005 else "WARN",
        f"Portfolio weights sum to {total:.4%}, expected 100%",
        {"total": total, "difference": total - 1.0},
    )


@dataclass
class QAReport:
    as_of: date
    results: list[QAResult]

    @property
    def status(self) -> str:
        return max((r.status for r in self.results), key=lambda s: SEVERITY_ORDER[s])

    @property
    def publishable(self) -> bool:
        """A FAIL blocks publication. This is the point of a control."""
        return self.status != "FAIL"

    def failures(self) -> list[QAResult]:
        return [r for r in self.results if r.status == "FAIL"]

    def warnings(self) -> list[QAResult]:
        return [r for r in self.results if r.status == "WARN"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of.isoformat(),
            "overall_status": self.status,
            "publishable": self.publishable,
            "n_checks": len(self.results),
            "n_pass": sum(r.status == "PASS" for r in self.results),
            "n_warn": len(self.warnings()),
            "n_fail": len(self.failures()),
            "results": [r.as_dict() for r in self.results],
        }


def run_all(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    weights: pd.Series,
    as_of: date,
    min_history: int = 250,
) -> QAReport:
    """Run the full control suite in the order a middle office would."""
    results = [
        check_missing_prices(prices),
        check_zero_or_negative(prices),
        check_stale_prices(prices),
        check_return_outliers(returns),
        check_history_sufficiency(prices, min_history),
        check_weights(weights),
    ]
    report = QAReport(as_of=as_of, results=results)
    log.info(
        "QA: %s (%d pass, %d warn, %d fail)",
        report.status, sum(r.status == "PASS" for r in results),
        len(report.warnings()), len(report.failures()),
    )
    return report

"""
Limit monitoring, breach detection and escalation.

A limit framework is a governance object, not a calculation. Two design
decisions here reflect that.

**Warning thresholds exist.** A limit that only tells you once it is breached
is a smoke alarm in a burnt building. Each limit carries a utilisation warning
level (default 80%) so a desk can act before the breach, and so the pack can
distinguish "approaching" from "in breach".

**Escalation is data, not a footnote.** Each breach carries a severity and a
named escalation level. Who gets told is a property of the limit, defined in
config and versioned, rather than something a person decides in the moment
under pressure. That is the difference between a control and a habit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict, field
from datetime import date
from typing import Any, Literal

import pandas as pd

log = logging.getLogger(__name__)

WARNING_UTILISATION = 0.80

Status = Literal["OK", "WARNING", "BREACH"]


@dataclass
class Limit:
    limit_id: str
    name: str
    metric: str                # what it measures, e.g. "var_99_1d"
    threshold: float
    unit: str = "fraction"     # fraction | amount | count
    scope: str = "portfolio"   # portfolio | instrument | sector
    escalation: str = "Risk Manager"
    warning_utilisation: float = WARNING_UTILISATION

    def evaluate(self, value: float, subject: str | None = None) -> "LimitCheck":
        utilisation = value / self.threshold if self.threshold else float("inf")
        if utilisation > 1.0:
            status: Status = "BREACH"
        elif utilisation >= self.warning_utilisation:
            status = "WARNING"
        else:
            status = "OK"
        return LimitCheck(
            limit_id=self.limit_id,
            name=self.name,
            metric=self.metric,
            subject=subject or self.scope,
            value=value,
            threshold=self.threshold,
            utilisation=utilisation,
            status=status,
            escalation=self.escalation if status == "BREACH" else "",
            unit=self.unit,
        )


@dataclass
class LimitCheck:
    limit_id: str
    name: str
    metric: str
    subject: str
    value: float
    threshold: float
    utilisation: float
    status: Status
    escalation: str
    unit: str

    @property
    def headroom(self) -> float:
        return self.threshold - self.value

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["headroom"] = self.headroom
        return d

    def describe(self) -> str:
        pct = f"{self.utilisation:.0%}"
        if self.status == "BREACH":
            return (
                f"BREACH — {self.name}: {self._fmt(self.value)} against a limit of "
                f"{self._fmt(self.threshold)} ({pct} utilised). "
                f"Escalate to {self.escalation}."
            )
        if self.status == "WARNING":
            return (
                f"WARNING — {self.name} at {pct} of limit "
                f"({self._fmt(self.value)} of {self._fmt(self.threshold)})."
            )
        return f"OK — {self.name} at {pct} of limit."

    def _fmt(self, v: float) -> str:
        if self.unit == "fraction":
            return f"{v:.2%}"
        if self.unit == "amount":
            return f"{v:,.0f}"
        return f"{v:g}"


@dataclass
class LimitReport:
    as_of: date
    checks: list[LimitCheck] = field(default_factory=list)

    @property
    def breaches(self) -> list[LimitCheck]:
        return [c for c in self.checks if c.status == "BREACH"]

    @property
    def warnings(self) -> list[LimitCheck]:
        return [c for c in self.checks if c.status == "WARNING"]

    @property
    def status(self) -> Status:
        if self.breaches:
            return "BREACH"
        if self.warnings:
            return "WARNING"
        return "OK"

    def as_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of.isoformat(),
            "overall_status": self.status,
            "n_limits": len(self.checks),
            "n_breaches": len(self.breaches),
            "n_warnings": len(self.warnings),
            "checks": [c.as_dict() for c in self.checks],
        }

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([c.as_dict() for c in self.checks])


def load_limits(config: list[dict[str, Any]]) -> list[Limit]:
    return [Limit(**c) for c in config]


def evaluate_all(
    limits: list[Limit],
    metrics: dict[str, float],
    as_of: date,
    per_instrument: dict[str, dict[str, float]] | None = None,
) -> LimitReport:
    """
    Evaluate every configured limit against current metrics.

    `metrics` holds portfolio-level values keyed by metric name.
    `per_instrument` holds {instrument: {metric: value}} for instrument-scoped
    limits such as single-name concentration.
    """
    checks: list[LimitCheck] = []

    for lim in limits:
        if lim.scope == "portfolio":
            if lim.metric not in metrics:
                log.warning("Metric %s not available for limit %s", lim.metric, lim.limit_id)
                continue
            checks.append(lim.evaluate(metrics[lim.metric]))
        else:
            if not per_instrument:
                continue
            for name, vals in per_instrument.items():
                if lim.metric in vals:
                    checks.append(lim.evaluate(vals[lim.metric], subject=name))

    report = LimitReport(as_of=as_of, checks=checks)
    if report.breaches:
        for b in report.breaches:
            log.warning(b.describe())
    return report

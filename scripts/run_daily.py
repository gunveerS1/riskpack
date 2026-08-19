"""
The daily BAU job.

    python scripts/run_daily.py

Runs the full pipeline in the order a middle office does:

    load prices -> compute returns -> RUN CONTROLS -> risk metrics
    -> limits -> backtest -> stress -> publish pack

Controls sit before the risk calculation on purpose. If a control fails the
pack is still produced, but marked unpublishable and the process exits non-zero
so a scheduler treats it as a failed run rather than a successful one.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from riskpack import backtest, data, limits as lim_mod, quality, report, stress, var  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("riskpack")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--portfolio", default=str(ROOT / "config" / "portfolio.yaml"))
    ap.add_argument("--limits", default=str(ROOT / "config" / "limits.yaml"))
    ap.add_argument("--prices", default=None)
    ap.add_argument("--out", default=str(ROOT / "output"))
    ap.add_argument("--real-data", action="store_true",
                    help="Assert the price file is real market data, not synthetic")
    ap.add_argument("--skip-backtest", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")

    cfg = yaml.safe_load(Path(args.portfolio).read_text())
    lim_cfg = yaml.safe_load(Path(args.limits).read_text())

    pf, rk = cfg["portfolio"], cfg["risk"]
    weights = pd.Series(pf["holdings"], dtype=float)
    pv = float(pf["market_value"])

    # --- load and prepare -------------------------------------------------
    prov = data.read_provenance()
    if args.real_data and prov["source"] != "real":
        log.error("--real-data asserted but the price file is %s (%s)",
                  prov["source"], prov.get("detail", ""))
        log.error("Run scripts/fetch_data.py to download real market data.")
        return 3
    if not args.real_data and prov["source"] == "real":
        log.info("Real market data detected; pass --real-data to label the pack accordingly.")

    prices = data.load_prices(Path(args.prices) if args.prices else None)
    prices = prices[[c for c in weights.index if c in prices.columns]]
    missing = set(weights.index) - set(prices.columns)
    if missing:
        log.error("No price data for: %s", sorted(missing))
        return 2

    lookback = int(rk["lookback_days"])
    returns = data.log_returns(prices)
    recent = returns.tail(lookback)
    as_of = prices.index[-1].date()

    # --- controls FIRST ---------------------------------------------------
    qa = quality.run_all(
        prices.tail(lookback + 1), recent, weights, as_of,
        min_history=int(cfg["quality"]["min_history"]),
    )
    if not qa.publishable:
        log.error("CONTROL FAILURE — pack will be marked unpublishable")
        for f in qa.failures():
            log.error("  %s: %s", f.check, f.message)

    # --- risk metrics -----------------------------------------------------
    conf, horizon = float(rk["confidence"]), int(rk["horizon_days"])
    var_results = var.compute_all(recent, weights, conf, horizon, portfolio_value=pv)
    component = var.component_var(recent, weights, conf, portfolio_value=pv)
    stats = data.summary_statistics(recent)

    port = var.portfolio_returns(recent, weights)
    vol_annual = data.annualise(float(port.std(ddof=1)))

    stress_results = stress.run_suite(
        returns, weights, cfg["stress_scenarios"], portfolio_value=pv)
    worst_stress = abs(min(s.portfolio_pnl_pct for s in stress_results)) if stress_results else 0.0

    # --- limits -----------------------------------------------------------
    metrics = {
        "var_99_1d": var_results["historical"].var,
        "es_99_1d": var_results["historical"].expected_shortfall,
        "vol_annual": vol_annual,
        "worst_stress_loss": worst_stress,
    }
    per_instrument = {
        inst: {"pct_of_var": float(row.pct_of_var), "weight": float(row.weight)}
        for inst, row in component.iterrows()
    }
    limit_report = lim_mod.evaluate_all(
        lim_mod.load_limits(lim_cfg["limits"]), metrics, as_of, per_instrument)

    # --- backtest ---------------------------------------------------------
    backtests = []
    if not args.skip_backtest:
        full_port = var.portfolio_returns(returns, weights)
        bt_cfg = cfg["backtest"]
        for name, fn in [
            ("historical", lambda tr, c: var.historical_var(tr, c).var),
            ("parametric", lambda tr, c: var.parametric_var(tr, c).var),
        ]:
            try:
                backtests.append(backtest.rolling_backtest(
                    full_port, fn, window=int(bt_cfg["window"]),
                    confidence=float(bt_cfg["confidence"]), method_name=name))
            except ValueError as err:
                log.warning("Backtest skipped for %s: %s", name, err)

    # --- publish ----------------------------------------------------------
    ctx = {
        "as_of": as_of,
        "portfolio_name": pf["name"],
        "currency": pf["base_currency"],
        "portfolio_value": pv,
        "confidence": conf,
        "horizon": horizon,
        "lookback": lookback,
        "is_real_data": args.real_data and prov["source"] == "real",
        "data_source": prov["source"],
        "qa": qa,
        "limits": limit_report,
        "var": var_results,
        "backtests": backtests,
        "stress": stress_results,
        "component": component,
        "stats": stats,
    }
    html, xlsx = report.generate(ctx, Path(args.out))

    print("\n" + "=" * 66)
    print(f"  RISK PACK — {as_of:%d %b %Y} — {pf['name']}")
    print("=" * 66)
    print(f"  Controls         {qa.status}  ({len(qa.failures())} fail, {len(qa.warnings())} warn)")
    print(f"  Publishable      {'YES' if qa.publishable else 'NO — controls failed'}")
    print(f"  Limits           {limit_report.status}  "
          f"({len(limit_report.breaches)} breach, {len(limit_report.warnings)} warning)")
    print(f"  VaR 99% 1d       {var_results['historical'].var:.3%}  "
          f"({var_results['historical'].var_amount:,.0f} {pf['base_currency']})")
    print(f"  ES  99% 1d       {var_results['historical'].expected_shortfall:.3%}")
    print(f"  Worst stress     {min(s.portfolio_pnl_pct for s in stress_results):+.2%}")
    for b in backtests:
        print(f"  Backtest {b.method:<11} {b.n_breaches} breaches vs "
              f"{b.expected_breaches:.1f} expected — {b.basel_zone}")
    for c in limit_report.breaches:
        print(f"  ! {c.describe()}")
    print(f"\n  HTML   {html}")
    print(f"  Excel  {xlsx}")
    print("=" * 66)

    return 0 if qa.publishable else 1


if __name__ == "__main__":
    raise SystemExit(main())

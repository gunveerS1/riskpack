"""
Risk pack generation — HTML and Excel.

Both formats, deliberately. A middle office publishes to two audiences: a pack
that gets read on screen and in meetings, and a workbook that gets picked apart
cell by cell. Producing only one of them is not how the function actually works.

Report design follows one rule: **the reader must see the exceptions first.**
Control status and breaches sit above the analytics, because a pack whose
failures are on page four is a pack whose failures get missed.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

STATUS_COLOUR = {
    "PASS": "#2f9e6b", "OK": "#2f9e6b", "GREEN": "#2f9e6b",
    "WARN": "#c9821a", "WARNING": "#c9821a", "AMBER": "#c9821a",
    "FAIL": "#c0392b", "BREACH": "#c0392b", "RED": "#c0392b",
}


def _pct(x: float | None, dp: int = 2) -> str:
    return "—" if x is None else f"{x:.{dp}%}"


def _amt(x: float | None) -> str:
    return "—" if x is None else f"{x:,.0f}"


def _badge(status: str) -> str:
    c = STATUS_COLOUR.get(status, "#666")
    return (f'<span style="background:{c};color:#fff;padding:2px 9px;'
            f'border-radius:99px;font-size:11px;font-weight:700">{status}</span>')


def build_html(ctx: dict[str, Any]) -> str:
    qa = ctx["qa"]
    lim = ctx["limits"]
    vars_ = ctx["var"]
    bt = ctx["backtests"]
    stress = ctx["stress"]
    comp = ctx["component"]
    stats = ctx["stats"]
    pv = ctx["portfolio_value"]

    synth_banner = ""
    if not ctx.get("is_real_data", False):
        synth_banner = (
            '<div class="banner">SYNTHETIC DEVELOPMENT DATA — figures in this pack '
            'are generated, not market observed. Run <code>scripts/fetch_data.py</code> '
            'for real market data.</div>'
        )

    block_banner = ""
    if not qa.publishable:
        block_banner = (
            '<div class="banner err">PUBLICATION BLOCKED — one or more data quality '
            'controls failed. Risk figures below are shown for investigation only and '
            'must not be distributed or used for limit decisions.</div>'
        )

    qa_rows = "".join(
        f"<tr><td>{r.check}</td><td>{_badge(r.status)}</td><td>{r.message}</td></tr>"
        for r in qa.results
    )

    lim_rows = "".join(
        f"<tr><td>{c.limit_id}</td><td>{c.name}</td><td>{c.subject}</td>"
        f"<td class='n'>{c._fmt(c.value)}</td><td class='n'>{c._fmt(c.threshold)}</td>"
        f"<td class='n'>{c.utilisation:.0%}</td><td>{_badge(c.status)}</td>"
        f"<td>{c.escalation or '—'}</td></tr>"
        for c in sorted(lim.checks, key=lambda x: -x.utilisation)
    )

    var_rows = "".join(
        f"<tr><td>{v.method.replace('_',' ').title()}</td>"
        f"<td class='n'>{_pct(v.var)}</td><td class='n'>{_amt(v.var_amount)}</td>"
        f"<td class='n'>{_pct(v.expected_shortfall)}</td>"
        f"<td class='n'>{_amt(v.es_amount)}</td></tr>"
        for v in vars_.values()
    )

    bt_rows = "".join(
        f"<tr><td>{b.method}</td><td class='n'>{b.n_observations}</td>"
        f"<td class='n'>{b.n_breaches}</td><td class='n'>{b.expected_breaches}</td>"
        f"<td class='n'>{b.breach_rate:.2%}</td><td class='n'>{b.kupiec_pvalue}</td>"
        f"<td>{_badge(b.basel_zone)}</td><td>{b.christoffersen_verdict}</td></tr>"
        for b in bt
    )

    stress_rows = "".join(
        f"<tr><td>{s.scenario}</td><td>{s.kind}</td>"
        f"<td class='n' style='color:{'#c0392b' if s.portfolio_pnl_pct<0 else '#2f9e6b'}'>"
        f"{s.portfolio_pnl_pct:+.2%}</td>"
        f"<td class='n'>{_amt(s.portfolio_pnl_amount)}</td>"
        f"<td>{s.worst_instrument} ({s.worst_instrument_pnl_pct:+.1%})</td></tr>"
        for s in stress
    )

    comp_rows = "".join(
        f"<tr><td>{i}</td><td class='n'>{r['weight']:.1%}</td>"
        f"<td class='n'>{r['component_var']:.3%}</td>"
        f"<td class='n'>{r['pct_of_var']:.1f}%</td></tr>"
        for i, r in comp.iterrows()
    )

    # Bracket access throughout, never attribute access. Several stat names
    # collide with pandas Series methods - r.skew, r.min and r.max return the
    # METHOD, not the value, and the failure surfaces as an obscure formatting
    # error rather than anything that points at the cause.
    stats_rows = "".join(
        f"<tr><td>{i}</td><td class='n'>{r['vol_annual']:.1%}</td>"
        f"<td class='n'>{r['ewma_vol_daily']:.3%}</td><td class='n'>{r['skew']:+.2f}</td>"
        f"<td class='n'>{r['excess_kurtosis']:+.1f}</td>"
        f"<td class='n'>{r['min']:.1%}</td><td class='n'>{r['max']:.1%}</td></tr>"
        for i, r in stats.iterrows()
    )

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Risk Pack — {ctx['as_of']:%d %b %Y}</title><style>
body{{font:13px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
color:#1a1f26;background:#f5f7f9;margin:0;padding:22px}}
.wrap{{max-width:1120px;margin:0 auto}}
header{{background:#12263f;color:#fff;padding:20px 24px;border-radius:10px 10px 0 0}}
header h1{{margin:0;font-size:21px}} header p{{margin:4px 0 0;opacity:.8;font-size:12.5px}}
.status-bar{{display:flex;gap:26px;background:#1b3557;color:#fff;padding:12px 24px;font-size:12.5px}}
.status-bar div span{{opacity:.65;margin-right:6px}}
main{{background:#fff;padding:4px 24px 26px;border-radius:0 0 10px 10px;
box-shadow:0 1px 3px rgba(0,0,0,.08)}}
h2{{font-size:14px;text-transform:uppercase;letter-spacing:.5px;color:#12263f;
margin:26px 0 9px;padding-bottom:5px;border-bottom:2px solid #12263f}}
h2:first-of-type{{margin-top:20px}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:6px}}
th{{background:#eef2f6;text-align:left;padding:7px 9px;font-size:11.5px;
color:#4a5866;border-bottom:1px solid #d8e0e8}}
td{{padding:7px 9px;border-bottom:1px solid #eef2f6;vertical-align:top}}
td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums}}
tr:hover td{{background:#fafbfc}}
.banner{{background:#fff4e0;border-left:4px solid #c9821a;padding:11px 15px;
margin:16px 0;font-size:12.5px;border-radius:0 6px 6px 0}}
.banner.err{{background:#fdeeec;border-left-color:#c0392b}}
.note{{color:#66727f;font-size:11.5px;margin:4px 0 0}}
footer{{margin-top:24px;color:#8894a0;font-size:11px;text-align:center}}
</style></head><body><div class="wrap">
<header>
  <h1>Daily Market Risk Pack</h1>
  <p>{ctx['portfolio_name']} &middot; {ctx['as_of']:%A, %d %B %Y} &middot;
     Market value {_amt(pv)} {ctx['currency']}</p>
</header>
<div class="status-bar">
  <div><span>Controls</span>{_badge(qa.status)}</div>
  <div><span>Limits</span>{_badge(lim.status)}</div>
  <div><span>Breaches</span>{len(lim.breaches)}</div>
  <div><span>Warnings</span>{len(lim.warnings)}</div>
  <div><span>Publishable</span>{_badge('PASS' if qa.publishable else 'FAIL')}</div>
</div>
<main>
{synth_banner}{block_banner}

<h2>1. Data Quality Controls</h2>
<p class="note">Controls run before any risk figure is calculated. A FAIL blocks publication.</p>
<table><tr><th>Control</th><th>Status</th><th>Detail</th></tr>{qa_rows}</table>

<h2>2. Limit Utilisation &amp; Breaches</h2>
<table><tr><th>ID</th><th>Limit</th><th>Scope</th><th class="n">Current</th>
<th class="n">Threshold</th><th class="n">Utilisation</th><th>Status</th><th>Escalate to</th></tr>
{lim_rows}</table>

<h2>3. Value at Risk &amp; Expected Shortfall</h2>
<p class="note">{ctx['confidence']:.0%} confidence, {ctx['horizon']}-day horizon,
{ctx['lookback']}-session lookback. Losses shown positive.</p>
<table><tr><th>Method</th><th class="n">VaR %</th><th class="n">VaR {ctx['currency']}</th>
<th class="n">ES %</th><th class="n">ES {ctx['currency']}</th></tr>{var_rows}</table>

<h2>4. Model Backtesting</h2>
<p class="note">Walk-forward. Kupiec tests breach count; Christoffersen tests whether
breaches cluster. Both matter — a model can pass one and fail the other.</p>
<table><tr><th>Model</th><th class="n">Obs</th><th class="n">Breaches</th>
<th class="n">Expected</th><th class="n">Rate</th><th class="n">Kupiec p</th>
<th>Basel zone</th><th>Independence</th></tr>{bt_rows}</table>

<h2>5. Stress Testing</h2>
<table><tr><th>Scenario</th><th>Type</th><th class="n">P&amp;L %</th>
<th class="n">P&amp;L {ctx['currency']}</th><th>Worst instrument</th></tr>{stress_rows}</table>

<h2>6. VaR Attribution by Position</h2>
<p class="note">Component VaR sums to total portfolio VaR, so it answers which
position is consuming the risk budget.</p>
<table><tr><th>Instrument</th><th class="n">Weight</th><th class="n">Component VaR</th>
<th class="n">% of total</th></tr>{comp_rows}</table>

<h2>7. Instrument Statistics</h2>
<p class="note">Excess kurtosis above zero means fatter tails than a normal
distribution — the empirical case for preferring historical over parametric VaR.</p>
<table><tr><th>Instrument</th><th class="n">Annual vol</th><th class="n">EWMA daily</th>
<th class="n">Skew</th><th class="n">Excess kurt</th><th class="n">Min</th>
<th class="n">Max</th></tr>{stats_rows}</table>

<footer>Generated {datetime.now():%Y-%m-%d %H:%M} by RiskPack &middot;
Portfolio project — not investment advice, not a production risk system.</footer>
</main></div></body></html>"""


def write_excel(ctx: dict[str, Any], path: Path) -> None:
    """
    Excel workbook, one tab per section.

    Risk functions live in Excel; a pack that can't be interrogated in a
    spreadsheet doesn't get used.
    """
    qa, lim = ctx["qa"], ctx["limits"]

    summary = pd.DataFrame([
        ("Portfolio", ctx["portfolio_name"]),
        ("As of", f"{ctx['as_of']:%Y-%m-%d}"),
        ("Market value", ctx["portfolio_value"]),
        ("Data source", "Real market data" if ctx.get("is_real_data") else "SYNTHETIC"),
        ("Control status", qa.status),
        ("Publishable", "YES" if qa.publishable else "NO — controls failed"),
        ("Limit status", lim.status),
        ("Breaches", len(lim.breaches)),
        ("Warnings", len(lim.warnings)),
        ("VaR 99% 1d (historical)", ctx["var"]["historical"].var),
        ("ES 99% 1d (historical)", ctx["var"]["historical"].expected_shortfall),
    ], columns=["Metric", "Value"])

    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        summary.to_excel(xl, sheet_name="Summary", index=False)
        pd.DataFrame([r.as_dict() for r in qa.results]).to_excel(
            xl, sheet_name="Controls", index=False)
        lim.to_frame().to_excel(xl, sheet_name="Limits", index=False)
        pd.DataFrame([v.as_dict() for v in ctx["var"].values()]).to_excel(
            xl, sheet_name="VaR", index=False)
        pd.DataFrame([b.as_dict() for b in ctx["backtests"]]).to_excel(
            xl, sheet_name="Backtest", index=False)
        pd.DataFrame([s.as_dict() for s in ctx["stress"]]).to_excel(
            xl, sheet_name="Stress", index=False)
        ctx["component"].to_excel(xl, sheet_name="VaR Attribution")
        ctx["stats"].to_excel(xl, sheet_name="Instrument Stats")

    log.info("Excel pack written to %s", path)


def generate(ctx: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{ctx['as_of']:%Y%m%d}"
    html_path = out_dir / f"risk_pack_{stamp}.html"
    xlsx_path = out_dir / f"risk_pack_{stamp}.xlsx"

    html_path.write_text(build_html(ctx), encoding="utf-8")
    write_excel(ctx, xlsx_path)
    return html_path, xlsx_path

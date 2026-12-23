# RiskPack — Daily Market Risk Reporting & Limit Monitoring

Produces a daily market risk pack for a multi-asset portfolio: data quality
controls, VaR and Expected Shortfall by three methods, model backtesting, limit
utilisation with breach escalation, and stress testing — published to HTML and
Excel.

Built to mirror what a market risk middle office actually does each morning.

---

## Quick start

```bash
git clone <repo> && cd riskpack
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/make_dev_data.py --days 1500   # synthetic data, works offline
python scripts/run_daily.py                   # generate the pack
pytest -q                                     # 34 tests
```

For real market data (Stooq — free, no API key):

```bash
python scripts/fetch_data.py
python scripts/run_daily.py --real-data
```

Output lands in `output/` as `risk_pack_YYYYMMDD.html` and `.xlsx`.

---

## The pipeline

```
load prices → returns → ►CONTROLS◄ → VaR/ES → limits → backtest → stress → publish
```

**Controls run before the risk calculation, and that ordering is the design.**

A market risk system consumes a price feed. When the feed degrades the engine
doesn't crash — it fails quietly, in the reassuring direction:

```
stale price → zero return → lower measured volatility → lower VaR → no breach fires
```

A broken feed makes the book look *safer*. Nothing alerts, the pack publishes,
and a wrong number reaches the risk committee. So a failed control blocks
publication rather than footnoting itself, and `run_daily.py` exits non-zero so
a scheduler treats it as a failed run.

---

## What I actually found

I built this expecting to show that stale prices suppress VaR. **The data only
partly agreed, and the disagreement is the more interesting result.**

Freezing 6 of 8 price feeds for 10 sessions, measured against a clean run:

| Metric | Change | Why |
| --- | --- | --- |
| EWMA volatility | **−27.4%** | Recency-weighted — recent zero returns dominate |
| Parametric VaR | −3.1% | Full-window standard deviation dilutes 10 stale days |
| Historical VaR | **0.0%** | The 1% quantile is set by the worst 2–3 days in the window; freezing recent prices never touches them |

So the original claim was too broad. **A risk metric's exposure to data-quality
failure depends on its estimator's weighting scheme.** Recency-weighted
estimators (EWMA, short-window vol) are highly vulnerable; long-window
quantile estimators are almost immune.

The practical consequence for a control framework: you cannot write one
data-quality rule and assume it protects every metric. EWMA-driven intraday
limits need tight staleness tolerances; a 250-day historical VaR does not. The
control has to know what it's protecting.

Reproduce it: `python scripts/compare_stale_impact.py` runs both the clean and
frozen scenarios in one shot and prints the table above. To freeze a single
feed and watch the control fire in a real pack, use
`python scripts/make_dev_data.py --inject-stale SPY --stale-days 5` followed by
`run_daily.py`.

---

## Methodology

### VaR — three methods, deliberately

| Method | Assumption | Strength | Weakness |
| --- | --- | --- | --- |
| Historical simulation | None | Keeps real fat tails and skew | Can only produce losses already seen |
| Parametric (var-cov) | Normal returns | Fast, smooth, closed-form ES | Systematically understates tails |
| Monte Carlo | Normal, Cholesky correlation | Scales to large books, non-linear payoffs | Inherits the normality assumption |

They disagree, and the disagreement is informative. On this data (mean excess
kurtosis ≈ 17), historical ES exceeds parametric ES by roughly 5% over the
250-day window the pack uses (1.418% vs 1.352%) — the normality assumption's
cost, measured rather than asserted.

**Sign convention:** VaR and ES are positive numbers representing losses. A VaR
of 0.021 means "expect to lose more than 2.1% on 1 day in 100". There's a test
pinning this, because flipping it produces plausible-looking numbers that are
exactly backwards.

**Why ES as well as VaR.** VaR gives the threshold and says nothing about what
lies beyond it. It is also not sub-additive — a combined portfolio's VaR can
exceed the sum of its parts — so it is not a coherent risk measure. ES is, which
is why Basel's FRTB moved to ES at 97.5%.

### Backtesting

A VaR number is a falsifiable claim; backtesting is what makes it one.

- **Kupiec POF** — is the breach *count* right? Likelihood ratio, χ²(1).
- **Christoffersen** — are breaches *independent*, or do they cluster? A model
  with the right count but all breaches in one week is broken: it fails exactly
  when it matters.
- **Basel traffic light** — Green / Amber / Red on breach count, which drives
  the supervisory capital multiplier.

Walk-forward: each day's VaR uses only prior data. Estimating on the full
sample then testing against it is look-ahead bias and makes any model look
excellent.

**Kupiec alone is not enough**, and this project demonstrates why. On this data
parametric VaR *passes* Kupiec — the breach count is roughly right — while its
ES is ~5% below historical over the 250-day window. Kupiec tests how *often* you breach, never how
*badly*. A model can pass the count test and still be wrong in the way that
costs money.

### Limits

Each limit carries a warning threshold (default 80% utilisation) and a named
escalation path, both in versioned config. A limit that only speaks once
breached gives the desk no chance to act, and deciding who to call during a
live breach is not a control.

### Component VaR

Attribution uses marginal contribution — the derivative of portfolio volatility
with respect to each weight — scaled so components sum exactly to total VaR.
That additivity is what makes it answer the question a desk head actually asks:
*which position is consuming the risk budget?*

---

## Configuration

Everything a reviewer would question lives in `config/`, versioned and
diffable rather than buried in code.

- `portfolio.yaml` — holdings, market value, confidence, lookback, stress scenarios
- `limits.yaml` — limit definitions, thresholds, warning levels, escalation paths

---

## Layout

```
riskpack/
  data.py       market data fetch, log returns, EWMA volatility
  quality.py    data quality controls + attestation log
  var.py        historical / parametric / Monte Carlo VaR, ES, component VaR
  backtest.py   Kupiec, Christoffersen, Basel traffic light
  limits.py     limit framework, breach detection, escalation
  stress.py     historical replay + hypothetical shocks
  report.py     HTML and Excel pack generation
scripts/
  fetch_data.py    real market data (Stooq)
  make_dev_data.py synthetic generator for offline work and CI
  run_daily.py     the daily BAU job
tests/            34 tests
config/           portfolio and limit definitions
```

The synthetic generator isn't a random walk. It reproduces Student-t
innovations (fat tails), GARCH-style volatility clustering, and a common market
factor — because a risk model that only works on well-behaved data is untested.

---

## Limitations

Stated plainly, because a system this opinionated invites the questions.

- **Linear positions only.** No options, so no delta/gamma/vega. A real book
  needs full revaluation or a Greeks-based approximation.
- **Square-root-of-time scaling** assumes i.i.d. returns. Real returns cluster,
  so multi-day VaR is understated in stressed periods. Kept because it's the
  regulatory convention.
- **No liquidity horizon.** FRTB varies the horizon by instrument liquidity;
  this treats everything as 1-day.
- **Monte Carlo assumes multivariate normal.** Copulas or a t-distribution
  would capture tail dependence better.
- **Historical VaR is bounded by its window.** It cannot produce a loss it has
  never seen — which is exactly what stress testing is for.
- **No P&L attribution or explain.** A real middle office reconciles predicted
  against actual P&L daily; this doesn't.
- **Synthetic data by default.** All figures above come from the generator. Run
  `fetch_data.py` for real market data before quoting anything.

---

## Not investment advice

A portfolio project demonstrating market risk methodology. Not a production
risk system, not calibrated to any real book, and not a basis for any
investment decision.

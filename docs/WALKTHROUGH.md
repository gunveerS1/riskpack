# RiskPack — walkthrough

Read this before you talk about the project. Every design decision is here in
plain language so you can defend it rather than recite it.

---

## The 60-second pitch

> A market risk middle office publishes a risk pack every morning — VaR, limit
> utilisation, breaches, stress results — and the desk and risk committee act
> on it.
>
> I built that pipeline end to end. It computes VaR and Expected Shortfall by
> three methods, backtests them, checks the book against a configured limit
> framework with escalation paths, runs stress scenarios, and publishes to HTML
> and Excel.
>
> The design decision I'd point to is that data quality controls run *before*
> the risk calculation and a failure blocks publication. That's because of how
> this system fails: a stale price feed produces zero returns, which lowers
> measured volatility, which lowers VaR, which means no limit breach fires. A
> broken feed makes the book look *safer*. Nothing alerts.

Then stop and let them ask.

---

## Why this problem

Every line in the JD's Risk Reporting & Middle Office track is in here:

| JD says | RiskPack does |
| --- | --- |
| "production of internal and regulatory risk reports/packs" | `report.py` — daily HTML + Excel pack |
| "validating and reconciling large datasets to ensure accuracy, completeness, consistency" | `quality.py` — six controls, attestation log |
| "analysis on risk drivers and movements (liquidity, market, credit)" | VaR, ES, component VaR attribution |
| "draft clear, concise commentary for stakeholders" | Auto-generated breach descriptions and pack notes |
| "monitor key limits/thresholds, investigate exceptions or breaches, escalate" | `limits.py` — utilisation, warnings, named escalation |
| "QA checks, validations, attestation routines" | The control suite and its log |
| "build and maintain approved automation tools" | `run_daily.py`, the scheduled BAU job |
| "participate in UAT" | 31 tests |

Say this if asked why you chose it. It's true and it shows you read the JD
rather than skimmed it.

---

## The three decisions

### 1. Controls run before the calculation, and a failure blocks publication

Most pipelines validate data *after* producing output, or log a warning and
carry on. That's backwards for risk, because of the failure direction described
above. A system that produces a number nobody can trust has produced nothing.

`run_daily.py` exits non-zero on control failure so a scheduler treats it as a
failed run, not a successful one. The pack is still generated — marked
unpublishable — so someone can investigate.

### 2. Three VaR methods, kept deliberately in disagreement

It would be simpler to pick one. The disagreement is the information.

Historical simulation makes no distributional assumption and keeps whatever fat
tails the data had. Parametric assumes normality and is therefore smooth, fast,
and systematically wrong in the tail. Monte Carlo shares that assumption but
scales.

On my data (mean excess kurtosis around 17), historical ES exceeds parametric
ES by roughly **29%**. That's the cost of the normality assumption, measured
rather than asserted.

### 3. Backtesting tests two different things, because one isn't enough

Kupiec asks whether the breach *count* is right. Christoffersen asks whether
breaches are *independent* or cluster. A model can pass the first and fail the
second — right number of breaches, all in one week, meaning it failed to adapt
to a volatility regime exactly when that mattered.

**And here's the finding worth volunteering:** parametric VaR *passes* Kupiec on
my data. Its breach count is fine. But its ES is 29% below historical. Kupiec
tests how *often* you breach, never how *badly*. A model can pass the standard
regulatory count test and still be materially wrong.

---

## The result I got wrong first ★

This is your best interview moment. Use it.

**My hypothesis:** stale prices suppress volatility, therefore they suppress
VaR, therefore bad data hides risk.

**What I measured** — freezing 6 of 8 feeds for 10 sessions:

| Metric | Change |
| --- | --- |
| EWMA volatility | **−27.4%** |
| Parametric VaR | −3.1% |
| Historical VaR | **0.0%** |

**Historical VaR didn't move at all.** The 1% quantile over 250 days is
determined by the worst two or three days in the window. Freezing *recent*
prices never touches them.

So my hypothesis was too broad. The correct statement is: **a risk metric's
vulnerability to data-quality failure depends on its estimator's weighting
scheme.** Recency-weighted estimators — EWMA, short-window vol — are highly
exposed. Long-window quantile estimators are nearly immune.

**The practical consequence**, which is the part that matters: you cannot write
one data-quality rule and assume it protects every metric. An EWMA-driven
intraday limit needs a tight staleness tolerance. A 250-day historical VaR
doesn't. The control has to know what it's protecting.

Delivering this well: state the hypothesis, state what you measured, state that
it was partly wrong, state the corrected version. That sequence is what
demonstrates you actually ran the experiment rather than assumed the answer.

---

## Questions you'll get

**"What is VaR, in one sentence?"**
> The loss threshold you expect to exceed with a given probability over a given
> horizon. A 99% 1-day VaR of 2% means we'd expect to lose more than 2% of
> portfolio value on about one day in a hundred.

**"What's wrong with VaR?"**
> Three things. It says nothing about losses *beyond* the threshold — two books
> with identical VaR can have very different tails. It's not sub-additive, so a
> combined portfolio's VaR can exceed the sum of its parts, which means it isn't
> a coherent risk measure and can penalise diversification. And it's backward
> looking — historical VaR literally cannot produce a loss it hasn't seen. ES
> fixes the first two, which is why FRTB moved to it; stress testing addresses
> the third.

**"Why log returns?"**
> They aggregate additively over time, so square-root-of-time scaling and
> multi-day compounding behave correctly. Over one day the difference from
> simple returns is negligible; over a 10-day stress window it isn't.

**"Why EWMA rather than rolling standard deviation?"**
> Rolling vol carries a large shock at constant weight until it abruptly drops
> out of the window, so volatility jumps for no market reason — the ghost
> feature. EWMA decays it smoothly and responds to regime change. I used
> lambda = 0.94, the RiskMetrics daily convention, roughly an 11-day half-life.

**"Your stress loss is 21% but VaR is 1.1%. Why the gap?"**
> They answer different questions. VaR is a bad day drawn from the recent
> distribution; stress is what happens when the distribution stops applying.
> The gap is the point — if stress weren't much worse than VaR, the scenarios
> would be too mild to be informative. There's a test asserting stress exceeds
> VaR for exactly that reason.

**"How would you extend this to credit risk?"**
> Different loss distribution. Market risk is roughly symmetric and continuous;
> credit is heavily skewed — small probability of large loss. I'd model
> probability of default, loss given default and exposure at default, then
> aggregate with a copula to capture default correlation, since defaults
> cluster. The reporting and control layers transfer directly; the risk engine
> is what changes.

**"What's the weakest part?"**
> Linear positions only — no options, so no gamma or vega, and a real trading
> book has convexity that a delta-equivalent treatment misses badly. Second is
> square-root-of-time scaling, which assumes i.i.d. returns when volatility
> clearly clusters, so multi-day VaR is understated in stress. Both are in the
> README.

**"How much did AI write?"**
> I used AI tooling heavily to implement it. What stayed mine was the judgment:
> deciding controls must precede calculation and block publication, designing
> the stale-feed experiment, and — when the results contradicted my hypothesis —
> deciding to report the corrected version rather than the tidy one. It also
> didn't catch the bug where `r.skew` returned the pandas Series *method*
> instead of the column; I found that by running it.

---

## Code to be able to point at

| File | Why |
| --- | --- |
| `quality.py` module docstring | The failure-direction argument, in full |
| `quality.check_stale_prices` | The control that matters most |
| `var.py` sign convention note | Positive = loss, with a test pinning it |
| `backtest.christoffersen_independence` | Why count alone isn't enough |
| `limits.py` warning thresholds | Why a limit needs an amber level |
| `tests/test_riskpack.py::test_stale_feed_suppresses_measured_volatility` | Demonstrates the mechanism, not just the check |

---

## Before the interview

- [ ] Run `pip install -r requirements.txt && pytest -q` — confirm 34 pass
- [ ] Run `scripts/fetch_data.py` for real market data, then `run_daily.py --real-data`
- [ ] **Memorise your real numbers.** Everything in the README is synthetic
- [ ] Open the generated HTML pack and read it as a stakeholder would
- [ ] Run `python scripts/compare_stale_impact.py` and reproduce the −27.4% / −3.1% / 0.0% table live
- [ ] Run `make_dev_data.py --inject-stale SPY --stale-days 5` then `run_daily.py` and watch the control block publication
- [ ] Change something — add an instrument, tighten a limit, rerun. An hour of
      that and the project is genuinely yours

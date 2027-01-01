# Treasury yield curves and asset-liability management

Compare how well two bond portfolios protect a long-term liability when Treasury rates rise, fall or change shape.

[![CI](https://github.com/nguyenmaudung/actuarial-alm-yield-curve-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenmaudung/actuarial-alm-yield-curve-copilot/actions/workflows/ci.yml)
[![Live app](https://img.shields.io/badge/live%20app-Streamlit-1f4e79)](https://nguyenmaudung-treasury-alm.streamlit.app)
![Python 3.12](https://img.shields.io/badge/python-3.12-1f4e79)

**Live demo:** https://nguyenmaudung-treasury-alm.streamlit.app (if it is asleep, press the wake-up button)

[Run in your browser](https://nguyenmaudung.github.io/actuarial-alm-yield-curve-copilot/)
for template mode only. The first visit downloads Python and can take a minute or two.
If the hosted Streamlit app is asleep, use its wake-up button.

## Headline results (valuation date 2026-12-31)

| Measure | Value |
|---|---|
| Curve dates bootstrapped (2022-01-03 to 2026-12-31) | 1,248 |
| Largest par-bond repricing error, all dates (per 100 face) | 7.11e-14 |
| Liability present value on the bootstrapped curve | $16,344,723.10 |
| Effective duration / sum of key rate durations | 10.2892 yr / 10.2892 yr |
| Surplus change, -200 bp: un-immunized (5Y par bond) | -$2.365M |
| Surplus change, -200 bp: KRD-optimized portfolio | +$0.008M |
| Surplus change, 2s30s steepener: classical Redington | -$0.073M |
| Surplus change, 2s30s steepener: KRD-optimized portfolio | -$0.022M |

The Redington portfolio meets the classical conditions at a flat yield but loses surplus when
the curve steepens. The KRD-optimized portfolio keeps its key rate duration (KRD) mismatch small,
though not zero, and loses less in this scenario.

![Surplus change under stress](reports/figures/stress_surplus.png)

## How it works

```mermaid
flowchart LR
    A["U.S. Treasury par yields"] --> B["Tested Python engine"]
    B --> C["reports/*.json"]
    C --> D["Streamlit app"]
    C --> E["README and interview notes"]
```

## What it demonstrates

- **SOA Exam FM** — price bonds and measure duration and convexity.
- **Yield curve construction** — bootstrap discount factors and check par-bond repricing.
- **Asset-liability management** — compare Redington immunization with key rate duration optimization.
- **Cash-flow matching** — minimize the cost of covering scheduled payments.
- **Actuarial communication** — trace copilot responses to scenario inputs and source passages.

## Method and validation

![Par, spot and forward curves](reports/figures/par_spot_forward.png)

[View Treasury par yield history and the 2s10s spread](reports/figures/curve_history_2022_2026.png)

Positive discount factors across all dates? **Yes (0 exceptions)**.
The smallest discount factor was 0.182407. The tests also check flat-curve recovery,
par repricing and whether key rate durations sum to effective duration.

1. **Bootstrapping.** Treasury constant maturity par yields (semiannual basis) are interpolated
   with a shape-preserving cubic (PCHIP) to every half year up to 30 years, then solved for discount
   factors, spot rates and 6-month forwards.
2. **Risk.** Exam FM flat-yield duration and convexity, effective duration and convexity from 1 bp
   shifts of the par curve with full re-bootstrapping, and key rate durations at 2, 5, 10, 20 and 30
   years.
3. **Liability.** $1,000,000 a year in years 1-20, plus
   $10,000,000 in year 15. It is an illustrative schedule, not company data.
4. **Immunization.** Classical Redington at one flat yield, and a KRD-optimized portfolio that
   matches present value and effective duration on the curve and minimizes the key rate duration
   mismatch.
   The KRD-optimized weights are 48.7% 20Y par bond, 37.5% 10Y zero, 12.3% 5Y zero, 0.9% 2Y zero, 0.6% 30Y par bond.
   Redington's three conditions allow many portfolios; the one used has the smallest convexity
   allowed, 1.0500x the liability's, and is then the most diversified.
5. **Stress tests.** Parallel shifts, steepener, flattener, a 20-year butterfly, and
   two historical moves that the code finds in the data (the deepest 2s10s inversion was
   2023-07-03, -108 bp). Every shock is set at the quoted tenors, linear in
   between, and added to the interpolated par curve, as the key rate bumps are.
6. **Governed copilot.** A local BM25 + TF-IDF retriever over short summaries of ASOP 23, 41 and 56,
   the CAS AI Primer and Redington theory. The default mode needs no API key and writes no free-form
   prose. It shows the locked numbers and the most relevant passages. An optional LLM mode adds numeric
   consistency screening: a reply with a number that matches no value in the locked payload or a
   retrieved passage is replaced by the template. Passing the screen does not guarantee a correct reply.

| Scenario (surplus change) | Classical Redington | KRD-optimized | Un-immunized |
|---|---|---|---|
| Parallel +200 bp | +$0.035M | +$0.001M | +$1.589M |
| Parallel -200 bp | +$0.002M | +$0.008M | -$2.365M |
| Steepener (-50/+50 bp 2s30s) | -$0.073M | -$0.022M | +$0.258M |
| Flattener (+50/-50 bp 2s30s) | +$0.076M | +$0.024M | -$0.253M |
| Butterfly (+50 bp at 20Y) | -$0.028M | -$0.001M | +$0.472M |
| Historical 2022-01-03 to 2023-07-03 (max 2s10s inv.) | +$0.078M | +$0.051M | +$1.225M |
| Historical 2022-01-03 to 2023-12-29 (2023 year-end) | +$0.073M | +$0.033M | +$1.540M |

## Immunize, or match the cash flows?

Cash-flow matching (dedication) buys a bond for every payment date and lets the cash pay the
liability. A linear program finds the cheapest such set.

| | One zero-coupon bond per year | One coupon bond per year |
|---|---|---|
| Cost today | $16,344,723.10 | $16,468,938.24 |
| Above the liability's present value | $0.00 | $124,215.14 (0.76%) |
| Largest surplus change in the 7 stresses | +$0.000M | -$0.033M |

Neither needs rebalancing or a view on rates. With coupon bonds, mid-year coupons wait six
months at zero interest (up to $449,040.86), and the extra cost is the present value of
the forward interest that cash does not earn. The match equals the Exam FM method of working back
from the longest bond.

![Cash-flow matching](reports/figures/cashflow_match.png)

## Run it

```
pip install -r requirements-dev.txt
streamlit run app.py
python -m pytest -q
python -m ruff check .
python -m scripts.build_site
```

`python -m scripts.run_pipeline` rebuilds every file in `reports/` from the committed
`data/treasury_par_2022_2026.csv`, or from fresh downloads after `python -m scripts.download_data`.

## Data

U.S. Department of the Treasury,
[Daily Treasury Par Yield Curve Rates](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve),
2022-01-03 to 2026-12-31. The 4-month rate is blank on 199 dates and the
1.5-month rate on 780 dates. Neither tenor is used. No tenor used by the curve is missing on any date.

## Limitations

- The classical portfolio matches present value at a single flat yield. On the bootstrapped curve its
  starting surplus is $18,215.12 (+0.11% of the liability), not
  zero. Stress figures are changes from each portfolio's own starting point.
- Other portfolios meet the same three Redington conditions and react differently to twists, so the
  classical column describes one of them.
- Shocks are linear in maturity between quoted tenors. A move with a kink between two quotes is not
  tested.
- An exact key rate match is not possible with long-only holdings of these instruments, so the
  KRD-optimized portfolio keeps a mismatch. The smallest achievable total mismatch is
  0.3685 yr.
- The liability's cash flows do not depend on interest rates. The study excludes lapses, options or mortality.
- Assets are hypothetical Treasury-style zeros and par bonds priced off the same curve. No spreads,
  transaction costs, taxes or rebalancing. Immunization is measured at one instant.
- Constant maturity yields are interpolated from market quotes. A different interpolation would
  give somewhat different forward rates.
- The copilot's language-model check is numeric consistency screening, not a guarantee. It accepts a
  figure that matches some value in the locked payload or a retrieved passage after rounding or unit
  scaling. It does not test that the figure is attached to the right quantity, scenario or unit, or
  has the right sign.

## AI-Assisted Engineering & Actuarial Governance Disclosure (ASOP 56 / 23 / 41)

AI coding assistants helped produce the code and first drafts. Google Gemini and Anthropic
Claude contributed to the original implementation, tests and documentation. OpenAI Codex
updated the dashboard, browser build, documentation and regression tests. Deterministic,
tested Python produces the reported results. The pipeline renders this page from the same
values it writes to `reports/*.json`. No line-by-line human review is claimed. No credentialed
actuary has reviewed the work. This educational example provides neither an actuarial opinion
nor investment advice.

ASOP 23 took effect on 30 April 2017 and ASOP 56 on 1 October 2020.
The current ASOP 41 revision dates from 2010 and took effect on 1 May 2011.
A newer revision takes effect on 1 July 2027.

See the [AI governance log](docs/AI_GOVERNANCE_LOG.md) and
[interview defense](docs/INTERVIEW_DEFENSE.md).

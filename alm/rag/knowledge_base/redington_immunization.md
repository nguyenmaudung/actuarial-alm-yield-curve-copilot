---
title: Redington Immunization and Key-Rate Duration Optimization
official_url: https://www.soa.org/education/exam-req/edu-exam-fm-detail/
version_date: Classical Financial Mathematics Reference (Exam FM)
---

Summary written for this project - read the original

## Classical Redington Immunization Conditions

Redington immunization protects net economic surplus (asset present value minus liability present
value) against small parallel shifts in a flat yield curve. Under a nominal semiannual yield
i^(2), three simultaneous conditions are required for non-negative asset holdings: first, asset
present value equals liability present value so initial surplus is zero; second, asset modified
duration equals liability modified duration so the first derivative of surplus with respect to
yield vanishes; third, asset convexity strictly exceeds liability convexity so the second
derivative of surplus is strictly positive. By a second-order Taylor expansion around the valuation
yield, small parallel shifts in either direction generate non-negative surplus gains.

## Exam FM Duration and Convexity Formulas

For a deterministic cash-flow stream with payments CF_i at times t_i (in years) discounted at
nominal semiannual yield y with v = (1 + y/2)^(-1), the present value is sum(CF_i * v^(2*t_i)).
Macaulay duration is the present-value-weighted average time to payment in years, which equals
exact maturity for a zero-coupon bond. Modified duration equals Macaulay duration divided by
(1 + y/2) and measures negative relative price sensitivity per unit yield shift. Convexity equals
sum(t_i * (t_i + 0.5) * CF_i * v^(2*t_i)) divided by (P * (1 + y/2)^2), capturing the favorable
curvature that keeps asset values above liability values when rates move slightly up or down.

## Limitations of Classical Flat-Yield Immunization

Classical Redington theory assumes a flat term structure and infinitesimal parallel shifts. In
practice, Treasury curves slope, invert, steepen, and flatten across maturities. A portfolio that
matches total modified duration with a wide maturity barbell (for instance, short bills combined
with thirty-year zeros) satisfies classical convexity inequalities yet carries large exposure to
non-parallel twists such as bear flatteners or bull steepeners. In addition, durations and present
values drift as time passes and yields move, requiring periodic rebalancing and transaction-cost
management.

## Curve-Based Effective Duration and Key-Rate Duration Optimization

Curve-based immunization replaces flat-yield approximations with a bootstrapped discount curve and
measures risk via small par-curve bumps with full re-bootstrapping. Effective duration and effective
convexity capture sensitivity to parallel par-curve moves, while key-rate durations (such as 2Y, 5Y,
10Y, 20Y, and 30Y) decompose sensitivity across localized piecewise-linear shifts whose weights sum
to one at every maturity, ensuring the sum of key-rate durations matches effective duration.
Matching present value and effective duration while minimizing key-rate duration mismatch aligns
asset cash-flow timing more closely with liabilities and reduces surplus volatility under
steepeners, flatteners, and historical non-parallel shocks.

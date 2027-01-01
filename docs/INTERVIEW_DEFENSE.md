# Interview defense

Figures are for 2026-12-31 and are filled in from `reports/alm_metrics.json`.

## 30-second pitch

I built a small asset-liability study on real Treasury data. It bootstraps 1,248 daily curves,
measures a $16,344,723.10 liability with effective duration 10.2892 yr, and immunizes it two ways.
The classical Redington portfolio passes all three textbook conditions and still moves
-$0.073M in a steepener; optimizing the key rate durations cuts that to
-$0.022M. The code was built with AI assistants, and every number comes from tested
Python.

## Questions and answers

**1. Why bootstrap at all? Why not discount at the par yields?**
A par yield is the coupon rate that prices a coupon bond at 100, so it blends discount rates across
all earlier dates. Valuing a single future cash flow needs the zero-coupon (spot) rate for its date.

**2. How do you know the bootstrap is right?**
Every par bond built from the curve must reprice to 100. The largest error over 1,248 dates is
7.11e-14. A flat par curve must give equal flat spot and forward rates, and all discount
factors stayed positive: Yes (0 exceptions). The smallest was 0.182407.

**3. Macaulay, modified and effective duration: what is the difference?**
For this liability they are 10.4409 yr, 10.1626 yr and 10.2892 yr. Macaulay is the
present-value-weighted average time. Modified divides it by 1 + y/2 and measures sensitivity to its
own flat yield. Effective duration bumps the whole par curve by 1 bp, re-bootstraps and reprices, so
it reflects how spot rates at each maturity actually respond.

**4. State Redington's conditions. Do they guarantee there is no loss?**
Present values equal, durations equal, asset convexity greater than liability convexity. They
guarantee a non-negative surplus only for small parallel shifts of a flat curve. Many portfolios
meet them; this one has the least convexity allowed, 1.0500x the liability's, and is
then the most diversified, because excess convexity here means exposure to twists. It earns
$0.56 for +1 bp and $0.56 for -1 bp, yet changes -$0.073M in a
steepener.

**5. Why is the classical portfolio's surplus not zero on the curve?**
It matches present value at one flat yield (5.477%). Assets and liability have different
cash flow timing, so valuing each on the real curve gives a gap of $18,215.12. A
flat-yield match is not a market-value match.

**6. What do key rate durations add?**
They split duration by curve segment. At 2, 5, 10, 20 and 30 years the liability's are
0.0317, 0.1488, 4.2779, 5.8309 and 0.0000. The classical portfolio's gaps against them are -0.203 at 2, +0.405 at 5, -1.128 at 10, +0.413 at 20 and +0.425 at 30 years, so twists
move its surplus although total duration matches.

**7. Why do the key rate durations add up to effective duration?**
The bump weights at each maturity sum to one, so the 5 bumps together are one parallel
bump. The difference here is -2.95e-06 yr.

**8. Why can a zero-coupon bond have a negative key rate duration?**
These are par-curve bumps. Raise short par yields and hold the 30-year par yield fixed, and the
30-year spot rate must fall, so the long zero gains. The 30-year zero has -0.405 at 2
years, -7.161 at 10 and -21.085 at 20.

**9. Why does the KRD-optimized portfolio still have a key rate mismatch?**
Holdings cannot be negative. The smallest total absolute mismatch that a linear program finds for
these instruments is 0.3685 yr. The final weights (48.7% 20Y par bond, 37.5% 10Y zero, 12.3% 5Y zero, 0.9% 2Y zero, 0.6% 30Y par bond) have a root-sum-square
mismatch of 0.2231 yr, against 1.3523 yr for the classical portfolio.

**10. Why does the un-immunized portfolio gain in the historical scenarios?**
Rates rose (+416 bp at 2 years and +223 bp at 10 years up to
2023-07-03). Its duration, 4.3762 yr, is far below the liability's, so the liability
fell by more than the assets. The same mismatch costs -$2.365M
(-14.47% of the liability) when rates fall 200 bp. That is a bet, not a hedge.

**11. How do you stop a language model from inventing numbers?**
I cannot rule it out, so I screen for it and keep template mode as the default. The engine does the
calculating and writes a locked payload. A language-model reply is rejected if it contains a number
that matches no value in that payload or a retrieved passage, and each query is logged with a hash
of the payload. This is numeric consistency screening, not a guarantee: a real number attached to
the wrong quantity, scenario or unit, or quoted without its minus sign, can pass.

**12. What would change for a real insurer?**
Liability cash flows that respond to rates (lapses and options), mortality, credit assets with
spreads, transaction costs, rebalancing through time, stochastic scenarios, and the reporting basis
that applies.

**13. How do ASOP 23, 41 and 56 show up?**
ASOP 23: the data quality report records coverage and blank tenors. ASOP 56: intended purpose, tests
(repricing, known answers, reproducibility) and limitations are written down. ASOP 41: the valuation
date, reliance on Treasury data and on AI tools, and the constraints on use are disclosed. No
actuary signs this work.

**14. Why PCHIP?**
It passes through every observed yield and does not overshoot between them, unlike an unconstrained
cubic spline. A parametric fit such as Nelson-Siegel-Svensson would smooth more and reprice the
inputs only approximately.

**15. Immunization or cash-flow matching?**
Matching pays every liability from bond cash, so it needs no rebalancing and no assumption about
how the curve moves, but it needs a bond for every date. Here the zero-coupon match costs
$16,344,723.10, the liability's present value, and the coupon-bond match costs
$124,215.14 more. Immunization can use fewer bonds but only holds for the moves it was
built for.

**16. Build the coupon-bond match by hand.**
Start with the last year: hold enough of the longest bond that both of its final-year coupons (the
mid-year one waits at zero interest) and its principal cover that payment. Move back one year,
subtract the coupons already arriving from longer bonds, and cover the rest with that year's bond.
Repeat to year 1.

**17. Why does the coupon match cost more than the present value?**
Half-year coupons wait six months at zero interest. The extra cost equals the sum of each
balance times the fall in the discount factor to the next date.

**18. How is a stress applied, and why not re-interpolate the shocked quotes?**
A shock is set at the quoted tenors, taken as linear in between, and added to the interpolated par
curve, which is also how key rate bumps are built. Re-running PCHIP on shocked quotes is nonlinear:
it moved unquoted maturities by amounts that no key rate duration described, enough to turn the
sign of the flattener results. Now small shocks agree with the key rate durations to first order,
and a test checks it.

**19. Why a 20-year key rate?**
The curve takes a 20-year quote and the liability has much of its duration around it. Without that
key rate a 20-year par bond looked like half 10-year and half 30-year exposure, so curvature at 20
years could not be seen. Under the butterfly scenario the classical portfolio changes
-$0.028M and the KRD-optimized one -$0.001M.

## Formulas

- Bootstrap: DF(0.5) = 1 / (1 + y/2); DF_n = (1 - c_n/2 * sum of DF_i for i < n) / (1 + c_n/2).
- Spot (bond-equivalent): z_t = 2 * (DF_t^(-1/(2t)) - 1). Forward: f_n = 2 * (DF_{n-1}/DF_n - 1).
- Price at flat yield y: P = sum CF_t * v^(2t), with v = 1 / (1 + y/2).
- Macaulay duration = sum t * CF_t * v^(2t) / P. Modified = Macaulay / (1 + y/2).
- Convexity = sum t * (t + 0.5) * CF_t * v^(2t) / (P * (1 + y/2)^2).
- Effective duration = (P(-h) - P(+h)) / (2 * P * h). Effective convexity =
  (P(+h) + P(-h) - 2P) / (P * h^2), with h = 1 bp.
- Shock: par'(t) = par(t) + s(t), with s linear between the shifts at the quoted tenors. A key rate
  duration uses s = h * w_k, where the weights w_k sum to one at every maturity.
- Redington: PV_A = PV_L, D_A = D_L, C_A > C_L.
- Dedication: minimize sum x_j P_j subject to cumulative bond cash >= cumulative payments.

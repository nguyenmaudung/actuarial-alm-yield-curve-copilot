"""ALM immunization solvers (classical Redington and curve/KRD-based) and stress testing."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alm.config import (
    ASSET_MATURITIES,
    BUMP,
    BUTTERFLY_BP,
    BUTTERFLY_TENOR,
    CONVEXITY_MARGIN,
    CURVE_LABELS,
    CURVE_TENORS,
    FACE,
    HISTORICAL_START,
    HISTORICAL_YEAR_END,
    KEY_RATE_LABELS,
    LIABILITY,
    PARALLEL_SHIFT_BP,
    PORTFOLIO_LABELS,
    TWIST_BP,
    TWIST_LONG_TENOR,
    TWIST_SHORT_TENOR,
    UNIMMUNIZED_ASSET,
    LiabilityConfig,
)
from alm.curve import BootstrappedCurve, shift_curve
from alm.data import par_vector
from alm.risk import (
    CashFlowSchedule,
    CurveRiskMetrics,
    FlatYieldMetrics,
    build_bumped_curve_cache,
    coupon_bond,
    curve_risk_metrics,
    flat_price,
    flat_yield_metrics,
    implied_flat_yield,
    liability_schedule,
    zero_coupon_bond,
)


@dataclass(frozen=True)
class AssetInstrument:
    """Single Treasury-style asset in the immunization universe."""

    name: str
    kind: str  # "zero" or "par"
    maturity: int
    coupon_rate: float
    schedule: CashFlowSchedule


@dataclass(frozen=True)
class PortfolioSolution:
    """Solved asset portfolio holdings and summary diagnostics."""

    key: str
    label: str
    asset_names: tuple[str, ...]
    pv_weights: np.ndarray
    units: np.ndarray
    pv_assets: float
    pv_liability: float
    pv_rel_error: float
    duration_assets: float
    duration_liability: float
    duration_rel_error: float
    convexity_assets: float
    convexity_liability: float
    krd: dict[str, float]
    krd_mismatch_l2: float
    krd_lp_min_l1: float | None = None


@dataclass(frozen=True)
class StressScenario:
    """Named par-curve shock given at CURVE_TENORS (in decimals), linear in between."""

    scenario_id: str
    label: str
    description: str
    shifts: np.ndarray  # length len(CURVE_TENORS), decimal yield shifts


def build_asset_universe(
    curve: BootstrappedCurve,
    maturities: Sequence[int] = ASSET_MATURITIES,
    face: float = FACE,
) -> list[AssetInstrument]:
    """Construct Treasury-style zero and par coupon bonds for each maturity."""
    assets: list[AssetInstrument] = []
    for mat in maturities:
        assets.append(
            AssetInstrument(
                name=f"zero_{mat}y",
                kind="zero",
                maturity=int(mat),
                coupon_rate=0.0,
                schedule=zero_coupon_bond(float(mat), face=face),
            )
        )
    for mat in maturities:
        par_rate = curve.par_yield_at(float(mat))
        assets.append(
            AssetInstrument(
                name=f"par_{mat}y",
                kind="par",
                maturity=int(mat),
                coupon_rate=float(par_rate),
                schedule=coupon_bond(float(mat), coupon_rate=par_rate, face=face, freq=2),
            )
        )
    return assets


def _portfolio_krd_dict(
    units: np.ndarray,
    asset_risks: Sequence[CurveRiskMetrics],
    key_labels: Sequence[str] = KEY_RATE_LABELS,
) -> tuple[float, float, float, dict[str, float]]:
    """Aggregate curve PV, effective duration, effective convexity, and KRDs for holdings."""
    prices = np.array([r.price for r in asset_risks], dtype=float)
    dollar_pvs = units * prices
    total_pv = float(np.sum(dollar_pvs))
    weights = dollar_pvs / total_pv
    eff_dur = float(np.dot(weights, [r.effective_duration for r in asset_risks]))
    eff_conv = float(np.dot(weights, [r.effective_convexity for r in asset_risks]))
    krd = {
        label: float(np.dot(weights, [r.krd[label] for r in asset_risks]))
        for label in key_labels
    }
    return total_pv, eff_dur, eff_conv, krd


def _krd_l2(
    port_krd: dict[str, float],
    liab_krd: dict[str, float],
    key_labels: Sequence[str] = KEY_RATE_LABELS,
) -> float:
    """Euclidean norm of key-rate duration mismatch between assets and liability."""
    diff = np.array([port_krd[k] - liab_krd[k] for k in key_labels], dtype=float)
    return float(np.linalg.norm(diff))


def solve_classical_redington(
    liability: CashFlowSchedule,
    assets: Sequence[AssetInstrument],
    flat_yield: float,
    convexity_margin: float = CONVEXITY_MARGIN,
    curve: BootstrappedCurve | None = None,
    liab_curve_risk: CurveRiskMetrics | None = None,
    asset_curve_risks: Sequence[CurveRiskMetrics] | None = None,
) -> PortfolioSolution:
    """Solve classical Redington immunization at a flat nominal semiannual yield i^(2).

    Enforces non-negative holdings, PV_A = PV_L, ModDur_A = ModDur_L, and
    Conv_A >= (1 + convexity_margin) * Conv_L with relative residuals <= 1e-6.

    The conditions leave many solutions. Excess convexity is exposure to curve twists, so the
    least convexity that meets them is required first; among the portfolios that reach it, the
    most diversified (smallest sum of squared weights) is taken.
    """
    from scipy.optimize import linprog, minimize

    liab_flat: FlatYieldMetrics = flat_yield_metrics(liability, flat_yield)
    asset_flats = [flat_yield_metrics(a.schedule, flat_yield) for a in assets]

    n = len(assets)
    prices = np.array([m.price for m in asset_flats], dtype=float)
    durs = np.array([m.modified_duration for m in asset_flats], dtype=float)
    convs = np.array([m.convexity for m in asset_flats], dtype=float)

    target_dur = liab_flat.modified_duration
    target_conv = (1.0 + convexity_margin) * liab_flat.convexity

    # Stage 1: HiGHS LP finds the least asset convexity that meets all three conditions.
    a_eq = np.vstack([np.ones(n, dtype=float), durs])
    b_eq = np.array([1.0, target_dur], dtype=float)
    a_ub = np.array([-convs], dtype=float)
    b_ub = np.array([-target_conv], dtype=float)

    lp_res = linprog(
        c=convs,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=[(0.0, 1.0)] * n,
        method="highs",
    )
    if not lp_res.success or lp_res.x is None:
        raise ValueError(f"Classical Redington LP infeasible: {lp_res.message}")
    p_lp = np.maximum(np.asarray(lp_res.x, dtype=float), 0.0)
    min_conv = float(np.dot(convs, p_lp))

    # Stage 2: diversify without giving up any of that minimum (convexity is held at it).
    def obj(p: np.ndarray) -> float:
        return 0.5 * float(np.dot(p, p))

    def obj_jac(p: np.ndarray) -> np.ndarray:
        return p

    constraints = [
        {
            "type": "eq",
            "fun": lambda p: float(np.sum(p) - 1.0),
            "jac": lambda _p: np.ones(n, dtype=float),
        },
        {
            "type": "eq",
            "fun": lambda p: float((np.dot(durs, p) - target_dur) / target_dur),
            "jac": lambda _p: durs / target_dur,
        },
        {
            "type": "eq",
            "fun": lambda p: float((np.dot(convs, p) - min_conv) / min_conv),
            "jac": lambda _p: convs / min_conv,
        },
    ]

    slsqp_res = minimize(
        obj,
        x0=p_lp,
        jac=obj_jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=constraints,
        options={"ftol": 1e-13, "maxiter": 500},
    )

    p_best = p_lp
    if slsqp_res.success and slsqp_res.x is not None:
        cand = np.maximum(np.asarray(slsqp_res.x, dtype=float), 0.0)
        pv_err = abs(float(np.sum(cand)) - 1.0)
        dur_err = abs(float(np.dot(durs, cand)) - target_dur) / target_dur
        conv_err = abs(float(np.dot(convs, cand)) - min_conv) / min_conv
        if pv_err <= 1e-8 and dur_err <= 1e-8 and conv_err <= 1e-8:
            p_best = cand

    units = (p_best * liab_flat.price) / prices
    pv_assets = float(np.dot(units, prices))
    w_actual = (units * prices) / pv_assets
    dur_assets = float(np.dot(w_actual, durs))
    conv_assets = float(np.dot(w_actual, convs))

    pv_rel_error = abs(pv_assets - liab_flat.price) / liab_flat.price
    dur_rel_error = abs(dur_assets - target_dur) / target_dur

    krd_dict: dict[str, float] = {}
    krd_l2 = 0.0
    if curve is not None:
        cache = build_bumped_curve_cache(curve)
        l_risk = (
            curve_risk_metrics(liability, curve, cache=cache)
            if liab_curve_risk is None
            else liab_curve_risk
        )
        a_risks = (
            [curve_risk_metrics(a.schedule, curve, cache=cache) for a in assets]
            if asset_curve_risks is None
            else list(asset_curve_risks)
        )
        _, _, _, krd_dict = _portfolio_krd_dict(units, a_risks)
        krd_l2 = _krd_l2(krd_dict, l_risk.krd)

    return PortfolioSolution(
        key="classical",
        label=PORTFOLIO_LABELS["classical"],
        asset_names=tuple(a.name for a in assets),
        pv_weights=p_best,
        units=units,
        pv_assets=pv_assets,
        pv_liability=liab_flat.price,
        pv_rel_error=pv_rel_error,
        duration_assets=dur_assets,
        duration_liability=target_dur,
        duration_rel_error=dur_rel_error,
        convexity_assets=conv_assets,
        convexity_liability=liab_flat.convexity,
        krd=krd_dict,
        krd_mismatch_l2=krd_l2,
    )


def solve_curve_immunization(
    liability: CashFlowSchedule,
    assets: Sequence[AssetInstrument],
    curve: BootstrappedCurve,
    key_labels: Sequence[str] = KEY_RATE_LABELS,
    l2_reg: float = 1e-4,
    liab_curve_risk: CurveRiskMetrics | None = None,
    asset_curve_risks: Sequence[CurveRiskMetrics] | None = None,
) -> PortfolioSolution:
    """Solve curve-based immunization: match PV and effective duration, minimize KRD mismatch."""
    from scipy.optimize import linprog, minimize

    cache = build_bumped_curve_cache(curve)
    l_risk = (
        curve_risk_metrics(liability, curve, cache=cache)
        if liab_curve_risk is None
        else liab_curve_risk
    )
    a_risks = (
        [curve_risk_metrics(a.schedule, curve, cache=cache) for a in assets]
        if asset_curve_risks is None
        else list(asset_curve_risks)
    )

    n = len(assets)
    m = len(key_labels)
    prices = np.array([r.price for r in a_risks], dtype=float)
    eff_durs = np.array([r.effective_duration for r in a_risks], dtype=float)
    krd_mat = np.array(
        [[r.krd[k] for r in a_risks] for k in key_labels],
        dtype=float,
    )  # shape (m, n)
    krd_target = np.array([l_risk.krd[k] for k in key_labels], dtype=float)

    # Stage 1: Exact HiGHS LP minimizing L1 KRD mismatch subject to PV and EffDur match.
    # Variables: [p (n), u (m), v (m)] where krd_mat @ p - u + v = krd_target, u, v >= 0.
    c_lp = np.concatenate([np.zeros(n), np.ones(m), np.ones(m)])
    row_pv = np.concatenate([np.ones(n), np.zeros(2 * m)])
    row_dur = np.concatenate([eff_durs, np.zeros(2 * m)])
    rows_krd = np.hstack([krd_mat, -np.eye(m), np.eye(m)])
    a_eq = np.vstack([row_pv, row_dur, rows_krd])
    b_eq = np.concatenate([[1.0, l_risk.effective_duration], krd_target])
    bounds_lp = [(0.0, 1.0)] * n + [(0.0, None)] * (2 * m)

    lp_res = linprog(c=c_lp, A_eq=a_eq, b_eq=b_eq, bounds=bounds_lp, method="highs")
    if not lp_res.success or lp_res.x is None:
        raise ValueError(f"Curve immunization LP infeasible: {lp_res.message}")
    p_lp = np.maximum(np.asarray(lp_res.x[:n], dtype=float), 0.0)

    # Stage 2: Smooth L2 KRD mismatch + mild L2 diversification via SLSQP.
    def obj(p: np.ndarray) -> float:
        resid = krd_mat @ p - krd_target
        return float(np.dot(resid, resid) + l2_reg * np.dot(p, p))

    def obj_jac(p: np.ndarray) -> np.ndarray:
        resid = krd_mat @ p - krd_target
        return 2.0 * (krd_mat.T @ resid) + 2.0 * l2_reg * p

    target_dur = l_risk.effective_duration
    constraints = [
        {
            "type": "eq",
            "fun": lambda p: float(np.sum(p) - 1.0),
            "jac": lambda _p: np.ones(n, dtype=float),
        },
        {
            "type": "eq",
            "fun": lambda p: float((np.dot(eff_durs, p) - target_dur) / target_dur),
            "jac": lambda _p: eff_durs / target_dur,
        },
    ]

    slsqp_res = minimize(
        obj,
        x0=p_lp,
        jac=obj_jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=constraints,
        options={"ftol": 1e-13, "maxiter": 500},
    )

    p_best = p_lp
    if slsqp_res.success and slsqp_res.x is not None:
        cand = np.maximum(np.asarray(slsqp_res.x, dtype=float), 0.0)
        pv_err = abs(float(np.sum(cand)) - 1.0)
        dur_err = abs(float(np.dot(eff_durs, cand)) - target_dur) / target_dur
        if pv_err <= 1e-8 and dur_err <= 1e-8:
            p_best = cand

    units = (p_best * l_risk.price) / prices
    total_pv, port_dur, port_conv, port_krd = _portfolio_krd_dict(
        units, a_risks, key_labels=key_labels
    )
    return PortfolioSolution(
        key="curve_matched",
        label=PORTFOLIO_LABELS["curve_matched"],
        asset_names=tuple(a.name for a in assets),
        pv_weights=p_best,
        units=units,
        pv_assets=total_pv,
        pv_liability=l_risk.price,
        pv_rel_error=abs(total_pv - l_risk.price) / l_risk.price,
        duration_assets=port_dur,
        duration_liability=l_risk.effective_duration,
        duration_rel_error=abs(port_dur - l_risk.effective_duration) / l_risk.effective_duration,
        convexity_assets=port_conv,
        convexity_liability=l_risk.effective_convexity,
        krd=port_krd,
        krd_mismatch_l2=_krd_l2(port_krd, l_risk.krd, key_labels=key_labels),
        krd_lp_min_l1=float(lp_res.fun),
    )


def build_unimmunized_portfolio(
    liability: CashFlowSchedule,
    assets: Sequence[AssetInstrument],
    curve: BootstrappedCurve,
    asset_name: str = UNIMMUNIZED_ASSET,
    key_labels: Sequence[str] = KEY_RATE_LABELS,
    liab_curve_risk: CurveRiskMetrics | None = None,
    asset_curve_risks: Sequence[CurveRiskMetrics] | None = None,
) -> PortfolioSolution:
    """Simple un-immunized benchmark investing 100% of liability PV in one par bond."""
    names = [a.name for a in assets]
    if asset_name not in names:
        raise KeyError(f"Unimmunized benchmark asset '{asset_name}' not found in {names}")
    idx = names.index(asset_name)

    cache = build_bumped_curve_cache(curve)
    l_risk = (
        curve_risk_metrics(liability, curve, cache=cache)
        if liab_curve_risk is None
        else liab_curve_risk
    )
    a_risks = (
        [curve_risk_metrics(a.schedule, curve, cache=cache) for a in assets]
        if asset_curve_risks is None
        else list(asset_curve_risks)
    )

    p = np.zeros(len(assets), dtype=float)
    p[idx] = 1.0
    units = np.zeros(len(assets), dtype=float)
    units[idx] = l_risk.price / a_risks[idx].price

    total_pv, port_dur, port_conv, port_krd = _portfolio_krd_dict(
        units, a_risks, key_labels=key_labels
    )
    return PortfolioSolution(
        key="unimmunized",
        label=PORTFOLIO_LABELS["unimmunized"],
        asset_names=tuple(names),
        pv_weights=p,
        units=units,
        pv_assets=total_pv,
        pv_liability=l_risk.price,
        pv_rel_error=abs(total_pv - l_risk.price) / l_risk.price,
        duration_assets=port_dur,
        duration_liability=l_risk.effective_duration,
        duration_rel_error=abs(port_dur - l_risk.effective_duration) / l_risk.effective_duration,
        convexity_assets=port_conv,
        convexity_liability=l_risk.effective_convexity,
        krd=port_krd,
        krd_mismatch_l2=_krd_l2(port_krd, l_risk.krd, key_labels=key_labels),
    )


def flat_surplus_under_shift(
    liability: CashFlowSchedule,
    assets: Sequence[AssetInstrument],
    units: np.ndarray,
    base_yield: float,
    shift: float,
) -> float:
    """Flat-yield surplus (PV_A - PV_L) at yield = base_yield + shift."""
    shifted_y = base_yield + shift
    pv_a = sum(
        float(u) * flat_price(a.schedule, shifted_y)
        for u, a in zip(units, assets, strict=True)
    )
    pv_l = flat_price(liability, shifted_y)
    return float(pv_a - pv_l)


def twist_shift_vector(
    short_bp: float,
    long_bp: float,
    tenors: Sequence[float] = CURVE_TENORS,
    short_tenor: float = TWIST_SHORT_TENOR,
    long_tenor: float = TWIST_LONG_TENOR,
) -> np.ndarray:
    """Linear yield-curve twist between short_tenor and long_tenor, flat outside (in decimals)."""
    t = np.asarray(tenors, dtype=float)
    raw_bp = np.where(
        t <= short_tenor,
        short_bp,
        np.where(
            t >= long_tenor,
            long_bp,
            short_bp + (long_bp - short_bp) * (t - short_tenor) / (long_tenor - short_tenor),
        ),
    )
    return raw_bp / 10_000.0


def find_historical_stress_dates(frame: pd.DataFrame) -> dict[str, str | float]:
    """Identify the most inverted 2s10s date and last business day of HISTORICAL_YEAR_END."""
    complete = frame.dropna(subset=list(CURVE_LABELS)).copy()
    complete["spread_2s10s"] = complete["10Y"] - complete["2Y"]
    ordered = complete.sort_values(["spread_2s10s", "date"], ascending=[True, True])
    most_inv_row = ordered.iloc[0]
    most_inv_date = most_inv_row["date"].strftime("%Y-%m-%d")
    most_inv_spread_bp = float(most_inv_row["spread_2s10s"] * 10_000.0)

    yr_rows = complete.loc[complete["date"].dt.year == HISTORICAL_YEAR_END]
    if yr_rows.empty:
        raise ValueError(f"No complete curve rows found for year {HISTORICAL_YEAR_END}")
    last_2023_date = yr_rows["date"].max().strftime("%Y-%m-%d")

    return {
        "historical_start": HISTORICAL_START,
        "most_inverted_2s10s_date": most_inv_date,
        "most_inverted_2s10s_spread_bp": most_inv_spread_bp,
        "last_business_day_2023": last_2023_date,
    }


def build_stress_scenarios(
    frame: pd.DataFrame | None = None,
    parallel_bp: float = PARALLEL_SHIFT_BP,
    twist_bp: float = TWIST_BP,
) -> tuple[list[StressScenario], dict[str, str | float]]:
    """Construct synthetic (parallel, twist, butterfly) and historical curve-move scenarios."""
    n = len(CURVE_TENORS)
    scenarios: list[StressScenario] = [
        StressScenario(
            scenario_id="parallel_up_200bp",
            label=f"Parallel +{int(parallel_bp)} bp",
            description=f"Uniform +{int(parallel_bp)} bp shift across all par curve tenors.",
            shifts=np.full(n, parallel_bp / 10_000.0, dtype=float),
        ),
        StressScenario(
            scenario_id="parallel_down_200bp",
            label=f"Parallel -{int(parallel_bp)} bp",
            description=f"Uniform -{int(parallel_bp)} bp shift across all par curve tenors.",
            shifts=np.full(n, -parallel_bp / 10_000.0, dtype=float),
        ),
        StressScenario(
            scenario_id="steepener_2s30s",
            label=f"Steepener (-{int(twist_bp)}/+{int(twist_bp)} bp 2s30s)",
            description=(
                f"Piecewise-linear twist: -{int(twist_bp)} bp at <=2Y to "
                f"+{int(twist_bp)} bp at 30Y (+{int(2 * twist_bp)} bp 2s30s steepening)."
            ),
            shifts=twist_shift_vector(short_bp=-twist_bp, long_bp=twist_bp),
        ),
        StressScenario(
            scenario_id="flattener_2s30s",
            label=f"Flattener (+{int(twist_bp)}/-{int(twist_bp)} bp 2s30s)",
            description=(
                f"Piecewise-linear twist: +{int(twist_bp)} bp at <=2Y to "
                f"-{int(twist_bp)} bp at 30Y (-{int(2 * twist_bp)} bp 2s30s flattening)."
            ),
            shifts=twist_shift_vector(short_bp=twist_bp, long_bp=-twist_bp),
        ),
        StressScenario(
            scenario_id="butterfly_20y",
            label=f"Butterfly (+{int(BUTTERFLY_BP)} bp at {int(BUTTERFLY_TENOR)}Y)",
            description=(
                f"Curvature shock: +{int(BUTTERFLY_BP)} bp at {int(BUTTERFLY_TENOR)}Y, none at "
                "10Y and shorter or at 30Y, linear in between."
            ),
            shifts=np.where(
                np.array(CURVE_TENORS) == BUTTERFLY_TENOR, BUTTERFLY_BP / 10_000.0, 0.0
            ),
        ),
    ]

    hist_meta: dict[str, str | float] = {}
    if frame is not None:
        hist_meta = find_historical_stress_dates(frame)
        start_par = par_vector(frame, str(hist_meta["historical_start"]))
        inv_date = str(hist_meta["most_inverted_2s10s_date"])
        inv_par = par_vector(frame, inv_date)
        ye_date = str(hist_meta["last_business_day_2023"])
        ye_par = par_vector(frame, ye_date)

        scenarios.append(
            StressScenario(
                scenario_id="hist_2022_to_max_inversion",
                label=f"Historical {HISTORICAL_START} to {inv_date} (max 2s10s inv.)",
                description=(
                    f"Realized Treasury par-curve move from {HISTORICAL_START} to the "
                    f"most inverted 2s10s date ({inv_date}, "
                    f"{float(hist_meta['most_inverted_2s10s_spread_bp']):.0f} bp 2s10s)."
                ),
                shifts=inv_par - start_par,
            )
        )
        scenarios.append(
            StressScenario(
                scenario_id="hist_2022_to_2023_ye",
                label=f"Historical {HISTORICAL_START} to {ye_date} (2023 year-end)",
                description=(
                    f"Realized Treasury par-curve move from {HISTORICAL_START} to "
                    f"the last business day of {HISTORICAL_YEAR_END} ({ye_date})."
                ),
                shifts=ye_par - start_par,
            )
        )

    return scenarios, hist_meta


def evaluate_shift(
    base_curve: BootstrappedCurve,
    liability: CashFlowSchedule,
    assets: Sequence[AssetInstrument],
    holdings: Mapping[str, np.ndarray],
    shifts: np.ndarray,
) -> dict:
    """PV and surplus changes of unit holdings when the par curve moves by `shifts`."""
    shocked = shift_curve(base_curve, shifts)

    def _asset_pvs(curve: BootstrappedCurve) -> np.ndarray:
        return np.array(
            [curve.price_cashflows(a.schedule.times, a.schedule.amounts) for a in assets],
            dtype=float,
        )

    base_liab_pv = base_curve.price_cashflows(liability.times, liability.amounts)
    shock_liab_pv = shocked.price_cashflows(liability.times, liability.amounts)
    base_asset_pvs = _asset_pvs(base_curve)
    shock_asset_pvs = _asset_pvs(shocked)

    ports: dict[str, dict[str, float]] = {}
    for key, units in holdings.items():
        base_pv = float(np.dot(units, base_asset_pvs))
        shock_pv = float(np.dot(units, shock_asset_pvs))
        surplus_change = (shock_pv - shock_liab_pv) - (base_pv - base_liab_pv)
        ports[key] = {
            "asset_pv_base": base_pv,
            "asset_pv_shock": shock_pv,
            "asset_pv_change": shock_pv - base_pv,
            "surplus_change": surplus_change,
            "surplus_change_pct_liab": surplus_change / base_liab_pv,
        }

    return {
        "liability_pv_base": base_liab_pv,
        "liability_pv_shock": shock_liab_pv,
        "liability_pv_change": shock_liab_pv - base_liab_pv,
        "portfolios": ports,
    }


def evaluate_stress_scenarios(
    base_curve: BootstrappedCurve,
    liability: CashFlowSchedule,
    assets: Sequence[AssetInstrument],
    portfolios: dict[str, PortfolioSolution],
    scenarios: Sequence[StressScenario],
) -> list[dict]:
    """Re-bootstrap each shocked par curve and compute surplus changes for every portfolio."""
    holdings = {key: sol.units for key, sol in portfolios.items()}
    return [
        {
            "scenario_id": scenario.scenario_id,
            "label": scenario.label,
            "description": scenario.description,
            "shifts_bp": {
                lbl: round(float(s * 10_000.0), 2)
                for lbl, s in zip(CURVE_LABELS, scenario.shifts, strict=True)
            },
            **evaluate_shift(base_curve, liability, assets, holdings, scenario.shifts),
        }
        for scenario in scenarios
    ]


def run_immunization_suite(
    base_curve: BootstrappedCurve,
    frame: pd.DataFrame | None = None,
    liability_cfg: LiabilityConfig = LIABILITY,
) -> dict:
    """Run full liability analytics, asset universe, 3 portfolios, and stress tests."""
    liab = liability_schedule(liability_cfg)
    assets = build_asset_universe(base_curve)
    cache = build_bumped_curve_cache(base_curve, bump=BUMP)

    liab_curve_risk = curve_risk_metrics(liab, base_curve, cache=cache)
    asset_curve_risks = [
        curve_risk_metrics(a.schedule, base_curve, cache=cache) for a in assets
    ]

    flat_irr = implied_flat_yield(liab, liab_curve_risk.price)
    liab_flat = flat_yield_metrics(liab, flat_irr)
    asset_flats = [flat_yield_metrics(a.schedule, flat_irr) for a in assets]

    classical = solve_classical_redington(
        liability=liab,
        assets=assets,
        flat_yield=flat_irr,
        convexity_margin=CONVEXITY_MARGIN,
        curve=base_curve,
        liab_curve_risk=liab_curve_risk,
        asset_curve_risks=asset_curve_risks,
    )
    curve_matched = solve_curve_immunization(
        liability=liab,
        assets=assets,
        curve=base_curve,
        liab_curve_risk=liab_curve_risk,
        asset_curve_risks=asset_curve_risks,
    )
    unimmunized = build_unimmunized_portfolio(
        liability=liab,
        assets=assets,
        curve=base_curve,
        liab_curve_risk=liab_curve_risk,
        asset_curve_risks=asset_curve_risks,
    )

    portfolios = {
        "classical": classical,
        "curve_matched": curve_matched,
        "unimmunized": unimmunized,
    }
    scenarios, hist_meta = build_stress_scenarios(frame=frame)
    stress_results = evaluate_stress_scenarios(
        base_curve=base_curve,
        liability=liab,
        assets=assets,
        portfolios=portfolios,
        scenarios=scenarios,
    )

    return {
        "liability_schedule": liab,
        "liability_curve_risk": liab_curve_risk,
        "liability_flat": liab_flat,
        "flat_irr": flat_irr,
        "assets": assets,
        "asset_curve_risks": asset_curve_risks,
        "asset_flats": asset_flats,
        "portfolios": portfolios,
        "stress_results": stress_results,
        "historical_meta": hist_meta,
    }

"""Fixed-income and liability risk analytics: flat-yield (Exam FM) and curve-based measures.

Includes Macaulay/modified duration and convexity at a nominal semiannual yield i^(2),
effective duration and effective convexity via +/-1 bp parallel par-curve re-bootstrapping,
and key rate durations (2Y, 5Y, 10Y, 20Y, 30Y) with piecewise-linear par-curve weights summing
to 1 at every maturity.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from alm.config import BUMP, FACE, KEY_RATE_LABELS, KEY_RATE_TENORS, LIABILITY, LiabilityConfig
from alm.curve import BootstrappedCurve, bootstrap_from_par_grid


@dataclass(frozen=True)
class CashFlowSchedule:
    """Deterministic cash-flow stream with payment times in years."""

    times: np.ndarray
    amounts: np.ndarray

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=float)
        cf = np.asarray(self.amounts, dtype=float)
        if t.ndim != 1 or cf.ndim != 1 or len(t) != len(cf) or len(t) == 0:
            raise ValueError("times and amounts must be non-empty 1D arrays of equal length")
        if np.any(t <= 0.0):
            raise ValueError("all cash-flow times must be strictly positive")
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "amounts", cf)


def zero_coupon_bond(maturity: float, face: float = FACE) -> CashFlowSchedule:
    """Zero-coupon bond paying face at maturity."""
    return CashFlowSchedule(
        times=np.array([float(maturity)], dtype=float),
        amounts=np.array([float(face)], dtype=float),
    )


def coupon_bond(
    maturity: float,
    coupon_rate: float,
    face: float = FACE,
    freq: int = 2,
) -> CashFlowSchedule:
    """Fixed-rate bond paying semiannual (or freq-per-year) coupons plus face at maturity."""
    n_periods = round(maturity * freq)
    if n_periods < 1 or not np.isclose(n_periods / freq, maturity, atol=1e-9):
        raise ValueError(f"maturity={maturity} is not a positive multiple of 1/{freq} years")
    times = np.arange(1, n_periods + 1, dtype=float) / float(freq)
    amounts = np.full(n_periods, face * coupon_rate / float(freq), dtype=float)
    amounts[-1] += face
    return CashFlowSchedule(times=times, amounts=amounts)


def liability_schedule(cfg: LiabilityConfig = LIABILITY) -> CashFlowSchedule:
    """Deterministic annual liability: level payments over [first_year, last_year] + lump sum."""
    years = np.arange(cfg.first_year, cfg.last_year + 1, dtype=float)
    amounts = np.full(len(years), cfg.level_payment, dtype=float)
    lump_idx = int(cfg.lump_sum_year - cfg.first_year)
    if 0 <= lump_idx < len(amounts):
        amounts[lump_idx] += cfg.lump_sum
    else:
        years = np.append(years, float(cfg.lump_sum_year))
        amounts = np.append(amounts, cfg.lump_sum)
        order = np.argsort(years)
        years = years[order]
        amounts = amounts[order]
    return CashFlowSchedule(times=years, amounts=amounts)


@dataclass(frozen=True)
class FlatYieldMetrics:
    """Exam FM flat-yield analytics under nominal semiannual yield i^(2)."""

    yield_rate: float
    price: float
    macaulay_duration: float
    modified_duration: float
    convexity: float


def flat_price(schedule: CashFlowSchedule, yield_rate: float) -> float:
    """Present value of cash flows at nominal semiannual yield i^(2)."""
    half_factor = 1.0 + yield_rate / 2.0
    if half_factor <= 0.0:
        raise ValueError(f"yield_rate={yield_rate} produces non-positive discounting factor")
    discount = half_factor ** (-2.0 * schedule.times)
    return float(np.dot(schedule.amounts, discount))


def flat_yield_metrics(schedule: CashFlowSchedule, yield_rate: float) -> FlatYieldMetrics:
    """Price, Macaulay duration (years), modified duration, and convexity at yield i^(2)."""
    half_factor = 1.0 + yield_rate / 2.0
    if half_factor <= 0.0:
        raise ValueError(f"yield_rate={yield_rate} produces non-positive discounting factor")
    v_2t = half_factor ** (-2.0 * schedule.times)
    pv_terms = schedule.amounts * v_2t
    price = float(np.sum(pv_terms))
    if price <= 0.0:
        raise ValueError("schedule present value must be positive to compute duration/convexity")
    mac_dur = float(np.sum(schedule.times * pv_terms) / price)
    mod_dur = mac_dur / half_factor
    convexity = float(
        np.sum(schedule.times * (schedule.times + 0.5) * pv_terms)
        / (price * (half_factor**2))
    )
    return FlatYieldMetrics(
        yield_rate=float(yield_rate),
        price=price,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
    )


def implied_flat_yield(schedule: CashFlowSchedule, target_pv: float) -> float:
    """Solve for the nominal semiannual flat yield i^(2) matching target_pv."""
    if target_pv <= 0.0:
        raise ValueError("target_pv must be strictly positive")

    def objective(y: float) -> float:
        return flat_price(schedule, y) - target_pv

    from scipy.optimize import brentq

    return float(brentq(objective, -0.20, 1.00, xtol=1e-13, rtol=1e-13))


def key_rate_weights(
    maturities: Sequence[float] | np.ndarray,
    key_tenors: Sequence[float] = KEY_RATE_TENORS,
) -> np.ndarray:
    """Piecewise-linear key-rate bump weights of shape (n_keys, n_maturities).

    Weights are flat at 1 below the first key tenor and above the last key tenor,
    and partition unity (sum to 1.0) at every maturity.
    """
    t = np.asarray(maturities, dtype=float)
    ks = np.asarray(key_tenors, dtype=float)
    if len(ks) == 0 or (len(ks) > 1 and np.any(np.diff(ks) <= 0.0)):
        raise ValueError("key_tenors must be non-empty and strictly increasing")

    weights = np.zeros((len(ks), len(t)), dtype=float)
    if len(ks) == 1:
        weights[0, :] = 1.0
        return weights

    weights[0, :] = np.where(
        t <= ks[0],
        1.0,
        np.where(t < ks[1], (ks[1] - t) / (ks[1] - ks[0]), 0.0),
    )
    for i in range(1, len(ks) - 1):
        left, mid, right = ks[i - 1], ks[i], ks[i + 1]
        up = np.where((t > left) & (t <= mid), (t - left) / (mid - left), 0.0)
        down = np.where((t > mid) & (t < right), (right - t) / (right - mid), 0.0)
        weights[i, :] = up + down

    weights[-1, :] = np.where(
        t >= ks[-1],
        1.0,
        np.where(t > ks[-2], (t - ks[-2]) / (ks[-1] - ks[-2]), 0.0),
    )
    return weights


@dataclass(frozen=True)
class CurveRiskMetrics:
    """Curve-based risk measures via par-curve bumping with full re-bootstrapping."""

    price: float
    effective_duration: float
    effective_convexity: float
    krd: dict[str, float]


@dataclass(frozen=True)
class BumpedCurveCache:
    """Pre-bootstrapped bumped curves for fast, consistent risk evaluation across assets."""

    base: BootstrappedCurve
    parallel_up: BootstrappedCurve
    parallel_dn: BootstrappedCurve
    krd_up: tuple[BootstrappedCurve, ...]
    krd_dn: tuple[BootstrappedCurve, ...]
    key_labels: tuple[str, ...]
    bump: float


def build_bumped_curve_cache(
    curve: BootstrappedCurve,
    bump: float = BUMP,
    key_tenors: Sequence[float] = KEY_RATE_TENORS,
    key_labels: Sequence[str] = KEY_RATE_LABELS,
) -> BumpedCurveCache:
    """Pre-bootstrap +/-bump parallel and key-rate shifted par curves."""
    if len(key_tenors) != len(key_labels):
        raise ValueError("key_tenors and key_labels must have equal length")

    par_up = bootstrap_from_par_grid(
        curve.par_yields + bump,
        maturities=curve.maturities,
        input_tenors=curve.input_tenors,
        input_par_yields=curve.input_par_yields + bump,
    )
    par_dn = bootstrap_from_par_grid(
        curve.par_yields - bump,
        maturities=curve.maturities,
        input_tenors=curve.input_tenors,
        input_par_yields=curve.input_par_yields - bump,
    )

    weights = key_rate_weights(curve.maturities, key_tenors=key_tenors)
    in_weights = key_rate_weights(curve.input_tenors, key_tenors=key_tenors)

    krd_up_list: list[BootstrappedCurve] = []
    krd_dn_list: list[BootstrappedCurve] = []
    for i in range(len(key_tenors)):
        krd_up_list.append(
            bootstrap_from_par_grid(
                curve.par_yields + bump * weights[i],
                maturities=curve.maturities,
                input_tenors=curve.input_tenors,
                input_par_yields=curve.input_par_yields + bump * in_weights[i],
            )
        )
        krd_dn_list.append(
            bootstrap_from_par_grid(
                curve.par_yields - bump * weights[i],
                maturities=curve.maturities,
                input_tenors=curve.input_tenors,
                input_par_yields=curve.input_par_yields - bump * in_weights[i],
            )
        )

    return BumpedCurveCache(
        base=curve,
        parallel_up=par_up,
        parallel_dn=par_dn,
        krd_up=tuple(krd_up_list),
        krd_dn=tuple(krd_dn_list),
        key_labels=tuple(key_labels),
        bump=float(bump),
    )


def curve_risk_metrics(
    schedule: CashFlowSchedule,
    curve: BootstrappedCurve,
    bump: float = BUMP,
    key_tenors: Sequence[float] = KEY_RATE_TENORS,
    key_labels: Sequence[str] = KEY_RATE_LABELS,
    cache: BumpedCurveCache | None = None,
) -> CurveRiskMetrics:
    """Compute curve PV, effective duration/convexity, and KRDs for a cash-flow schedule."""
    bumped = (
        build_bumped_curve_cache(curve, bump=bump, key_tenors=key_tenors, key_labels=key_labels)
        if cache is None
        else cache
    )
    h = bumped.bump
    p0 = bumped.base.price_cashflows(schedule.times, schedule.amounts)
    if p0 <= 0.0:
        raise ValueError("present value must be positive to compute duration/convexity")
    p_up = bumped.parallel_up.price_cashflows(schedule.times, schedule.amounts)
    p_dn = bumped.parallel_dn.price_cashflows(schedule.times, schedule.amounts)

    eff_dur = (p_dn - p_up) / (2.0 * p0 * h)
    eff_conv = (p_up + p_dn - 2.0 * p0) / (p0 * (h**2))

    krds: dict[str, float] = {}
    for label, c_up, c_dn in zip(
        bumped.key_labels, bumped.krd_up, bumped.krd_dn, strict=True
    ):
        kp_up = c_up.price_cashflows(schedule.times, schedule.amounts)
        kp_dn = c_dn.price_cashflows(schedule.times, schedule.amounts)
        krds[label] = float((kp_dn - kp_up) / (2.0 * p0 * h))

    return CurveRiskMetrics(
        price=float(p0),
        effective_duration=float(eff_dur),
        effective_convexity=float(eff_conv),
        krd=krds,
    )

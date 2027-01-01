"""Tests for flat-yield (Exam FM) analytics, effective risk measures, and KRDs."""

import numpy as np
import pytest

from alm.config import CURVE_TENORS, KEY_RATE_LABELS, KEY_RATE_TENORS
from alm.curve import bootstrap_curve
from alm.risk import (
    coupon_bond,
    curve_risk_metrics,
    flat_price,
    flat_yield_metrics,
    implied_flat_yield,
    key_rate_weights,
    liability_schedule,
    zero_coupon_bond,
)


@pytest.mark.parametrize("maturity", [0.5, 2.0, 5.0, 10.0, 15.0, 30.0])
@pytest.mark.parametrize("yield_rate", [0.01, 0.045, 0.08])
def test_zero_coupon_macaulay_duration_equals_maturity(
    maturity: float,
    yield_rate: float,
) -> None:
    """For any zero-coupon bond, Macaulay duration equals exact maturity and matches Exam FM."""
    bond = zero_coupon_bond(maturity=maturity, face=100.0)
    m = flat_yield_metrics(bond, yield_rate)

    expected_price = 100.0 * (1.0 + yield_rate / 2.0) ** (-2.0 * maturity)
    expected_mod = maturity / (1.0 + yield_rate / 2.0)
    expected_conv = maturity * (maturity + 0.5) / ((1.0 + yield_rate / 2.0) ** 2)

    assert np.isclose(m.price, expected_price, rtol=1e-12)
    assert np.isclose(m.macaulay_duration, maturity, atol=1e-12)
    assert np.isclose(m.modified_duration, expected_mod, atol=1e-12)
    assert np.isclose(m.convexity, expected_conv, rtol=1e-12)


def test_flat_yield_analytic_derivatives_match_finite_differences() -> None:
    """Modified duration and convexity match central finite differences of flat_price."""
    sched = liability_schedule()
    y0 = 0.05
    h = 1e-5
    metrics = flat_yield_metrics(sched, y0)
    p0 = flat_price(sched, y0)
    p_up = flat_price(sched, y0 + h)
    p_dn = flat_price(sched, y0 - h)

    fd_mod_dur = (p_dn - p_up) / (2.0 * p0 * h)
    fd_conv = (p_up + p_dn - 2.0 * p0) / (p0 * h * h)

    assert np.isclose(metrics.modified_duration, fd_mod_dur, rtol=1e-7)
    assert np.isclose(metrics.convexity, fd_conv, rtol=1e-5)

    # Round-trip implied flat yield
    y_solved = implied_flat_yield(sched, p0)
    assert np.isclose(y_solved, y0, atol=1e-12)


def test_key_rate_weights_partition_unity() -> None:
    """Piecewise-linear KRD weights are non-negative, flat outside [2Y, 30Y], and sum to 1."""
    grid = np.linspace(0.5, 35.0, 70)
    weights = key_rate_weights(grid, key_tenors=KEY_RATE_TENORS)

    assert weights.shape == (len(KEY_RATE_TENORS), len(grid))
    assert np.all(weights >= 0.0)
    assert np.all(weights <= 1.0)
    assert np.allclose(weights.sum(axis=0), 1.0, atol=1e-14)

    # Flat below 2Y and above 30Y
    assert np.allclose(weights[0, grid <= 2.0], 1.0)
    assert np.allclose(weights[-1, grid >= 30.0], 1.0)


@pytest.mark.parametrize(
    "par_yields",
    [
        # Flat curve
        [0.045] * len(CURVE_TENORS),
        # Upward-sloping curve
        [0.035, 0.037, 0.040, 0.042, 0.045, 0.047, 0.049, 0.053, 0.054],
        # Inverted curve with equal adjacent 7Y and 10Y tenors (like 2023-12-29)
        [0.0526, 0.0479, 0.0423, 0.0401, 0.0384, 0.0388, 0.0388, 0.0420, 0.0403],
    ],
)
def test_sum_of_krds_matches_effective_duration(par_yields: list[float]) -> None:
    """Sum of key-rate durations must match effective duration across curve shapes."""
    curve = bootstrap_curve(par_yields)
    schedules = [
        liability_schedule(),
        zero_coupon_bond(10.0),
        coupon_bond(20.0, coupon_rate=curve.par_yield_at(20.0)),
    ]
    for sched in schedules:
        risk = curve_risk_metrics(sched, curve)
        krd_sum = sum(risk.krd.values())
        assert np.isclose(krd_sum, risk.effective_duration, rtol=1e-4, atol=1e-4), (
            f"sum(KRD)={krd_sum:.6f} vs eff_dur={risk.effective_duration:.6f}"
        )


def test_a_par_bond_at_a_key_tenor_has_all_its_duration_at_that_key() -> None:
    """Its price depends on its own par yield only, so every other key rate duration is zero."""
    curve = bootstrap_curve([0.0466, 0.0482, 0.0498, 0.05, 0.0504, 0.0512, 0.0521, 0.0562, 0.0559])
    assert 20.0 in KEY_RATE_TENORS
    for tenor, label in zip(KEY_RATE_TENORS, KEY_RATE_LABELS, strict=True):
        risk = curve_risk_metrics(coupon_bond(tenor, curve.par_yield_at(tenor)), curve)
        assert risk.krd[label] == pytest.approx(risk.effective_duration, rel=1e-6)
        assert all(abs(v) < 1e-6 for other, v in risk.krd.items() if other != label)


def test_flat_curve_effective_duration_matches_modified_duration() -> None:
    """On a flat par curve, effective duration and convexity match Exam FM flat analytics."""
    y = 0.05
    curve = bootstrap_curve([y] * len(CURVE_TENORS))
    sched = liability_schedule()
    flat_m = flat_yield_metrics(sched, y)
    curve_m = curve_risk_metrics(sched, curve)

    assert np.isclose(curve_m.price, flat_m.price, rtol=1e-12)
    assert np.isclose(curve_m.effective_duration, flat_m.modified_duration, rtol=1e-5)
    assert np.isclose(curve_m.effective_convexity, flat_m.convexity, rtol=1e-4)

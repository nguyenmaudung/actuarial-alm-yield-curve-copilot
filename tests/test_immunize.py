"""Tests for classical Redington immunization, curve/KRD immunization, and stress tests."""

import json

import numpy as np
import pandas as pd
import pytest

from alm.config import (
    BUMP,
    CONVEXITY_MARGIN,
    CURVE_LABELS,
    CURVE_TENORS,
    KEY_RATE_LABELS,
    KEY_RATE_TENORS,
)
from alm.curve import bootstrap_curve, shift_curve
from alm.immunize import (
    build_asset_universe,
    build_stress_scenarios,
    build_unimmunized_portfolio,
    evaluate_shift,
    find_historical_stress_dates,
    flat_surplus_under_shift,
    run_immunization_suite,
    solve_classical_redington,
    solve_curve_immunization,
    twist_shift_vector,
)
from alm.pipeline import build_alm_metrics
from alm.risk import curve_risk_metrics, implied_flat_yield, liability_schedule

LATEST_PAR = [0.0466, 0.0482, 0.0498, 0.0500, 0.0504, 0.0512, 0.0521, 0.0562, 0.0559]
BUTTERFLY_UNIT = np.where(np.array(CURVE_TENORS) == 20.0, 1.0, 0.0)


def _first_order_change(schedule, curve, shifts: np.ndarray) -> float:
    """PV change that the key rate durations predict for a shock given at the quoted tenors."""
    risk = curve_risk_metrics(schedule, curve)
    at_keys = np.interp(KEY_RATE_TENORS, CURVE_TENORS, shifts)
    return -risk.price * sum(
        risk.krd[label] * move for label, move in zip(KEY_RATE_LABELS, at_keys, strict=True)
    )


def _synthetic_frame() -> pd.DataFrame:
    """Small deterministic 4-date Treasury fixture spanning 2022, 2023 inversion/YE, and 2026."""
    rows = [
        ("2022-01-03", [0.0022, 0.0040, 0.0078, 0.0104, 0.0137, 0.0155, 0.0163, 0.0205, 0.0201]),
        ("2023-07-03", [0.0553, 0.0543, 0.0494, 0.0456, 0.0419, 0.0403, 0.0386, 0.0408, 0.0387]),
        ("2023-12-29", [0.0526, 0.0479, 0.0423, 0.0401, 0.0384, 0.0388, 0.0388, 0.0420, 0.0403]),
        ("2026-12-31", [0.0466, 0.0482, 0.0498, 0.0500, 0.0504, 0.0512, 0.0521, 0.0562, 0.0559]),
    ]
    records = []
    for date_str, vals in rows:
        rec = {"date": pd.Timestamp(date_str)}
        for lbl, v in zip(CURVE_LABELS, vals, strict=True):
            rec[lbl] = v
        records.append(rec)
    return pd.DataFrame(records)


def test_classical_redington_identities_and_local_surplus() -> None:
    """Verify Redington PV/duration residuals <= 1e-6, Conv_A > Conv_L, and +/-1bp surplus."""
    par = [0.0466, 0.0482, 0.0498, 0.0500, 0.0504, 0.0512, 0.0521, 0.0562, 0.0559]
    curve = bootstrap_curve(par)
    liab = liability_schedule()
    assets = build_asset_universe(curve)
    liab_pv = curve.price_cashflows(liab.times, liab.amounts)
    flat_y = implied_flat_yield(liab, liab_pv)

    sol = solve_classical_redington(liability=liab, assets=assets, flat_yield=flat_y, curve=curve)

    assert np.all(sol.pv_weights >= -1e-12)
    assert np.all(sol.units >= -1e-12)
    assert sol.pv_rel_error <= 1e-6
    assert sol.duration_rel_error <= 1e-6
    assert sol.convexity_assets > sol.convexity_liability

    # Under +/-1 bp flat parallel shifts, surplus change >= -1e-8 * PV_L (actually > 0).
    s_plus = flat_surplus_under_shift(liab, assets, sol.units, flat_y, +BUMP)
    s_minus = flat_surplus_under_shift(liab, assets, sol.units, flat_y, -BUMP)
    tol = -1e-8 * sol.pv_liability
    assert s_plus >= tol, f"Surplus under +1 bp flat shift was {s_plus}"
    assert s_minus >= tol, f"Surplus under -1 bp flat shift was {s_minus}"


def test_curve_immunization_matches_pv_duration_and_reduces_krd_mismatch() -> None:
    """Curve-based solver matches PV/effective duration and lowers KRD L2 vs un-immunized."""
    par = [0.0466, 0.0482, 0.0498, 0.0500, 0.0504, 0.0512, 0.0521, 0.0562, 0.0559]
    curve = bootstrap_curve(par)
    liab = liability_schedule()
    assets = build_asset_universe(curve)

    flat_y = implied_flat_yield(liab, curve.price_cashflows(liab.times, liab.amounts))
    classical = solve_classical_redington(liab, assets, flat_y, curve=curve)
    curve_sol = solve_curve_immunization(liab, assets, curve)
    unimm = build_unimmunized_portfolio(liab, assets, curve)

    assert np.all(curve_sol.units >= -1e-12)
    assert curve_sol.pv_rel_error <= 1e-6
    assert curve_sol.duration_rel_error <= 1e-6
    assert curve_sol.krd_mismatch_l2 <= classical.krd_mismatch_l2 + 1e-4
    assert curve_sol.krd_mismatch_l2 < unimm.krd_mismatch_l2


def test_stress_suite_and_historical_date_detection() -> None:
    """Stress suite detects historical dates dynamically and protects surplus under rate drops."""
    frame = _synthetic_frame()
    hist = find_historical_stress_dates(frame)
    assert hist["most_inverted_2s10s_date"] == "2023-07-03"
    assert hist["last_business_day_2023"] == "2023-12-29"

    latest_par = frame.iloc[-1][list(CURVE_LABELS)].to_numpy(dtype=float)
    base_curve = bootstrap_curve(latest_par)
    suite = run_immunization_suite(base_curve=base_curve, frame=frame)

    stress_map = {s["scenario_id"]: s for s in suite["stress_results"]}
    assert set(stress_map.keys()) == {
        "parallel_up_200bp",
        "parallel_down_200bp",
        "steepener_2s30s",
        "flattener_2s30s",
        "butterfly_20y",
        "hist_2022_to_max_inversion",
        "hist_2022_to_2023_ye",
    }

    # Under a -200 bp rally, the short-duration un-immunized 5Y bond loses far more surplus.
    down = stress_map["parallel_down_200bp"]["portfolios"]
    unimm_abs = abs(down["unimmunized"]["surplus_change"])
    assert abs(down["curve_matched"]["surplus_change"]) < unimm_abs
    assert abs(down["classical"]["surplus_change"]) < unimm_abs


def test_zero_shift_changes_nothing_and_classical_gap_is_reported() -> None:
    """A zero shock moves no value; the classical flat-yield match is not exact on the curve."""
    frame = _synthetic_frame()
    curve = bootstrap_curve(frame.iloc[-1][list(CURVE_LABELS)].to_numpy(dtype=float))
    suite = run_immunization_suite(base_curve=curve, frame=frame)
    holdings = {key: sol.units for key, sol in suite["portfolios"].items()}
    unchanged = evaluate_shift(
        curve,
        suite["liability_schedule"],
        suite["assets"],
        holdings,
        np.zeros(len(CURVE_LABELS)),
    )
    assert abs(unchanged["liability_pv_change"]) < 1e-6
    for result in unchanged["portfolios"].values():
        assert abs(result["surplus_change"]) < 1e-6

    metrics = build_alm_metrics(frame)
    classical = metrics["portfolios"]["classical"]
    assert classical["curve_basis_surplus"] == round(
        classical["curve_pv_assets"] - metrics["liability"]["curve_pv"], 4
    )
    assert abs(metrics["portfolios"]["curve_matched"]["curve_basis_surplus"]) < 1.0
    matched = metrics["portfolios"]["curve_matched"]
    assert matched["krd_min_l1_mismatch_long_only"] >= 0.0


def test_metrics_pipeline_is_strictly_deterministic() -> None:
    """Re-running build_alm_metrics reproduces identical JSON output with no timestamps."""
    frame = _synthetic_frame()
    m1 = build_alm_metrics(frame)
    m2 = build_alm_metrics(frame)

    s1 = json.dumps(m1, indent=2, sort_keys=False, allow_nan=False)
    s2 = json.dumps(m2, indent=2, sort_keys=False, allow_nan=False)
    assert s1 == s2
    assert "timestamp" not in s1.lower()


def test_a_twist_moves_unquoted_maturities_by_the_stated_amount() -> None:
    """Linear from -/+50 bp at 2Y to +/-50 bp at 30Y means that at every maturity, 15Y included."""
    curve = bootstrap_curve(LATEST_PAR)
    share = np.clip(curve.maturities - 2.0, 0.0, 28.0) / 28.0
    for sign in (1.0, -1.0):
        shocked = shift_curve(curve, twist_shift_vector(-50.0 * sign, 50.0 * sign))
        moved_bp = (shocked.par_yields - curve.par_yields) * 10_000.0
        assert moved_bp == pytest.approx(sign * (-50.0 + 100.0 * share), abs=1e-9)

    # A parallel shift is the same whether applied to the quotes or to the interpolated grid.
    requoted = bootstrap_curve(np.array(LATEST_PAR) + 0.02)
    shifted = shift_curve(curve, np.full(len(CURVE_TENORS), 0.02))
    assert shifted.discount_factors == pytest.approx(requoted.discount_factors, rel=1e-12)

    with pytest.raises(ValueError, match="one value per input tenor"):
        shift_curve(curve, np.array([0.01]))


@pytest.mark.parametrize(
    "shifts",
    [
        twist_shift_vector(-0.1, 0.1),
        twist_shift_vector(0.1, -0.1),
        0.1e-4 * BUTTERFLY_UNIT,
    ],
    ids=["steepener", "flattener", "butterfly"],
)
def test_small_shocks_move_values_as_the_key_rate_durations_say(shifts: np.ndarray) -> None:
    """Stress revaluation and key rate durations must describe the same curve move."""
    curve = bootstrap_curve(LATEST_PAR)
    shocked = shift_curve(curve, shifts)
    schedules = [liability_schedule(), *(a.schedule for a in build_asset_universe(curve))]
    for schedule in schedules:
        base = curve.price_cashflows(schedule.times, schedule.amounts)
        actual = shocked.price_cashflows(schedule.times, schedule.amounts) - base
        predicted = _first_order_change(schedule, curve, shifts)
        assert actual == pytest.approx(predicted, abs=1e-7 * base)


def test_twist_stress_signs_follow_the_key_rate_durations() -> None:
    """The 50 bp flattener and steepener move the liability and the hedge the way KRDs predict."""
    curve = bootstrap_curve(LATEST_PAR)
    suite = run_immunization_suite(base_curve=curve)
    units = suite["portfolios"]["curve_matched"].units
    stress = {s["scenario_id"]: s for s in suite["stress_results"]}
    scenarios = {s.scenario_id: s for s in build_stress_scenarios()[0]}

    for scenario_id in ("steepener_2s30s", "flattener_2s30s"):
        shifts = scenarios[scenario_id].shifts
        liability = _first_order_change(suite["liability_schedule"], curve, shifts)
        assets = sum(
            u * _first_order_change(a.schedule, curve, shifts)
            for u, a in zip(units, suite["assets"], strict=True)
        )
        result = stress[scenario_id]
        assert result["liability_pv_change"] * liability > 0.0
        assert result["portfolios"]["curve_matched"]["surplus_change"] * (assets - liability) > 0.0

    assert stress["flattener_2s30s"]["liability_pv_change"] < 0.0
    assert stress["steepener_2s30s"]["liability_pv_change"] > 0.0


def test_the_butterfly_moves_only_the_20_year_quote() -> None:
    scenarios = {s.scenario_id: s for s in build_stress_scenarios()[0]}
    shifts_bp = scenarios["butterfly_20y"].shifts * 10_000.0
    assert shifts_bp == pytest.approx(50.0 * BUTTERFLY_UNIT)


def test_redington_takes_the_least_convexity_allowed_and_then_diversifies() -> None:
    """Excess convexity is twist exposure; equal weighting must not buy it back."""
    curve = bootstrap_curve(LATEST_PAR)
    liab = liability_schedule()
    assets = build_asset_universe(curve)
    flat_y = implied_flat_yield(liab, curve.price_cashflows(liab.times, liab.amounts))

    sol = solve_classical_redington(liability=liab, assets=assets, flat_yield=flat_y)

    ratio = sol.convexity_assets / sol.convexity_liability
    assert ratio == pytest.approx(1.0 + CONVEXITY_MARGIN, rel=1e-8)
    # Tie-break among the minimum-convexity portfolios: no bond dominates (a vertex would).
    assert float(sol.pv_weights.max()) < 0.3

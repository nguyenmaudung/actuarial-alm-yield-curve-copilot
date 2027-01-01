"""Tests for classical Redington immunization, curve/KRD immunization, and stress tests."""

import json

import numpy as np
import pandas as pd

from alm.config import BUMP, CURVE_LABELS
from alm.curve import bootstrap_curve
from alm.immunize import (
    build_asset_universe,
    build_unimmunized_portfolio,
    evaluate_shift,
    find_historical_stress_dates,
    flat_surplus_under_shift,
    run_immunization_suite,
    solve_classical_redington,
    solve_curve_immunization,
)
from alm.pipeline import build_alm_metrics
from alm.risk import implied_flat_yield, liability_schedule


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

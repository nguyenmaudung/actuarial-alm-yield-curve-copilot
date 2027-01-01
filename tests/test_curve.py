"""Tests for Treasury par-curve PCHIP interpolation and spot/forward bootstrapping."""

import numpy as np
import pytest

from alm.config import CURVE_TENORS, DATA_RAW, PROCESSED_CSV, YEARS
from alm.curve import bootstrap_curve, validate_dataset_curves
from alm.data import build_par_dataset, load_par_dataset


def test_flat_par_curve_gives_flat_spot_and_forward() -> None:
    """A flat par curve at yield c must bootstrap to spot == forward == c everywhere."""
    flat_rate = 0.045
    par_yields = np.full(len(CURVE_TENORS), flat_rate, dtype=float)
    curve = bootstrap_curve(par_yields)

    assert np.all(curve.discount_factors > 0.0)
    assert np.allclose(curve.par_yields, flat_rate, atol=1e-12)
    assert np.allclose(curve.spot_rates, flat_rate, atol=1e-12)
    assert np.allclose(curve.forward_rates, flat_rate, atol=1e-12)

    expected_df = (1.0 + flat_rate / 2.0) ** (-2.0 * curve.maturities)
    assert np.allclose(curve.discount_factors, expected_df, atol=1e-12)

    # Log-linear DF interpolation at off-grid maturities is exact for a flat curve.
    for t in (0.25, 1.25, 4.75, 15.3):
        expected = (1.0 + flat_rate / 2.0) ** (-2.0 * t)
        assert np.isclose(curve.discount_factor(t), expected, atol=1e-12)


@pytest.mark.parametrize(
    "par_yields",
    [
        # Upward-sloping curve
        [0.030, 0.033, 0.037, 0.039, 0.042, 0.044, 0.046, 0.050, 0.051],
        # Deeply inverted curve (similar to mid-2023)
        [0.055, 0.054, 0.049, 0.045, 0.042, 0.040, 0.039, 0.041, 0.039],
        # Low-rate steep curve (similar to early 2022)
        [0.0022, 0.0040, 0.0078, 0.0104, 0.0137, 0.0155, 0.0163, 0.0205, 0.0201],
    ],
)
def test_par_bonds_reprice_to_100_within_1e_10(par_yields: list[float]) -> None:
    """Every par bond on the semiannual grid and observed tenors reprices to 100 within 1e-10."""
    curve = bootstrap_curve(par_yields)
    assert np.all(curve.discount_factors > 0.0)

    for tenor in CURVE_TENORS:
        price = curve.reprice_par_bond(tenor)
        assert abs(price - 100.0) < 1e-10, f"tenor={tenor} repriced to {price}"

    for maturity in curve.maturities:
        price = curve.reprice_par_bond(float(maturity))
        assert abs(price - 100.0) < 1e-10


def test_log_linear_df_interpolation_monotonicity_and_bounds() -> None:
    """Log-linear DF interpolation matches nodes exactly and interpolates smoothly in between."""
    par = [0.040, 0.042, 0.044, 0.045, 0.046, 0.047, 0.048, 0.051, 0.052]
    curve = bootstrap_curve(par)

    assert np.isclose(curve.discount_factor(0.0), 1.0, atol=1e-15)
    for t, df_node in zip(curve.maturities, curve.discount_factors, strict=True):
        assert np.isclose(curve.discount_factor(float(t)), float(df_node), atol=1e-15)

    mid_df = curve.discount_factor(2.25)
    expected_mid = float(np.sqrt(curve.discount_factor(2.0) * curve.discount_factor(2.5)))
    assert np.isclose(mid_df, expected_mid, atol=1e-15)

    with pytest.raises(ValueError, match="maturities must lie"):
        curve.discount_factor(31.0)


def test_discount_factors_positive_on_every_dataset_date() -> None:
    """Bootstrap every date in the 2022-2026 Treasury dataset and assert DF > 0 everywhere."""
    if PROCESSED_CSV.exists():
        frame = load_par_dataset(PROCESSED_CSV)
    elif all((DATA_RAW / f"par_yield_{y}.csv").exists() for y in YEARS):
        frame, _ = build_par_dataset(DATA_RAW, YEARS)
    else:
        pytest.skip("Neither processed CSV nor raw Treasury CSVs are available")

    summary = validate_dataset_curves(frame)
    assert summary["dates_checked"] > 0
    assert summary["nonpositive_df_dates"] == [], (
        f"Non-positive DFs found: {summary['nonpositive_df_dates'][:5]}"
    )
    assert summary["df_positive_all_dates"] is True
    assert summary["min_df_across_dataset"] > 0.0
    assert summary["max_par_reprice_error"] < 1e-10

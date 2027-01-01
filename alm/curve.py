"""Treasury par-curve interpolation and spot/forward bootstrapping.

CMT par yields are quoted on a bond-equivalent (semiannual) basis. Par yields at the
bootstrapping tenors are interpolated to every half-year node (0.5..30.0) using PCHIP,
discount factors are bootstrapped recursively, and discount factors between nodes use
log-linear interpolation.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from alm.config import CURVE_LABELS, CURVE_TENORS, GRID_STEP, MAX_MATURITY


def half_year_grid(
    step: float = GRID_STEP,
    max_maturity: float = MAX_MATURITY,
) -> np.ndarray:
    """Return the semiannual maturity grid [0.5, 1.0, ..., max_maturity]."""
    n_steps = round(max_maturity / step)
    if not np.isclose(n_steps * step, max_maturity, atol=1e-12):
        raise ValueError(f"max_maturity={max_maturity} must be an integer multiple of step={step}")
    return np.arange(1, n_steps + 1, dtype=float) * step


def interpolate_par_curve(
    par_yields: Sequence[float] | np.ndarray,
    tenors: Sequence[float] = CURVE_TENORS,
    maturities: np.ndarray | None = None,
) -> np.ndarray:
    """Interpolate par yields onto the semiannual grid using PCHIP on maturity."""
    x = np.asarray(tenors, dtype=float)
    y = np.asarray(par_yields, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("tenors and par_yields must be 1D sequences of equal length")
    if np.any(np.isnan(y)):
        raise ValueError("par_yields contains NaN values")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("tenors must be strictly increasing")
    grid = half_year_grid() if maturities is None else np.asarray(maturities, dtype=float)
    interpolator = PchipInterpolator(x, y)
    return np.asarray(interpolator(grid), dtype=float)


@dataclass(frozen=True)
class BootstrappedCurve:
    """Bootstrapped Treasury curve on the semiannual maturity grid."""

    input_tenors: np.ndarray
    input_par_yields: np.ndarray
    maturities: np.ndarray
    par_yields: np.ndarray
    discount_factors: np.ndarray
    spot_rates: np.ndarray
    forward_rates: np.ndarray

    def df_at(self, times: Sequence[float] | np.ndarray) -> np.ndarray:
        """Log-linearly interpolated discount factors for an array of maturities in years."""
        t = np.asarray(times, dtype=float)
        if np.any(t < 0.0) or np.any(t > float(self.maturities[-1]) + 1e-12):
            raise ValueError(
                f"maturities must lie within [0.0, {float(self.maturities[-1])}]"
            )
        t_clipped = np.clip(t, 0.0, float(self.maturities[-1]))
        t_nodes = np.concatenate(([0.0], self.maturities))
        log_df_nodes = np.concatenate(([0.0], np.log(self.discount_factors)))
        return np.exp(np.interp(t_clipped, t_nodes, log_df_nodes))

    def discount_factor(self, maturity: float) -> float:
        """Log-linearly interpolated discount factor at a single maturity (years)."""
        return float(self.df_at(np.array([maturity], dtype=float))[0])

    def spot_rate(self, maturity: float) -> float:
        """Bond-equivalent (semiannual) spot rate at any maturity in (0, max_maturity]."""
        if maturity <= 0.0:
            raise ValueError("maturity must be strictly positive")
        df = self.discount_factor(maturity)
        return float(2.0 * (df ** (-1.0 / (2.0 * maturity)) - 1.0))

    def price_cashflows(
        self,
        times: Sequence[float] | np.ndarray,
        amounts: Sequence[float] | np.ndarray,
    ) -> float:
        """Present value of a cash-flow schedule under the bootstrapped discount curve."""
        t = np.asarray(times, dtype=float)
        cf = np.asarray(amounts, dtype=float)
        if t.shape != cf.shape:
            raise ValueError("times and amounts must have the same shape")
        return float(np.dot(cf, self.df_at(t)))

    def par_yield_at(self, maturity: float) -> float:
        """Exact par coupon rate (BEY) implied by the curve for a semiannual maturity."""
        idx = int(np.argmin(np.abs(self.maturities - maturity)))
        if not np.isclose(self.maturities[idx], maturity, atol=1e-9):
            raise ValueError(f"maturity={maturity} is not on the semiannual grid")
        return float(self.par_yields[idx])

    def reprice_par_bond(
        self,
        maturity: float,
        coupon_rate: float | None = None,
        face: float = 100.0,
    ) -> float:
        """Price a semiannual par bond on the bootstrapped discount curve."""
        n_periods = round(maturity * 2.0)
        if n_periods < 1 or not np.isclose(n_periods * 0.5, maturity, atol=1e-9):
            raise ValueError(f"maturity={maturity} must be a positive multiple of 0.5 years")
        rate = self.par_yield_at(maturity) if coupon_rate is None else float(coupon_rate)
        times = np.arange(1, n_periods + 1, dtype=float) * 0.5
        amounts = np.full(n_periods, face * rate / 2.0, dtype=float)
        amounts[-1] += face
        return self.price_cashflows(times, amounts)


def bootstrap_from_par_grid(
    par_grid: Sequence[float] | np.ndarray,
    maturities: np.ndarray | None = None,
    input_tenors: Sequence[float] = CURVE_TENORS,
    input_par_yields: Sequence[float] | np.ndarray | None = None,
) -> BootstrappedCurve:
    """Bootstrap discount factors, BEY spot rates, and 6M forwards from a half-year par grid."""
    grid = half_year_grid() if maturities is None else np.asarray(maturities, dtype=float)
    par = np.asarray(par_grid, dtype=float)
    if grid.ndim != 1 or par.ndim != 1 or len(grid) != len(par):
        raise ValueError("maturities and par_grid must be 1D arrays of equal length")
    if len(grid) == 0 or not np.isclose(grid[0], 0.5, atol=1e-12):
        raise ValueError("maturities grid must start at 0.5 years")
    if len(grid) > 1 and not np.allclose(np.diff(grid), 0.5, atol=1e-12):
        raise ValueError("maturities grid must use uniform 0.5-year spacing")

    n = len(grid)
    df = np.empty(n, dtype=float)
    denom_0 = 1.0 + par[0] / 2.0
    if denom_0 <= 0.0:
        raise ValueError(f"Non-positive 6M compounding factor at par={par[0]}")
    df[0] = 1.0 / denom_0
    cum_df = df[0]

    for i in range(1, n):
        half_c = par[i] / 2.0
        denom = 1.0 + half_c
        if denom <= 0.0:
            raise ValueError(f"Non-positive compounding factor at t={grid[i]} (par={par[i]})")
        df_i = (1.0 - half_c * cum_df) / denom
        if df_i <= 0.0 or not np.isfinite(df_i):
            raise ValueError(
                f"Non-positive discount factor DF={df_i:.6g} at maturity t={grid[i]}Y"
            )
        df[i] = df_i
        cum_df += df_i

    spot = 2.0 * (df ** (-1.0 / (2.0 * grid)) - 1.0)
    prev_df = np.concatenate(([1.0], df[:-1]))
    forward = 2.0 * (prev_df / df - 1.0)

    in_t = np.asarray(input_tenors, dtype=float)
    if input_par_yields is None:
        in_y = np.interp(in_t, grid, par)
    else:
        in_y = np.asarray(input_par_yields, dtype=float)

    return BootstrappedCurve(
        input_tenors=in_t,
        input_par_yields=in_y,
        maturities=grid,
        par_yields=par,
        discount_factors=df,
        spot_rates=spot,
        forward_rates=forward,
    )


def bootstrap_curve(
    par_yields: Sequence[float] | np.ndarray,
    tenors: Sequence[float] = CURVE_TENORS,
    step: float = GRID_STEP,
    max_maturity: float = MAX_MATURITY,
) -> BootstrappedCurve:
    """Interpolate input CMT par yields with PCHIP and bootstrap the full semiannual curve."""
    grid = half_year_grid(step=step, max_maturity=max_maturity)
    par_grid = interpolate_par_curve(par_yields=par_yields, tenors=tenors, maturities=grid)
    return bootstrap_from_par_grid(
        par_grid=par_grid,
        maturities=grid,
        input_tenors=tenors,
        input_par_yields=np.asarray(par_yields, dtype=float),
    )


def shift_curve(
    curve: BootstrappedCurve, shifts: Sequence[float] | np.ndarray
) -> BootstrappedCurve:
    """Add a par-yield shock to a curve and re-bootstrap it.

    `shifts` (decimals) are given at curve.input_tenors and are linear in maturity between them.
    They are added to the half-year par grid, as the key rate bumps are. PCHIP is not re-run on the
    shocked quotes: it is nonlinear, so re-running it moves unquoted maturities by amounts that
    neither the stated shock nor the key rate durations describe.
    """
    delta = np.asarray(shifts, dtype=float)
    if delta.shape != curve.input_tenors.shape:
        raise ValueError("shifts must have one value per input tenor")
    return bootstrap_from_par_grid(
        curve.par_yields + np.interp(curve.maturities, curve.input_tenors, delta),
        maturities=curve.maturities,
        input_tenors=curve.input_tenors,
        input_par_yields=curve.input_par_yields + delta,
    )


def validate_dataset_curves(frame: pd.DataFrame) -> dict:
    """Bootstrap every complete date in the dataset and report any non-positive DF exceptions."""
    failures: list[dict[str, str]] = []
    min_df = float("inf")
    max_reprice_error = 0.0
    checked = 0

    dates = frame["date"].dt.strftime("%Y-%m-%d").tolist()
    values = frame[list(CURVE_LABELS)].to_numpy(dtype=float)

    for date_str, row_vals in zip(dates, values, strict=True):
        if np.isnan(row_vals).any():
            continue
        checked += 1
        try:
            curve = bootstrap_curve(row_vals)
        except ValueError as exc:
            failures.append({"date": date_str, "error": str(exc)})
            continue
        row_min_df = float(np.min(curve.discount_factors))
        if row_min_df < min_df:
            min_df = row_min_df
        for tenor in CURVE_TENORS:
            err = abs(curve.reprice_par_bond(tenor) - 100.0)
            if err > max_reprice_error:
                max_reprice_error = err

    return {
        "dates_checked": checked,
        "df_positive_all_dates": len(failures) == 0,
        "nonpositive_df_dates": failures,
        "min_df_across_dataset": None if not np.isfinite(min_df) else min_df,
        "max_par_reprice_error": max_reprice_error,
    }

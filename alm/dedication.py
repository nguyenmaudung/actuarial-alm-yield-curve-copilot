"""Cash-flow matching (dedication): the cheapest long-only bond set that pays every liability.

Cash that arrives early is carried to the next payment date at zero interest, so no path of rates
can leave a payment unfunded and nothing has to be sold or rebalanced.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from alm.config import GRID_STEP
from alm.curve import BootstrappedCurve
from alm.immunize import AssetInstrument, StressScenario, build_asset_universe, evaluate_shift
from alm.risk import CashFlowSchedule


@dataclass(frozen=True)
class Dedication:
    """A solved cash-flow match on a half-year grid ending at the last liability payment."""

    units: np.ndarray
    cost: float  # market value of the bonds on the curve
    times: np.ndarray
    received: np.ndarray  # bond cash on each date
    paid: np.ndarray  # liability payment on each date
    balance: np.ndarray  # cash carried after paying


def _on_grid(schedule: CashFlowSchedule, times: np.ndarray) -> np.ndarray:
    """Cash of one schedule on each grid date; payments after the last date are not counted."""
    cash = np.zeros(len(times))
    for time, amount in zip(schedule.times, schedule.amounts, strict=True):
        if time <= times[-1] + 1e-9:
            k = round(time / GRID_STEP) - 1
            if not np.isclose(times[k], time):
                raise ValueError(f"payment at {time} years is not on the {GRID_STEP}-year grid")
            cash[k] += amount
    return cash


def solve_dedication(
    liability: CashFlowSchedule,
    assets: Sequence[AssetInstrument],
    curve: BootstrappedCurve,
) -> Dedication:
    """Minimize cost subject to cumulative bond cash >= cumulative payments on every date."""
    times = GRID_STEP * np.arange(1, round(float(liability.times.max()) / GRID_STEP) + 1)
    flows = np.column_stack([_on_grid(a.schedule, times) for a in assets])
    paid = _on_grid(liability, times)
    prices = np.array(
        [curve.price_cashflows(a.schedule.times, a.schedule.amounts) for a in assets]
    )
    result = linprog(
        prices,
        A_ub=-np.cumsum(flows, axis=0),
        b_ub=-np.cumsum(paid),
        bounds=[(0.0, None)] * len(assets),
        method="highs",
    )
    if not result.success:
        raise ValueError(f"These bonds cannot cover every payment: {result.message}")
    units = np.maximum(result.x, 0.0)
    received = flows @ units
    return Dedication(
        units=units,
        cost=float(prices @ units),
        times=times,
        received=received,
        paid=paid,
        balance=np.cumsum(received - paid),
    )


def dedication_universe(
    curve: BootstrappedCurve, liability: CashFlowSchedule, kind: str
) -> list[AssetInstrument]:
    """One bond per annual payment date: kind "zero" or "par" (semiannual coupons)."""
    years = [round(float(t)) for t in liability.times]
    if not np.allclose(years, liability.times):
        raise ValueError("the dedication universe assumes whole-year liability dates")
    return [a for a in build_asset_universe(curve, maturities=years) if a.kind == kind]


def analyse_dedication(
    curve: BootstrappedCurve,
    liability: CashFlowSchedule,
    scenarios: Sequence[StressScenario],
) -> dict[str, dict]:
    """Solve the zero-coupon and coupon-bond matches and stress both."""
    liability_pv = curve.price_cashflows(liability.times, liability.amounts)
    out: dict[str, dict] = {}
    for key, kind in (("zero", "zero"), ("coupon", "par")):
        assets = dedication_universe(curve, liability, kind)
        solved = solve_dedication(liability, assets, curve)
        changes, surpluses = {}, []
        for scenario in scenarios:
            shocked = evaluate_shift(curve, liability, assets, {key: solved.units},
                                     scenario.shifts)
            holding = shocked["portfolios"][key]
            changes[scenario.scenario_id] = holding["surplus_change"]
            surpluses.append(holding["asset_pv_shock"] - shocked["liability_pv_shock"])
        annual = []
        for year in range(1, round(float(solved.times[-1])) + 1):
            mid = np.isclose(solved.times, year - 0.5)
            end = np.isclose(solved.times, float(year))
            annual.append(
                {
                    "year": year,
                    "mid_year_cash": float(solved.received[mid].sum()),
                    "year_end_cash": float(solved.received[end].sum()),
                    "paid": float(solved.paid[mid | end].sum()),
                    "balance": float(solved.balance[end].sum()),
                }
            )
        out[key] = {
            "cost": solved.cost,
            "premium_over_pv": solved.cost - liability_pv,
            "premium_pct": (solved.cost - liability_pv) / liability_pv,
            "bonds_held": int(np.count_nonzero(solved.units > 1e-6)),
            "units": {a.name: float(u) for a, u in zip(assets, solved.units, strict=True)},
            "peak_cash": float(solved.balance.max()),
            "surplus_change": changes,
            "largest_surplus_change": max(changes.values(), key=abs),
            "min_surplus_after_shock": min(surpluses),
            "annual": annual,
        }
    return out

"""Tests for cash-flow matching: textbook backward substitution, identities and infeasibility."""

import numpy as np
import pytest

from alm.curve import bootstrap_curve
from alm.dedication import analyse_dedication, dedication_universe, solve_dedication
from alm.immunize import AssetInstrument, build_stress_scenarios
from alm.risk import CashFlowSchedule, liability_schedule, zero_coupon_bond

PAR = [0.0466, 0.0482, 0.0498, 0.0500, 0.0504, 0.0512, 0.0521, 0.0562, 0.0559]


def _bond(name: str, times: list[float], amounts: list[float]) -> AssetInstrument:
    return AssetInstrument(name, "par", int(times[-1]), 0.0,
                           CashFlowSchedule(np.array(times), np.array(amounts)))


def test_two_bond_match_equals_the_hand_calculation() -> None:
    """Longest bond first: 1060/106 = 10 units, then (1000 - 10 * 6)/106 of the 1-year bond."""
    assets = [_bond("one", [1.0], [106.0]), _bond("two", [1.0, 2.0], [6.0, 106.0])]
    liability = CashFlowSchedule(np.array([1.0, 2.0]), np.array([1000.0, 1060.0]))

    solved = solve_dedication(liability, assets, bootstrap_curve(PAR))

    assert solved.units == pytest.approx([940.0 / 106.0, 10.0], rel=1e-9)
    assert solved.balance == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-6)


def test_zero_coupon_match_costs_exactly_the_present_value() -> None:
    curve = bootstrap_curve(PAR)
    liability = liability_schedule()
    assets = dedication_universe(curve, liability, "zero")

    solved = solve_dedication(liability, assets, curve)

    assert solved.units == pytest.approx(liability.amounts / 100.0, rel=1e-9)
    assert solved.cost == pytest.approx(
        curve.price_cashflows(liability.times, liability.amounts), rel=1e-10
    )


def test_coupon_match_agrees_with_backward_substitution_and_the_idle_cash_identity() -> None:
    curve = bootstrap_curve(PAR)
    liability = liability_schedule()
    assets = dedication_universe(curve, liability, "par")

    solved = solve_dedication(liability, assets, curve)

    # By hand: per 100 face, bond n pays 100 * (1 + c_n) in its last year and 100 * c_n before.
    units = np.zeros(len(assets))
    for n in range(len(assets) - 1, -1, -1):
        later_coupons = sum(units[j] * 100.0 * assets[j].coupon_rate
                            for j in range(n + 1, len(assets)))
        units[n] = (liability.amounts[n] - later_coupons) / (100.0 * (1 + assets[n].coupon_rate))
    assert solved.units == pytest.approx(units, rel=1e-8)

    assert np.all(solved.balance >= -1e-5)
    factors = curve.df_at(solved.times)
    idle = solved.balance[:-1] @ (factors[:-1] - factors[1:]) + solved.balance[-1] * factors[-1]
    present_value = curve.price_cashflows(liability.times, liability.amounts)
    assert solved.cost - present_value == pytest.approx(idle, rel=1e-8)
    assert solved.cost > present_value


def test_a_missing_maturity_makes_the_match_impossible() -> None:
    curve = bootstrap_curve(PAR)
    only_two_year = [AssetInstrument("zero_2y", "zero", 2, 0.0, zero_coupon_bond(2.0))]
    with pytest.raises(ValueError, match="cannot cover"):
        solve_dedication(liability_schedule(), only_two_year, curve)


def test_matched_portfolios_stay_funded_in_every_stress() -> None:
    curve = bootstrap_curve(PAR)
    scenarios, _ = build_stress_scenarios(frame=None)

    result = analyse_dedication(curve, liability_schedule(), scenarios)

    assert result["zero"]["largest_surplus_change"] == pytest.approx(0.0, abs=1e-5)
    for solved in result.values():
        assert solved["min_surplus_after_shock"] >= -1e-5
        assert len(solved["annual"]) == 20
        assert solved["bonds_held"] == 20

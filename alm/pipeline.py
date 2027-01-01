"""Deterministic end-to-end ALM pipeline: curves, metrics JSON, figures, and doc rendering."""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alm.config import (
    BUMP,
    BUTTERFLY_TENOR,
    CURVE_LABELS,
    CURVE_TENORS,
    DAILY_CSV,
    DATA_QUALITY_JSON,
    DATA_RAW,
    DOCS_DIR,
    FIGURES_DIR,
    HISTORICAL_START,
    KEY_RATE_LABELS,
    LIABILITY,
    METRICS_JSON,
    PROCESSED_CSV,
    ROOT,
    SEED,
    TEMPLATES_DIR,
    YEARS,
)
from alm.curve import BootstrappedCurve, bootstrap_curve, validate_dataset_curves
from alm.data import (
    build_par_dataset,
    curve_rows,
    load_par_dataset,
    par_vector,
    summarize_par_dataset,
    write_par_dataset,
)
from alm.dedication import analyse_dedication
from alm.immunize import (
    PortfolioSolution,
    build_stress_scenarios,
    flat_surplus_under_shift,
    run_immunization_suite,
)
from alm.plots import generate_all_figures

PLACEHOLDER_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def _round_float(val: float, digits: int = 8) -> float:
    """Round float deterministically while avoiding signed negative zero."""
    rounded = round(float(val), digits)
    return 0.0 if rounded == 0.0 else rounded


def _round_nested(value: Any, digits: int = 4) -> Any:
    """Round every float inside nested dicts and lists."""
    if isinstance(value, dict):
        return {k: _round_nested(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_nested(v, digits) for v in value]
    if isinstance(value, float):
        return _round_float(value, 8 if abs(value) < 1.0 else digits)
    return value


def _curve_snapshot_dict(date_str: str, curve: BootstrappedCurve) -> dict[str, Any]:
    """Serialize one bootstrapped curve snapshot to JSON-compatible primitives."""
    par_map = {
        lbl: float(y)
        for lbl, y in zip(CURVE_LABELS, curve.input_par_yields, strict=True)
    }
    return {
        "date": date_str,
        "par_tenors": [float(t) for t in curve.input_tenors],
        "par_labels": list(CURVE_LABELS),
        "par_yields": [_round_float(y, 6) for y in curve.input_par_yields],
        "par_by_tenor": {k: _round_float(v, 6) for k, v in par_map.items()},
        "spread_2s10s_bp": _round_float((par_map["10Y"] - par_map["2Y"]) * 10_000.0, 2),
        "spread_2s30s_bp": _round_float((par_map["30Y"] - par_map["2Y"]) * 10_000.0, 2),
        "grid_maturities": [float(t) for t in curve.maturities],
        "grid_par": [_round_float(y, 8) for y in curve.par_yields],
        "grid_spot": [_round_float(y, 8) for y in curve.spot_rates],
        "grid_forward": [_round_float(y, 8) for y in curve.forward_rates],
        "grid_df": [_round_float(d, 10) for d in curve.discount_factors],
    }


def build_daily_curve_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute daily summary yields, slopes, and bootstrapped spot rates for all complete dates."""
    complete = curve_rows(frame)
    dates = complete["date"].dt.strftime("%Y-%m-%d").tolist()
    par_vals = complete[list(CURVE_LABELS)].to_numpy(dtype=float)

    idx_2y = CURVE_LABELS.index("2Y")
    idx_10y = CURVE_LABELS.index("10Y")
    idx_30y = CURVE_LABELS.index("30Y")
    idx_5y = CURVE_LABELS.index("5Y")
    idx_6m = CURVE_LABELS.index("6M")

    records: list[dict[str, Any]] = []
    for date_str, row in zip(dates, par_vals, strict=True):
        curve = bootstrap_curve(row)
        spot_10y = curve.spot_rate(10.0)
        spot_30y = curve.spot_rate(30.0)
        records.append(
            {
                "date": date_str,
                "6M": _round_float(row[idx_6m], 6),
                "2Y": _round_float(row[idx_2y], 6),
                "5Y": _round_float(row[idx_5y], 6),
                "10Y": _round_float(row[idx_10y], 6),
                "30Y": _round_float(row[idx_30y], 6),
                "spread_2s10s_bp": _round_float((row[idx_10y] - row[idx_2y]) * 10_000.0, 2),
                "spread_2s30s_bp": _round_float((row[idx_30y] - row[idx_2y]) * 10_000.0, 2),
                "spot_10Y": _round_float(spot_10y, 6),
                "spot_30Y": _round_float(spot_30y, 6),
                "min_df": _round_float(float(np.min(curve.discount_factors)), 8),
            }
        )
    return pd.DataFrame(records)


def _serialize_portfolio(
    sol: PortfolioSolution,
    curve_pv: float,
    curve_eff_dur: float,
    curve_eff_conv: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a PortfolioSolution to a clean deterministic JSON dictionary."""
    out: dict[str, Any] = {
        "label": sol.label,
        "pv_weights": {
            name: _round_float(w, 8)
            for name, w in zip(sol.asset_names, sol.pv_weights, strict=True)
        },
        "units": {
            name: _round_float(u, 6)
            for name, u in zip(sol.asset_names, sol.units, strict=True)
        },
        "pv_assets": _round_float(sol.pv_assets, 4),
        "pv_liability": _round_float(sol.pv_liability, 4),
        "pv_rel_error": _round_float(sol.pv_rel_error, 12),
        "duration_assets": _round_float(sol.duration_assets, 6),
        "duration_liability": _round_float(sol.duration_liability, 6),
        "duration_rel_error": _round_float(sol.duration_rel_error, 12),
        "convexity_assets": _round_float(sol.convexity_assets, 6),
        "convexity_liability": _round_float(sol.convexity_liability, 6),
        "curve_pv_assets": _round_float(curve_pv, 4),
        "curve_effective_duration": _round_float(curve_eff_dur, 6),
        "curve_effective_convexity": _round_float(curve_eff_conv, 6),
        "krd": {k: _round_float(sol.krd[k], 6) for k in KEY_RATE_LABELS},
        "krd_mismatch_l2": _round_float(sol.krd_mismatch_l2, 6),
    }
    if extra:
        out.update(extra)
    return out


def build_alm_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute the full deterministic ALM metrics dictionary (no timestamps)."""
    np.random.seed(SEED)
    complete = curve_rows(frame)
    validation = validate_dataset_curves(complete)

    latest_date = complete["date"].max().strftime("%Y-%m-%d")
    latest_par = par_vector(complete, latest_date)
    latest_curve = bootstrap_curve(latest_par)
    latest_reprice_err = max(
        abs(latest_curve.reprice_par_bond(tenor) - 100.0) for tenor in CURVE_TENORS
    )

    suite = run_immunization_suite(
        base_curve=latest_curve,
        frame=complete,
        liability_cfg=LIABILITY,
    )
    liab_sched = suite["liability_schedule"]
    liab_curve = suite["liability_curve_risk"]
    liab_flat = suite["liability_flat"]
    flat_irr = suite["flat_irr"]
    assets = suite["assets"]
    asset_curve_risks = suite["asset_curve_risks"]
    asset_flats = suite["asset_flats"]
    portfolios: dict[str, PortfolioSolution] = suite["portfolios"]
    hist_meta = suite["historical_meta"]

    # Curve-based metrics for each solved portfolio (including classical evaluated on real curve).
    asset_curve_pvs = np.array([r.price for r in asset_curve_risks], dtype=float)
    asset_eff_durs = np.array([r.effective_duration for r in asset_curve_risks], dtype=float)
    asset_eff_convs = np.array([r.effective_convexity for r in asset_curve_risks], dtype=float)

    port_json: dict[str, Any] = {}
    for key, sol in portfolios.items():
        dollar_pvs = sol.units * asset_curve_pvs
        c_pv = float(np.sum(dollar_pvs))
        w_curve = dollar_pvs / c_pv
        c_dur = float(np.dot(w_curve, asset_eff_durs))
        c_conv = float(np.dot(w_curve, asset_eff_convs))
        extra: dict[str, Any] = {}
        if key == "classical":
            s_up = flat_surplus_under_shift(liab_sched, assets, sol.units, flat_irr, +BUMP)
            s_dn = flat_surplus_under_shift(liab_sched, assets, sol.units, flat_irr, -BUMP)
            extra = {
                "flat_yield": _round_float(flat_irr, 8),
                "convexity_ratio": _round_float(sol.convexity_assets / sol.convexity_liability, 6),
                "flat_shift_plus_1bp_surplus": _round_float(s_up, 6),
                "flat_shift_minus_1bp_surplus": _round_float(s_dn, 6),
            }
        # Surplus on the bootstrapped curve itself; a flat-yield match need not be zero here.
        extra["curve_basis_surplus"] = _round_float(c_pv - liab_curve.price, 4)
        if sol.krd_lp_min_l1 is not None:
            extra["krd_min_l1_mismatch_long_only"] = _round_float(sol.krd_lp_min_l1, 6)
        port_json[key] = _serialize_portfolio(sol, c_pv, c_dur, c_conv, extra=extra)

    assets_json = [
        {
            "name": asset.name,
            "kind": asset.kind,
            "maturity": asset.maturity,
            "coupon_rate": _round_float(asset.coupon_rate, 6),
            "curve_price": _round_float(c_risk.price, 6),
            "flat_price": _round_float(f_risk.price, 6),
            "flat_mod_dur": _round_float(f_risk.modified_duration, 6),
            "flat_convexity": _round_float(f_risk.convexity, 6),
            "effective_duration": _round_float(c_risk.effective_duration, 6),
            "effective_convexity": _round_float(c_risk.effective_convexity, 6),
            "krd": {k: _round_float(c_risk.krd[k], 6) for k in KEY_RATE_LABELS},
        }
        for asset, c_risk, f_risk in zip(assets, asset_curve_risks, asset_flats, strict=True)
    ]

    stress_json = []
    for item in suite["stress_results"]:
        stress_json.append(
            {
                "scenario_id": item["scenario_id"],
                "label": item["label"],
                "description": item["description"],
                "shifts_bp": item["shifts_bp"],
                "liability_pv_base": _round_float(item["liability_pv_base"], 4),
                "liability_pv_shock": _round_float(item["liability_pv_shock"], 4),
                "liability_pv_change": _round_float(item["liability_pv_change"], 4),
                "portfolios": {
                    p_key: {
                        "asset_pv_base": _round_float(p_val["asset_pv_base"], 4),
                        "asset_pv_shock": _round_float(p_val["asset_pv_shock"], 4),
                        "asset_pv_change": _round_float(p_val["asset_pv_change"], 4),
                        "surplus_change": _round_float(p_val["surplus_change"], 4),
                        "surplus_change_pct_liab": _round_float(
                            p_val["surplus_change_pct_liab"], 8
                        ),
                    }
                    for p_key, p_val in item["portfolios"].items()
                },
            }
        )

    snapshot_dates = [latest_date]
    for candidate in (
        hist_meta.get("historical_start"),
        hist_meta.get("most_inverted_2s10s_date"),
        hist_meta.get("last_business_day_2023"),
    ):
        if isinstance(candidate, str) and candidate not in snapshot_dates:
            snapshot_dates.append(candidate)

    snapshots = {
        d: _curve_snapshot_dict(d, bootstrap_curve(par_vector(complete, d)))
        for d in sorted(snapshot_dates)
    }

    scenarios, _ = build_stress_scenarios(frame=complete)
    dedication = analyse_dedication(latest_curve, liab_sched, scenarios)

    krd_sum = float(sum(liab_curve.krd.values()))
    return {
        "seed": SEED,
        "valuation_date": latest_date,
        "dataset_summary": {
            "first_date": complete["date"].min().strftime("%Y-%m-%d"),
            "last_date": latest_date,
            "n_dates": int(len(complete)),
            "df_positive_all_dates": bool(validation["df_positive_all_dates"]),
            "nonpositive_df_dates": validation["nonpositive_df_dates"],
            "min_df_across_dataset": _round_float(
                float(validation["min_df_across_dataset"]), 10
            ),
            "max_par_reprice_error_dataset": float(validation["max_par_reprice_error"]),
            "max_par_reprice_error_latest": float(latest_reprice_err),
            "historical_start": str(hist_meta.get("historical_start", HISTORICAL_START)),
            "most_inverted_2s10s_date": str(hist_meta.get("most_inverted_2s10s_date", "")),
            "most_inverted_2s10s_spread_bp": _round_float(
                float(hist_meta.get("most_inverted_2s10s_spread_bp", 0.0)), 2
            ),
            "last_business_day_2023": str(hist_meta.get("last_business_day_2023", "")),
        },
        "latest_curve": _curve_snapshot_dict(latest_date, latest_curve),
        "liability": {
            "config": {
                "level_payment": float(LIABILITY.level_payment),
                "first_year": int(LIABILITY.first_year),
                "last_year": int(LIABILITY.last_year),
                "lump_sum": float(LIABILITY.lump_sum),
                "lump_sum_year": int(LIABILITY.lump_sum_year),
            },
            "total_undiscounted_cashflows": _round_float(float(np.sum(liab_sched.amounts)), 2),
            "curve_pv": _round_float(liab_curve.price, 4),
            "flat_irr": _round_float(flat_irr, 8),
            "flat_pv": _round_float(liab_flat.price, 4),
            "flat_macaulay_duration": _round_float(liab_flat.macaulay_duration, 6),
            "flat_modified_duration": _round_float(liab_flat.modified_duration, 6),
            "flat_convexity": _round_float(liab_flat.convexity, 6),
            "effective_duration": _round_float(liab_curve.effective_duration, 6),
            "effective_convexity": _round_float(liab_curve.effective_convexity, 6),
            "krd": {k: _round_float(liab_curve.krd[k], 6) for k in KEY_RATE_LABELS},
            "krd_sum": _round_float(krd_sum, 6),
            "krd_vs_eff_dur_diff": _round_float(krd_sum - liab_curve.effective_duration, 8),
        },
        "assets": assets_json,
        "portfolios": port_json,
        "stress_tests": stress_json,
        "dedication": _round_nested(dedication),
        "scenario_snapshots": snapshots,
    }


def _fmt_dollars(val: float) -> str:
    """Format currency values cleanly with sign before the dollar mark."""
    return f"-${abs(val):,.2f}" if val < 0.0 else f"${val:,.2f}"


def _fmt_millions(val: float) -> str:
    """Format currency deltas in millions with explicit sign."""
    m = val / 1e6
    return f"-${abs(m):.3f}M" if m < 0.0 else f"+${m:.3f}M"


def _join_words(items: list[str]) -> str:
    """Join two or more items as 'a, b and c'."""
    return f"{', '.join(items[:-1])} and {items[-1]}"


def build_template_context(
    metrics: dict[str, Any],
    data_quality: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Build exact string substitutions from reports/alm_metrics.json for doc templates."""
    summary = metrics["dataset_summary"]
    curve = metrics["latest_curve"]
    liab = metrics["liability"]
    ports = metrics["portfolios"]
    classical = ports["classical"]
    curve_m = ports["curve_matched"]
    unimm = ports["unimmunized"]

    stress_by_id = {s["scenario_id"]: s for s in metrics["stress_tests"]}

    def _s_chg(sid: str, pkey: str) -> str:
        return _fmt_millions(stress_by_id[sid]["portfolios"][pkey]["surplus_change"])

    def _s_pct(sid: str, pkey: str) -> str:
        return f"{stress_by_id[sid]['portfolios'][pkey]['surplus_change_pct_liab'] * 100.0:+.2f}%"

    stress_rows = []
    for s in metrics["stress_tests"]:
        c_val = _fmt_millions(s["portfolios"]["classical"]["surplus_change"])
        k_val = _fmt_millions(s["portfolios"]["curve_matched"]["surplus_change"])
        u_val = _fmt_millions(s["portfolios"]["unimmunized"]["surplus_change"])
        stress_rows.append(f"| {s['label']} | {c_val} | {k_val} | {u_val} |")

    dq_4m = "N/A"
    dq_15m = "N/A"
    if data_quality and "missing_values_by_column" in data_quality:
        dq_4m = str(data_quality["missing_values_by_column"].get("4M", "N/A"))
        dq_15m = str(data_quality["missing_values_by_column"].get("1.5M", "N/A"))

    zero_match = metrics["dedication"]["zero"]
    coupon_match = metrics["dedication"]["coupon"]

    par_by_t = curve["par_by_tenor"]
    assets_by_name = {a["name"]: a for a in metrics["assets"]}
    instrument = {"zero": "zero", "par": "par bond"}
    curve_weights = ", ".join(
        f"{weight * 100.0:.1f}% {assets_by_name[name]['maturity']}Y "
        f"{instrument[assets_by_name[name]['kind']]}"
        for name, weight in sorted(curve_m["pv_weights"].items(), key=lambda kv: -kv[1])
        if weight >= 0.0005
    )
    hist_shift = stress_by_id["hist_2022_to_max_inversion"]["shifts_bp"]
    config = liab["config"]
    key_years = {label: label.removesuffix("Y") for label in liab["krd"]}
    class_gaps = [
        f"{classical['krd'][label] - liab['krd'][label]:+.3f} at {years}"
        for label, years in key_years.items()
    ]
    missing_dates = (data_quality or {}).get("dates_missing_curve_tenors")
    if missing_dates is None:
        tenor_gaps = "Dates missing a curve tenor are left out."
    elif not missing_dates:
        tenor_gaps = "No tenor used by the curve is missing on any date."
    else:
        tenor_gaps = f"Dates left out for missing a curve tenor: {len(missing_dates):,}."
    return {
        "KEY_RATE_YEARS": _join_words(list(key_years.values())),
        "N_KEY_RATES": str(len(key_years)),
        "BUTTERFLY_YEARS": f"{BUTTERFLY_TENOR:.0f}",
        "N_STRESSES": str(len(metrics["stress_tests"])),
        "CURVE_TENOR_GAPS": tenor_gaps,
        "LIAB_KRD_LIST": _join_words([f"{liab['krd'][label]:.4f}" for label in key_years]),
        "CLASS_KRD_GAPS": f"{_join_words(class_gaps)} years",
        "STRESS_BFLY_CLASS": _s_chg("butterfly_20y", "classical"),
        "STRESS_BFLY_CURVE": _s_chg("butterfly_20y", "curve_matched"),
        "LIAB_LEVEL_PAYMENT": f"${config['level_payment']:,.0f}",
        "LIAB_FIRST_YEAR": str(config["first_year"]),
        "LIAB_LAST_YEAR": str(config["last_year"]),
        "LIAB_LUMP_SUM": f"${config['lump_sum']:,.0f}",
        "LIAB_LUMP_YEAR": str(config["lump_sum_year"]),
        "CURVE_WEIGHTS": curve_weights,
        "ZERO30_KRD_2Y": f"{assets_by_name['zero_30y']['krd']['2Y']:.3f}",
        "ZERO30_KRD_10Y": f"{assets_by_name['zero_30y']['krd']['10Y']:.3f}",
        "ZERO30_KRD_20Y": f"{assets_by_name['zero_30y']['krd']['20Y']:.3f}",
        "CLASS_S_PLUS": _fmt_dollars(float(classical["flat_shift_plus_1bp_surplus"])),
        "CLASS_S_MINUS": _fmt_dollars(float(classical["flat_shift_minus_1bp_surplus"])),
        "HIST_INV_SHIFT_2Y": f"{hist_shift['2Y']:+.0f} bp",
        "HIST_INV_SHIFT_10Y": f"{hist_shift['10Y']:+.0f} bp",
        "UNIMM_NAME": str(unimm["label"]),
        "VALUATION_DATE": str(metrics["valuation_date"]),
        "FIRST_DATE": str(summary["first_date"]),
        "LAST_DATE": str(summary["last_date"]),
        "N_DATES": f"{int(summary['n_dates']):,}",
        "DF_POSITIVE_ALL": "Yes (0 exceptions)"
        if summary["df_positive_all_dates"]
        else f"No ({len(summary['nonpositive_df_dates'])} exceptions)",
        "MIN_DF": f"{float(summary['min_df_across_dataset']):.6f}",
        "MAX_REPRICE_ERR": f"{float(summary['max_par_reprice_error_dataset']):.2e}",
        "PAR_2Y_PCT": f"{float(par_by_t['2Y']) * 100.0:.2f}%",
        "PAR_10Y_PCT": f"{float(par_by_t['10Y']) * 100.0:.2f}%",
        "PAR_30Y_PCT": f"{float(par_by_t['30Y']) * 100.0:.2f}%",
        "SPREAD_2S10S_BP": f"{float(curve['spread_2s10s_bp']):+.1f} bp",
        "SPREAD_2S30S_BP": f"{float(curve['spread_2s30s_bp']):+.1f} bp",
        "MOST_INV_DATE": str(summary["most_inverted_2s10s_date"]),
        "MOST_INV_SPREAD_BP": f"{float(summary['most_inverted_2s10s_spread_bp']):+.0f} bp",
        "LAST_BDAY_2023": str(summary["last_business_day_2023"]),
        "LIAB_PV": _fmt_dollars(float(liab["curve_pv"])),
        "LIAB_IRR_PCT": f"{float(liab['flat_irr']) * 100.0:.3f}%",
        "LIAB_MAC_DUR": f"{float(liab['flat_macaulay_duration']):.4f} yr",
        "LIAB_MOD_DUR": f"{float(liab['flat_modified_duration']):.4f} yr",
        "LIAB_FLAT_CONV": f"{float(liab['flat_convexity']):.2f}",
        "LIAB_EFF_DUR": f"{float(liab['effective_duration']):.4f} yr",
        "LIAB_EFF_CONV": f"{float(liab['effective_convexity']):.2f}",
        "LIAB_KRD_SUM": f"{float(liab['krd_sum']):.4f} yr",
        "LIAB_KRD_DIFF": f"{float(liab['krd_vs_eff_dur_diff']):+.2e} yr",
        "CLASS_PV_REL_ERR": f"{float(classical['pv_rel_error']):.2e}",
        "CLASS_DUR_REL_ERR": f"{float(classical['duration_rel_error']):.2e}",
        "CLASS_CONV": f"{float(classical['convexity_assets']):.2f}",
        "CLASS_CONV_RATIO": f"{float(classical['convexity_ratio']):.4f}x",
        "CLASS_KRD_L2": f"{float(classical['krd_mismatch_l2']):.4f} yr",
        "CLASS_CURVE_SURPLUS": _fmt_dollars(float(classical["curve_basis_surplus"])),
        "CLASS_CURVE_SURPLUS_PCT": (
            f"{float(classical['curve_basis_surplus']) / float(liab['curve_pv']) * 100.0:+.2f}%"
        ),
        "CURVE_MIN_L1": f"{float(curve_m['krd_min_l1_mismatch_long_only']):.4f} yr",
        "CURVE_PV_REL_ERR": f"{float(curve_m['pv_rel_error']):.2e}",
        "CURVE_DUR_REL_ERR": f"{float(curve_m['duration_rel_error']):.2e}",
        "CURVE_EFF_CONV": f"{float(curve_m['curve_effective_convexity']):.2f}",
        "CURVE_KRD_L2": f"{float(curve_m['krd_mismatch_l2']):.4f} yr",
        "UNIMM_EFF_DUR": f"{float(unimm['curve_effective_duration']):.4f} yr",
        "UNIMM_KRD_L2": f"{float(unimm['krd_mismatch_l2']):.4f} yr",
        "STRESS_PAR_UP_CLASS": _s_chg("parallel_up_200bp", "classical"),
        "STRESS_PAR_UP_CURVE": _s_chg("parallel_up_200bp", "curve_matched"),
        "STRESS_PAR_UP_UNIMM": _s_chg("parallel_up_200bp", "unimmunized"),
        "STRESS_PAR_DN_CLASS": _s_chg("parallel_down_200bp", "classical"),
        "STRESS_PAR_DN_CURVE": _s_chg("parallel_down_200bp", "curve_matched"),
        "STRESS_PAR_DN_UNIMM": _s_chg("parallel_down_200bp", "unimmunized"),
        "STRESS_PAR_DN_UNIMM_PCT": _s_pct("parallel_down_200bp", "unimmunized"),
        "STRESS_STEEP_CLASS": _s_chg("steepener_2s30s", "classical"),
        "STRESS_STEEP_CURVE": _s_chg("steepener_2s30s", "curve_matched"),
        "STRESS_STEEP_UNIMM": _s_chg("steepener_2s30s", "unimmunized"),
        "STRESS_FLAT_CLASS": _s_chg("flattener_2s30s", "classical"),
        "STRESS_FLAT_CURVE": _s_chg("flattener_2s30s", "curve_matched"),
        "STRESS_FLAT_UNIMM": _s_chg("flattener_2s30s", "unimmunized"),
        "STRESS_HIST_INV_CLASS": _s_chg("hist_2022_to_max_inversion", "classical"),
        "STRESS_HIST_INV_CURVE": _s_chg("hist_2022_to_max_inversion", "curve_matched"),
        "STRESS_HIST_INV_UNIMM": _s_chg("hist_2022_to_max_inversion", "unimmunized"),
        "STRESS_HIST_23_CLASS": _s_chg("hist_2022_to_2023_ye", "classical"),
        "STRESS_HIST_23_CURVE": _s_chg("hist_2022_to_2023_ye", "curve_matched"),
        "STRESS_HIST_23_UNIMM": _s_chg("hist_2022_to_2023_ye", "unimmunized"),
        "STRESS_TABLE_ROWS": "\n".join(stress_rows),
        "DED_BONDS": str(coupon_match["bonds_held"]),
        "DED_ZERO_COST": _fmt_dollars(float(zero_match["cost"])),
        "DED_CPN_COST": _fmt_dollars(float(coupon_match["cost"])),
        "DED_ZERO_PREMIUM": _fmt_dollars(round(float(zero_match["premium_over_pv"]), 2)),
        "DED_CPN_PREMIUM": _fmt_dollars(float(coupon_match["premium_over_pv"])),
        "DED_CPN_PREMIUM_PCT": f"{float(coupon_match['premium_pct']) * 100.0:.2f}%",
        "DED_ZERO_WORST": _fmt_millions(round(float(zero_match["largest_surplus_change"]), 2)),
        "DED_CPN_WORST": _fmt_millions(float(coupon_match["largest_surplus_change"])),
        "DED_CPN_PEAK_CASH": _fmt_dollars(float(coupon_match["peak_cash"])),
        "DED_CPN_MIN_SURPLUS": _fmt_dollars(float(coupon_match["min_surplus_after_shock"])),
        "MISSING_4M_COUNT": dq_4m,
        "MISSING_15M_COUNT": dq_15m,
    }


def render_template_file(template_path: Path, out_path: Path, context: dict[str, str]) -> Path:
    """Replace {{TOKEN}} placeholders strictly from context and write out_path."""
    raw = template_path.read_text(encoding="utf-8")

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in context:
            raise KeyError(f"Unknown template token '{{{{{key}}}}}' in {template_path.name}")
        return context[key]

    rendered = PLACEHOLDER_RE.sub(_replace, raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8", newline="\n")
    return out_path


def render_docs_from_templates(
    metrics: dict[str, Any],
    data_quality: dict[str, Any] | None = None,
    templates_dir: Path = TEMPLATES_DIR,
    root_dir: Path = ROOT,
    docs_dir: Path = DOCS_DIR,
) -> list[Path]:
    """Render README.md and docs/INTERVIEW_DEFENSE.md from templates using metrics JSON."""
    context = build_template_context(metrics, data_quality=data_quality)
    rendered_paths: list[Path] = []
    pairs = [
        (templates_dir / "README.md.tmpl", root_dir / "README.md"),
        (templates_dir / "INTERVIEW_DEFENSE.md.tmpl", docs_dir / "INTERVIEW_DEFENSE.md"),
    ]
    for tmpl, dest in pairs:
        if tmpl.exists():
            rendered_paths.append(render_template_file(tmpl, dest, context))
    return rendered_paths


def write_json_deterministic(data: dict[str, Any], path: Path) -> None:
    """Write canonical deterministic JSON with LF newlines and NaN disallowed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, sort_keys=False, allow_nan=False) + "\n"
    path.write_text(payload, encoding="utf-8", newline="\n")


def _quality_without_raw_files(frame: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Data quality report when only the committed CSV is available.

    The saved report is kept while every figure that can be recomputed from the CSV still agrees
    with it (it also records what only the raw files show); otherwise it is replaced.
    """
    summary = summarize_par_dataset(frame)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if all(saved.get(key) == value for key, value in summary.items()):
            return saved
    write_json_deterministic(summary, path)
    return summary


def run_full_pipeline(
    raw_dir: Path = DATA_RAW,
    processed_csv: Path = PROCESSED_CSV,
    metrics_json: Path = METRICS_JSON,
    data_quality_json: Path = DATA_QUALITY_JSON,
    daily_csv: Path = DAILY_CSV,
    figures_dir: Path = FIGURES_DIR,
    render_docs: bool = True,
) -> dict[str, Any]:
    """Run the full deterministic ALM pipeline from raw CSVs (or processed CSV) to artifacts."""
    np.random.seed(SEED)

    if all((raw_dir / f"par_yield_{year}.csv").exists() for year in YEARS):
        frame, data_quality = build_par_dataset(raw_dir, YEARS)
        write_par_dataset(frame, processed_csv)
        write_json_deterministic(data_quality, data_quality_json)
    else:
        frame = load_par_dataset(processed_csv)
        data_quality = _quality_without_raw_files(frame, data_quality_json)

    daily_df = build_daily_curve_table(frame)
    daily_csv.parent.mkdir(parents=True, exist_ok=True)
    daily_df.to_csv(daily_csv, index=False, lineterminator="\n")

    metrics = build_alm_metrics(frame)
    write_json_deterministic(metrics, metrics_json)
    generate_all_figures(metrics, daily_df, figures_dir=figures_dir)

    if render_docs:
        render_docs_from_templates(metrics, data_quality=data_quality)

    return metrics

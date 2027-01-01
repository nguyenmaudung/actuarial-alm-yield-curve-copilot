"""Streamlit dashboard for Actuarial ALM Yield Curve & Governed Copilot.

Portfolios and stress results come from precomputed artifacts; only the custom-shock panel
revalues them live with the same tested engine. Uses only the packages in requirements.txt.
"""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from alm.config import (
    AUDIT_LOG,
    DAILY_CSV,
    DATA_QUALITY_JSON,
    KB_DIR,
    KEY_RATE_LABELS,
    METRICS_JSON,
    LiabilityConfig,
)
from alm.curve import bootstrap_curve
from alm.immunize import build_asset_universe, evaluate_shift, twist_shift_vector
from alm.rag import HybridRetriever, answer_query, payload_sha256
from alm.risk import liability_schedule

REPO_URL = "https://github.com/nguyenmaudung/actuarial-alm-yield-curve-copilot"
PORTFOLIO_KEYS = ("classical", "curve_matched", "unimmunized")

st.set_page_config(
    page_title="Actuarial ALM Yield Curve Copilot",
    layout="wide",
)


def _artifact_path(env_var: str, default_path: Path) -> Path:
    """Resolve an artifact path with optional environment variable override for testing."""
    override = os.environ.get(env_var)
    return Path(override) if override else default_path


@st.cache_data(show_spinner=False)
def _load_json(path_str: str) -> dict[str, Any] | None:
    """Load a precomputed JSON artifact if present."""
    path = Path(path_str)
    if not path.exists():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


@st.cache_data(show_spinner=False)
def _load_daily_csv(path_str: str) -> pd.DataFrame | None:
    """Load precomputed daily Treasury curve summary CSV if present."""
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def _load_retriever() -> HybridRetriever:
    """Build deterministic BM25 + TF-IDF RRF retriever over local knowledge summaries."""
    return HybridRetriever.from_directory(KB_DIR)


def _no_latex(text: str) -> str:
    """Escape dollar signs so Streamlit markdown does not typeset amounts as LaTeX."""
    return text.replace("$", "\\$")


def _millions(value: float) -> str:
    """Signed dollar amount in millions."""
    return f"{'-' if value < 0 else '+'}${abs(value) / 1e6:,.3f}M"


def _dollars(value: float) -> str:
    """Whole dollars with the sign before the dollar mark."""
    return f"{'-' if value < 0 else ''}${abs(value):,.0f}"


@st.cache_data(show_spinner=False)
def _custom_shock(metrics_path_str: str, parallel_bp: int, twist_bp: int) -> dict[str, Any]:
    """Revalue the saved holdings after shifting the latest par curve."""
    metrics = _load_json(metrics_path_str)
    curve = bootstrap_curve(metrics["latest_curve"]["par_yields"])
    assets = build_asset_universe(curve)
    holdings = {
        key: np.array([metrics["portfolios"][key]["units"][a.name] for a in assets])
        for key in PORTFOLIO_KEYS
    }
    liability = liability_schedule(LiabilityConfig(**metrics["liability"]["config"]))
    shifts = parallel_bp / 10_000.0 + twist_shift_vector(short_bp=-twist_bp, long_bp=twist_bp)
    return evaluate_shift(curve, liability, assets, holdings, shifts)


def _build_locked_copilot_payload(
    metrics: dict[str, Any],
    scenario_id: str,
) -> dict[str, Any]:
    """Assemble the locked deterministic numeric payload for the selected date/scenario."""
    latest = metrics["latest_curve"]
    liab = metrics["liability"]
    ports = metrics["portfolios"]

    payload: dict[str, Any] = {
        "valuation_date": metrics["valuation_date"],
        "curve": {
            "2Y": latest["par_by_tenor"]["2Y"],
            "5Y": latest["par_by_tenor"]["5Y"],
            "10Y": latest["par_by_tenor"]["10Y"],
            "30Y": latest["par_by_tenor"]["30Y"],
            "spread_2s10s_bp": latest["spread_2s10s_bp"],
            "spread_2s30s_bp": latest["spread_2s30s_bp"],
        },
        "liability": {
            "curve_pv": liab["curve_pv"],
            "flat_irr": liab["flat_irr"],
            "effective_duration": liab["effective_duration"],
            "effective_convexity": liab["effective_convexity"],
            "flat_macaulay_duration": liab["flat_macaulay_duration"],
            "flat_modified_duration": liab["flat_modified_duration"],
            "flat_convexity": liab["flat_convexity"],
            "krd": liab["krd"],
        },
        "portfolios": {
            key: {
                "label": p["label"],
                "pv_rel_error": p["pv_rel_error"],
                "curve_effective_duration": p["curve_effective_duration"],
                "curve_effective_convexity": p["curve_effective_convexity"],
                "curve_basis_surplus": p["curve_basis_surplus"],
                "krd_mismatch_l2": p["krd_mismatch_l2"],
            }
            for key, p in ports.items()
        },
    }

    if scenario_id != "base_latest":
        stress_map = {s["scenario_id"]: s for s in metrics["stress_tests"]}
        if scenario_id in stress_map:
            s = stress_map[scenario_id]
            payload["stress_scenario"] = {
                "scenario_id": s["scenario_id"],
                "label": s["label"],
                "liability_pv_change": s["liability_pv_change"],
                "portfolios": {
                    p_key: {
                        "surplus_change": p_val["surplus_change"],
                        "surplus_change_pct_liab": p_val["surplus_change_pct_liab"],
                    }
                    for p_key, p_val in s["portfolios"].items()
                },
            }
    return payload


def _render_curve_and_risk_tab(
    metrics: dict[str, Any],
    daily_df: pd.DataFrame | None,
    data_quality: dict[str, Any] | None,
) -> None:
    """Tab 1: Bootstrapped Par/Spot/Forward curve, 2022-2026 history, and risk analytics."""
    summary = metrics["dataset_summary"]
    snapshots = metrics.get("scenario_snapshots", {})
    snap_dates = sorted(snapshots.keys())
    default_idx = (
        snap_dates.index(metrics["valuation_date"])
        if metrics["valuation_date"] in snap_dates
        else max(len(snap_dates) - 1, 0)
    )

    col_sel, col_info = st.columns([1.2, 2.8])
    with col_sel:
        selected_date = st.selectbox(
            "Curve snapshot date",
            options=snap_dates,
            index=default_idx,
            key="snapshot_date",
        )
    snap = snapshots[selected_date] if selected_date in snapshots else metrics["latest_curve"]
    with col_info:
        st.caption(
            f"Dataset coverage: {summary['first_date']} to {summary['last_date']} "
            f"({summary['n_dates']:,} trading days). "
            f"DF > 0 on all dates: {summary['df_positive_all_dates']} | "
            f"Max par repricing error: {summary['max_par_reprice_error_dataset']:.2e}."
        )

    par_map = snap["par_by_tenor"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("2Y Par Yield", f"{par_map['2Y'] * 100.0:.2f}%")
    m2.metric("10Y Par Yield", f"{par_map['10Y'] * 100.0:.2f}%")
    m3.metric("30Y Par Yield", f"{par_map['30Y'] * 100.0:.2f}%")
    m4.metric("2s10s Spread", f"{snap['spread_2s10s_bp']:+.1f} bp")

    fig_curve = go.Figure()
    mats = snap["grid_maturities"]
    fig_curve.add_trace(
        go.Scatter(
            x=mats,
            y=[v * 100.0 for v in snap["grid_par"]],
            mode="lines",
            name="PCHIP Par Yield (BEY)",
            line={"color": "#1f4e79", "width": 2.5},
        )
    )
    fig_curve.add_trace(
        go.Scatter(
            x=snap["par_tenors"],
            y=[v * 100.0 for v in snap["par_yields"]],
            mode="markers",
            name="Observed CMT Nodes",
            marker={"color": "#1f4e79", "size": 8},
        )
    )
    fig_curve.add_trace(
        go.Scatter(
            x=mats,
            y=[v * 100.0 for v in snap["grid_spot"]],
            mode="lines",
            name="Bootstrapped Spot (BEY)",
            line={"color": "#d95f02", "width": 2.2},
        )
    )
    fig_curve.add_trace(
        go.Scatter(
            x=mats,
            y=[v * 100.0 for v in snap["grid_forward"]],
            mode="lines",
            name="6M Implied Forward (BEY)",
            line={"color": "#2ca02c", "width": 2.0, "dash": "dash"},
        )
    )
    fig_curve.update_layout(
        title=f"Bootstrapped Treasury Term Structure ({snap['date']})",
        xaxis_title="Maturity (Years)",
        yaxis_title="Yield (% p.a., BEY)",
        height=420,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    st.plotly_chart(fig_curve)

    if daily_df is not None and not daily_df.empty:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["2Y"] * 100.0,
                mode="lines",
                name="2Y Par (%)",
                line={"color": "#1f77b4"},
            )
        )
        fig_hist.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["10Y"] * 100.0,
                mode="lines",
                name="10Y Par (%)",
                line={"color": "#d95f02"},
            )
        )
        fig_hist.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["30Y"] * 100.0,
                mode="lines",
                name="30Y Par (%)",
                line={"color": "#2ca02c"},
            )
        )
        fig_hist.update_layout(
            title="Historical U.S. Treasury Par Yields (2022–2026)",
            xaxis_title="Date",
            yaxis_title="Par Yield (%)",
            height=360,
            margin={"l": 40, "r": 20, "t": 50, "b": 40},
        )
        st.plotly_chart(fig_hist)

    st.subheader(f"Liability & Asset Risk Analytics ({metrics['valuation_date']})")
    liab = metrics["liability"]
    l_cols = st.columns(5)
    l_cols[0].metric("Liability Curve PV", f"${liab['curve_pv']:,.0f}")
    l_cols[1].metric("Implied Flat IRR", f"{liab['flat_irr'] * 100.0:.3f}%")
    l_cols[2].metric("Effective Duration", f"{liab['effective_duration']:.4f} yr")
    l_cols[3].metric("Sum of KRDs", f"{liab['krd_sum']:.4f} yr")
    l_cols[4].metric("Effective Convexity", f"{liab['effective_convexity']:.2f}")

    asset_rows = [
        {
            "Asset": a["name"],
            "Type": a["kind"],
            "Maturity (Y)": a["maturity"],
            "Coupon (%)": round(a["coupon_rate"] * 100.0, 2),
            "Curve Price": round(a["curve_price"], 4),
            "Flat ModDur": round(a["flat_mod_dur"], 4),
            "EffDur": round(a["effective_duration"], 4),
            "EffConv": round(a["effective_convexity"], 2),
            "KRD 2Y": round(a["krd"]["2Y"], 3),
            "KRD 5Y": round(a["krd"]["5Y"], 3),
            "KRD 10Y": round(a["krd"]["10Y"], 3),
            "KRD 30Y": round(a["krd"]["30Y"], 3),
        }
        for a in metrics["assets"]
    ]
    st.dataframe(pd.DataFrame(asset_rows), hide_index=True)

    if data_quality is not None:
        with st.expander("ASOP 23 Data Quality Summary"):
            st.json(data_quality)


def _render_custom_shock(metrics: dict[str, Any], metrics_path: Path) -> None:
    """Sliders that revalue the three saved portfolios under a user-chosen curve shock."""
    st.subheader("Try your own shock")
    left, right = st.columns(2)
    parallel_bp = left.slider(
        "Parallel shift (bp)", -300, 300, value=100, step=25, key="shock_parallel"
    )
    twist_bp = right.slider(
        "2s30s twist (bp at each end; positive steepens)",
        -150,
        150,
        value=0,
        step=25,
        key="shock_twist",
    )
    shock = _custom_shock(str(metrics_path), parallel_bp, twist_bp)
    columns = st.columns(4)
    columns[0].metric("Liability PV change", _millions(shock["liability_pv_change"]))
    for column, key in zip(columns[1:], PORTFOLIO_KEYS, strict=True):
        column.metric(
            f"Surplus change: {metrics['portfolios'][key]['label']}",
            _millions(shock["portfolios"][key]["surplus_change"]),
        )


def _render_dedication(metrics: dict[str, Any]) -> None:
    """Cash-flow matching next to immunization: cost, cash carried and stress behaviour."""
    match = metrics.get("dedication")
    if not match:
        return
    zero, coupon = match["zero"], match["coupon"]
    st.subheader("Cash-flow matching (dedication)")
    columns = st.columns(4)
    columns[0].metric("Zero-coupon set: cost", _dollars(zero["cost"]))
    columns[1].metric("Coupon-bond set: cost", _dollars(coupon["cost"]))
    columns[2].metric("Extra cost of coupon bonds", _dollars(coupon["premium_over_pv"]))
    columns[3].metric(
        "Largest surplus change in the stresses", _millions(coupon["largest_surplus_change"])
    )

    years = [row["year"] for row in coupon["annual"]]
    figure = go.Figure()
    for column, name, color in (
        ("mid_year_cash", "Bond cash at mid-year (waits 6 months)", "#d95f02"),
        ("year_end_cash", "Bond cash at year end", "#1f77b4"),
    ):
        figure.add_trace(
            go.Bar(
                x=years,
                y=[row[column] / 1e6 for row in coupon["annual"]],
                name=name,
                marker_color=color,
            )
        )
    figure.add_trace(
        go.Scatter(
            x=years,
            y=[row["paid"] / 1e6 for row in coupon["annual"]],
            name="Liability due at year end",
            mode="markers",
            marker={"symbol": "line-ew-open", "size": 16, "color": "#000000"},
        )
    )
    figure.update_layout(
        barmode="stack",
        title="Coupon-bond match, year by year ($ Millions)",
        xaxis_title="Year",
        yaxis_title="$ Millions",
        height=380,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    st.plotly_chart(figure)
    st.caption(
        _no_latex(
            f"Both sets use {coupon['bonds_held']} bonds, one for each payment year, and never "
            "need rebalancing. Mid-year coupons wait at zero interest; the extra cost is the "
            "interest that cash does not earn. Immunization can use fewer bonds but must be "
            "rebalanced and depends on how the curve moves."
        )
    )


def _render_immunization_and_stress_tab(metrics: dict[str, Any], metrics_path: Path) -> None:
    """Tab 2: Classical Redington vs. Curve/KRD immunization, KRD bars, and stress tests."""
    ports = metrics["portfolios"]
    liab = metrics["liability"]

    st.subheader(f"Portfolio Immunization Diagnostics ({metrics['valuation_date']})")
    diag_rows = []
    for key in ("classical", "curve_matched", "unimmunized"):
        p = ports[key]
        diag_rows.append(
            {
                "Portfolio": p["label"],
                "Curve EffDur (yr)": round(p["curve_effective_duration"], 4),
                "Curve convexity": round(p["curve_effective_convexity"], 2),
                "Curve-basis surplus ($)": round(p["curve_basis_surplus"]),
                "KRD Mismatch (L2)": round(p["krd_mismatch_l2"], 4),
                "PV match error": f"{p['pv_rel_error']:.2e}",
                "Duration match error": f"{p['duration_rel_error']:.2e}",
            }
        )
    st.dataframe(pd.DataFrame(diag_rows), hide_index=True)
    st.caption(
        f"Liability: effective duration {liab['effective_duration']:.4f} yr, effective convexity "
        f"{liab['effective_convexity']:.2f}. Match errors are on each portfolio's own basis "
        "(flat yield for classical, bootstrapped curve for the others)."
    )

    classical = ports["classical"]
    st.caption(
        _no_latex(
            f"Classical Redington flat-yield check (i^(2) = {classical['flat_yield'] * 100:.3f}%): "
            f"Conv_A / Conv_L = {classical['convexity_ratio']:.4f}x | "
            f"Surplus under +1 bp = ${classical['flat_shift_plus_1bp_surplus']:,.2f} | "
            f"Surplus under -1 bp = ${classical['flat_shift_minus_1bp_surplus']:,.2f}."
        )
    )
    st.caption(
        _no_latex(
            "Classical holdings match the liability at one flat yield. Valued on the bootstrapped "
            f"curve their starting surplus is {_dollars(classical['curve_basis_surplus'])}; the "
            "stress figures below are changes from that starting point."
        )
    )

    col_w, col_k = st.columns(2)
    with col_w:
        asset_names = list(ports["classical"]["pv_weights"].keys())
        fig_w = go.Figure()
        for key, color in (
            ("classical", "#1f77b4"),
            ("curve_matched", "#2ca02c"),
            ("unimmunized", "#d62728"),
        ):
            fig_w.add_trace(
                go.Bar(
                    x=asset_names,
                    y=[ports[key]["pv_weights"][a] * 100.0 for a in asset_names],
                    name=ports[key]["label"],
                    marker_color=color,
                )
            )
        fig_w.update_layout(
            barmode="group",
            title="Asset Allocation Weights (% of Initial PV)",
            xaxis_title="Instrument",
            yaxis_title="Weight (%)",
            height=380,
            margin={"l": 40, "r": 20, "t": 50, "b": 40},
        )
        st.plotly_chart(fig_w)

    with col_k:
        keys = list(KEY_RATE_LABELS)
        fig_krd = go.Figure()
        fig_krd.add_trace(
            go.Bar(
                x=keys,
                y=[liab["krd"][k] for k in keys],
                name="Liability Schedule",
                marker_color="#222222",
            )
        )
        for key, color in (
            ("classical", "#1f77b4"),
            ("curve_matched", "#2ca02c"),
            ("unimmunized", "#d62728"),
        ):
            fig_krd.add_trace(
                go.Bar(
                    x=keys,
                    y=[ports[key]["krd"][k] for k in keys],
                    name=ports[key]["label"],
                    marker_color=color,
                )
            )
        fig_krd.update_layout(
            barmode="group",
            title="Key Rate Duration Profile (Years)",
            xaxis_title="Key Rate Tenor",
            yaxis_title="KRD (Years)",
            height=380,
            margin={"l": 40, "r": 20, "t": 50, "b": 40},
        )
        st.plotly_chart(fig_krd)

    st.subheader("Stress Test Surplus Impact (Synthetic & Historical Curve Moves)")
    stress = metrics["stress_tests"]
    labels = [s["label"] for s in stress]
    fig_stress = go.Figure()
    for key, color in (
        ("classical", "#1f77b4"),
        ("curve_matched", "#2ca02c"),
        ("unimmunized", "#d62728"),
    ):
        fig_stress.add_trace(
            go.Bar(
                x=labels,
                y=[s["portfolios"][key]["surplus_change"] / 1e6 for s in stress],
                name=ports[key]["label"],
                marker_color=color,
            )
        )
    fig_stress.update_layout(
        barmode="group",
        title="Surplus Change Under Rate Shocks ($ Millions)",
        xaxis_title="Scenario",
        yaxis_title="Surplus Change ($M)",
        height=420,
        margin={"l": 40, "r": 20, "t": 50, "b": 80},
    )
    st.plotly_chart(fig_stress)

    stress_rows = []
    for s in stress:
        stress_rows.append(
            {
                "Scenario": s["label"],
                "2Y Shift (bp)": s["shifts_bp"]["2Y"],
                "10Y Shift (bp)": s["shifts_bp"]["10Y"],
                "30Y Shift (bp)": s["shifts_bp"]["30Y"],
                "Liab PV Chg ($M)": round(s["liability_pv_change"] / 1e6, 3),
                "Classical ΔSurplus ($M)": round(
                    s["portfolios"]["classical"]["surplus_change"] / 1e6, 3
                ),
                "Curve-Based ΔSurplus ($M)": round(
                    s["portfolios"]["curve_matched"]["surplus_change"] / 1e6, 3
                ),
                "Un-immunized ΔSurplus ($M)": round(
                    s["portfolios"]["unimmunized"]["surplus_change"] / 1e6, 3
                ),
            }
        )
    st.dataframe(pd.DataFrame(stress_rows), hide_index=True)

    _render_custom_shock(metrics, metrics_path)
    _render_dedication(metrics)


def _render_governed_copilot_tab(
    metrics: dict[str, Any],
    mode: str,
    api_key: str,
    api_base: str,
    model_name: str,
    temperature: float,
    audit_path: Path,
) -> None:
    """Tab 3: Governed retrieval copilot grounded strictly in locked JSON & local KB."""
    st.subheader("Governed Actuarial ALM Copilot")
    st.markdown(
        "Every number reported by this copilot comes strictly from the locked deterministic "
        "JSON payload below or retrieved actuarial governance summaries. In optional **llm** "
        "mode, any reply containing a number absent from the payload or retrieved chunks is "
        "automatically rejected and replaced with the deterministic template."
    )

    scenario_options = [("base_latest", f"Base Valuation Date ({metrics['valuation_date']})")] + [
        (s["scenario_id"], s["label"]) for s in metrics["stress_tests"]
    ]
    option_labels = {sid: lbl for sid, lbl in scenario_options}
    selected_scenario = st.selectbox(
        "Locked numeric context (date / scenario)",
        options=[sid for sid, _ in scenario_options],
        format_func=lambda sid: option_labels[sid],
        key="copilot_scenario",
    )

    payload = _build_locked_copilot_payload(metrics, selected_scenario)
    p_hash = payload_sha256(payload)
    st.caption(f"Locked numeric payload SHA-256: `{p_hash}`")

    with st.expander("Inspect Locked Numeric Payload (JSON)"):
        st.json(payload)

    query = st.text_input(
        "Ask about immunization results, stress tests, ASOP 23 / 41 / 56, or CAS AI governance",
        value="How do ASOP 56 and Redington immunization apply to these results?",
        key="copilot_query",
    )
    st.caption("Questions are recorded in this app's audit log. Do not enter personal data.")
    run_clicked = st.button("Ask Governed Copilot", key="copilot_submit")

    if run_clicked and query.strip():
        retriever = _load_retriever()
        resp = answer_query(
            query=query.strip(),
            payload=payload,
            retriever=retriever,
            mode=mode,
            api_key=api_key if mode == "llm" else None,
            api_base=api_base,
            model=model_name,
            temperature=temperature,
            top_k=3,
            audit_log_path=audit_path,
        )

        if resp.fallback_reason:
            st.warning(_no_latex(resp.fallback_reason))

        st.markdown(_no_latex(resp.answer))

        st.markdown("#### Retrieved Chunks & Provenance")
        chunk_rows = [
            {
                "Chunk ID": hit.chunk.chunk_id,
                "Document": hit.chunk.doc_title,
                "Section": hit.chunk.heading,
                "Version": hit.chunk.version_date,
                "RRF": round(hit.rrf_score, 4),
                "BM25": round(hit.bm25_score, 3),
                "TF-IDF": round(hit.tfidf_score, 3),
                "Official URL": hit.chunk.official_url,
            }
            for hit in resp.retrieved
        ]
        st.dataframe(pd.DataFrame(chunk_rows), hide_index=True)

        if resp.audit_logged_to_disk:
            st.success(f"Audit record appended to `{audit_path}` (mode: `{resp.model_mode}`).")
        else:
            st.info(
                "Filesystem is read-only; audit record could not be written to disk and is "
                "shown below:"
            )
            st.json(resp.audit_record)


def main() -> None:
    """Main Streamlit entry point."""
    st.title("Actuarial ALM Yield Curve & Governed Copilot")
    st.caption(
        "U.S. Treasury CMT Par Bootstrapping · Key-Rate Durations · "
        "Redington Immunization · Stress Testing · Governed Retrieval Copilot"
    )

    metrics_path = _artifact_path("ALM_METRICS_PATH", METRICS_JSON)
    daily_path = _artifact_path("ALM_DAILY_CSV_PATH", DAILY_CSV)
    dq_path = _artifact_path("ALM_DATA_QUALITY_PATH", DATA_QUALITY_JSON)
    audit_path = _artifact_path("ALM_AUDIT_LOG_PATH", AUDIT_LOG)

    with st.sidebar:
        st.header("Copilot Settings")
        mode = st.radio(
            "Response mode",
            options=["template", "llm"],
            index=0,
            key="copilot_mode",
            help="Template mode is deterministic and requires no API key.",
        )
        api_key = ""
        api_base = "https://api.openai.com/v1"
        model_name = "gpt-4o-mini"
        temperature = 0.0
        if mode == "llm":
            api_key = st.text_input(
                "OpenAI-compatible API key (ephemeral; never stored or logged)",
                type="password",
                key="copilot_api_key",
            )
            api_base = st.text_input(
                "API base URL",
                value="https://api.openai.com/v1",
                key="copilot_api_base",
            )
            model_name = st.text_input("Model", value="gpt-4o-mini", key="copilot_model")
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1,
                key="copilot_temp",
            )

        st.divider()
        st.markdown(
            "**Governance Notice (ASOP 23 / 41 / 56)**\n\n"
            "All quantitative metrics are precomputed by deterministic tested Python code "
            "using official U.S. Treasury par yield curve data. Educational portfolio project; "
            "not investment advice or a formal Statement of Actuarial Opinion."
        )
        st.markdown(f"[Source code and method]({REPO_URL})")

    metrics = _load_json(str(metrics_path))
    daily_df = _load_daily_csv(str(daily_path))
    data_quality = _load_json(str(dq_path))

    if metrics is None:
        st.warning(
            f"Precomputed metrics file `{metrics_path}` not found. "
            "Run `python -m scripts.run_pipeline` to generate artifacts first."
        )
        return

    tab_curve, tab_imm, tab_copilot = st.tabs(
        ["Curve & Risk", "Immunization & Stress", "Governed Copilot"]
    )
    with tab_curve:
        _render_curve_and_risk_tab(metrics, daily_df, data_quality)
    with tab_imm:
        _render_immunization_and_stress_tab(metrics, metrics_path)
    with tab_copilot:
        _render_governed_copilot_tab(
            metrics=metrics,
            mode=mode,
            api_key=api_key,
            api_base=api_base,
            model_name=model_name,
            temperature=temperature,
            audit_path=audit_path,
        )


main()

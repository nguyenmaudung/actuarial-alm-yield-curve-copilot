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

from alm import ui
from alm.config import (
    AUDIT_LOG,
    DAILY_CSV,
    DATA_QUALITY_JSON,
    KB_DIR,
    KEY_RATE_LABELS,
    METRICS_JSON,
    ROOT,
    LiabilityConfig,
)
from alm.curve import bootstrap_curve
from alm.immunize import build_asset_universe, evaluate_shift, twist_shift_vector
from alm.rag import HybridRetriever, answer_query, payload_sha256
from alm.risk import liability_schedule

REPO_URL = "https://github.com/nguyenmaudung/actuarial-alm-yield-curve-copilot"
PORTFOLIO_KEYS = tuple(ui.PORTFOLIOS)

st.set_page_config(
    page_title="Actuarial ALM Yield Curve Copilot",
    page_icon="📈",
    layout="wide",
)


def _artifact_path(env_var: str, default_path: Path) -> Path:
    """Resolve an artifact path with optional environment variable override for testing."""
    override = os.environ.get(env_var)
    return Path(override) if override else default_path


def _load_json(path_str: str) -> dict[str, Any] | None:
    """Load a precomputed JSON artifact if present.

    Not cached: a redeploy that keeps the process alive would otherwise show old numbers.
    """
    path = Path(path_str)
    if not path.exists():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _load_daily_csv(path_str: str) -> pd.DataFrame | None:
    """Load precomputed daily Treasury curve summary CSV if present."""
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


def _stamp(*paths: Path) -> tuple[int, ...]:
    """Cache key: modification times of the files a cached value is built from."""
    return tuple(path.stat().st_mtime_ns for path in paths)


@st.cache_resource(max_entries=1, show_spinner=False)
def _load_retriever(version: tuple[int, ...]) -> HybridRetriever:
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


@st.cache_data(max_entries=200, show_spinner=False)
def _custom_shock(
    metrics_path_str: str, parallel_bp: int, twist_bp: int, version: tuple[int, ...]
) -> dict[str, Any]:
    """Revalue the saved holdings after shifting the latest par curve.

    ``version`` covers the metrics file and the pricing code, so neither can go stale.
    """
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
            f"{summary['first_date']} to {summary['last_date']} · "
            f"{summary['n_dates']:,} trading days  \n"
            f"All discount factors positive? {'Yes' if summary['df_positive_all_dates'] else 'No'}"
            f" · Maximum par repricing error {summary['max_par_reprice_error_dataset']:.2e}."
        )

    par_map = snap["par_by_tenor"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("2Y Par Yield", f"{par_map['2Y'] * 100.0:.2f}%")
    m2.metric("10Y Par Yield", f"{par_map['10Y'] * 100.0:.2f}%")
    m3.metric("30Y Par Yield", f"{par_map['30Y'] * 100.0:.2f}%")
    m4.metric("2s10s Spread", f"{snap['spread_2s10s_bp']:+.1f} bp")

    curve = go.Figure()
    for field, label, color, dash in (
        ("grid_par", "Par (PCHIP)", ui.BLUE, "solid"),
        ("grid_spot", "Spot", ui.ORANGE, "solid"),
        ("grid_forward", "6-month forward", ui.TEAL, "dash"),
    ):
        curve.add_scatter(
            x=snap["grid_maturities"],
            y=[rate * 100 for rate in snap[field]],
            mode="lines",
            name=label,
            line={"color": color, "width": 2.5, "dash": dash},
        )
    curve.add_scatter(
        x=snap["par_tenors"],
        y=[rate * 100 for rate in snap["par_yields"]],
        mode="markers",
        name="Treasury quotes",
        marker={"color": ui.BLUE, "size": 8},
    )
    ui.chart(
        curve,
        f"Treasury yields · {snap['date']}",
        "Maturity (years)",
        "Bond-equivalent yield (% per year)",
        "%{y:.3f}%",
    )

    if daily_df is not None and not daily_df.empty:
        history = go.Figure()
        for tenor in ("2Y", "10Y", "30Y"):
            history.add_scatter(
                x=daily_df["date"], y=daily_df[tenor] * 100, mode="lines", name=tenor
            )
        history.update_xaxes(hoverformat="%d %b %Y")
        ui.chart(history, "Treasury yield history", "Date", "Par yield (%)", "%{y:.2f}%")

    st.subheader(f"Liability and asset risk ({metrics['valuation_date']})")
    liab = metrics["liability"]
    l_cols = [*st.columns(3), *st.columns(3)]  # three a row, so values are not cut off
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
            "Coupon (%)": a["coupon_rate"] * 100,
            "Curve price": a["curve_price"],
            "Flat ModDur": a["flat_mod_dur"],
            "EffDur": a["effective_duration"],
            "EffConv": a["effective_convexity"],
            **{f"KRD {tenor}": a["krd"][tenor] for tenor in KEY_RATE_LABELS},
        }
        for a in metrics["assets"]
    ]
    assets = pd.DataFrame(asset_rows)
    key_rates = [f"KRD {tenor}" for tenor in KEY_RATE_LABELS]
    ui.table(
        assets.drop(columns=key_rates),
        {
            "Maturity (Y)": "%.0f",
            "Coupon (%)": "%.2f%%",
            "Curve price": "$%.4f",
            "Flat ModDur": "%.4f",
            "EffDur": "%.4f",
            "EffConv": "%.2f",
        },
    )
    st.caption("Key rate durations of the same assets (years).")
    ui.table(assets[["Asset", *key_rates]], dict.fromkeys(key_rates, "%.3f"))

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
    try:
        version = _stamp(metrics_path, *sorted((ROOT / "alm").glob("*.py")))
        shock = _custom_shock(str(metrics_path), parallel_bp, twist_bp, version)
    except ValueError:
        # A very high, steep par curve has no positive discount factor at long maturities.
        st.warning(
            "This shock cannot be priced: the shocked par curve implies a negative discount "
            "factor at long maturities. Reduce the parallel shift or the twist."
        )
        return
    columns = [*st.columns(2), *st.columns(2)]  # two rows, so portfolio names are not cut off
    columns[0].metric("Liability PV change", _millions(shock["liability_pv_change"]))
    for column, key in zip(columns[1:], PORTFOLIO_KEYS, strict=True):
        ui.surplus_metric(
            column,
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
    columns = [*st.columns(2), *st.columns(2)]  # two rows, so labels are not cut off
    columns[0].metric("Zero-coupon set: cost", _dollars(zero["cost"]))
    columns[1].metric("Coupon-bond set: cost", _dollars(coupon["cost"]))
    columns[2].metric("Extra cost of coupon bonds", _dollars(coupon["premium_over_pv"]))
    ui.surplus_metric(
        columns[3],
        "Largest surplus change in the stresses",
        _millions(coupon["largest_surplus_change"]),
    )

    years = [row["year"] for row in coupon["annual"]]
    figure = go.Figure()
    for column, name, color in (
        ("mid_year_cash", "Mid-year coupons", ui.ORANGE),
        ("year_end_cash", "Year-end cash", ui.BLUE),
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
            marker={"symbol": "line-ew-open", "size": 16, "color": ui.PURPLE},
        )
    )
    figure.update_layout(barmode="stack")
    ui.chart(
        figure,
        "Coupon-bond cash flows",
        "Payment year",
        "Cash flow ($ millions)",
        "%{y:$.3f}M",
    )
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

    st.subheader(f"Portfolio comparison · {metrics['valuation_date']}")
    diag_rows = []
    for key in PORTFOLIO_KEYS:
        p = ports[key]
        diag_rows.append(
            {
                "Portfolio": p["label"],
                "Effective duration (yr)": p["curve_effective_duration"],
                "Curve convexity": p["curve_effective_convexity"],
                "Starting surplus": p["curve_basis_surplus"],
                "KRD mismatch (L2, yr)": p["krd_mismatch_l2"],
                "PV match error": p["pv_rel_error"],
                "Duration match error": p["duration_rel_error"],
            }
        )
    diagnostics = pd.DataFrame(diag_rows)
    errors = ["PV match error", "Duration match error"]
    ui.table(
        diagnostics.drop(columns=errors),
        {
            "Effective duration (yr)": "%.4f",
            "Curve convexity": "%.2f",
            "Starting surplus": "dollar",
            "KRD mismatch (L2, yr)": "%.4f",
        },
    )
    ui.table(diagnostics[["Portfolio", *errors]], dict.fromkeys(errors, "%.2e"))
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

    allocation, durations = st.columns(2)
    with allocation:
        names = list(classical["pv_weights"])
        weights = go.Figure()
        for key, label in ui.PORTFOLIOS.items():
            weights.add_bar(
                x=[name.replace("_", " ").title() for name in names],
                y=[ports[key]["pv_weights"][name] * 100 for name in names],
                name=label,
            )
        ui.chart(weights, "Asset allocation", "Instrument", "Share of initial PV (%)", "%{y:.2f}%")

    with durations:
        profile = go.Figure()
        for key, label in ui.PORTFOLIOS.items():
            profile.add_bar(
                x=KEY_RATE_LABELS, y=[ports[key]["krd"][k] for k in KEY_RATE_LABELS], name=label
            )
        profile.add_bar(
            x=KEY_RATE_LABELS, y=[liab["krd"][k] for k in KEY_RATE_LABELS], name="Liability"
        )
        ui.chart(profile, "Key rate duration", "Tenor (years)", "Duration (years)", "%{y:.3f} yr")

    st.subheader("Stress tests")
    stress = metrics["stress_tests"]
    labels = [s["label"] for s in stress]
    impact = go.Figure()
    for key, label in ui.PORTFOLIOS.items():
        impact.add_bar(
            x=labels,
            y=[s["portfolios"][key]["surplus_change"] / 1e6 for s in stress],
            name=label,
        )
    impact.update_xaxes(
        tickvals=labels,
        ticktext=[label.split(" (")[0].replace(" to ", "<br>to ") for label in labels],
    )
    ui.chart(impact, "Surplus change by shock", "", "Change ($ millions)", "%{y:$.3f}M")

    shifts = ("2Y", "10Y", "20Y", "30Y")
    results = pd.DataFrame(
        [
            {
                "Scenario": s["label"],
                **{f"{k} shift (bp)": s["shifts_bp"][k] for k in shifts},
                "Liability PV change ($M)": s["liability_pv_change"] / 1e6,
                **{
                    f"{label} surplus change ($M)": s["portfolios"][key]["surplus_change"] / 1e6
                    for key, label in ui.PORTFOLIOS.items()
                },
            }
            for s in stress
        ]
    )
    # Two narrow tables on screen; the download keeps every column in one.
    shift_columns = [f"{k} shift (bp)" for k in shifts]
    ui.table(results[["Scenario", *shift_columns]], dict.fromkeys(shift_columns, "%.1f"))
    st.caption("Change in liability present value and in each portfolio's surplus ($ millions).")
    changes = results.drop(columns=shift_columns).rename(
        columns={
            "Liability PV change ($M)": "Liability PV",
            **{f"{label} surplus change ($M)": label for label in ui.PORTFOLIOS.values()},
        }
    )
    ui.table(changes, dict.fromkeys(changes.columns[1:], "$%.3f"))
    st.download_button(
        "Download stress results (CSV)",
        data=results.to_csv(index=False, lineterminator="\n"),
        file_name=f"alm-stress-{metrics['valuation_date']}.csv",
        mime="text/csv",
        on_click="ignore",
    )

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
        "In template mode every number comes from the locked deterministic JSON payload below "
        "or the retrieved governance summaries. The optional **llm** mode adds numeric "
        "consistency screening: a reply with a number that matches nothing in those is "
        "replaced by the template. The screen is not a guarantee: a number attached to the "
        "wrong quantity, sign or unit can pass."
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
        retriever = _load_retriever(
            _stamp(*sorted(KB_DIR.glob("*.md")), ROOT / "alm" / "rag" / "retriever.py")
        )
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

        if resp.model_mode == "llm":
            st.caption(
                "Language-model text. It passed numeric consistency screening, which is not a "
                "guarantee: check each figure against the payload."
            )
        st.markdown(_no_latex(resp.answer))

        st.markdown("#### Retrieved Chunks & Provenance")
        chunk_rows = [
            {
                "Chunk ID": hit.chunk.chunk_id,
                "Document": hit.chunk.doc_title,
                "Section": hit.chunk.heading,
                "Version": hit.chunk.version_date,
                "RRF": hit.rrf_score,
                "BM25": hit.bm25_score,
                "TF-IDF": hit.tfidf_score,
                "Official URL": hit.chunk.official_url,
            }
            for hit in resp.retrieved
        ]
        chunks = pd.DataFrame(chunk_rows)
        ui.table(chunks[["Document", "Section", "Official URL"]], {}, links=("Official URL",))
        ui.table(
            chunks[["Chunk ID", "Version", "RRF", "BM25", "TF-IDF"]],
            {"RRF": "%.4f", "BM25": "%.3f", "TF-IDF": "%.3f"},
        )

        if resp.audit_logged_to_disk:
            st.success(f"Audit record appended to `{audit_path}` (mode: `{resp.model_mode}`).")
        else:
            st.info(
                "Filesystem is read-only; audit record could not be written to disk and is "
                "shown below:"
            )
            st.json(resp.audit_record)


def _render_headlines(metrics: dict[str, Any]) -> None:
    """Compare both hedges under the same saved steepener at the valuation date."""
    liability = metrics["liability"]
    scenario = next(s for s in metrics["stress_tests"] if s["scenario_id"] == "steepener_2s30s")
    portfolios = scenario["portfolios"]
    cards = [*st.columns(2), *st.columns(2)]  # two rows, so portfolio names are not cut off
    cards[0].metric(
        "Liability present value",
        f"${liability['curve_pv'] / 1e6:,.3f}M",
        border=True,
        help=f"Valued on {metrics['valuation_date']} using the bootstrapped Treasury curve.",
    )
    cards[1].metric("Effective duration", f"{liability['effective_duration']:.4f} yr", border=True)
    for card, key in zip(cards[2:], ("classical", "curve_matched"), strict=True):
        ui.surplus_metric(
            card,
            f"{ui.PORTFOLIOS[key]} · steepener",
            _millions(portfolios[key]["surplus_change"]),
            border=True,
            help=f"Change in assets minus liabilities under {scenario['label']}.",
        )


def main() -> None:
    """Main Streamlit entry point."""
    ui.header(
        "Treasury yield curves and liability hedging",
        "How much surplus does each bond portfolio gain or lose when short and long rates "
        "move in different directions?",
    )

    metrics_path = _artifact_path("ALM_METRICS_PATH", METRICS_JSON)
    daily_path = _artifact_path("ALM_DAILY_CSV_PATH", DAILY_CSV)
    dq_path = _artifact_path("ALM_DATA_QUALITY_PATH", DATA_QUALITY_JSON)
    audit_path = _artifact_path("ALM_AUDIT_LOG_PATH", AUDIT_LOG)

    with st.sidebar:
        st.header("About")
        st.markdown(
            "Compare bond portfolios against a schedule of future payments.  \n"
            "Explore rate shocks and trace the results to their inputs."
        )
        st.markdown(
            "**Data** · U.S. Treasury daily par yields  \n"
            "**Method** · Bootstrap the curve and reprice each hedge."
        )
        st.markdown(f"[Code]({REPO_URL}) · [Portfolio](https://nguyenmaudung.github.io)")
        st.caption("Built with AI coding assistants; figures come from tested code.")
        st.divider()
        st.subheader("Copilot settings")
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
            "The app reads saved results and reprices fixed holdings for custom shocks. "
            "This educational study provides neither investment advice nor an actuarial opinion."
        )

    metrics = _load_json(str(metrics_path))
    daily_df = _load_daily_csv(str(daily_path))
    data_quality = _load_json(str(dq_path))

    if metrics is None:
        st.warning(
            f"Precomputed metrics file `{metrics_path}` not found. "
            "Run `python -m scripts.run_pipeline` to generate artifacts first."
        )
        return

    _render_headlines(metrics)
    st.caption(
        f"Valuation on {metrics['valuation_date']} · Steepener cards show changes in surplus "
        "when short rates fall and long rates rise. KRD means key rate duration."
    )
    tab_curve, tab_imm, tab_copilot = st.tabs(
        ["Curve & Risk", "Immunization & Stress", "Governed Copilot"]
    )
    with tab_curve:
        st.caption("Choose a date to compare Treasury quotes with spot and forward rates.")
        _render_curve_and_risk_tab(metrics, daily_df, data_quality)
    with tab_imm:
        st.caption("Compare each hedge with the liability, then try a rate shock of your own.")
        _render_immunization_and_stress_tab(metrics, metrics_path)
    with tab_copilot:
        st.caption("Pick a scenario and check the answer against its figures and sources.")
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

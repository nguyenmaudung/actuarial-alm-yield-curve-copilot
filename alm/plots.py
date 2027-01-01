"""Static high-DPI Matplotlib charts for reports/figures/."""

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from alm.config import FIGURES_DIR, KEY_RATE_LABELS

DPI = 180


def plot_par_spot_forward(metrics: dict[str, Any], out_path: Path) -> Path:
    """Plot latest bootstrapped Par, BEY Spot, and 6M Forward yield curves."""
    curve = metrics["latest_curve"]
    val_date = metrics["valuation_date"]
    mats = np.asarray(curve["grid_maturities"], dtype=float)
    par_pct = np.asarray(curve["grid_par"], dtype=float) * 100.0
    spot_pct = np.asarray(curve["grid_spot"], dtype=float) * 100.0
    fwd_pct = np.asarray(curve["grid_forward"], dtype=float) * 100.0
    obs_t = np.asarray(curve["par_tenors"], dtype=float)
    obs_y = np.asarray(curve["par_yields"], dtype=float) * 100.0

    fig = Figure(figsize=(9.5, 5.2), dpi=DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    ax.plot(mats, par_pct, label="PCHIP Par Yield (BEY)", color="#1f4e79", linewidth=2.2)
    ax.scatter(
        obs_t, obs_y, label="Observed Treasury CMT Par Nodes", color="#1f4e79", s=34, zorder=5
    )
    ax.plot(mats, spot_pct, label="Bootstrapped Spot Rate (BEY)", color="#d95f02", linewidth=2.0)
    ax.plot(
        mats,
        fwd_pct,
        label="6M Implied Forward Rate (BEY)",
        color="#2ca02c",
        linewidth=1.8,
        linestyle="--",
    )
    ax.set_title(
        f"U.S. Treasury Term Structure — Par, Spot & 6M Forward ({val_date})",
        fontsize=12,
    )
    ax.set_xlabel("Maturity (Years)", fontsize=10)
    ax.set_ylabel("Yield (% p.a., Bond-Equivalent Basis)", fontsize=10)
    ax.set_xlim(0.0, 30.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    return out_path


def plot_curve_history(
    daily_df: pd.DataFrame,
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot 2022-2026 Treasury par yield history (2Y/10Y/30Y) and 2s10s spread."""
    df = daily_df.copy()
    dates = pd.to_datetime(df["date"])
    summary = metrics["dataset_summary"]
    inv_date = pd.Timestamp(summary["most_inverted_2s10s_date"])
    ye2023_date = pd.Timestamp(summary["last_business_day_2023"])

    fig = Figure(figsize=(10.0, 6.4), dpi=DPI)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax1.tick_params(labelbottom=False)

    ax1.plot(dates, df["2Y"] * 100.0, label="2Y Par", color="#1f77b4", linewidth=1.6)
    ax1.plot(dates, df["10Y"] * 100.0, label="10Y Par", color="#d95f02", linewidth=1.8)
    ax1.plot(dates, df["30Y"] * 100.0, label="30Y Par", color="#2ca02c", linewidth=1.5)
    ax1.axvline(inv_date, color="#b2182b", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.axvline(ye2023_date, color="#555555", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.set_title("U.S. Treasury Par Yield History & 2s10s Slope (2022–2026)", fontsize=12)
    ax1.set_ylabel("Par Yield (%)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)

    spread_bp = df["spread_2s10s_bp"].to_numpy(dtype=float)
    ax2.plot(dates, spread_bp, color="#1f4e79", linewidth=1.4, label="10Y - 2Y Spread (bp)")
    ax2.axhline(0.0, color="black", linewidth=0.9)
    ax2.fill_between(
        dates,
        spread_bp,
        0.0,
        where=spread_bp < 0.0,
        color="#d62728",
        alpha=0.22,
        label="Inverted (2s10s < 0 bp)",
    )
    ax2.axvline(
        inv_date,
        color="#b2182b",
        linestyle="--",
        linewidth=1.1,
        label=f"Max inversion ({summary['most_inverted_2s10s_date']})",
    )
    ax2.axvline(
        ye2023_date,
        color="#555555",
        linestyle=":",
        linewidth=1.1,
        label=f"2023 year-end ({summary['last_business_day_2023']})",
    )
    ax2.set_ylabel("2s10s Spread (bp)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5, ncol=2)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    return out_path


def plot_krd_bars(metrics: dict[str, Any], out_path: Path) -> Path:
    """Grouped bar chart of key rate durations: liability vs. three asset portfolios."""
    keys = list(KEY_RATE_LABELS)
    liab_krd = [float(metrics["liability"]["krd"][k]) for k in keys]
    ports = metrics["portfolios"]
    class_krd = [float(ports["classical"]["krd"][k]) for k in keys]
    curve_krd = [float(ports["curve_matched"]["krd"][k]) for k in keys]
    unimm_krd = [float(ports["unimmunized"]["krd"][k]) for k in keys]

    x = np.arange(len(keys), dtype=float)
    width = 0.20

    fig = Figure(figsize=(9.5, 5.2), dpi=DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    ax.bar(x - 1.5 * width, liab_krd, width, label="Liability Schedule", color="#222222")
    ax.bar(x - 0.5 * width, class_krd, width, label="Classical Redington", color="#1f77b4")
    ax.bar(x + 0.5 * width, curve_krd, width, label="Curve-Based (KRD-Matched)", color="#2ca02c")
    ax.bar(x + 1.5 * width, unimm_krd, width, label="Un-immunized (5Y Par)", color="#d62728")

    ax.set_title(
        f"Key Rate Duration Profile by Tenor ({metrics['valuation_date']})",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(keys, fontsize=10)
    ax.set_xlabel("Key Rate Tenor", fontsize=10)
    ax.set_ylabel("Key Rate Duration (Years)", fontsize=10)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    return out_path


def plot_stress_surplus(metrics: dict[str, Any], out_path: Path) -> Path:
    """Grouped bar chart of surplus change ($M) across synthetic and historical stress tests."""
    stress = metrics["stress_tests"]
    short_labels = [
        s["label"].replace("Historical 2022-01-03 to ", "Hist 2022->") for s in stress
    ]
    classical_m = [s["portfolios"]["classical"]["surplus_change"] / 1e6 for s in stress]
    curve_m = [s["portfolios"]["curve_matched"]["surplus_change"] / 1e6 for s in stress]
    unimm_m = [s["portfolios"]["unimmunized"]["surplus_change"] / 1e6 for s in stress]

    x = np.arange(len(stress), dtype=float)
    width = 0.26

    fig = Figure(figsize=(10.5, 5.4), dpi=DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    ax.bar(x - width, classical_m, width, label="Classical Redington", color="#1f77b4")
    ax.bar(x, curve_m, width, label="Curve-Based (KRD-Matched)", color="#2ca02c")
    ax.bar(x + width, unimm_m, width, label="Un-immunized (5Y Par)", color="#d62728")

    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_title(
        f"Stress Test Surplus Impact — Immunized vs. Un-immunized ({metrics['valuation_date']})",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=18, ha="right", fontsize=8.8)
    ax.set_ylabel("Surplus Change ($ Millions)", fontsize=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    return out_path


def plot_cashflow_match(metrics: dict[str, Any], out_path: Path) -> Path:
    """Coupon-bond cash-flow match: when the bond cash arrives against when it is paid."""
    annual = metrics["dedication"]["coupon"]["annual"]
    years = np.array([row["year"] for row in annual], dtype=float)
    mid = np.array([row["mid_year_cash"] for row in annual]) / 1e6
    end = np.array([row["year_end_cash"] for row in annual]) / 1e6

    fig = Figure(figsize=(10.5, 5.0), dpi=DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    ax.bar(years, mid, 0.6, label="Bond cash at mid-year (waits 6 months)", color="#d95f02")
    ax.bar(years, end, 0.6, bottom=mid, label="Bond cash at year end", color="#1f77b4")
    ax.plot(years, [row["paid"] / 1e6 for row in annual], linestyle="none", marker="_",
            markersize=18, markeredgewidth=2.5, color="black", label="Liability due at year end")
    ax.set_title(f"Cash-flow matching with coupon bonds ({metrics['valuation_date']})", fontsize=12)
    ax.set_xlabel("Year", fontsize=10)
    ax.set_ylabel("$ Millions", fontsize=10)
    ax.set_xticks(years)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    return out_path


def generate_all_figures(
    metrics: dict[str, Any],
    daily_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Path]:
    """Generate the static PNG figures and return their file paths."""
    return {
        "par_spot_forward": plot_par_spot_forward(metrics, figures_dir / "par_spot_forward.png"),
        "curve_history": plot_curve_history(
            daily_df, metrics, figures_dir / "curve_history_2022_2026.png"
        ),
        "krd_profile": plot_krd_bars(metrics, figures_dir / "krd_profile.png"),
        "stress_surplus": plot_stress_surplus(metrics, figures_dir / "stress_surplus.png"),
        "cashflow_match": plot_cashflow_match(metrics, figures_dir / "cashflow_match.png"),
    }

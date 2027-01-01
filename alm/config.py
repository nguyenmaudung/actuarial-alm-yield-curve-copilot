"""Central configuration: paths, tenors, liability schedule, asset universe and scenarios.

Every assumption that drives a reported number lives here so it can be reviewed in one place.
"""

from dataclasses import dataclass
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
PROCESSED_CSV = ROOT / "data" / "treasury_par_2022_2026.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_JSON = REPORTS_DIR / "alm_metrics.json"
DATA_QUALITY_JSON = REPORTS_DIR / "data_quality.json"
DAILY_CSV = REPORTS_DIR / "daily_curve_metrics.csv"
DOCS_DIR = ROOT / "docs"
TEMPLATES_DIR = DOCS_DIR / "templates"
AUDIT_LOG = ROOT / "logs" / "prompt_audit_log.jsonl"
KB_DIR = Path(__file__).resolve().parent / "rag" / "knowledge_base"

YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)

# Raw Treasury CSV header -> processed column label (yields stored as decimals).
RAW_COLUMN_MAP: dict[str, str] = {
    "1 Mo": "1M",
    "1.5 Month": "1.5M",
    "2 Mo": "2M",
    "3 Mo": "3M",
    "4 Mo": "4M",
    "6 Mo": "6M",
    "1 Yr": "1Y",
    "2 Yr": "2Y",
    "3 Yr": "3Y",
    "5 Yr": "5Y",
    "7 Yr": "7Y",
    "10 Yr": "10Y",
    "20 Yr": "20Y",
    "30 Yr": "30Y",
}
ALL_TENOR_LABELS: tuple[str, ...] = tuple(RAW_COLUMN_MAP.values())

# Par-curve input nodes used for bootstrapping (years) and their column labels.
CURVE_TENORS: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)
CURVE_LABELS: tuple[str, ...] = ("6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y")

GRID_STEP = 0.5
MAX_MATURITY = 30.0

KEY_RATE_TENORS: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 30.0)
KEY_RATE_LABELS: tuple[str, ...] = ("2Y", "5Y", "10Y", "20Y", "30Y")
BUMP = 1e-4  # one basis point, used for effective duration/convexity and key rate durations


@dataclass(frozen=True)
class LiabilityConfig:
    """Deterministic annual liability schedule: level payments plus one lump sum."""

    level_payment: float = 1_000_000.0
    first_year: int = 1
    last_year: int = 20
    lump_sum: float = 10_000_000.0
    lump_sum_year: int = 15


LIABILITY = LiabilityConfig()

ASSET_MATURITIES: tuple[int, ...] = (2, 5, 10, 20, 30)
FACE = 100.0
CONVEXITY_MARGIN = 0.05  # classical Redington: require Conv_A >= (1 + margin) * Conv_L
UNIMMUNIZED_ASSET = "par_5y"  # the simple benchmark portfolio holds only this bond

PARALLEL_SHIFT_BP = 200.0
TWIST_SHORT_TENOR = 2.0
TWIST_LONG_TENOR = 30.0
TWIST_BP = 50.0  # steepener: short -TWIST_BP, long +TWIST_BP; flattener is the mirror image
BUTTERFLY_TENOR = 20.0  # curvature shock: this quote moves, its neighbouring quotes do not
BUTTERFLY_BP = 50.0
HISTORICAL_START = "2022-01-03"
HISTORICAL_YEAR_END = 2023

PORTFOLIO_LABELS: dict[str, str] = {
    "classical": "Classical Redington (flat yield)",
    "curve_matched": "KRD-optimized (curve-based)",
    "unimmunized": "Un-immunized (100% 5Y par bond)",
}

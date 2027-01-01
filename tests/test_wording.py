"""Wording that must not claim more than the results and checks deliver."""

import json
import re

from alm.config import METRICS_JSON, ROOT

# The governance log is left out: it quotes the old name when it records the change.
READER_FACING = (
    "README.md",
    "app.py",
    "docs/INTERVIEW_DEFENSE.md",
    "docs/templates/README.md.tmpl",
    "docs/templates/INTERVIEW_DEFENSE.md.tmpl",
    "reports/alm_metrics.json",
    *sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "alm").rglob("*")
        if path.suffix in {".py", ".md"}
    ),
)
# "An exact key rate match is not possible" is allowed; saying a portfolio is matched is not.
MATCH_CLAIM = re.compile(
    r"krd[- ]match(ed|ing)|key[- ]rate([- ]duration)?[- ]match(ed|ing)|matching\s+key\s+rate",
    re.IGNORECASE,
)


def test_no_reader_facing_text_claims_a_key_rate_match() -> None:
    for name in READER_FACING:
        assert not MATCH_CLAIM.search((ROOT / name).read_text(encoding="utf-8")), name


def test_the_hand_written_comparison_of_the_two_hedges_matches_the_results() -> None:
    """README: Redington loses when the curve steepens, and the KRD-optimized one loses less."""
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    steepener = next(
        s for s in metrics["stress_tests"] if s["scenario_id"] == "steepener_2s30s"
    )["portfolios"]
    classical = steepener["classical"]["surplus_change"]
    optimized = steepener["curve_matched"]["surplus_change"]
    assert classical < optimized < 0.0


def test_documents_call_the_number_check_a_screen_and_not_a_guarantee() -> None:
    for name in ("README.md", "docs/INTERVIEW_DEFENSE.md"):
        text = " ".join((ROOT / name).read_text(encoding="utf-8").split()).lower()
        assert "numeric consistency screening" in text and "not a guarantee" in text, name

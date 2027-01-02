"""Smoke tests for app.py using streamlit.testing.v1.AppTest across all three tabs."""

import json
import os
import re
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from alm.config import CURVE_LABELS, DAILY_CSV, METRICS_JSON, ROOT
from alm.pipeline import build_alm_metrics, build_daily_curve_table, write_json_deterministic
from alm.rag import copilot, endpoint


def _prepare_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use committed artifacts if present; otherwise build tiny synthetic precomputed artifacts."""
    monkeypatch.setenv("ALM_AUDIT_LOG_PATH", str(tmp_path / "prompt_audit_log.jsonl"))
    if METRICS_JSON.exists() and DAILY_CSV.exists():
        return

    rows = [
        ("2022-01-03", [0.0022, 0.0040, 0.0078, 0.0104, 0.0137, 0.0155, 0.0163, 0.0205, 0.0201]),
        ("2023-07-03", [0.0553, 0.0543, 0.0494, 0.0456, 0.0419, 0.0403, 0.0386, 0.0408, 0.0387]),
        ("2023-12-29", [0.0526, 0.0479, 0.0423, 0.0401, 0.0384, 0.0388, 0.0388, 0.0420, 0.0403]),
        ("2026-12-31", [0.0466, 0.0482, 0.0498, 0.0500, 0.0504, 0.0512, 0.0521, 0.0562, 0.0559]),
    ]
    records = []
    for date_str, vals in rows:
        rec = {"date": pd.Timestamp(date_str)}
        for lbl, v in zip(CURVE_LABELS, vals, strict=True):
            rec[lbl] = v
        records.append(rec)
    frame = pd.DataFrame(records)

    metrics = build_alm_metrics(frame)
    daily_df = build_daily_curve_table(frame)
    dq = {
        "source": "Synthetic unit test fixture",
        "rows_merged": len(frame),
        "duplicate_dates_removed": 0,
        "first_date": "2022-01-03",
        "last_date": "2026-12-31",
        "missing_values_by_column": {"4M": 0, "1.5M": 0},
        "dates_missing_curve_tenors": [],
    }

    metrics_path = tmp_path / "alm_metrics.json"
    daily_path = tmp_path / "daily_curve_metrics.csv"
    dq_path = tmp_path / "data_quality.json"
    write_json_deterministic(metrics, metrics_path)
    daily_df.to_csv(daily_path, index=False, lineterminator="\n")
    write_json_deterministic(dq, dq_path)

    monkeypatch.setenv("ALM_METRICS_PATH", str(metrics_path))
    monkeypatch.setenv("ALM_DAILY_CSV_PATH", str(daily_path))
    monkeypatch.setenv("ALM_DATA_QUALITY_PATH", str(dq_path))


def test_app_renders_all_three_tabs_without_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AppTest loads app.py, renders all 3 tabs, and runs a governed copilot query cleanly."""
    _prepare_artifacts(tmp_path, monkeypatch)
    saved = json.loads(Path(os.environ.get("ALM_METRICS_PATH", METRICS_JSON)).read_bytes())
    downloads: list[str] = []
    download_button = st.download_button

    def capture_csv(label: str, data: str, **kwargs: str) -> bool:
        """Inspect the actual download while still rendering the Streamlit widget."""
        downloads.append(data)
        return download_button(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_csv)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()

    assert not at.exception, f"App raised exception on load: {at.exception}"
    assert len(at.tabs) == 3
    labels = [tab.label for tab in at.tabs]
    assert "Curve & Risk" in labels
    assert "Immunization & Stress" in labels
    assert "Governed Copilot" in labels
    assert all(tab.caption for tab in at.tabs)

    cards = list(at.metric)[:4]
    assert all(card.proto.show_border for card in cards)
    liability = saved["liability"]
    assert cards[0].value == f"${liability['curve_pv'] / 1e6:,.3f}M"
    assert cards[1].value == f"{liability['effective_duration']:.4f} yr"
    stress = saved["stress_tests"]
    steepener = next(s for s in stress if s["scenario_id"] == "steepener_2s30s")
    for card, key in zip(cards[2:], ("classical", "curve_matched"), strict=True):
        change = steepener["portfolios"][key]["surplus_change"]
        assert card.value == f"{'-' if change < 0 else '+'}${abs(change) / 1e6:,.3f}M"

    charts = at.get("plotly_chart")
    assert len(charts) == 6
    for chart in charts:
        spec = json.loads(chart.proto.spec)
        layout = spec["layout"]["template"]["layout"]
        assert layout["hovermode"] == "x unified"
        assert layout["legend"]["orientation"] == "h"
        assert not layout["xaxis"]["showgrid"] and layout["yaxis"]["showgrid"]
        assert all(trace["hovertemplate"] for trace in spec["data"])

    assert len(downloads) == 1
    exported = pd.read_csv(StringIO(downloads[0]))
    shifts, changes = [d.value for d in at.dataframe if "Scenario" in d.value]
    displayed = shifts.merge(changes, on="Scenario", sort=False)
    assert len(displayed) == len(exported)
    # Same values as the download; the on-screen change columns have shorter names.
    displayed.columns = exported[
        [*shifts.columns, *(c for c in exported if c not in shifts.columns)]
    ].columns
    pd.testing.assert_frame_equal(exported[displayed.columns], displayed, check_dtype=False)
    assert exported["Scenario"].tolist() == [s["label"] for s in stress]
    assert exported["KRD-optimized surplus change ($M)"].tolist() == pytest.approx(
        [s["portfolios"]["curve_matched"]["surplus_change"] / 1e6 for s in stress]
    )

    # Exercise the Governed Copilot tab query workflow in deterministic template mode.
    at.text_input(key="copilot_query").set_value(
        "How does ASOP 56 relate to Redington immunization stress tests?"
    )
    at.button(key="copilot_submit").click().run()
    assert not at.exception, f"App raised exception on copilot submit: {at.exception}"

    # Dollar amounts must be escaped, otherwise Streamlit typesets them as LaTeX.
    answer = next(m.value for m in at.markdown if "Governed ALM Copilot Response" in m.value)
    assert "\\$" in answer
    assert not re.search(r"(?<!\\)\$", answer)


def test_an_accepted_language_model_reply_is_labelled_as_screened_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copilot tab calls the number check a screen, before and after a reply passes it."""
    _prepare_artifacts(tmp_path, monkeypatch)
    body = {"choices": [{"message": {"content": "See the locked payload for the figures."}}]}
    monkeypatch.setattr(
        copilot,
        "open_public",
        lambda _req, timeout: BytesIO(json.dumps(body).encode("utf-8")),
    )
    monkeypatch.setattr(endpoint, "resolve_host", lambda _host, _port: ["93.184.216.34"])

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert any(
        "numeric consistency screening" in m.value and "not a guarantee" in m.value
        for m in at.markdown
    )
    at.radio(key="copilot_mode").set_value("llm").run()
    at.text_input(key="copilot_api_key").set_value("test-key-not-a-secret")
    at.button(key="copilot_submit").click().run()

    assert not at.exception, f"App raised exception on llm reply: {at.exception}"
    assert any("See the locked payload" in m.value for m in at.markdown)
    assert any("not a guarantee" in caption.value for caption in at.caption)


def test_a_shock_without_a_discount_curve_warns_instead_of_crashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The top of both sliders implies negative discount factors: say so and keep rendering."""
    _prepare_artifacts(tmp_path, monkeypatch)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    at.slider(key="shock_parallel").set_value(300)
    at.slider(key="shock_twist").set_value(150)
    at.run()

    assert not at.exception, f"App raised exception on an infeasible shock: {at.exception}"
    assert any("cannot be priced" in warning.value for warning in at.warning)
    assert "Liability PV change" not in [metric.label for metric in at.metric]
    # Everything after the shock panel still renders.
    headings = [heading.value for heading in at.subheader]
    assert "Cash-flow matching (dedication)" in headings
    assert "Governed Actuarial ALM Copilot" in headings

    at.slider(key="shock_twist").set_value(0).run()
    assert not at.warning
    assert "Liability PV change" in [metric.label for metric in at.metric]


def test_custom_shock_panel_agrees_with_the_precomputed_stress_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A +200 bp slider shock must show the same figures as the saved parallel stress test."""
    _prepare_artifacts(tmp_path, monkeypatch)
    metrics_path = Path(os.environ.get("ALM_METRICS_PATH", METRICS_JSON))
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    expected = next(
        s for s in saved["stress_tests"] if s["scenario_id"] == "parallel_up_200bp"
    )

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    at.slider(key="shock_parallel").set_value(200)
    at.slider(key="shock_twist").set_value(0)
    at.run()

    assert not at.exception, f"App raised exception on custom shock: {at.exception}"
    shown = {metric.label: metric.value for metric in at.metric}
    change = expected["liability_pv_change"]
    assert shown["Liability PV change"] == f"{'-' if change < 0 else '+'}${abs(change) / 1e6:,.3f}M"
    for key, portfolio in saved["portfolios"].items():
        value = expected["portfolios"][key]["surplus_change"]
        assert shown[f"Surplus change: {portfolio['label']}"] == (
            f"{'-' if value < 0 else '+'}${abs(value) / 1e6:,.3f}M"
        )


def test_custom_shock_cache_is_keyed_by_the_files_it_reads(tmp_path: Path) -> None:
    import app

    source = tmp_path / "metrics.json"
    source.write_bytes(METRICS_JSON.read_bytes())
    os.utime(source, ns=(10**9, 10**9))
    version = app._stamp(source)
    first = app._custom_shock(str(source), 100, 0, version)

    changed = json.loads(source.read_text(encoding="utf-8"))
    for portfolio in changed["portfolios"].values():
        portfolio["units"] = {name: 2 * units for name, units in portfolio["units"].items()}
    source.write_text(json.dumps(changed), encoding="utf-8")
    os.utime(source, ns=(2 * 10**9, 2 * 10**9))
    assert app._stamp(source) != version
    second = app._custom_shock(str(source), 100, 0, app._stamp(source))
    assert second != first


def test_header_renders_with_and_without_its_image(tmp_path: Path) -> None:
    def page(image: str) -> None:
        from pathlib import Path

        from alm import ui

        ui.header("Title", "Sentence.", Path(image))

    for image in (ROOT / "assets" / "header.jpg", tmp_path / "missing.jpg"):
        at = AppTest.from_function(page, args=(str(image),), default_timeout=30).run()
        assert not at.exception and [t.value for t in at.title] == ["Title"]


def test_no_metric_row_has_more_than_four_columns() -> None:
    def blocks(node):
        yield node
        for child in getattr(node, "children", {}).values():
            yield from blocks(child)

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    rows = []
    for node in blocks(app._tree):
        children = getattr(node, "children", {}).values()
        columns = [child for child in children if child.type == "column"]
        if any(leaf.type == "metric" for column in columns for leaf in blocks(column)):
            rows.append(len(columns))
    assert rows and max(rows) <= 4

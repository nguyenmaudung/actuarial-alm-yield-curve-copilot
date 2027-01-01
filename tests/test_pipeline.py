"""The pipeline rebuilds its reports from the committed CSV alone (no raw downloads)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alm import pipeline
from alm.config import ALL_TENOR_LABELS, CURVE_LABELS
from alm.data import write_par_dataset


def _processed_csv(path: Path) -> None:
    rows = [
        ("2022-01-03", [0.0022, 0.0040, 0.0078, 0.0104, 0.0137, 0.0155, 0.0163, 0.0205, 0.0201]),
        ("2023-07-03", [0.0553, 0.0543, 0.0494, 0.0456, 0.0419, 0.0403, 0.0386, 0.0408, 0.0387]),
        ("2023-12-29", [0.0526, 0.0479, 0.0423, 0.0401, 0.0384, 0.0388, 0.0388, 0.0420, 0.0403]),
        ("2026-12-31", [0.0466, 0.0482, 0.0498, 0.0500, 0.0504, 0.0512, 0.0521, 0.0562, 0.0559]),
    ]
    frame = pd.DataFrame([values for _, values in rows], columns=list(CURVE_LABELS))
    frame.insert(0, "date", pd.to_datetime([date for date, _ in rows]))
    write_par_dataset(frame.reindex(columns=["date", *ALL_TENOR_LABELS], fill_value=np.nan), path)


def test_data_quality_is_rebuilt_from_the_processed_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline, "generate_all_figures", lambda *_args, **_kwargs: {})
    csv_path, report_path = tmp_path / "par.csv", tmp_path / "data_quality.json"
    _processed_csv(csv_path)

    def _run() -> dict:
        pipeline.run_full_pipeline(
            raw_dir=tmp_path / "no_raw_files",
            processed_csv=csv_path,
            metrics_json=tmp_path / "alm_metrics.json",
            data_quality_json=report_path,
            daily_csv=tmp_path / "daily.csv",
            render_docs=False,
        )
        return json.loads(report_path.read_text(encoding="utf-8"))

    built = _run()
    assert built["rows_merged"] == 4 and built["dates_missing_curve_tenors"] == []
    assert built["missing_values_by_column"]["4M"] == 4

    # A saved report that no longer matches the CSV is replaced.
    report_path.write_text(json.dumps({**built, "rows_merged": 99}), encoding="utf-8")
    assert _run() == built

    # One that still matches keeps what only the raw files can show.
    with_raw_details = {**built, "rows_per_file": {"par_yield_2022.csv": 1}}
    report_path.write_text(json.dumps(with_raw_details), encoding="utf-8")
    assert _run() == with_raw_details

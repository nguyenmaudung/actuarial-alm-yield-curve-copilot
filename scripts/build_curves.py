"""Merge official 2022-2026 U.S. Treasury par yield CSVs into one clean ascending dataset."""

import json

from alm.config import DATA_QUALITY_JSON, DATA_RAW, PROCESSED_CSV, YEARS
from alm.data import build_par_dataset, write_par_dataset


def main() -> None:
    """Build data/treasury_par_2022_2026.csv and reports/data_quality.json from raw CSVs."""
    merged, report = build_par_dataset(DATA_RAW, YEARS)
    write_par_dataset(merged, PROCESSED_CSV)
    DATA_QUALITY_JSON.parent.mkdir(parents=True, exist_ok=True)
    DATA_QUALITY_JSON.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"Wrote {PROCESSED_CSV} ({report['rows_merged']} rows, "
        f"{report['first_date']} to {report['last_date']}); "
        f"missing curve tenors: {len(report['dates_missing_curve_tenors'])}."
    )


if __name__ == "__main__":
    main()

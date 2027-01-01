"""Rebuild the processed data, metrics JSON, figures and generated documents."""

from alm.pipeline import run_full_pipeline


def main() -> None:
    metrics = run_full_pipeline()
    liability = metrics["liability"]
    print(f"valuation date      {metrics['valuation_date']}")
    print(f"curve dates         {metrics['dataset_summary']['n_dates']}")
    print(f"liability PV        {liability['curve_pv']:,.2f}")
    print(f"effective duration  {liability['effective_duration']:.4f}")


if __name__ == "__main__":
    main()

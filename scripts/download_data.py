"""Download the official U.S. Treasury Daily Par Yield Curve CSV files into data/raw/.

The committed data/treasury_par_2022_2026.csv is enough to run the app and the tests; this script
is only needed to rebuild it from the source.
"""

from urllib import request

from alm.config import DATA_RAW, TREASURY_URL, YEARS


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        target = DATA_RAW / f"par_yield_{year}.csv"
        req = request.Request(
            TREASURY_URL.format(year=year), headers={"User-Agent": "alm-yield-curve-study"}
        )
        with request.urlopen(req, timeout=60) as response:
            body = response.read()
        if not body.startswith(b"Date,"):
            raise RuntimeError(f"{year}: the response is not a par yield CSV")
        target.write_bytes(body)
        print(f"{target.name}: {len(body):,} bytes")


if __name__ == "__main__":
    main()

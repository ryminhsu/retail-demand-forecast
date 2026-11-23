"""Download the M5 competition files and US state boundaries.

M5: Nixtla's mirror of the Kaggle M5 Forecasting data (sales, calendar, prices).
States: Natural Earth 1:110m admin-1 boundaries (public domain), used for the dashboard map.
"""
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
M5_URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
NE_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
          "geojson/ne_110m_admin_1_states_provinces.geojson")
FILES = ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]


def download(url, dst):
    if dst.exists():
        print("have", dst.name)
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dst.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dst)
    print("got", dst.name, dst.stat().st_size // 1024, "KB")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    download(M5_URL, RAW / "m5.zip")
    with zipfile.ZipFile(RAW / "m5.zip") as z:
        names = z.namelist()
        for f in FILES:
            src = next(n for n in names if n.endswith(f))
            if not (RAW / f).exists():
                (RAW / f).write_bytes(z.read(src))
    download(NE_URL, RAW / "ne110_states.geojson")
    for f in FILES:
        print(f, (RAW / f).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()

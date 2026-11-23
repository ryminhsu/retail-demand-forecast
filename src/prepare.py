"""Convert the M5 CSVs into compact arrays.

data/processed/sales.npy     float32 [30490 series, 1941 days], unit sales d_1..d_1941
data/processed/price.npy     float32 [30490, 1969], daily sell price, NaN when the item is not on sale
data/processed/meta.parquet  one row per series: item, department, category, store, state
data/processed/calendar.parquet  one row per day d_1..d_1969 with calendar, event and SNAP columns
"""
import numpy as np
import pandas as pd

from common import PROC, RAW


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    sales = pd.read_csv(RAW / "sales_train_evaluation.csv")
    id_cols = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    meta = sales[id_cols].reset_index(drop=True)
    meta.insert(0, "id", meta.item_id + "_" + meta.store_id)
    S = sales.drop(columns=id_cols).to_numpy(np.float32)
    assert S.shape == (30490, 1941), S.shape
    np.save(PROC / "sales.npy", S)
    meta.to_parquet(PROC / "meta.parquet")

    cal = pd.read_csv(RAW / "calendar.csv", parse_dates=["date"])
    cal["day"] = np.arange(len(cal))  # column index
    cal["d"] = "d_" + (cal["day"] + 1).astype(str)
    for k in ("event_name_1", "event_type_1"):
        cal[k] = cal[k].fillna("none")
    cal["event"] = (cal["event_type_1"] != "none").astype(np.int8)
    cal["event_code"] = pd.factorize(cal["event_name_1"], sort=True)[0].astype(np.int16)
    cal["event_type_code"] = pd.factorize(cal["event_type_1"], sort=True)[0].astype(np.int8)
    cal["dow"] = cal["date"].dt.day_of_week.astype(np.int8)   # 0 = Monday
    cal["mday"] = cal["date"].dt.day.astype(np.int8)
    cal["month"] = cal["date"].dt.month.astype(np.int8)
    cal["doy"] = cal["date"].dt.day_of_year.astype(np.int16)
    cal["year"] = cal["date"].dt.year.astype(np.int16)
    keep = ["day", "d", "date", "wm_yr_wk", "dow", "mday", "month", "doy", "year", "event",
            "event_name_1", "event_type_1", "event_code", "event_type_code", "snap_CA", "snap_TX", "snap_WI"]
    cal[keep].to_parquet(PROC / "calendar.parquet")

    # weekly prices -> daily matrix
    pr = pd.read_csv(RAW / "sell_prices.csv")
    weeks = np.sort(cal["wm_yr_wk"].unique())
    wk_idx = {w: i for i, w in enumerate(weeks)}
    key = meta["item_id"] + "|" + meta["store_id"]
    row = pd.Series(np.arange(len(meta)), index=key)
    W = np.full((len(meta), len(weeks)), np.nan, dtype=np.float32)
    W[row[pr["item_id"] + "|" + pr["store_id"]].to_numpy(), pr["wm_yr_wk"].map(wk_idx).to_numpy()] = pr["sell_price"]
    P = W[:, cal["wm_yr_wk"].map(wk_idx).to_numpy()]
    np.save(PROC / "price.npy", P)

    print("sales", S.shape, "total units", int(S.sum()))
    print("price", P.shape, "share on sale", round(float(np.isfinite(P[:, :1941]).mean()), 3))
    print("days", cal["date"].iloc[0].date(), "to", cal["date"].iloc[1940].date())


if __name__ == "__main__":
    main()

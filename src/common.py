"""Shared constants, data loading and the M5 accuracy metric (WRMSSE).

Day numbering: column c of every matrix is M5 day d_{c+1}.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

H = 28                    # forecast horizon, days
VAL_ORIGIN = 1885 - 1     # last known column for the validation forecast (d_1885)
TEST_ORIGIN = 1913 - 1    # last known column for the test forecast (d_1913)
ORIGINS = {"val": VAL_ORIGIN, "test": TEST_ORIGIN}

# The 12 aggregation levels of the M5 competition.
LEVELS = [
    ("total", []),
    ("state", ["state_id"]),
    ("store", ["store_id"]),
    ("category", ["cat_id"]),
    ("department", ["dept_id"]),
    ("state_category", ["state_id", "cat_id"]),
    ("state_department", ["state_id", "dept_id"]),
    ("store_category", ["store_id", "cat_id"]),
    ("store_department", ["store_id", "dept_id"]),
    ("item", ["item_id"]),
    ("item_state", ["item_id", "state_id"]),
    ("item_store", ["item_id", "store_id"]),
]
REPORT_LEVELS = ["total", "state", "store", "category", "department", "store_department", "item_store"]
LEVEL_NAME = {
    "total": "Total", "state": "State", "store": "Store", "category": "Category",
    "department": "Department", "state_category": "State × category",
    "state_department": "State × department", "store_category": "Store × category",
    "store_department": "Store × department", "item": "Item", "item_state": "Item × state",
    "item_store": "Item × store",
}


def load():
    """Sales matrix (series x days), daily prices (NaN when not on sale), series info, calendar."""
    sales = np.load(PROC / "sales.npy")
    price = np.load(PROC / "price.npy")
    meta = pd.read_parquet(PROC / "meta.parquet")
    cal = pd.read_parquet(PROC / "calendar.parquet")
    return sales, price, meta, cal


def agg_matrix(meta, keys):
    """Sparse 0/1 matrix mapping bottom series to the groups of one level, plus group labels."""
    if not keys:
        return sparse.csr_matrix(np.ones((1, len(meta)), dtype=np.float32)), ["Total"]
    lab = meta[keys].astype(str).agg(" / ".join, axis=1)
    codes, uniq = pd.factorize(lab, sort=True)
    m = sparse.csr_matrix((np.ones(len(meta), dtype=np.float32), (codes, np.arange(len(meta)))),
                          shape=(len(uniq), len(meta)))
    return m, list(uniq)


class Evaluator:
    """WRMSSE and WAPE for a 28-day forecast made at a given origin.

    Scales use each series' history from its first sale to the origin; weights use dollar
    sales over the 28 days up to the origin, as in the competition.
    """

    def __init__(self, sales, price, meta, origin):
        self.origin = origin
        self.y = sales[:, origin + 1: origin + 1 + H].astype(np.float64)
        hist = sales[:, : origin + 1].astype(np.float64)
        dollars = (np.nan_to_num(price[:, origin - H + 1: origin + 1]) * hist[:, -H:]).sum(1)
        self.levels = {}
        for name, keys in LEVELS:
            A, labels = agg_matrix(meta, keys)
            h = np.asarray(A @ hist)
            started = np.maximum.accumulate(h > 0, axis=1)
            d = np.diff(h, axis=1) ** 2
            d[~started[:, :-1]] = np.nan  # count differences from the first sale onwards
            scale = np.nanmean(d, axis=1)
            w = np.asarray(A @ dollars).ravel()
            self.levels[name] = {"A": A, "labels": labels, "scale": scale, "w": w / w.sum(),
                                 "y": np.asarray(A @ self.y)}

    def score(self, pred):
        pred = np.asarray(pred, dtype=np.float64)
        out = {}
        for name, L in self.levels.items():
            p = np.asarray(L["A"] @ pred)
            mse = ((L["y"] - p) ** 2).mean(1)
            rmsse = np.sqrt(mse / L["scale"])
            out[name] = {
                "wrmsse": float(np.nansum(L["w"] * rmsse)),
                "wape": float(np.abs(L["y"] - p).sum() / L["y"].sum() * 100),
            }
        out["all"] = {"wrmsse": float(np.mean([out[n]["wrmsse"] for n, _ in LEVELS])),
                      "wape": out["item_store"]["wape"]}
        return out

    def wrmsse(self, pred):
        return self.score(pred)["all"]["wrmsse"]

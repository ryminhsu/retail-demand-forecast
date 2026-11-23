"""Train the forecasting models and save 28-day forecasts for every item-store series.

  python src/train.py base        seasonal naive and 28-day moving average
  python src/train.py lgb         LightGBM, one model per forecast week (direct strategy)
  python src/train.py nn 5        DeepAR-style GRU with a negative-binomial output, 5 seeds
  python src/train.py merge       collect everything into results/pred_val.npz / pred_test.npz

Each model makes two forecasts: from d_1885 (validation, d_1886-d_1913) and from d_1913
(test, d_1914-d_1941). Model weights are fitted on data up to d_1885 only; the test forecast
uses the same weights with the observed history up to d_1913 as input.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean of all-NaN price windows

from common import ORIGINS, RES, TEST_ORIGIN, VAL_ORIGIN, H, Evaluator, load

# LightGBM and PyTorch ship different OpenMP runtimes; on macOS they crash or hang in one
# process. Each model family therefore runs in its own process and imports only its library.
MODE = sys.argv[1] if len(sys.argv) > 1 else "base"
if MODE == "lgb":
    import lightgbm as lgb
elif MODE == "nn":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


def save(name, preds, info=None):
    RES.mkdir(exist_ok=True)
    for split, p in preds.items():
        np.save(RES / f"pred_{name}_{split}.npy", np.asarray(p, dtype=np.float32))
    if info is not None:
        json.dump(info, open(RES / f"info_{name}.json", "w"), indent=2)


# baselines
def run_base(sales):
    for split, o in ORIGINS.items():
        week = sales[:, o - 6: o + 1]                       # last 7 observed days
        snaive = np.tile(week, (1, H // 7))                 # same weekday last week
        ma = np.repeat(sales[:, o - 27: o + 1].mean(1, keepdims=True), H, axis=1)
        save("snaive", {split: snaive})
        save("ma28", {split: ma})
    print("baselines saved")


# LightGBM
TRAIN_DAYS = int(os.environ.get("TRAIN_DAYS", 600))         # target days per model: about 20 months before the validation origin
BUCKETS = [(1, 7), (8, 14), (15, 21), (22, 28)]
LGB_PARAMS = {
    "objective": "tweedie", "tweedie_variance_power": 1.1, "metric": "rmse",
    "learning_rate": 0.05, "num_leaves": 255, "min_data_in_leaf": 100,
    "feature_fraction": 0.8, "bagging_fraction": 0.5, "bagging_freq": 1, "lambda_l2": 0.1,
    "max_bin": 255, "num_threads": 10, "verbose": -1, "seed": 0,
}
MAX_TREES = int(os.environ.get("MAX_TREES", 800))
LGB_CHECKPOINTS = [100, 200, 300, 400, 600, 800]
CAT_FEATURES = ["item", "dept", "cat", "store", "state", "event_code", "event_type"]


class History:
    """Cumulative sums of the sales matrix with every day after `origin` hidden.

    Features read only from here, so a feature that peeks past the origin turns into NaN.
    """

    def __init__(self, sales, origin):
        S = sales.astype(np.float64)
        S[:, origin + 1:] = np.nan
        z = np.zeros((len(S), 1))
        self.S = S.astype(np.float32)
        self.C = np.concatenate([z, np.cumsum(S, 1)], 1)
        self.C2 = np.concatenate([z, np.cumsum(S ** 2, 1)], 1)
        self.Z = np.concatenate([z, np.cumsum(S == 0, 1)], 1).astype(np.float32)
        idx = np.where(S > 0, np.arange(S.shape[1])[None, :], -1)
        self.last_sale = np.maximum.accumulate(idx, axis=1).astype(np.int16)
        first = np.argmax(sales > 0, axis=1)
        self.first_sale = np.where(sales.max(1) > 0, first, 10 ** 4)

    def rmean(self, e, w):
        return (self.C[:, e + 1] - self.C[:, e + 1 - w]) / w


def lgb_frame(hist, price, meta_codes, cal, cols, lag, keep=None):
    """Feature rows for every series and every target column in `cols` (column-major order).
    The most recent sales value used is `lag` days before the target day.
    `keep` is an optional [series, len(cols)] mask of rows to return."""
    weekly = [k for k in range(7, 64, 7) if k >= lag][:4]
    lags = sorted(set(range(lag, lag + 7)) | set(weekly))
    pmax = np.nanmax(price[:, :1941], axis=1)
    snap = cal[["snap_CA", "snap_TX", "snap_WI"]].to_numpy()
    n = hist.S.shape[0]
    X, names, pos = None, None, 0
    for j, c in enumerate(cols):
        e = c - lag
        f = {f"lag_{k}": hist.S[:, c - k] for k in lags}
        for w in (7, 28, 56, 112, 364):
            f[f"mean_{w}"] = hist.rmean(e, w)
        m28 = f["mean_28"]
        f["std_28"] = np.sqrt(np.maximum((hist.C2[:, e + 1] - hist.C2[:, e - 27]) / 28 - m28 ** 2, 0))
        f["zero_share_28"] = (hist.Z[:, e + 1] - hist.Z[:, e - 27]) / 28
        ls = hist.last_sale[:, e].astype(np.float32)
        f["days_since_sale"] = np.where(ls >= 0, e - ls, np.nan)
        f["age"] = c - hist.first_sale
        p = price[:, c]
        f["price"] = p
        f["price_rel_max"] = p / pmax
        f["price_change_7"] = p / price[:, c - 7] - 1
        f["price_change_28"] = p / np.nanmean(price[:, c - 28:c], axis=1) - 1
        row = cal.iloc[c]
        for k, col in (("dow", "dow"), ("mday", "mday"), ("month", "month"),
                       ("event_code", "event_code"), ("event_type", "event_type_code")):
            f[k] = row[col]
        f["snap"] = snap[c, meta_codes["state"]]
        f.update(meta_codes)
        if X is None:
            names = list(f)
            rows = int(keep.sum()) if keep is not None else n * len(cols)
            X = np.empty((rows, len(names)), np.float32)
        m = keep[:, j] if keep is not None else slice(None)
        block = np.empty((n, len(names)), np.float32)
        for i, k in enumerate(names):
            block[:, i] = f[k]
        block = block[m]
        X[pos:pos + len(block)] = block
        pos += len(block)
    return X, names


def run_lgb(sales, price, meta, cal):
    """Each weekly model is grown to MAX_TREES; forecasts are kept at several tree counts and the
    count with the lowest validation WRMSSE (whole 28-day forecast, all four models) is used.
    Early stopping on validation RMSE was tried first and stopped after 60-100 trees, with a worse
    validation WRMSSE."""
    meta_codes = {"item": pd.factorize(meta.item_id, sort=True)[0], "dept": pd.factorize(meta.dept_id, sort=True)[0],
                  "cat": pd.factorize(meta.cat_id, sort=True)[0], "store": pd.factorize(meta.store_id, sort=True)[0],
                  "state": pd.factorize(meta.state_id, sort=True)[0]}
    n = len(sales)
    ckpts = [c for c in LGB_CHECKPOINTS if c <= MAX_TREES]
    preds = {s: np.zeros((len(ckpts), n, H), np.float32) for s in ORIGINS}
    info = {"params": LGB_PARAMS, "train_days": TRAIN_DAYS, "checkpoints": ckpts, "buckets": []}
    for a, b in BUCKETS:
        t0 = time.time()
        lag = b  # every day in the bucket must be at least `lag` days after the origin
        hist = History(sales, VAL_ORIGIN)
        tr_cols = np.arange(VAL_ORIGIN - TRAIN_DAYS + 1, VAL_ORIGIN + 1)
        on_sale = np.isfinite(price[:, tr_cols])  # train only on days the item was on the shelf
        X, names = lgb_frame(hist, price, meta_codes, cal, tr_cols, lag, keep=on_sale)
        y = sales[:, tr_cols].T[on_sale.T]
        va_cols = np.arange(VAL_ORIGIN + a, VAL_ORIGIN + b + 1)
        Xv, _ = lgb_frame(hist, price, meta_codes, cal, va_cols, lag)
        del hist
        dtr = lgb.Dataset(X, y, feature_name=names, categorical_feature=CAT_FEATURES, free_raw_data=True)
        print(f"lgb days {a}-{b}: {len(y):,} train rows, {X.shape[1]} features", flush=True)
        model = lgb.train(LGB_PARAMS, dtr, num_boost_round=MAX_TREES)
        del X, dtr
        hist = History(sales, TEST_ORIGIN)
        te_cols = np.arange(TEST_ORIGIN + a, TEST_ORIGIN + b + 1)
        Xt, _ = lgb_frame(hist, price, meta_codes, cal, te_cols, lag)
        del hist
        for j, k in enumerate(ckpts):
            preds["val"][j, :, a - 1:b] = model.predict(Xv, num_iteration=k).reshape(len(va_cols), n).T
            preds["test"][j, :, a - 1:b] = model.predict(Xt, num_iteration=k).reshape(len(te_cols), n).T
        imp = pd.Series(model.feature_importance("gain"), index=model.feature_name())
        imp = (imp / imp.sum()).sort_values(ascending=False)
        info["buckets"].append({"days": [a, b], "minutes": round((time.time() - t0) / 60, 1),
                                "top_features": imp.head(8).round(3).to_dict()})
        print(info["buckets"][-1], flush=True)
    for s, o in ORIGINS.items():
        preds[s][:, ~np.isfinite(price[:, o + 1:o + 1 + H])] = 0  # not on sale
        preds[s] = np.maximum(preds[s], 0)
    ev = Evaluator(sales, price, meta, VAL_ORIGIN)
    scores = [ev.wrmsse(preds["val"][j]) for j in range(len(ckpts))]
    best = int(np.argmin(scores))
    info["val_wrmsse_by_trees"] = {str(k): round(v, 4) for k, v in zip(ckpts, scores)}
    info["trees"] = ckpts[best]
    print("val WRMSSE by trees", info["val_wrmsse_by_trees"], "-> using", ckpts[best], flush=True)
    save("lgb", {s: preds[s][best] for s in ORIGINS}, info)


# DeepAR-style GRU
ENC = 112                 # days of history the encoder reads
NN_FIRST_ORIGIN = 800     # earliest training origin (column), about three years before validation


def nn_inputs(price, meta, cal):
    """Known-in-advance inputs per day: calendar (shared) and price/SNAP (per series)."""
    d = cal
    shared = np.stack([
        np.sin(2 * np.pi * d.dow / 7), np.cos(2 * np.pi * d.dow / 7),
        np.sin(2 * np.pi * d.doy / 365.25), np.cos(2 * np.pi * d.doy / 365.25),
        np.sin(2 * np.pi * d.mday / 31), np.cos(2 * np.pi * d.mday / 31),
        *[(d.event_type_1 == t).astype(float) for t in ("Sporting", "Cultural", "National", "Religious")],
    ], 1).astype(np.float32)                                         # [days, 10]
    snap = cal[["snap_CA", "snap_TX", "snap_WI"]].to_numpy(np.float32).T  # [3, days]
    state = pd.factorize(meta.state_id, sort=True)[0]
    mean_p = np.nanmean(price[:, :1941], axis=1, keepdims=True)
    on = np.isfinite(price).astype(np.float32)
    prel = np.nan_to_num(price / mean_p, nan=0.0).astype(np.float32) - on  # 0 at the usual price
    per_series = np.stack([prel, on], -1)                            # [series, days, 2]
    return shared, snap, state, per_series


if MODE == "nn":
    class DeepARGRU(nn.Module):
        def __init__(self, n_known, sizes, hidden=128, dropout=0.1):
            super().__init__()
            dims = {"item": 16, "dept": 4, "cat": 2, "store": 4, "state": 2}
            self.emb = nn.ModuleDict({k: nn.Embedding(sizes[k], dims[k]) for k in dims})
            n_static = sum(dims.values()) + 1
            self.enc = nn.GRU(1 + n_known + n_static, hidden, num_layers=2, batch_first=True, dropout=dropout)
            self.dec = nn.GRU(n_known + n_static, hidden, num_layers=2, batch_first=True, dropout=dropout)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))

        def forward(self, y_enc, k_enc, k_dec, ids, scale):
            st = torch.cat([self.emb[k](ids[k]) for k in self.emb] + [torch.log(scale)[:, None]], -1)
            se = st[:, None].expand(-1, y_enc.shape[1], -1)
            sd = st[:, None].expand(-1, k_dec.shape[1], -1)
            _, h = self.enc(torch.cat([(y_enc / scale[:, None])[..., None], k_enc, se], -1))
            o, _ = self.dec(torch.cat([k_dec, sd], -1), h)
            out = self.head(o)
            mu = F.softplus(out[..., 0]) * scale[:, None]
            alpha = F.softplus(out[..., 1]) / torch.sqrt(scale)[:, None] + 1e-4
            return mu, alpha

    def nb_nll(y, mu, alpha):
        r = 1.0 / alpha
        ll = (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
              + r * torch.log(r / (r + mu)) + y * torch.log(mu / (r + mu) + 1e-8))
        return -ll.mean()


class Batcher:
    def __init__(self, sales, price, meta, cal):
        self.sales = sales
        self.shared, self.snap, self.state, self.per = nn_inputs(price, meta, cal)
        self.ids = {"item": pd.factorize(meta.item_id, sort=True)[0], "dept": pd.factorize(meta.dept_id, sort=True)[0],
                    "cat": pd.factorize(meta.cat_id, sort=True)[0], "store": pd.factorize(meta.store_id, sort=True)[0],
                    "state": self.state}
        self.sizes = {k: int(v.max()) + 1 for k, v in self.ids.items()}
        first_on = np.argmax(np.isfinite(price), axis=1)
        self.min_origin = np.maximum(first_on + 28, NN_FIRST_ORIGIN)

    def known(self, idx, cols):
        sh = self.shared[cols]                                   # [B, T, 10]
        sn = self.snap[self.state[idx][:, None], cols][..., None]
        ps = self.per[idx[:, None], cols]
        return np.concatenate([sh, sn, ps], -1)

    def make(self, idx, origin):
        """Inputs for series `idx` with forecast origins `origin` (arrays of equal length)."""
        enc_cols = origin[:, None] + np.arange(-ENC + 1, 1)[None]
        dec_cols = origin[:, None] + np.arange(1, H + 1)[None]
        y_enc = self.sales[idx[:, None], enc_cols]
        scale = 1.0 + y_enc.mean(1)
        return {"y_enc": y_enc, "k_enc": self.known(idx, enc_cols), "k_dec": self.known(idx, dec_cols),
                "ids": {k: v[idx] for k, v in self.ids.items()}, "scale": scale.astype(np.float32),
                "y_dec": self.sales[idx[:, None], dec_cols]}

    def sample(self, rng, n):
        idx = rng.integers(0, len(self.sales), n)
        hi = VAL_ORIGIN - H
        lo = np.minimum(self.min_origin[idx], hi)
        return self.make(idx, rng.integers(lo, hi + 1))


def to_dev(b, device):
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    return (t(b["y_enc"]), t(b["k_enc"]), t(b["k_dec"]),
            {k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in b["ids"].items()},
            t(b["scale"]), t(b["y_dec"]))


def nn_predict(model, B, origin, device, bs=4096):
    model.eval()
    n = len(B.sales)
    out = []
    with torch.no_grad():
        for s in range(0, n, bs):
            idx = np.arange(s, min(n, s + bs))
            b = B.make(idx, np.full(len(idx), origin))
            ye, ke, kd, ids, sc, _ = to_dev(b, device)
            mu, _ = model(ye, ke, kd, ids, sc)
            out.append(mu.cpu().numpy())
    return np.concatenate(out)


def run_nn(sales, price, meta, cal, seeds, epochs=30, steps=250, bs=1024, patience=6):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    B = Batcher(sales, price, meta, cal)
    ev_val = Evaluator(sales, price, meta, VAL_ORIGIN)
    on = {s: np.isfinite(price[:, o + 1:o + 1 + H]) for s, o in ORIGINS.items()}
    infos = []
    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = DeepARGRU(B.known(np.array([0]), np.array([[0]])).shape[-1], B.sizes).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        best, best_state, wait, hist = np.inf, None, 0, []
        for ep in range(epochs):
            model.train()
            losses = []
            for _ in range(steps):
                ye, ke, kd, ids, sc, yd = to_dev(B.sample(rng, bs), device)
                mu, alpha = model(ye, ke, kd, ids, sc)
                loss = nb_nll(yd, mu, alpha)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            pv = nn_predict(model, B, VAL_ORIGIN, device) * on["val"]
            score = ev_val.wrmsse(pv)
            sched.step(score)
            hist.append(round(score, 4))
            print(f"seed {seed} epoch {ep + 1} loss {np.mean(losses):.4f} val WRMSSE {score:.4f}", flush=True)
            if score < best - 1e-4:
                best, wait = score, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
        model.load_state_dict(best_state)
        preds = {s: nn_predict(model, B, o, device) * on[s] for s, o in ORIGINS.items()}
        save(f"nn_s{seed}", preds)
        infos.append({"seed": seed, "val_wrmsse": round(best, 4), "epochs": ep + 1,
                      "minutes": round((time.time() - t0) / 60, 1), "history": hist})
        print(infos[-1], flush=True)
        json.dump({"seeds": infos, "enc_days": ENC, "steps_per_epoch": steps, "batch": bs, "device": device},
                  open(RES / "info_nn.json", "w"), indent=2)


# merge
def run_merge():
    info = {k: json.load(open(RES / f"info_{k}.json")) for k in ("lgb", "nn")}
    seeds = [s["seed"] for s in info["nn"]["seeds"]]
    for split in ORIGINS:
        P = {m: np.load(RES / f"pred_{m}_{split}.npy") for m in ("snaive", "ma28", "lgb")}
        for s in seeds:
            P[f"nn_s{s}"] = np.load(RES / f"pred_nn_s{s}_{split}.npy")
        P["nn"] = np.mean([P[f"nn_s{s}"] for s in seeds], axis=0)
        P["blend"] = (P["lgb"] + P["nn"]) / 2
        np.savez_compressed(RES / f"pred_{split}.npz", **P)
    json.dump(info, open(RES / "training_info.json", "w"), indent=2)
    print("merged", list(P))


if __name__ == "__main__":
    t0 = time.time()
    if MODE == "merge":
        run_merge()
    else:
        sales, price, meta, cal = load()
        if MODE == "base":
            run_base(sales)
        elif MODE == "lgb":
            run_lgb(sales, price, meta, cal)
        elif MODE == "nn":
            n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
            smoke = {"epochs": 2, "steps": int(os.environ.get("SMOKE"))} if os.environ.get("SMOKE") else {}
            run_nn(sales, price, meta, cal, list(range(n_seeds)), **smoke)
    print(f"{MODE} done in {(time.time() - t0) / 60:.1f} min")

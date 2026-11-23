"""Score the forecasts, write metrics, README figures, the README results table and the dashboard data."""
import json

import matplotlib
import numpy as np
import pandas as pd

from common import (H, LEVEL_NAME, LEVELS, ORIGINS, REPORT_LEVELS, RES, ROOT, TEST_ORIGIN, Evaluator,
                    agg_matrix, load)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

FIG = ROOT / "figures"
WEB = ROOT / "web"
MODELS = ["snaive", "ma28", "lgb", "nn", "blend"]
LABEL = {"snaive": "Same weekday last week", "ma28": "28-day average", "lgb": "LightGBM",
         "nn": "GRU (DeepAR-style)", "blend": "LightGBM + GRU average"}
SHORT = {"snaive": "Last week", "ma28": "28-day avg", "lgb": "LightGBM", "nn": "GRU", "blend": "Average"}
INK, MUTED, GRID = "#1B1D2A", "#666A78", "#E4E4EA"
COL = {"actual": INK, "snaive": "#8E979C", "ma28": "#B3A58C", "lgb": "#3B4CA8", "nn": "#C0502E", "blend": "#1F8A63"}
N_TOP = 300               # item-store series shipped to the dashboard
HIST_AGG, HIST_ITEM = 364, 112

# M5 does not publish store locations. Points sit inside each state for display only.
STORE_XY = {"CA_1": (-121.9, 39.6), "CA_2": (-120.6, 37.0), "CA_3": (-118.6, 34.6), "CA_4": (-122.4, 41.3),
            "TX_1": (-97.3, 32.9), "TX_2": (-99.6, 30.6), "TX_3": (-96.4, 29.9),
            "WI_1": (-90.3, 45.5), "WI_2": (-88.4, 43.6), "WI_3": (-90.6, 43.6)}
STATE_NAME = {"CA": "California", "TX": "Texas", "WI": "Wisconsin"}
CAT_NAME = {"FOODS": "Foods", "HOBBIES": "Hobbies", "HOUSEHOLD": "Household"}


def wape(y, p):
    return float(np.abs(y - p).sum() / max(y.sum(), 1e-9) * 100)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def r(x, d=3):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def main():
    FIG.mkdir(exist_ok=True)
    sales, price, meta, cal = load()
    P = {s: dict(np.load(RES / f"pred_{s}.npz")) for s in ORIGINS}
    info = json.load(open(RES / "training_info.json"))
    seeds = [k for k in P["test"] if k.startswith("nn_s")]
    ev = {s: Evaluator(sales, price, meta, o) for s, o in ORIGINS.items()}

    metrics = {s: {m: ev[s].score(P[s][m]) for m in MODELS} for s in ORIGINS}
    seed_scores = {s: [ev[s].score(P[s][k]) for k in seeds] for s in ORIGINS}
    spread = {s: {lv: {"wrmsse_mean": r(np.mean([x[lv]["wrmsse"] for x in seed_scores[s]]), 4),
                       "wrmsse_sd": r(np.std([x[lv]["wrmsse"] for x in seed_scores[s]]), 4),
                       "wape_sd": r(np.std([x[lv]["wape"] for x in seed_scores[s]]), 3)}
                  for lv in list(metrics[s]["lgb"])} for s in ORIGINS}
    headline = min(["lgb", "nn", "blend"], key=lambda m: metrics["val"][m]["all"]["wrmsse"])

    # planner view: weekly store-department totals
    A_sd, sd_labels = agg_matrix(meta, ["store_id", "dept_id"])
    y_test = sales[:, TEST_ORIGIN + 1:TEST_ORIGIN + 1 + H]
    weekly = lambda x: np.asarray(A_sd @ x).reshape(len(sd_labels), 4, 7).sum(-1)
    weekly_wape = {m: r(wape(weekly(y_test), weekly(P["test"][m])), 2) for m in MODELS}

    # top sellers, chosen on the 28 days before the test period (not on test actuals)
    dollars = np.nan_to_num(price[:, TEST_ORIGIN - 27:TEST_ORIGIN + 1]) * sales[:, TEST_ORIGIN - 27:TEST_ORIGIN + 1]
    top = np.argsort(-dollars.sum(1))[:N_TOP]
    best = P["test"][headline]
    item_wape = np.array([wape(y_test[i], best[i]) for i in top])
    zero_days = [(int(i), int(d)) for i in top for d in range(H) if y_test[i, d] == 0 and best[i, d] >= 5]
    top_share = float(dollars.sum(1)[top].sum() / dollars.sum() * 100)
    business = {
        "weekly_store_dept_wape": weekly_wape,
        "top_n": N_TOP, "top_dollar_share": r(top_share, 1),
        "top_item_wape_median": r(np.median(item_wape), 1),
        "top_item_wape_q": [r(np.percentile(item_wape, 25), 1), r(np.percentile(item_wape, 75), 1)],
        "zero_sale_days_forecast_5plus": len(zero_days),
        "zero_sale_series": len({i for i, _ in zero_days}),
    }

    out = {"headline": headline, "seeds": len(seeds), "test": metrics["test"], "val": metrics["val"],
           "nn_seed_spread": spread, "business": business,
           "period": {k: [str(cal.date.iloc[a].date()), str(cal.date.iloc[b].date())] for k, (a, b) in
                      {"train_lgb": (ORIGINS["val"] - info["lgb"]["train_days"] + 1, ORIGINS["val"]),
                       "val": (ORIGINS["val"] + 1, ORIGINS["val"] + H),
                       "test": (TEST_ORIGIN + 1, TEST_ORIGIN + H)}.items()}}
    json.dump(out, open(RES / "metrics.json", "w"), indent=2)

    # dashboard data
    o = TEST_ORIGIN
    dates = cal.date.dt.strftime("%Y-%m-%d").tolist()
    nodes = {}

    def add(key, name, level, parent, rows, hist_days, digits):
        y = sales[rows].sum(0)
        node = {"name": name, "level": level, "parent": parent,
                "hist": [round(float(v), digits) for v in y[o - hist_days + 1:o + 1]],
                "actual": [round(float(v), digits) for v in y[o + 1:o + 1 + H]],
                "fc": {m: [round(float(v), digits) for v in P["test"][m][rows].sum(0)] for m in MODELS},
                "wape": {m: r(wape(y[o + 1:o + 1 + H], P["test"][m][rows].sum(0)), 2) for m in MODELS},
                "children": []}
        nodes[key] = node
        if parent:
            nodes[parent]["children"].append(key)

    allrows = np.arange(len(meta))
    add("total", "All stores", "total", None, allrows, HIST_AGG, 0)
    for st in sorted(meta.state_id.unique()):
        add(st, STATE_NAME[st], "state", "total", allrows[meta.state_id == st], HIST_AGG, 0)
        for so in sorted(meta.store_id[meta.state_id == st].unique()):
            add(so, so.replace("_", " "), "store", st, allrows[meta.store_id == so], HIST_AGG, 0)
            for c in sorted(meta.cat_id.unique()):
                k = f"{so}|{c}"
                add(k, CAT_NAME[c], "category", so, allrows[(meta.store_id == so) & (meta.cat_id == c)], HIST_AGG, 0)
                for d in sorted(meta.dept_id[meta.cat_id == c].unique()):
                    kd = f"{so}|{d}"
                    add(kd, d.replace("_", " ").title(), "department", k,
                        allrows[(meta.store_id == so) & (meta.dept_id == d)], HIST_AGG, 1)
    for i in sorted(top, key=lambda i: -dollars.sum(1)[i]):
        add(meta.id[i], meta.item_id[i], "item", f"{meta.store_id[i]}|{meta.dept_id[i]}", np.array([i]), HIST_ITEM, 1)

    store_scores = {so: {m: r(nodes[so]["wape"][m], 2) for m in MODELS} for so in STORE_XY}
    level_rows = [{"level": n, "name": LEVEL_NAME[n], "series": len(ev["test"].levels[n]["labels"]),
                   **{m: {"wrmsse": r(metrics["test"][m][n]["wrmsse"], 4), "wape": r(metrics["test"][m][n]["wape"], 2)}
                      for m in MODELS},
                   "nn_sd": spread["test"][n]["wrmsse_sd"]} for n, _ in LEVELS]
    dash = {"dates": {"hist_start_agg": dates[o - HIST_AGG + 1], "hist_start_item": dates[o - HIST_ITEM + 1],
                      "test_start": dates[o + 1], "test_end": dates[o + H]},
            "labels": LABEL, "short": SHORT, "models": MODELS, "headline": headline, "seeds": len(seeds),
            "nodes": nodes, "stores": {k: {"xy": v, "wape": store_scores[k]} for k, v in STORE_XY.items()},
            "levels": level_rows,
            "overall": {m: {"wrmsse": r(metrics["test"][m]["all"]["wrmsse"], 4),
                            "val_wrmsse": r(metrics["val"][m]["all"]["wrmsse"], 4)} for m in MODELS},
            "overall_sd": spread["test"]["all"]["wrmsse_sd"], "business": business}
    (WEB / "data.js").write_text("window.M5 = " + json.dumps(dash, separators=(",", ":")) + ";\n")

    # README figures
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # 1. error by hierarchy level
    lv = REPORT_LEVELS
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    x = np.arange(len(lv))
    for m in MODELS:
        ax.plot(x, [metrics["test"][m][n]["wape"] for n in lv], color=COL[m], lw=2 if m == headline else 1.4,
                marker="o", ms=4, ls="--" if m in ("snaive", "ma28") else "-", label=LABEL[m])
    ax.set_xticks(x, [LEVEL_NAME[n] for n in lv], fontsize=9)
    ax.set_ylabel("WAPE (%)", color=MUTED)
    style(ax)
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.set_title("Test-period error by aggregation level (daily, 28 days)", fontsize=11, color=INK, loc="left")
    fig.savefig(FIG / "error_by_level.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. total sales, last 16 weeks plus the test window
    y = sales.sum(0)
    span = np.arange(o - 111, o + 1 + H)
    d = pd.to_datetime(cal.date.iloc[span].to_numpy())
    dt = d[-H:]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(d, y[span], color=COL["actual"], lw=1.8, label="Actual")
    ax.axvspan(dt[0], dt[-1], color=GRID, alpha=0.5, lw=0)
    for m in ("snaive", "lgb", "nn"):
        ax.plot(dt, P["test"][m].sum(0), color=COL[m], lw=1.5, ls="--" if m == "snaive" else "-", label=LABEL[m])
    style(ax)
    ax.set_ylabel("units per day", color=MUTED)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_title("Total unit sales, 10 stores, with the 28-day test forecast (shaded)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.1))
    fig.savefig(FIG / "total_forecast.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. store map
    geo = json.load(open(WEB / "us_states.geojson"))
    vals = {k: store_scores[k][headline] for k in STORE_XY}
    lo, hi = min(vals.values()), max(vals.values())
    cmap = matplotlib.colormaps["YlOrRd"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for f in geo["features"]:
        fc = "#DCDDE6" if f["properties"]["name"] in STATE_NAME else "#F0F0F3"
        for poly in f["geometry"]["coordinates"]:
            ax.add_patch(Polygon(poly[0], closed=True, fc=fc, ec="white", lw=0.7))
    for k, (sx, sy) in STORE_XY.items():
        t = (vals[k] - lo) / max(hi - lo, 1e-9)
        ax.scatter(sx, sy, s=120, color=cmap(0.25 + 0.65 * t), edgecolor=INK, lw=0.6, zorder=3)
        ax.text(sx + 0.7, sy, f"{k}  {vals[k]:.1f}%", fontsize=8.5, va="center", color=INK, zorder=4)
    ax.set_xlim(-125, -66); ax.set_ylim(24, 50)
    ax.set_aspect(1.25); ax.axis("off")
    ax.set_title(f"Store-level daily error, {LABEL[headline]} (WAPE, test period)", fontsize=11, color=INK, loc="left")
    ax.text(-125, 24.3, "Store positions within each state are schematic; M5 does not publish store locations.",
            fontsize=8, color=MUTED)
    fig.savefig(FIG / "store_map.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4. six top sellers
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.8), sharex=True)
    span = np.arange(o - 27, o + 1 + H)
    d = pd.to_datetime(cal.date.iloc[span].to_numpy())
    for ax, i in zip(axes.ravel(), top[:6]):
        ax.plot(d, sales[i, span], color=COL["actual"], lw=1.4)
        ax.plot(d[-H:], best[i], color=COL[headline], lw=1.6)
        ax.axvspan(d[-H], d[-1], color=GRID, alpha=0.5, lw=0)
        style(ax)
        ax.set_title(f"{meta.item_id[i]}, {meta.store_id[i]}  ·  WAPE {wape(y_test[i], best[i]):.0f}%",
                     fontsize=9, color=INK, loc="left")
        ax.tick_params(axis="x", labelsize=8, rotation=0)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[1, 15]))
    fig.suptitle(f"Top sellers: daily units, actual (dark) and {LABEL[headline]} forecast", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "top_items.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # README results table
    T, V = metrics["test"], metrics["val"]
    rows = ["| Level | Series | " + " | ".join(SHORT[m] for m in MODELS) + " | GRU seed SD |",
            "|---|---:|" + "---:|" * len(MODELS) + "---:|"]

    def cells(key, lvl):
        vals = [T[m][lvl][key] for m in MODELS]
        f = "{:.3f}" if key == "wrmsse" else "{:.1f}"
        return [f"**{f.format(v)}**" if v == min(vals) else f.format(v) for v in vals]

    for lvl in REPORT_LEVELS:
        n = len(ev["test"].levels[lvl]["labels"])
        rows.append(f"| {LEVEL_NAME[lvl]} | {n:,} | " + " | ".join(cells("wrmsse", lvl))
                    + f" | ± {spread['test'][lvl]['wrmsse_sd']:.3f} |")
    rows.append("| **All 12 levels (official WRMSSE)** | 42,840 | " + " | ".join(cells("wrmsse", "all"))
                + f" | ± {spread['test']['all']['wrmsse_sd']:.3f} |")
    wrows = ["| Level | " + " | ".join(SHORT[m] for m in MODELS) + " |", "|---|" + "---:|" * len(MODELS)]
    for lvl in REPORT_LEVELS:
        wrows.append(f"| {LEVEL_NAME[lvl]} | " + " | ".join(cells("wape", lvl)) + " |")
    vrow = ", ".join(f"{SHORT[m]} {V[m]['all']['wrmsse']:.3f}" for m in MODELS)
    gain = (1 - T[headline]["all"]["wrmsse"] / T["snaive"]["all"]["wrmsse"]) * 100
    b = business
    text = (
        "**WRMSSE** (lower is better; 1.0 is roughly the error of a one-step naive forecast in-sample). "
        "Per-level values use the competition weights; the last row is the mean over all 12 M5 levels. "
        f"Bold marks the best model in each row. GRU scores are for the mean of {len(seeds)} seeds; "
        "the seed SD column is the spread of single-seed scores.\n\n" + "\n".join(rows) + "\n\n"
        "**WAPE, %** (total absolute daily error over total units, same test period):\n\n" + "\n".join(wrows) + "\n\n"
        f"Validation WRMSSE (d_1886 to d_1913): {vrow}. "
        f"{LABEL[headline]} had the lowest validation score and is the headline model. "
        f"On the test period its WRMSSE is {gain:.0f}% below the same-weekday-last-week reference.\n\n"
        f"Planner view: summed to weekly store-department totals (70 series x 4 weeks, close to the level at which "
        f"replenishment is planned), WAPE is {b['weekly_store_dept_wape'][headline]:.1f}% for {SHORT[headline]} and "
        f"{b['weekly_store_dept_wape']['snaive']:.1f}% for last week's sales. "
        f"For the {b['top_n']} top-selling item-store series ({b['top_dollar_share']:.0f}% of dollar sales), the median "
        f"28-day WAPE is {b['top_item_wape_median']:.0f}% (interquartile range {b['top_item_wape_q'][0]:.0f} to "
        f"{b['top_item_wape_q'][1]:.0f}%). {b['zero_sale_days_forecast_5plus']} item-days across "
        f"{b['zero_sale_series']} of these series had zero sales while the forecast was 5 units or more; "
        "for steady sellers this pattern usually means the shelf was empty, not that demand disappeared."
    )
    readme = (ROOT / "README.md").read_text()
    start, end = "<!--RESULTS-->", "<!--/RESULTS-->"
    readme = readme[:readme.index(start)] + start + "\n" + text + "\n" + end + readme[readme.index(end) + len(end):]
    (ROOT / "README.md").write_text(readme)

    print("headline", headline)
    for s in ORIGINS:
        print(s, {m: round(metrics[s][m]["all"]["wrmsse"], 4) for m in MODELS})
    print("test wape", {m: {n: round(T[m][n]["wape"], 1) for n in REPORT_LEVELS} for m in MODELS})
    print("seed sd", spread["test"]["all"], "business", business)


if __name__ == "__main__":
    main()

"""Generate the SVG figures and metrics for the Group 1 slides.

Reads the cached Kaggle data, reproduces the notebook split and EDA, and uses
the saved test predictions in ``model/`` for the evaluation figures.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import TimeSeriesSplit
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "assets"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
LINE = "#E2E8F0"
GRID = "#EEF2F7"
BLUE = "#2563EB"
AMBER = "#B45309"
NO = "#94A3B8"
LIGHT_BLUE = "#DBEAFE"
LIGHT_AMBER = "#FEF3C7"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": SLATE,
        "text.color": INK,
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "grid.color": GRID,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
    }
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"wrote {path.name} ({path.stat().st_size / 1024:.0f} KB)")


def panel(ax, letter: str) -> None:
    ax.text(-0.075, 1.06, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", color=MUTED, va="bottom", ha="left")


def pct(ax, axis: str = "x") -> None:
    fmt = lambda v, pos: f"{v:.0%}"
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def clean_axes(ax, grid_axis: str | None = "x") -> None:
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
log("loading data")
cache = Path.home() / ".cache/kagglehub/datasets/jsphyg/weather-dataset-rattle-package"
candidates = list(cache.glob("versions/*/weatherAUS.csv"))
if candidates:
    csv = candidates[0]
else:
    import kagglehub

    csv = Path(kagglehub.dataset_download("jsphyg/weather-dataset-rattle-package")) / "weatherAUS.csv"

data = pd.read_csv(csv)
df = (
    data.drop_duplicates()
    .dropna(subset=["Date", "RainTomorrow"])
    .assign(
        Date=lambda d: pd.to_datetime(d["Date"]),
        RainToday=lambda d: d["RainToday"].map({"Yes": 1, "No": 0}),
        RainTomorrow=lambda d: d["RainTomorrow"].map({"Yes": 1, "No": 0}),
    )
    .sort_values(["Date", "Location"])
    .reset_index(drop=True)
)
df["Month"] = df["Date"].dt.month
d1 = df["Date"].iloc[int(len(df) * 0.70)]
d2 = df["Date"].iloc[int(len(df) * 0.85)]
train = df[df.Date < d1].copy()
val = df[(df.Date >= d1) & (df.Date < d2)].copy()
test = df[df.Date >= d2].copy()

target = "RainTomorrow"
X_train, y_train = train.drop(columns=[target, "Date"]), train[target]
X_val, y_val = val.drop(columns=[target, "Date"]), val[target]
X_test, y_test = test.drop(columns=[target, "Date"]), test[target]
for d in (X_train, X_val, X_test):
    d["RainToday"] = d["RainToday"].astype(float)

heavy = ["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm"]
cat_cols = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm"]
num_cols = [c for c in X_train.columns if c not in cat_cols + ["Month"]]
eda_num = [c for c in num_cols if c != "RainToday"]
base = float(train[target].mean())

log(f"rows train/val/test: {len(train):,} / {len(val):,} / {len(test):,}")

# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4.0))
segments = [("Train", train, 2, LIGHT_BLUE), ("Validation", val, 1, "#93C5FD"), ("Test", test, 0, BLUE)]
for name, part, yy, color in segments:
    left = mdates.date2num(part.Date.min())
    right = mdates.date2num(part.Date.max())
    ax.barh(yy, right - left, left=left, height=0.34, color=color, edgecolor="white", linewidth=2)
    mid = (left + right) / 2
    ax.text(mid, yy + 0.26, f"{part.Date.min():%b %Y} – {part.Date.max():%b %Y}",
            ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.text(mid, yy - 0.26, f"{len(part):,} rows · {part.RainTomorrow.mean():.1%} rain",
            ha="center", va="top", fontsize=9.2, color=INK)
ax.set_yticks([2, 1, 0], ["Train", "Validation", "Test"], fontsize=11, fontweight="bold")
ax.set_ylim(-0.7, 2.65)
ax.set_xlim(mdates.date2num(train.Date.min()) - 80, mdates.date2num(test.Date.max()) + 80)
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for spine in ["left", "right", "top"]:
    ax.spines[spine].set_visible(False)
ax.tick_params(axis="both", length=0)
save(fig, "timeline.svg")

# ---------------------------------------------------------------------------
# Missingness
# ---------------------------------------------------------------------------
log("missingness")
miss_train = train.isna().mean().sort_values(ascending=False)
fields = {"Sunshine": "Sunshine", "Evaporation": "Evaporation", "Cloud9am": "Cloud",
          "Pressure9am": "Pressure", "WindGustSpeed": "Wind gust"}
miss_loc = train.groupby("Location")[
    ["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm", "Pressure9am",
     "Pressure3pm", "WindGustDir", "WindGustSpeed", "WindDir9am"]
].agg(lambda s: s.isna().mean())
station_counts = {label: int((miss_loc[col] == 1.0).sum()) for col, label in fields.items()}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1.35, 1]})
top = miss_train.head(6).sort_values()
ax = axes[0]
bars = ax.barh(top.index, top.values, color=BLUE, height=0.62)
ax.set_xlim(0, 0.50)
pct(ax)
ax.set_xlabel("Share missing")
ax.set_title("Most incomplete fields (train)", loc="left")
for b, v in zip(bars, top.values):
    ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.1%}",
            va="center", fontsize=8.5, color=MUTED)
clean_axes(ax)
panel(ax, "a")

order = sorted(station_counts, key=station_counts.get)
ax = axes[1]
bars = ax.barh(order, [station_counts[k] for k in order], color=BLUE, height=0.62)
ax.set_xlim(0, 22)
ax.set_xlabel("Stations with no sensor")
ax.set_title("Stations fully missing a field", loc="left")
for b, k in zip(bars, order):
    ax.text(station_counts[k] + 0.4, b.get_y() + b.get_height() / 2, str(station_counts[k]),
            va="center", fontsize=9, color=MUTED)
clean_axes(ax)
panel(ax, "b")
fig.tight_layout(w_pad=2.2)
save(fig, "missing_share.svg")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1, 1.15]})
tmp = df[["Date", "Location", "Sunshine", "Evaporation"]].copy()
tmp["split"] = np.where(tmp.Date < d1, "Train", np.where(tmp.Date < d2, "Validation", "Test"))
common = set.intersection(*[set(g.Location) for _, g in tmp.groupby("split")])
by_split = (tmp[tmp.Location.isin(common)].groupby("split")[["Sunshine", "Evaporation"]]
             .agg(lambda s: s.isna().mean()).reindex(["Train", "Validation", "Test"]))
ax = axes[0]
x = np.arange(3)
w = 0.36
ax.bar(x - w / 2, by_split["Sunshine"], width=w, color=BLUE, label="Sunshine")
ax.bar(x + w / 2, by_split["Evaporation"], width=w, color="#93C5FD", label="Evaporation")
for i, (a, b) in enumerate(zip(by_split["Sunshine"], by_split["Evaporation"])):
    ax.text(i - w / 2, a + 0.018, f"{a:.0%}", ha="center", fontsize=8, color=BLUE)
    ax.text(i + w / 2, b + 0.018, f"{b:.0%}", ha="center", fontsize=8, color=SLATE)
ax.set_xticks(x, ["Train", "Val", "Test"])
ax.set_ylim(0, 0.86)
pct(ax, "y")
ax.set_title("Missing share, same stations", loc="left")
ax.legend(loc="upper left", fontsize=8)
clean_axes(ax, "y")
panel(ax, "a")

ax = axes[1]
rows = []
for c in ["Sunshine", "Evaporation", "Cloud3pm"]:
    s = train[c].notna()
    rows.append((c, train.loc[s, target].mean(), train.loc[~s, target].mean()))
labels = [r[0] for r in rows]
y = np.arange(len(rows))
h = 0.32
ax.barh(y + h / 2, [r[1] for r in rows], height=h, color=BLUE, label="Recorded")
ax.barh(y - h / 2, [r[2] for r in rows], height=h, color="#93C5FD", label="Missing")
for i, r in enumerate(rows):
    ax.text(r[1] + 0.008, i + h / 2, f"{r[1]:.1%}", va="center", fontsize=8, color=BLUE)
    ax.text(r[2] + 0.008, i - h / 2, f"{r[2]:.1%}", va="center", fontsize=8, color=SLATE)
ax.axvline(base, color=AMBER, ls="--", lw=1.2)
ax.text(base + 0.006, len(rows) - 0.42, f"overall {base:.1%}", color=AMBER, fontsize=8)
ax.set_yticks(y, labels)
ax.set_xlim(0, 0.42)
pct(ax)
ax.set_xlabel("P(rain tomorrow)")
ax.set_title("Missingness is not a rain signal", loc="left")
ax.legend(loc="lower right", fontsize=8)
clean_axes(ax)
panel(ax, "b")
fig.tight_layout(w_pad=2.2)
save(fig, "missing_over_time.svg")

# Cleaned-data missingness + class balance (notebook cleaning panel)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.45, 1]})
miss_all = df.isna().mean().sort_values(ascending=False).head(12).sort_values()
ax = axes[0]
bars = ax.barh(miss_all.index, miss_all.values, color=BLUE, height=0.66)
ax.set_xlim(0, 0.56)
pct(ax)
ax.set_xlabel("Share missing")
ax.set_title("Most incomplete fields (cleaned data)", loc="left")
for b, v in zip(bars, miss_all.values):
    ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.0%}",
            va="center", fontsize=9, color=MUTED)
clean_axes(ax)
panel(ax, "a")
ax = axes[1]
bal = df[target].value_counts(normalize=True).sort_index()
labels = ["No rain", "Rain"]
bars = ax.bar(labels, [bal.get(0, 0), bal.get(1, 0)], color=[NO, BLUE], width=0.55)
for b, v in zip(bars, [bal.get(0, 0), bal.get(1, 0)]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.1%}", ha="center", fontsize=11, color=INK)
ax.set_ylim(0, 0.9)
pct(ax, "y")
ax.set_ylabel("Share of usable rows")
ax.set_title("Target class balance", loc="left")
clean_axes(ax, "y")
panel(ax, "b")
fig.tight_layout(w_pad=2.2)
save(fig, "missing_cleaning.svg")

# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------
log("distributions")
plot_df = train.assign(**{target: train[target].map({0: "No rain", 1: "Rain"})})
fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
specs = [
    ("Humidity3pm", "Humidity at 3pm", "percent"),
    ("Sunshine", "Sunshine", "hours"),
    ("Pressure3pm", "Pressure at 3pm", "hPa"),
]
for ax, (col, title, unit) in zip(axes.ravel()[:3], specs):
    for lab, color in [("No rain", NO), ("Rain", BLUE)]:
        s = plot_df.loc[plot_df[target] == lab, col].dropna()
        ax.hist(s, bins=36, density=True, alpha=0.35, color=color, label=lab)
        if len(s) > 2:
            from scipy.stats import gaussian_kde
            xs = np.linspace(s.min(), s.max(), 200)
            ax.plot(xs, gaussian_kde(s)(xs), color=color, lw=1.6)
    ax.set_title(title, loc="left")
    ax.set_xlabel(unit)
    ax.set_yticks([])
    clean_axes(ax)
    ax.legend(loc="upper right", fontsize=8)
for ax, (col, title, unit) in zip([axes.ravel()[0]], specs[:1]):
    panel(ax, "a")
panel(axes.ravel()[1], "b")
panel(axes.ravel()[2], "c")

ax = axes.ravel()[3]
cloud = train.groupby("Cloud3pm")[target].agg(rate="mean", n="size")
cloud = cloud[cloud["n"] >= 30]          # level 9 has a single row
ax.bar(cloud.index, cloud["rate"], color=BLUE, width=0.72)
ax.axhline(base, color=AMBER, ls="--", lw=1.1)
ax.set_xlim(-0.6, 8.6)
ax.set_xticks(range(9))
pct(ax, "y")
ax.set_xlabel("Cloud at 3pm (oktas)")
ax.set_ylabel("P(rain tomorrow)")
ax.set_title("Cloud cover is monotonic", loc="left")
clean_axes(ax, "y")
panel(ax, "d")
fig.tight_layout(h_pad=2.2, w_pad=2.0)
save(fig, "distributions.svg")

# Full 4x4 numeric distributions (notebook cell 19), larger type
with plt.rc_context({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 11.5,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5}):
    fig, axes = plt.subplots(4, 4, figsize=(18, 14))
    for k, (ax, col) in enumerate(zip(axes.ravel(), eda_num)):
        show_leg = (k == 0)
        if col in {"Cloud9am", "Cloud3pm"}:
            sns.histplot(data=plot_df, x=col, hue=target, hue_order=["No rain", "Rain"],
                         discrete=True, stat="density", common_norm=False, multiple="dodge",
                         shrink=0.8, palette={"No rain": NO, "Rain": BLUE}, legend=show_leg, ax=ax)
        elif col == "Rainfall":
            sns.kdeplot(data=plot_df.assign(Rainfall=np.log1p(plot_df["Rainfall"])), x="Rainfall",
                        hue=target, hue_order=["No rain", "Rain"], palette={"No rain": NO, "Rain": BLUE},
                        common_norm=False, fill=True, alpha=0.18, linewidth=1.3, legend=show_leg,
                        ax=ax, warn_singular=False)
            ax.set_title("log1p(Rainfall)")
            ax.set_xlabel("")
            continue
        else:
            sns.kdeplot(data=plot_df, x=col, hue=target, hue_order=["No rain", "Rain"],
                        palette={"No rain": NO, "Rain": BLUE}, common_norm=False,
                        fill=True, alpha=0.18, linewidth=1.3, legend=show_leg, ax=ax, warn_singular=False)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_yticks([])
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(h_pad=1.4, w_pad=1.2)
    save(fig, "numeric_all.svg")

# ---------------------------------------------------------------------------
# Categorical patterns
# ---------------------------------------------------------------------------
log("categorical")
fig = plt.figure(figsize=(10.5, 7.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], hspace=0.42, wspace=0.30)
ax = fig.add_subplot(gs[:, 0])
loc = train.groupby("Location")[target].agg(rate="mean", n="size").sort_values("rate")
y = np.arange(len(loc))
ax.hlines(y, 0, loc["rate"], color=LINE, lw=1)
ax.scatter(loc["rate"], y, s=22, color=BLUE, zorder=3)
ax.axvline(base, color=AMBER, ls="--", lw=1.1)
ax.set_yticks(y, loc.index, fontsize=6.4)
ax.set_xlim(0, 0.42)
pct(ax)
ax.set_xlabel("P(rain tomorrow)")
ax.set_title("Rain rate by station (train)", loc="left")
clean_axes(ax)
panel(ax, "a")

ax = fig.add_subplot(gs[0, 1])
rt = train.groupby("RainToday")[target].agg(rate="mean", n="size")
ax.bar(["No rain", "Rain"], rt["rate"], color=[NO, BLUE], width=0.55)
ax.axhline(base, color=AMBER, ls="--", lw=1.1)
for i, (rate, n) in enumerate(zip(rt["rate"], rt["n"])):
    ax.text(i, rate + 0.015, f"{rate:.1%}\nn={n:,}", ha="center", fontsize=8, color=INK)
ax.set_ylim(0, 0.58)
pct(ax, "y")
ax.set_ylabel("P(rain tomorrow)")
ax.set_title("Rain today", loc="left")
clean_axes(ax, "y")
panel(ax, "b")

ax = fig.add_subplot(gs[1, 1])
m = train.groupby("Month")[target].mean()
ax.plot(m.index, m.values, color=BLUE, lw=2, marker="o", ms=3.5)
ax.axhline(base, color=AMBER, ls="--", lw=1.1)
ax.set_xticks(range(1, 13))
ax.set_ylim(0.15, 0.30)
pct(ax, "y")
ax.set_xlabel("Month")
ax.set_ylabel("P(rain tomorrow)")
ax.set_title("Season", loc="left")
clean_axes(ax, "y")
panel(ax, "c")
save(fig, "categorical.svg")

# Full station panel (notebook cell 21, first figure)
def rate_table(col):
    g = train.groupby(col)[target].agg(rate="mean", n="size")
    g["lo"], g["hi"] = wilson_ci(g["rate"], g["n"])
    return g

def wilson_ci(p, n, z=1.96):
    p = np.asarray(p, float)
    n = np.asarray(n, float)
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h

loc = rate_table("Location").sort_values("rate")
fig, ax = plt.subplots(figsize=(7.5, 11.5))
yy = np.arange(len(loc))
ax.barh(yy, loc["rate"], xerr=[loc["rate"] - loc["lo"], loc["hi"] - loc["rate"]],
        color=BLUE, ecolor="#94A3B8", capsize=2, height=0.7)
ax.set_yticks(yy, loc.index, fontsize=7)
ax.axvline(base, color=AMBER, ls="--", lw=1.2, label=f"overall {base:.1%}")
pct(ax)
ax.set_xlabel("P(rain tomorrow)")
ax.set_title("Rain rate by station (train, 95% Wilson CI)", loc="left")
ax.legend(loc="lower right", fontsize=8)
clean_axes(ax)
fig.tight_layout()
save(fig, "categorical_location.svg")

# Side-by-side version for the slide: all 49 stations visible
loc_sorted = loc.reset_index()
half = (len(loc_sorted) + 1) // 2
fig, axes = plt.subplots(1, 2, figsize=(15, 8.5), sharex=True)
for ax, part, label in [(axes[0], loc_sorted.iloc[:half], "Stations 1–25"),
                        (axes[1], loc_sorted.iloc[half:], "Stations 26–49")]:
    yy = np.arange(len(part))
    ax.barh(yy, part["rate"],
            xerr=[part["rate"] - part["lo"], part["hi"] - part["rate"]],
            color=BLUE, ecolor="#94A3B8", capsize=2, height=0.72)
    ax.set_yticks(yy, part["Location"], fontsize=8)
    ax.axvline(base, color=AMBER, ls="--", lw=1.2)
    ax.set_xlim(0, 0.42)
    pct(ax)
    ax.set_xlabel("P(rain tomorrow)")
    ax.set_title(label, loc="left")
    clean_axes(ax)
fig.suptitle("Rain rate by station (train, 95% Wilson CI)", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "categorical_location_split.svg")

# Full season / wind / RainToday grid (notebook cell 21, second figure)
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.ravel(), ["Month", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]):
    t = rate_table(col)
    if col in ("Month", "RainToday"):
        t = t.sort_index()
        if col == "RainToday":
            t.index = ["No rain" if v == 0 else "Rain" for v in t.index]
        ax.bar(t.index, t["rate"], yerr=[t["rate"] - t["lo"], t["hi"] - t["rate"]],
               color=BLUE, ecolor="#94A3B8", capsize=2)
        if col == "Month":
            ax.set_xticks(range(1, 13))
        ax.set_ylabel("P(rain tomorrow)")
        pct(ax, "y")
        ax.axhline(base, color=AMBER, ls="--", lw=1.1)
        if col == "RainToday":
            for x, (rate, n) in enumerate(zip(t["rate"], t["n"])):
                ax.text(x, rate + 0.015, f"{rate:.1%}\nn={n:,}", ha="center", va="bottom", fontsize=9)
            ax.set_ylim(0, max(t["rate"]) * 1.35)
    else:
        t = t.sort_values("rate")
        yy = np.arange(len(t))
        ax.barh(yy, t["rate"], xerr=[t["rate"] - t["lo"], t["hi"] - t["rate"]],
                color=BLUE, ecolor="#94A3B8", capsize=2)
        ax.set_yticks(yy, t.index, fontsize=8)
        ax.set_xlabel("P(rain tomorrow)")
        pct(ax)
        ax.axvline(base, color=AMBER, ls="--", lw=1.1)
    ax.set_title(f"Rain rate by {col}", loc="left")
    clean_axes(ax, "y" if col in ("Month", "RainToday") else "x")
ax = axes.ravel()[-1]
ax.axis("off")
ax.text(0.0, 1.0,
        "Bars: share of days followed by rain\n"
        "Whiskers: 95% Wilson interval\n"
        f"Red line: overall {base:.1%}\n\n"
        "Month: 12 months\nWind: 16 compass points\nRainToday: 0 / 1",
        transform=ax.transAxes, va="top", ha="left", fontsize=11, color=SLATE)
fig.suptitle("Rain rate by season, wind direction, and RainToday (train)", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "categorical_grid.svg")

# ---------------------------------------------------------------------------
# Type-aware association
# ---------------------------------------------------------------------------
log("association")
from sklearn.feature_selection import mutual_info_classif

def numeric_row(col):
    m = train[col].notna()
    x = train.loc[m, col].to_numpy()
    yy = train.loc[m, target].to_numpy()
    auc = roc_auc_score(yy, x)
    mi = mutual_info_classif(x.reshape(-1, 1), yy, discrete_features=False, random_state=42)[0]
    return {"feature": col, "auc": max(auc, 1 - auc),
            "spearman": spearmanr(x, yy).statistic, "mi": mi}

assoc = pd.DataFrame([numeric_row(c) for c in eda_num]).sort_values("auc")
fig, axes = plt.subplots(1, 3, figsize=(11, 6.0), sharey=True)
for ax, col, title in [
    (axes[0], "spearman", "Spearman"),
    (axes[1], "auc", "Univariate AUC"),
    (axes[2], "mi", "Mutual information"),
]:
    vals = assoc[col].values
    colors = [AMBER if v < 0 else BLUE for v in vals] if col == "spearman" else BLUE
    ax.barh(assoc["feature"], vals, color=colors, height=0.64)
    ax.axvline(0 if col == "spearman" else (0.5 if col == "auc" else 0), color=SLATE, lw=0.8)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
if True:
    axes[1].set_xlim(0.5, max(0.84, assoc["auc"].max() + 0.02))
    axes[0].set_xlim(-0.55, 0.55)
fig.suptitle("Association with RainTomorrow (train)", x=0.01, ha="left", fontsize=11.5)
fig.tight_layout(w_pad=1.6)
save(fig, "association.svg")

# ---------------------------------------------------------------------------
# Binned curves
# ---------------------------------------------------------------------------
log("binned")
def wilson(p, n, z=1.96):
    p = np.asarray(p, float)
    n = np.asarray(n, float)
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h

def binned(col, q=10):
    d = train[[col, target]].dropna().reset_index(drop=True)
    d["bin"] = pd.qcut(d[col].rank(method="first"), q, labels=False)
    g = d.groupby("bin").agg(x=(col, "median"), rate=(target, "mean"), n=(target, "size"))
    g["lo"], g["hi"] = wilson(g["rate"], g["n"])
    return g

fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
for ax, col in zip(axes.ravel(), ["Sunshine", "Humidity3pm", "Rainfall", "Temp9am"]):
    g = binned(col)
    rho = spearmanr(np.arange(len(g)), g["rate"]).statistic
    ax.errorbar(g["x"], g["rate"], yerr=np.vstack([g["rate"] - g["lo"], g["hi"] - g["rate"]]),
                fmt="o-", color=BLUE, ecolor="#94A3B8", capsize=2, lw=1.7, ms=4)
    ax.axhline(base, color=AMBER, ls="--", lw=1.1)
    ax.set_title(f"{col}  ·  bin ρ {rho:+.2f}", loc="left")
    ax.set_ylabel("P(rain tomorrow)")
    ax.set_xlabel(col)
    pct(ax, "y")
    if col == "Rainfall":
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlim(left=0)
    clean_axes(ax, "y")
fig.tight_layout(h_pad=2.0, w_pad=2.2)
save(fig, "binned.svg")

# Full 3x3 decile curves (notebook cell 25)
binned_features = ["Sunshine", "Humidity3pm", "Cloud3pm", "Cloud9am", "Rainfall",
                   "Pressure9am", "Temp3pm", "MinTemp", "WindGustSpeed"]
with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 11,
                     "xtick.labelsize": 10, "ytick.labelsize": 10}):
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    for ax, col in zip(axes.ravel(), binned_features):
        g = binned(col)
        rho = spearmanr(np.arange(len(g)), g["rate"]).statistic
        ax.errorbar(g["x"], g["rate"], yerr=np.vstack([g["rate"] - g["lo"], g["hi"] - g["rate"]]),
                    fmt="o-", color=BLUE, ecolor="#94A3B8", capsize=2, lw=1.5, ms=4)
        ax.axhline(base, color=AMBER, ls="--", lw=1.0)
        ax.set_title(f"{col}\nbin ρ {rho:+.2f}", loc="left", fontsize=11)
        ax.set_ylabel("P(rain tomorrow)")
        ax.set_xlabel(col)
        pct(ax, "y")
        if col == "Rainfall":
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_xlim(left=0)
        clean_axes(ax, "y")
    fig.suptitle("Rain rate by decile of each feature (train, 95% Wilson CI)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    save(fig, "binned_all.svg")

# ---------------------------------------------------------------------------
# Correlation matrices
# ---------------------------------------------------------------------------
log("correlation")
matrix_cols = eda_num + ["RainToday", target]
pearson = train[matrix_cols].corr()
spearman = train[matrix_cols].corr(method="spearman")
mask = np.triu(np.ones_like(pearson, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(10, 8.4))
sns_kw = dict(mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
              center=0, square=True, linewidths=0.4,
              cbar_kws={"label": "Spearman correlation", "shrink": 0.72},
              annot_kws={"size": 5.4})
import seaborn as sns
sns.heatmap(spearman, ax=ax, **sns_kw)
ax.set_title("Spearman correlation, lower triangle (train)", fontsize=12, pad=12)
ax.tick_params(axis="x", rotation=45, labelsize=7.6)
ax.tick_params(axis="y", rotation=0, labelsize=7.6)
fig.tight_layout()
save(fig, "corr_spearman.svg")

fig, axes = plt.subplots(1, 2, figsize=(17, 7.6))
for ax, mat, title, cbar in [
    (axes[0], pearson, "Pearson", "Pearson correlation"),
    (axes[1], spearman, "Spearman", "Spearman correlation"),
]:
    sns.heatmap(mat, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                center=0, square=True, linewidths=0.4,
                cbar_kws={"label": cbar, "shrink": 0.66},
                annot_kws={"size": 4.6}, ax=ax)
    ax.set_title(f"{title}, lower triangle (train)", fontsize=12, pad=10)
    ax.tick_params(axis="x", rotation=45, labelsize=6.6)
    ax.tick_params(axis="y", rotation=0, labelsize=6.6)
fig.tight_layout(w_pad=2.0)
save(fig, "corr_dual.svg")

fig, ax = plt.subplots(figsize=(8, 10.5))
sns.heatmap(miss_loc, cmap="Blues", vmin=0, vmax=1, linewidths=0.3, linecolor="white",
            cbar_kws={"label": "Share missing", "shrink": 0.62}, ax=ax)
ax.set_title("Missing share by station (train)", fontsize=12, pad=10)
ax.set_xlabel("")
ax.set_ylabel("")
ax.tick_params(axis="x", rotation=45, labelsize=7.2)
ax.tick_params(axis="y", labelsize=6.2)
fig.tight_layout()
save(fig, "missing_heatmap.svg")

# Side-by-side heatmap: all 49 stations visible
fig, axes = plt.subplots(1, 2, figsize=(16, 8.5))
for ax, part, label in [(axes[0], miss_loc.iloc[:25], "Stations 1–25"),
                        (axes[1], miss_loc.iloc[25:], "Stations 26–49")]:
    sns.heatmap(part, ax=ax, cmap="Blues", vmin=0, vmax=1, linewidths=0.3,
                linecolor="white", cbar=(ax is axes[1]),
                cbar_kws={"label": "Share missing", "shrink": 0.6})
    ax.set_title(label, loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=7.5)
    ax.tick_params(axis="y", labelsize=7.5)
fig.suptitle("Missing share by station (train)", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "missing_heatmap_split.svg")

# ---------------------------------------------------------------------------
# Threshold curve (recompute OOF)
# ---------------------------------------------------------------------------
log("threshold curve")
class MedianImputer(BaseEstimator, TransformerMixin):
    def __init__(self, cols, flag_cols=(), group_col=None):
        self.cols, self.flag_cols, self.group_col = cols, flag_cols, group_col

    def fit(self, X, y=None):
        self.global_med_ = X[self.cols].median()
        if self.group_col:
            self.group_med_ = X.groupby(self.group_col)[self.cols].median()
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.flag_cols:
            X[c + "_missing"] = X[c].isna().astype(int)
        if self.group_col:
            fill = X[[self.group_col]].join(self.group_med_, on=self.group_col)[self.cols]
            X[self.cols] = X[self.cols].fillna(fill)
        X[self.cols] = X[self.cols].fillna(self.global_med_)
        return X


def make_hgb(learning_rate=0.1, max_iter=100, max_leaf_nodes=31,
             l2_regularization=0.0, min_samples_leaf=20):
    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                unknown_value=np.nan, encoded_missing_value=np.nan), cat_cols)],
        remainder="passthrough",
    )
    return Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(
        categorical_features=list(range(len(cat_cols))), learning_rate=learning_rate,
        max_iter=max_iter, max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2_regularization, min_samples_leaf=min_samples_leaf,
        early_stopping=False, class_weight="balanced", random_state=42))])


best_hgb = {"l2_regularization": 10.0, "learning_rate": 0.05, "max_iter": 300,
            "max_leaf_nodes": 63, "min_samples_leaf": 50}
X_tv = pd.concat([X_train, X_val])
y_tv = pd.concat([y_train, y_val])
oof = np.full(len(X_tv), np.nan)
for tr_idx, te_idx in TimeSeriesSplit(n_splits=5).split(X_tv):
    mdl = make_hgb(**best_hgb).fit(X_tv.iloc[tr_idx], y_tv.iloc[tr_idx])
    oof[te_idx] = mdl.predict_proba(X_tv.iloc[te_idx])[:, 1]
m = ~np.isnan(oof)
prec, rec, thr = precision_recall_curve(y_tv[m], oof[m])
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
cv_thr = float(thr[np.argmax(f1)])

fig, ax = plt.subplots(figsize=(8.4, 4.1))
ax.plot(thr, f1, color=BLUE, lw=2.0)
ax.axvline(cv_thr, color=AMBER, ls="--", lw=1.3)
ax.scatter([cv_thr], [f1.max()], color=AMBER, s=26, zorder=3)
ax.annotate(f"threshold {cv_thr:.3f}\nOOF F1 {f1.max():.3f}",
            xy=(cv_thr, f1.max()), xytext=(0.08, 0.56),
            fontsize=8.5, color=SLATE,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_xlabel("Decision threshold")
ax.set_ylabel("F1 on out-of-fold predictions")
ax.set_title("Threshold chosen on train+validation", loc="left")
clean_axes(ax, "y")
fig.tight_layout()
save(fig, "threshold.svg")

# ---------------------------------------------------------------------------
# Evaluation figures from saved predictions
# ---------------------------------------------------------------------------
log("evaluation figures")
meta = json.loads((ROOT / "model" / "metadata.json").read_text())
preds = pd.read_csv(ROOT / "model" / "test_predictions.csv")
y = preds["y"].to_numpy()
p = preds["p_hgb"].to_numpy()
q = preds["p_logreg"].to_numpy()
pred = p >= cv_thr
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
for ax, mat, title, share in [
    (axes[0], np.array([[tn, fp], [fn, tp]]), "Counts", False),
    (axes[1], np.array([[tn / (tn + fp), fp / (tn + fp)], [fn / (fn + tp), tp / (fn + tp)]]),
     "Share of each true class", True),
]:
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max() * 1.15)
    for i in range(2):
        for j in range(2):
            label = f"{mat[i, j]:.0%}" if share else f"{int(mat[i, j]):,}"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=12, color=INK if mat[i, j] < mat.max() * 0.65 else "white")
    ax.set_xticks([0, 1], ["No rain", "Rain"])
    ax.set_yticks([0, 1], ["No rain", "Rain"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, loc="left")
    ax.tick_params(length=0)
fig.suptitle(f"Test confusion matrix · threshold {cv_thr:.3f}", x=0.01, ha="left", fontsize=11.5)
fig.tight_layout()
save(fig, "confusion.svg")

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
for pp, name, color in [(p, "HistGB", BLUE), (q, "LogReg", AMBER)]:
    fpr, tpr, _ = roc_curve(y, pp)
    axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{name}  {roc_auc_score(y, pp):.3f}")
axes[0].plot([0, 1], [0, 1], color="#CBD5E1", ls="--", lw=1)
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC", loc="left")
axes[0].legend(loc="lower right", fontsize=8)
clean_axes(axes[0], "x")

for pp, name, color in [(p, "HistGB", BLUE), (q, "LogReg", AMBER)]:
    pr, rc, _ = precision_recall_curve(y, pp)
    axes[1].plot(rc, pr, color=color, lw=2, label=f"{name}  {average_precision_score(y, pp):.3f}")
axes[1].axhline(y.mean(), color="#CBD5E1", ls="--", lw=1)
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-recall", loc="left")
axes[1].legend(loc="lower left", fontsize=8)
clean_axes(axes[1], "x")
fig.tight_layout(w_pad=2.4)
save(fig, "roc_pr.svg")

rng = np.random.default_rng(605)
B = 1000
boot = np.zeros((B, 2))
diff = np.zeros(B)
for b in range(B):
    idx = rng.integers(0, len(y), len(y))
    boot[b] = [roc_auc_score(y[idx], p[idx]), roc_auc_score(y[idx], q[idx])]
    diff[b] = boot[b, 0] - boot[b, 1]
lo, hi = np.percentile(boot[:, 0], [2.5, 97.5])
dlo, dhi = np.percentile(diff, [2.5, 97.5])

fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
axes[0].hist(boot[:, 0], bins=40, color=BLUE, alpha=0.85)
for v in (lo, hi):
    axes[0].axvline(v, color=AMBER, ls="--", lw=1.1)
axes[0].set_title("Test ROC-AUC, HistGB", loc="left")
axes[0].set_xlabel("AUC")
axes[0].set_yticks([])
clean_axes(axes[0], "y")
axes[1].hist(diff, bins=40, color=BLUE, alpha=0.85)
axes[1].axvline(0, color=SLATE, lw=1)
for v in (dlo, dhi):
    axes[1].axvline(v, color=AMBER, ls="--", lw=1.1)
axes[1].set_title("AUC difference, HistGB − LogReg", loc="left")
axes[1].set_xlabel("difference")
axes[1].set_yticks([])
clean_axes(axes[1], "y")
fig.tight_layout(w_pad=2.2)
save(fig, "bootstrap.svg")

per_loc = pd.read_csv(ROOT / "model" / "per_station_test.csv")
no_sun = miss_loc.index[miss_loc["Sunshine"] == 1.0]
per_loc["no_sun"] = per_loc["Location"].isin(no_sun)
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for flag, label, color in [(False, "Has Sunshine", BLUE), (True, "No Sunshine sensor", AMBER)]:
    sub = per_loc[per_loc["no_sun"] == flag]
    ax.scatter(sub["rain_rate"], sub["recall"], s=np.sqrt(sub["n"]) * 2.2,
               color=color, alpha=0.75, label=label, edgecolor="white", linewidth=0.5)
ax.set_xlabel("Station rain rate")
ax.set_ylabel("Test recall (rain)")
pct(ax)
clean_axes(ax, "y")
r = per_loc[["rain_rate", "recall"]].corr().iloc[0, 1]
ax.set_title(f"Wetter stations are easier · r = {r:.2f}", loc="left")
ax.legend(loc="lower right", fontsize=8)
for name in ["Newcastle", "Uluru", "Cairns"]:
    row = per_loc[per_loc.Location == name]
    if len(row):
        ax.annotate(name, (row.rain_rate.iloc[0], row.recall.iloc[0]),
                    xytext=(4, 6), textcoords="offset points", fontsize=7.5, color=SLATE)
fig.tight_layout()
save(fig, "stations.svg")

# Full 49-station AUC bars (notebook cell 49)
per_sorted = per_loc.sort_values("auc")
fig, ax = plt.subplots(figsize=(7.5, 11))
colors = [AMBER if flag else BLUE for flag in per_sorted["no_sun"]]
ax.barh(np.arange(len(per_sorted)), per_sorted["auc"], color=colors, height=0.72)
ax.set_yticks(np.arange(len(per_sorted)), per_sorted["Location"], fontsize=6.5)
ax.axvline(roc_auc_score(y, p), color="#334155", ls="--", lw=1.2,
           label=f"overall {roc_auc_score(y, p):.3f}")
ax.set_xlim(0.65, 1.0)
ax.set_xlabel("Test ROC-AUC")
ax.set_title("Test ROC-AUC by station (49 stations)", loc="left")
ax.legend(loc="lower right", fontsize=8)
clean_axes(ax)
fig.tight_layout()
save(fig, "station_bars.svg")

# Side-by-side station bars: all 49 visible
ps = per_sorted.reset_index(drop=True)
half = (len(ps) + 1) // 2
fig, axes = plt.subplots(1, 2, figsize=(15, 8.5), sharex=True)
for ax, part, label in [(axes[0], ps.iloc[:half], "Stations 1–25"),
                        (axes[1], ps.iloc[half:], "Stations 26–49")]:
    colors = [AMBER if flag else BLUE for flag in part["no_sun"]]
    ax.barh(np.arange(len(part)), part["auc"], color=colors, height=0.72)
    ax.set_yticks(np.arange(len(part)), part["Location"], fontsize=7.5)
    ax.axvline(roc_auc_score(y, p), color="#334155", ls="--", lw=1.1)
    ax.set_xlim(0.65, 1.0)
    ax.set_xlabel("Test ROC-AUC")
    ax.set_title(label, loc="left")
    clean_axes(ax)
fig.suptitle("Test ROC-AUC by station (49 stations)", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "station_bars_split.svg")

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
log("writing metrics")
sun_flag = test["Location"].isin(no_sun).to_numpy()
metrics = {
    "threshold": cv_thr,
    "oof_f1": float(f1.max()),
    "test_auc": float(roc_auc_score(y, p)),
    "test_ap": float(average_precision_score(y, p)),
    "test_auc_logreg": float(roc_auc_score(y, q)),
    "test_ap_logreg": float(average_precision_score(y, q)),
    "recall": float(recall_score(y, pred)),
    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    "n_test": int(len(y)), "base": base,
    "boot": {"auc_lo": float(lo), "auc_hi": float(hi),
             "diff_lo": float(dlo), "diff_hi": float(dhi),
             "diff_mean": float(diff.mean()), "win": float((diff > 0).mean())},
    "per_station": {"auc_min": float(per_loc.auc.min()), "auc_max": float(per_loc.auc.max()),
                    "recall_min": float(per_loc.recall.min()), "recall_max": float(per_loc.recall.max()),
                    "corr": float(r)},
    "sun": {
        "has_auc": float(roc_auc_score(y[~sun_flag], p[~sun_flag])),
        "no_auc": float(roc_auc_score(y[sun_flag], p[sun_flag])),
        "has_recall": float(recall_score(y[~sun_flag], pred[~sun_flag])),
        "no_recall": float(recall_score(y[sun_flag], pred[sun_flag])),
        "has_n": int((~sun_flag).sum()),
        "no_n": int(sun_flag.sum()),
    },
    "split": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test)),
              "rain_train": float(y_train.mean()), "rain_val": float(y_val.mean()),
              "rain_test": float(y_test.mean())},
    "missing": {k: float(v) for k, v in miss_train.head(8).items()},
    "station_counts": station_counts,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
log("done")

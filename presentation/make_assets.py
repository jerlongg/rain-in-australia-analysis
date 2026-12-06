"""Generate the SVG figures and metrics used by the presentation deck.

Reads the cached Kaggle weather data, reproduces the notebook's cleaning,
split, preprocessing and final models, and writes assets to
presentation/assets/.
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
from matplotlib.lines import Line2D
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "assets"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0F172A"
MUTED = "#64748B"
BLUE = "#2563EB"
AMBER = "#F59E0B"
LINE = "#E2E8F0"
GRID = "#EEF2F7"
NO = "#94A3B8"
LIGHT_BLUE = "#DBEAFE"
LIGHT_AMBER = "#FEF3C7"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#334155",
        "text.color": INK,
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "grid.color": GRID,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"wrote {path.name} ({path.stat().st_size / 1024:.0f} KB)")


def panel_label(ax, letter: str) -> None:
    ax.text(
        -0.08,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=MUTED,
        va="bottom",
        ha="left",
    )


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

df = df.sort_values(["Date", "Location"]).reset_index(drop=True)
d1 = df["Date"].iloc[int(len(df) * 0.70)]
d2 = df["Date"].iloc[int(len(df) * 0.85)]
train = df[df.Date < d1].copy()
val = df[(df.Date >= d1) & (df.Date < d2)].copy()
test = df[df.Date >= d2].copy()

target = "RainTomorrow"
drop_cols = [target, "Date"]
X_train, y_train = train.drop(columns=drop_cols), train[target]
X_val, y_val = val.drop(columns=drop_cols), val[target]
X_test, y_test = test.drop(columns=drop_cols), test[target]

heavy = ["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm"]
cat_cols = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm"]
num_cols = [c for c in X_train.columns if c not in cat_cols + ["Month"]]
for d in (X_train, X_val, X_test):
    d["RainToday"] = d["RainToday"].astype(float)

log(f"rows train/val/test: {len(train):,} / {len(val):,} / {len(test):,}")
log(f"rain rate: {y_train.mean():.3f} / {y_val.mean():.3f} / {y_test.mean():.3f}")

# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 3.1))
segments = [
    ("Train", train, 2, "#DBEAFE"),
    ("Validation", val, 1, "#93C5FD"),
    ("Test", test, 0, BLUE),
]
for name, part, y, color in segments:
    left = mdates.date2num(part.Date.min())
    right = mdates.date2num(part.Date.max())
    ax.barh(y, right - left, left=left, height=0.34, color=color, edgecolor="white", linewidth=2)
    mid = (left + right) / 2
    ax.text(
        mid,
        y + 0.26,
        f"{part.Date.min():%b %Y} – {part.Date.max():%b %Y}",
        ha="center",
        va="bottom",
        fontsize=9,
        color=MUTED,
    )
    ax.text(
        mid,
        y - 0.26,
        f"{len(part):,} rows · {part.RainTomorrow.mean():.1%} rain",
        ha="center",
        va="top",
        fontsize=9.2,
        color=INK,
    )

ax.set_yticks([2, 1, 0], ["Train", "Validation", "Test"], fontsize=11, fontweight="bold")
ax.set_ylim(-0.7, 2.65)
ax.set_xlim(mdates.date2num(train.Date.min()) - 80, mdates.date2num(test.Date.max()) + 80)
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for spine in ["left", "right", "top"]:
    ax.spines[spine].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0)
save(fig, "timeline.svg")

# ---------------------------------------------------------------------------
# Missingness summary
# ---------------------------------------------------------------------------
cols = [
    "Sunshine",
    "Evaporation",
    "Cloud9am",
    "Cloud3pm",
    "Pressure9am",
    "Pressure3pm",
    "WindGustDir",
    "WindGustSpeed",
    "WindDir9am",
]
miss_loc = train.groupby("Location")[cols].agg(lambda s: s.isna().mean())
missingness = df.isna().mean().sort_values(ascending=False)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.15, 1.25, 1.05]})

# (a) top missing fields
top = missingness.head(6).sort_values()
ax = axes[0]
bars = ax.barh(top.index, top.values, color=BLUE, height=0.62)
ax.set_xlim(0, 0.56)
ax.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
ax.set_xlabel("Share missing")
ax.set_title("Most incomplete fields", loc="left")
for b, v in zip(bars, top.values):
    ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center", fontsize=9, color=MUTED)
ax.grid(axis="x", color=GRID)
ax.tick_params(axis="y", length=0)
panel_label(ax, "a")

# (b) stations with 100% missing
fields = {
    "Sunshine": "Sunshine",
    "Evaporation": "Evaporation",
    "Cloud9am": "Cloud",
    "Pressure9am": "Pressure",
    "WindGustSpeed": "Wind gust",
}
counts = {label: int((miss_loc[col] == 1.0).sum()) for col, label in fields.items()}
order = sorted(counts, key=counts.get)
ax = axes[1]
bars = ax.barh(order, [counts[k] for k in order], color=BLUE, height=0.62)
ax.set_xlim(0, 22)
ax.set_xlabel("Stations with no sensor")
ax.set_title("Stations fully missing a field", loc="left")
for b, k in zip(bars, order):
    ax.text(counts[k] + 0.5, b.get_y() + b.get_height() / 2, str(counts[k]), va="center", fontsize=9, color=MUTED)
ax.grid(axis="x", color=GRID)
ax.tick_params(axis="y", length=0)
panel_label(ax, "b")

# (c) missing over time, stations present in every split
tmp = df[["Date", "Location", "Sunshine", "Evaporation"]].copy()
tmp["split"] = np.where(tmp.Date < d1, "Train", np.where(tmp.Date < d2, "Validation", "Test"))
common = set.intersection(*[set(g.Location) for _, g in tmp.groupby("split")])
by_split = (
    tmp[tmp.Location.isin(common)]
    .groupby("split")[["Sunshine", "Evaporation"]]
    .agg(lambda s: s.isna().mean())
    .reindex(["Train", "Validation", "Test"])
)
ax = axes[2]
x = np.arange(3)
w = 0.36
ax.bar(x - w / 2, by_split["Sunshine"], width=w, color=BLUE, label="Sunshine")
ax.bar(x + w / 2, by_split["Evaporation"], width=w, color=AMBER, label="Evaporation")
for i, (a, b) in enumerate(zip(by_split["Sunshine"], by_split["Evaporation"])):
    ax.text(i - w / 2, a + 0.02, f"{a:.0%}", ha="center", fontsize=8.5, color=BLUE)
    ax.text(i + w / 2, b + 0.02, f"{b:.0%}", ha="center", fontsize=8.5, color="#B45309")
ax.set_xticks(x, ["Train", "Val", "Test"])
ax.set_ylim(0, 0.86)
ax.yaxis.set_major_formatter(lambda y, pos: f"{y:.0%}")
ax.set_title("Missing share, same stations", loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.grid(axis="y", color=GRID)
ax.tick_params(axis="x", length=0)
panel_label(ax, "c")

fig.tight_layout(w_pad=2.0)
save(fig, "missingness.svg")

# ---------------------------------------------------------------------------
# EDA four-panel
# ---------------------------------------------------------------------------
eda_num = [
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed9am",
    "WindSpeed3pm",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Cloud9am",
    "Cloud3pm",
    "Temp9am",
    "Temp3pm",
]
base = train[target].mean()
plot_df = train.assign(**{target: train[target].map({0: "No", 1: "Yes"})})

fig, axes = plt.subplots(1, 4, figsize=(14, 4.0), gridspec_kw={"width_ratios": [1.25, 1.15, 0.85, 1.35]})

for ax, col, title, clip in [
    (axes[0], "Humidity3pm", "Humidity at 3pm", (0, 100)),
    (axes[1], "Sunshine", "Sunshine hours", (0, 15)),
]:
    sns.kdeplot(
        data=plot_df,
        x=col,
        hue=target,
        hue_order=["No", "Yes"],
        palette={"No": NO, "Yes": BLUE},
        common_norm=False,
        fill=True,
        alpha=0.22,
        linewidth=1.6,
        clip=clip,
        warn_singular=False,
        ax=ax,
    )
    ax.set_title(title, loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    leg = ax.get_legend()
    if leg:
        leg.set_title("Tomorrow")
        for txt, new in zip(leg.get_texts(), ["No rain", "Rain"]):
            txt.set_text(new)
        leg._legend_box.align = "left"

axes[0].set_xlabel("percent")
axes[1].set_xlabel("hours")
panel_label(axes[0], "a")
panel_label(axes[1], "b")

ax = axes[2]
rates = train.groupby("RainToday")[target].mean().reindex([0, 1])
bars = ax.bar(["No", "Yes"], rates.values, color=[NO, BLUE], width=0.55)
ax.axhline(base, color=AMBER, ls="--", lw=1.4)
ax.text(0.02, 0.50, f"overall {base:.1%}", color="#B45309", fontsize=8.5, ha="left", va="bottom")
for b, v in zip(bars, rates.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.1%}", ha="center", fontsize=9.5, color=INK)
ax.set_ylim(0, 0.56)
ax.yaxis.set_major_formatter(lambda y, pos: f"{y:.0%}")
ax.set_xlabel("Rain today")
ax.set_ylabel("P(rain tomorrow)")
ax.set_title("Persistence signal", loc="left")
ax.grid(axis="y", color=GRID)
ax.tick_params(axis="x", length=0)
panel_label(ax, "c")

corr_cols = eda_num + ["RainToday", target]
corr_t = train[corr_cols].corr()[target].drop(target)
top_corr = corr_t.reindex(corr_t.abs().sort_values(ascending=False).head(8).index).sort_values()
ax = axes[3]
colors = [BLUE if v > 0 else AMBER for v in top_corr]
bars = ax.barh(top_corr.index, top_corr.values, color=colors, height=0.64)
ax.axvline(0, color="#334155", lw=0.8)
ax.set_xlim(-0.62, 0.57)
ax.set_xlabel("Correlation with rain tomorrow")
ax.set_title("Strongest linear signals", loc="left")
for b, v in zip(bars, top_corr.values):
    ax.text(
        v + (0.015 if v > 0 else -0.015),
        b.get_y() + b.get_height() / 2,
        f"{v:+.2f}",
        va="center",
        ha="left" if v > 0 else "right",
        fontsize=8.3,
        color=MUTED,
    )
ax.grid(axis="x", color=GRID)
ax.tick_params(axis="y", length=0)
panel_label(ax, "d")

fig.tight_layout(w_pad=2.0)
save(fig, "eda.svg")

# ---------------------------------------------------------------------------
# Full correlation matrix (backup)
# ---------------------------------------------------------------------------
matrix_cols = eda_num + ["RainToday", target]
corr_matrix = train[matrix_cols].corr()
fig, ax = plt.subplots(figsize=(12, 10.2))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={"label": "Pearson correlation", "shrink": 0.72},
    annot_kws={"size": 6.8},
    ax=ax,
)
ax.set_title("Pairwise correlation matrix (training data)", fontsize=14, pad=14)
ax.tick_params(axis="x", rotation=45, labelsize=8.5)
ax.tick_params(axis="y", rotation=0, labelsize=8.5)
fig.tight_layout()
save(fig, "corr_matrix.svg")

# ---------------------------------------------------------------------------
# Full missingness heatmap (backup)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 11.5))
sns.heatmap(
    miss_loc[cols],
    cmap="Blues",
    vmin=0,
    vmax=1,
    linewidths=0.3,
    linecolor="white",
    cbar_kws={"label": "Share missing", "shrink": 0.65},
    ax=ax,
)
ax.set_title("Missing share by station (training data)", fontsize=13, pad=12)
ax.set_xlabel("")
ax.set_ylabel("")
ax.tick_params(axis="x", rotation=45, labelsize=7.5)
ax.tick_params(axis="y", labelsize=6.5)
fig.tight_layout()
save(fig, "missing_heatmap.svg")

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
log("defining pipelines")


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


def make_logreg(group_col=None, drop_heavy=False, C=1.0):
    cols = [c for c in num_cols if c not in heavy] if drop_heavy else num_cols
    flags = [] if drop_heavy else heavy
    flag_names = [c + "_missing" for c in flags]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), cols + flag_names),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
            ("month", OneHotEncoder(handle_unknown="ignore"), ["Month"]),
        ]
    )
    return Pipeline(
        [
            ("impute", MedianImputer(cols, flags, group_col)),
            ("pre", pre),
            ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000)),
        ]
    )


def make_hgb(learning_rate=0.1, max_iter=100, max_leaf_nodes=31, l2_regularization=0.0, min_samples_leaf=20):
    pre = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                cat_cols,
            )
        ],
        remainder="passthrough",
    )
    return Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                HistGradientBoostingClassifier(
                    categorical_features=list(range(len(cat_cols))),
                    learning_rate=learning_rate,
                    max_iter=max_iter,
                    max_leaf_nodes=max_leaf_nodes,
                    l2_regularization=l2_regularization,
                    min_samples_leaf=min_samples_leaf,
                    early_stopping=False,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


best_logreg = {"C": 0.1, "drop_heavy": False, "group_col": "Location"}
best_hgb = {
    "l2_regularization": 10.0,
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 50,
}

log("fitting validation model")
p_val = make_hgb(**best_hgb).fit(X_train, y_train).predict_proba(X_val)[:, 1]
val_auc = roc_auc_score(y_val, p_val)
val_ap = average_precision_score(y_val, p_val)
log(f"validation AUC {val_auc:.4f} AP {val_ap:.4f}")

log("threshold CV")
X_tv = pd.concat([X_train, X_val])
y_tv = pd.concat([y_train, y_val])
oof = np.full(len(X_tv), np.nan)
for tr_idx, te_idx in TimeSeriesSplit(n_splits=5).split(X_tv):
    mdl = make_hgb(**best_hgb).fit(X_tv.iloc[tr_idx], y_tv.iloc[tr_idx])
    oof[te_idx] = mdl.predict_proba(X_tv.iloc[te_idx])[:, 1]
mask = ~np.isnan(oof)
prec_curve, rec_curve, thr_curve = precision_recall_curve(y_tv[mask], oof[mask])
f1_curve = 2 * prec_curve[:-1] * rec_curve[:-1] / (prec_curve[:-1] + rec_curve[:-1] + 1e-12)
cv_thr = float(thr_curve[np.argmax(f1_curve)])
log(f"threshold {cv_thr:.3f} OOF F1 {f1_curve.max():.3f}")

log("fitting final models")
final = make_hgb(**best_hgb).fit(X_tv, y_tv)
p_test = final.predict_proba(X_test)[:, 1]
pred = p_test >= cv_thr
lr_final = make_logreg(**best_logreg).fit(X_tv, y_tv)
p_test_lr = lr_final.predict_proba(X_test)[:, 1]

tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = {
    "threshold": cv_thr,
    "oof_f1": float(f1_curve.max()),
    "test_auc": float(roc_auc_score(y_test, p_test)),
    "test_ap": float(average_precision_score(y_test, p_test)),
    "test_auc_logreg": float(roc_auc_score(y_test, p_test_lr)),
    "test_ap_logreg": float(average_precision_score(y_test, p_test_lr)),
    "accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred)),
    "recall": float(recall_score(y_test, pred)),
    "f1": float(f1_score(y_test, pred)),
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "n_test": int(len(y_test)),
    "n_rain_test": int(y_test.sum()),
    "majority_accuracy": float(1 - y_test.mean()),
    "val_auc": float(val_auc),
    "val_ap": float(val_ap),
}
log(f"test AUC {metrics['test_auc']:.4f} AP {metrics['test_ap']:.4f} cm {tn, fp, fn, tp}")

# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------
cm = np.array([[tn, fp], [fn, tp]])
row_pct = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.2, 4.6))
sns.heatmap(
    row_pct,
    annot=False,
    cmap="Blues",
    vmin=0,
    vmax=1,
    cbar=False,
    linewidths=3,
    linecolor="white",
    square=True,
    ax=ax,
)
for i in range(2):
    for j in range(2):
        ax.text(
            j + 0.5,
            i + 0.5,
            f"{cm[i, j]:,}\n{row_pct[i, j]:.0%}",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="white" if row_pct[i, j] > 0.55 else INK,
        )
ax.set_xticklabels(["No rain", "Rain"], fontsize=10)
ax.set_yticklabels(["No rain", "Rain"], fontsize=10, rotation=0)
ax.set_xlabel("Predicted", fontsize=10)
ax.set_ylabel("Actual", fontsize=10)
ax.set_title(f"Test confusion matrix · threshold {cv_thr:.3f}", loc="left", fontsize=12)
save(fig, "confusion.svg")

# ---------------------------------------------------------------------------
# ROC and PR curves
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
fpr, tpr, _ = roc_curve(y_test, p_test)
fpr_lr, tpr_lr, _ = roc_curve(y_test, p_test_lr)
axes[0].plot(fpr, tpr, color=BLUE, lw=2.2, label=f"HistGB  {metrics['test_auc']:.3f}")
axes[0].plot(fpr_lr, tpr_lr, color=AMBER, lw=2.0, label=f"LogReg  {metrics['test_auc_logreg']:.3f}")
axes[0].plot([0, 1], [0, 1], color="#CBD5E1", ls="--", lw=1)
axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1.02)
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC curve", loc="left")
axes[0].legend(frameon=False, loc="lower right", fontsize=9)
axes[0].grid(color=GRID)

pr, rc, _ = precision_recall_curve(y_test, p_test)
pr_lr, rc_lr, _ = precision_recall_curve(y_test, p_test_lr)
axes[1].plot(rc, pr, color=BLUE, lw=2.2, label=f"HistGB  {metrics['test_ap']:.3f}")
axes[1].plot(rc_lr, pr_lr, color=AMBER, lw=2.0, label=f"LogReg  {metrics['test_ap_logreg']:.3f}")
axes[1].axhline(y_test.mean(), color="#CBD5E1", ls="--", lw=1)
axes[1].text(0.02, y_test.mean() + 0.02, "no-skill", color=MUTED, fontsize=8.5)
axes[1].set_xlim(0, 1)
axes[1].set_ylim(0, 1.02)
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision–recall curve", loc="left")
axes[1].legend(frameon=False, loc="upper right", fontsize=9)
axes[1].grid(color=GRID)
fig.tight_layout(w_pad=2.0)
save(fig, "roc_pr.svg")

# Compact version with larger type for the slide
with plt.rc_context(
    {
        "font.size": 12.5,
        "axes.titlesize": 14,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10.5,
    }
):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
    axes[0].plot(fpr, tpr, color=BLUE, lw=2.2, label=f"HistGB  {metrics['test_auc']:.3f}")
    axes[0].plot(fpr_lr, tpr_lr, color=AMBER, lw=2.0, label=f"LogReg  {metrics['test_auc_logreg']:.3f}")
    axes[0].plot([0, 1], [0, 1], color="#CBD5E1", ls="--", lw=1)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve", loc="left")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(color=GRID)

    axes[1].plot(rc, pr, color=BLUE, lw=2.2, label=f"HistGB  {metrics['test_ap']:.3f}")
    axes[1].plot(rc_lr, pr_lr, color=AMBER, lw=2.0, label=f"LogReg  {metrics['test_ap_logreg']:.3f}")
    axes[1].axhline(y_test.mean(), color="#CBD5E1", ls="--", lw=1)
    axes[1].text(0.02, y_test.mean() + 0.02, "no-skill", color=MUTED, fontsize=9.5)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–recall curve", loc="left")
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].grid(color=GRID)
    fig.tight_layout(w_pad=2.0)
    save(fig, "roc_pr_slide.svg")

# ---------------------------------------------------------------------------
# Threshold curve (backup)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(thr_curve, f1_curve, color=BLUE, lw=2)
ax.axvline(cv_thr, color=AMBER, ls="--", lw=1.4)
ax.scatter([cv_thr], [f1_curve.max()], color=AMBER, zorder=5, s=28)
ax.annotate(
    f"{cv_thr:.3f}\nF1 {f1_curve.max():.3f}",
    xy=(cv_thr, f1_curve.max()),
    xytext=(cv_thr + 0.08, f1_curve.max() - 0.08),
    fontsize=9,
    color=INK,
    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
)
ax.set_xlabel("Threshold")
ax.set_ylabel("Out-of-fold F1")
ax.set_xlim(0, 1)
ax.set_title("Threshold selected on train + validation", loc="left")
ax.grid(color=GRID)
fig.tight_layout()
save(fig, "threshold.svg")

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
log("bootstrap")
rng = np.random.default_rng(605)
B = 1000
yt = y_test.values
yhat = pred.astype(int)
boot = np.zeros((B, 3))
diff = np.zeros(B)
for b in range(B):
    idx = rng.integers(0, len(yt), len(yt))
    boot[b] = [
        roc_auc_score(yt[idx], p_test[idx]),
        average_precision_score(yt[idx], p_test[idx]),
        recall_score(yt[idx], yhat[idx]),
    ]
    diff[b] = roc_auc_score(yt[idx], p_test[idx]) - roc_auc_score(yt[idx], p_test_lr[idx])
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
metrics["boot"] = {
    "auc_ci": [float(lo[0]), float(hi[0])],
    "ap_ci": [float(lo[1]), float(hi[1])],
    "recall_ci": [float(lo[2]), float(hi[2])],
    "auc_se": float(boot[:, 0].std(ddof=1)),
    "diff_mean": float(diff.mean()),
    "diff_ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
    "diff_win_share": float((diff > 0).mean()),
}
log(f"bootstrap AUC CI {lo[0]:.4f}-{hi[0]:.4f}, diff {diff.mean():.4f}")

fig, ax = plt.subplots(figsize=(9.2, 2.9))
labels = ["ROC-AUC", "PR-AUC", "Recall (rain)"]
points = [metrics["test_auc"], metrics["test_ap"], metrics["recall"]]
for i, (label, point, l, h) in enumerate(zip(labels, points, lo, hi)):
    y = 2 - i
    ax.plot([l, h], [y, y], color=BLUE, lw=5, solid_capstyle="round", alpha=0.28)
    ax.scatter([point], [y], color=BLUE, s=55, zorder=5)
    ax.text(l - 0.006, y, f"{l:.3f}", ha="right", va="center", fontsize=9, color=MUTED)
    ax.text(h + 0.006, y, f"{h:.3f}", ha="left", va="center", fontsize=9, color=MUTED)
    ax.text(0.685, y + 0.22, label, ha="left", va="bottom", fontsize=9.5, color=INK)
ax.set_xlim(0.68, 0.93)
ax.set_ylim(-0.55, 2.75)
ax.set_yticks([])
ax.set_xlabel("Test metric (95% bootstrap interval)")
ax.grid(axis="x", color=GRID)
ax.tick_params(axis="y", length=0)
for spine in ["left", "right", "top"]:
    ax.spines[spine].set_visible(False)
save(fig, "bootstrap.svg")

# ---------------------------------------------------------------------------
# Per-station
# ---------------------------------------------------------------------------
res = X_test[["Location"]].assign(y=y_test.values, p=p_test, yhat=pred.astype(int))
rows = []
for loc, g in res.groupby("Location"):
    rows.append(
        {
            "Location": loc,
            "n": len(g),
            "rain_rate": g.y.mean(),
            "auc": roc_auc_score(g.y, g.p) if g.y.nunique() == 2 else np.nan,
            "recall": recall_score(g.y, g.yhat, zero_division=0),
        }
    )
per_loc = pd.DataFrame(rows).set_index("Location").sort_values("auc")
per_loc["no_sun"] = per_loc.index.isin(miss_loc.index[miss_loc["Sunshine"] == 1.0])
metrics["per_station"] = {
    "auc_min": float(per_loc.auc.min()),
    "auc_max": float(per_loc.auc.max()),
    "recall_min": float(per_loc.recall.min()),
    "recall_max": float(per_loc.recall.max()),
    "corr_rain_recall": float(per_loc[["rain_rate", "recall"]].corr().iloc[0, 1]),
}
no_sun_g = res[res.Location.isin(miss_loc.index[miss_loc["Sunshine"] == 1.0])]
sun_g = res[~res.Location.isin(miss_loc.index[miss_loc["Sunshine"] == 1.0])]
metrics["sun_groups"] = {
    "has_sun_auc": float(roc_auc_score(sun_g.y, sun_g.p)),
    "has_sun_recall": float(recall_score(sun_g.y, sun_g.yhat)),
    "no_sun_auc": float(roc_auc_score(no_sun_g.y, no_sun_g.p)),
    "no_sun_recall": float(recall_score(no_sun_g.y, no_sun_g.yhat)),
    "has_sun_n": int(len(sun_g)),
    "no_sun_n": int(len(no_sun_g)),
}
log(f"per-station AUC {per_loc.auc.min():.3f}-{per_loc.auc.max():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

ax = axes[0]
colors = [AMBER if v else BLUE for v in per_loc["no_sun"]]
ax.scatter(per_loc["auc"], np.arange(len(per_loc)), c=colors, s=30, zorder=3)
ax.axvline(metrics["test_auc"], color="#334155", ls="--", lw=1.1)
ax.text(
    metrics["test_auc"] + 0.004,
    len(per_loc) - 0.5,
    f"overall {metrics['test_auc']:.3f}",
    fontsize=8.5,
    color=MUTED,
)
ax.text(0.705, 47, "each dot = one station · sorted by AUC", fontsize=8.2, color=MUTED)
ax.set_yticks([])
ax.set_ylim(-2, len(per_loc) + 1)
ax.set_xlim(0.70, 0.99)
ax.set_xlabel("Test ROC-AUC")
ax.set_title("ROC-AUC by station", loc="left")
ax.grid(axis="x", color=GRID)
ax.tick_params(axis="y", length=0)
ax.legend(
    handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="none", markersize=7, label="has Sunshine"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=AMBER, markeredgecolor="none", markersize=7, label="no Sunshine sensor"),
    ],
    frameon=False,
    fontsize=8,
    loc="lower right",
)
panel_label(ax, "a")

ax = axes[1]
sns.regplot(
    data=per_loc,
    x="rain_rate",
    y="recall",
    scatter_kws={"s": 26, "color": BLUE, "alpha": 0.75, "edgecolor": "white"},
    line_kws={"color": AMBER, "lw": 1.6},
    ax=ax,
)
ax.set_xlabel("Station rain rate")
ax.set_ylabel("Recall (rain)")
ax.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
ax.yaxis.set_major_formatter(lambda y, pos: f"{y:.0%}")
ax.set_title(f"Wetter stations are easier · r = {metrics['per_station']['corr_rain_recall']:.2f}", loc="left")
ax.grid(color=GRID)
panel_label(ax, "b")

fig.tight_layout(w_pad=1.8)
save(fig, "stations.svg")

# Single-panel version for the robustness slide
with plt.rc_context(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    }
):
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    colors = [AMBER if v else BLUE for v in per_loc["no_sun"]]
    ax.scatter(per_loc["auc"], np.arange(len(per_loc)), c=colors, s=34, zorder=3)
    ax.axvline(metrics["test_auc"], color="#334155", ls="--", lw=1.1)
    ax.text(
        metrics["test_auc"] + 0.004,
        len(per_loc) - 0.6,
        f"overall {metrics['test_auc']:.3f}",
        fontsize=9.5,
        color=MUTED,
    )
    ax.text(0.705, 47, "49 stations · sorted by AUC", fontsize=9.5, color=MUTED)
    ax.set_yticks([])
    ax.set_ylim(-2, len(per_loc) + 1)
    ax.set_xlim(0.70, 0.99)
    ax.set_xlabel("Test ROC-AUC")
    ax.set_title("ROC-AUC by station", loc="left")
    ax.grid(axis="x", color=GRID)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="none", markersize=7, label="has Sunshine"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=AMBER, markeredgecolor="none", markersize=7, label="no Sunshine sensor"),
        ],
        frameon=False,
        fontsize=9,
        loc="lower right",
    )
    fig.tight_layout()
    save(fig, "stations_slide.svg")

# ---------------------------------------------------------------------------
# Metrics JSON
# ---------------------------------------------------------------------------
metrics["split"] = {
    "train_rows": int(len(train)),
    "val_rows": int(len(val)),
    "test_rows": int(len(test)),
    "train_start": str(train.Date.min().date()),
    "train_end": str(train.Date.max().date()),
    "val_start": str(val.Date.min().date()),
    "val_end": str(val.Date.max().date()),
    "test_start": str(test.Date.min().date()),
    "test_end": str(test.Date.max().date()),
    "rain_train": float(y_train.mean()),
    "rain_val": float(y_val.mean()),
    "rain_test": float(y_test.mean()),
}
metrics["raw_rows"] = int(len(data))
metrics["clean_rows"] = int(len(df))
metrics["stations"] = int(df.Location.nunique())
metrics["missing_share"] = {k: float(v) for k, v in missingness.head(6).items()}
metrics["station_missing_counts"] = counts
metrics["split_missing"] = {
    "sunshine": [float(v) for v in by_split["Sunshine"]],
    "evaporation": [float(v) for v in by_split["Evaporation"]],
}
metrics["per_station_table"] = per_loc.reset_index().round(4).to_dict(orient="records")

(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
log("wrote metrics.json")
log("done")

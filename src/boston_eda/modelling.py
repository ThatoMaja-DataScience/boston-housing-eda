"""
Baseline modelling for the Boston Housing data (the EDA's "next steps").

* 5-fold cross-validation (shuffled, fixed seed) so every model is scored on the same splits.
* Models: mean baseline -> Linear Regression -> Ridge with log-transformed skewed features
  -> Random Forest -> Gradient Boosting.
* The race-derived feature ``B`` is excluded by default; ``compare_with_b`` measures what it adds.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

TARGET = "MEDV"
EXCLUDED = ("B",)
SKEWED = ["CRIM", "ZN"]
SEED = 42
OUTPUT = os.environ.get("EDA_OUTPUT", "reports/figures/")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"


def features(df: pd.DataFrame, include_b: bool = False) -> list[str]:
    drop = {TARGET} | (set() if include_b else set(EXCLUDED))
    return [c for c in df.columns if c not in drop]


def build_models(cols: list[str]) -> dict:
    log_skewed = ColumnTransformer(
        [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), [c for c in SKEWED if c in cols])],
        remainder="passthrough",
    )
    return {
        "Mean baseline": DummyRegressor(),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge + log features": make_pipeline(log_skewed, StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
    }


def evaluate(df: pd.DataFrame, include_b: bool = False, folds: int = 5) -> pd.DataFrame:
    cols = features(df, include_b)
    X, y = df[cols], df[TARGET]
    cv = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    rows = []
    for name, model in build_models(cols).items():
        s = cross_validate(model, X, y, cv=cv,
                           scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"))
        rows.append({
            "model": name,
            "rmse": -s["test_neg_root_mean_squared_error"].mean(),
            "rmse_std": s["test_neg_root_mean_squared_error"].std(),
            "mae": -s["test_neg_mean_absolute_error"].mean(),
            "r2": s["test_r2"].mean(),
        })
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)


def compare_with_b(df: pd.DataFrame) -> pd.DataFrame:
    """Does the race-derived feature B actually improve accuracy?"""
    a = evaluate(df, include_b=False).set_index("model")[["rmse", "r2"]]
    b = evaluate(df, include_b=True).set_index("model")[["rmse", "r2"]]
    out = a.join(b, lsuffix="_without_B", rsuffix="_with_B")
    out["rmse_change"] = out["rmse_with_B"] - out["rmse_without_B"]
    return out.round(3)


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.set_axisbelow(True)


def plot_results(df: pd.DataFrame, results: pd.DataFrame) -> list[str]:
    os.makedirs(OUTPUT, exist_ok=True)
    saved = []

    # 1) Cross-validated RMSE by model
    r = results.sort_values("rmse", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = [BLUE if i == 0 else NEUTRAL for i in range(len(r))]
    ax.barh(r["model"], r["rmse"], xerr=r["rmse_std"], color=colors, height=0.6,
            error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3})
    for y, (v, r2) in enumerate(zip(r["rmse"], r["r2"])):
        ax.text(v + r["rmse_std"].iloc[y] + 0.15, y, f"{v:.2f}  (R² {r2:.2f})", va="center", fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("RMSE, $1,000s (5-fold CV, lower is better)", color=INK_2)
    ax.set_xlim(0, r["rmse"].max() * 1.35)
    lin = r.set_index("model").loc["Linear Regression", "rmse"]
    cut = 1 - r["rmse"].iloc[0] / lin
    _style(ax, f"{r['model'].iloc[0]} cuts error by {cut:.0%} vs linear regression")
    fig.tight_layout()
    p = os.path.join(OUTPUT, "07_model_comparison.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    saved.append(p)

    # 2) Predicted vs actual (out-of-fold) for the best model — shows the $50k cap
    best = r["model"].iloc[0]
    cols = features(df)
    model = build_models(cols)[best]
    pred = cross_val_predict(model, df[cols], df[TARGET], cv=KFold(5, shuffle=True, random_state=SEED))
    fig, ax = plt.subplots(figsize=(6.5, 6))
    capped = df[TARGET] >= 50
    ax.scatter(df.loc[~capped, TARGET], pred[~capped], s=18, color=BLUE, alpha=0.6, edgecolor="none", label="Homes")
    ax.scatter(df.loc[capped, TARGET], pred[capped], s=26, color=ORANGE, edgecolor="white", linewidth=1,
               label=f"Censored at $50k ({capped.sum()})")
    lim = [0, 52]
    ax.plot(lim, lim, color=INK_2, lw=1, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.grid(color=GRID)
    ax.set_xlabel("Actual MEDV ($1,000s)", color=INK_2)
    ax.set_ylabel("Predicted MEDV, out-of-fold ($1,000s)", color=INK_2)
    ax.legend(frameon=False, loc="upper left")
    _style(ax, f"{best}: predicted vs actual")
    fig.tight_layout()
    p = os.path.join(OUTPUT, "08_predicted_vs_actual.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    saved.append(p)

    # 3) Permutation importance on a held-out split
    X_tr, X_te, y_tr, y_te = train_test_split(df[cols], df[TARGET], test_size=0.25, random_state=SEED)
    rf = build_models(cols)["Random Forest"].fit(X_tr, y_tr)
    imp = permutation_importance(rf, X_te, y_te, n_repeats=20, random_state=SEED, n_jobs=-1)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(np.array(cols)[order], imp.importances_mean[order], xerr=imp.importances_std[order],
            color=BLUE, height=0.6, error_kw={"ecolor": INK_2, "elinewidth": 1})
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Drop in R² when the feature is shuffled (held-out set)", color=INK_2)
    top = np.array(cols)[order][::-1][:2]
    _style(ax, f"What drives price most: {top[0]} and {top[1]}")
    fig.tight_layout()
    p = os.path.join(OUTPUT, "09_permutation_importance.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    saved.append(p)
    return saved


def main(data_path: str = "data/boston_house_prices.csv") -> pd.DataFrame:
    df = pd.read_csv(data_path)
    df = df.fillna(df.median(numeric_only=True))  # same median imputation as the EDA
    results = evaluate(df)
    print("=" * 65)
    print(" SECTION 9 — BASELINE MODELLING (5-fold CV, B excluded)")
    print("=" * 65)
    print(results.round(3).to_string(index=False))
    print("\nEffect of adding the race-derived feature B:")
    print(compare_with_b(df).to_string())
    for p in plot_results(df, results):
        print(f"  → Saved: {p}")
    return results


if __name__ == "__main__":  # pragma: no cover
    main()

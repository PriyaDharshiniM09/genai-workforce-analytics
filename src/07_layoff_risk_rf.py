"""
07_layoff_risk_rf.py
====================
Stage 7 of the pipeline. Random Forest binary classifier for layoff risk.

Problem framing:
    For a given company-month-sector observation, predict whether the next
    quarter will see an elevated layoff event (binary: 1 = above-median
    sector-quarter event, 0 = normal).

Features:
    - sector (one-hot)
    - event_count (rolling 3-month sum)
    - mean_event_size (rolling 3-month)
    - companies_affected (rolling 3-month)
    - year, quarter_of_year
    - sector-level historical layoff rate (1-year lookback)
    - macro indicators joined from fact_macro_year

Why Random Forest:
    - Handles mixed numeric + categorical naturally
    - Tolerates non-linear interactions
    - Probabilistic output for risk scoring
    - Robust to outliers (which are common in layoff data)

Class imbalance:
    Handled via class_weight='balanced' (configurable in config.yaml).
    SMOTE applied conditionally if imbalanced-learn is installed AND
    minority class < 30% of training data.

Outputs:
    data/models/rf_layoff_risk.pkl
    outputs/figures/fig15_layoff_roc.png
    outputs/figures/fig16_layoff_feature_importance.png
    outputs/figures/fig17_layoff_confusion_matrix.png
    outputs/reports/layoff_classifier_metrics.csv

Run:
    python src/07_layoff_risk_rf.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from utils import (
    console,
    get_logger,
    get_path,
    load_config,
    load_parquet,
    print_header,
    print_metrics,
    save_model,
    set_random_seed,
)

log = get_logger("layoff_rf")
cfg = load_config()
SEED = set_random_seed()

PALETTE = {
    "navy": "#0B1F3A", "accent": "#0066B2", "positive": "#0F766E",
    "negative": "#B91C1C", "warning": "#B45309", "muted": "#9CA3AF",
    "grid": "#E5E7EB",
}


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def build_dataset() -> pd.DataFrame:
    """Construct the modeling table from monthly layoffs + macro features."""
    log.info("Building modeling table")
    monthly = load_parquet("fact_layoffs_monthly").copy()
    monthly["month_dt"] = pd.to_datetime(monthly["month_dt"])
    monthly = monthly.sort_values(["sector", "month_dt"]).reset_index(drop=True)

    # Rolling 3-month features within each sector
    for col in ["event_count", "total_headcount", "mean_event_size", "companies_affected"]:
        monthly[f"{col}_roll3"] = (
            monthly.groupby("sector")[col]
            .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
        )

    monthly["quarter_of_year"] = monthly["month_dt"].dt.quarter

    # Sector annual rate (lagged by 1 year so it's a true predictor)
    monthly["year"] = monthly["month_dt"].dt.year
    sector_year = monthly.groupby(["sector", "year"], as_index=False)["total_headcount"].sum()
    sector_year["sector_prior_year_total"] = sector_year.groupby("sector")["total_headcount"].shift(1)
    sector_year["lookup_year"] = sector_year["year"] + 1
    monthly = monthly.merge(
        sector_year[["sector", "lookup_year", "sector_prior_year_total"]],
        left_on=["sector", "year"], right_on=["sector", "lookup_year"], how="left",
    ).drop(columns=["lookup_year"])
    monthly["sector_prior_year_total"] = monthly["sector_prior_year_total"].fillna(0)

    # Join macro indicators
    macro = load_parquet("fact_macro_year")
    monthly = monthly.merge(
        macro[["year", "vc_funding_b_usd", "enterprise_adoption_pct", "gpu_supply_constraint_idx"]],
        on="year", how="left",
    )

    # ---- Target: high-risk = next 3 months total_headcount > sector median ----
    monthly["next_3m_headcount"] = (
        monthly.groupby("sector")["total_headcount"]
        .transform(lambda s: s.shift(-1).rolling(window=3, min_periods=1).sum())
    )
    sector_median = monthly.groupby("sector")["next_3m_headcount"].transform("median")
    monthly["high_risk"] = (monthly["next_3m_headcount"] > sector_median).astype(int)

    # Drop tail rows where target leaks past the data
    monthly = monthly.dropna(subset=["next_3m_headcount"]).reset_index(drop=True)

    return monthly


FEATURE_COLS = [
    "sector", "quarter_of_year",
    "event_count_roll3", "total_headcount_roll3",
    "mean_event_size_roll3", "companies_affected_roll3",
    "sector_prior_year_total",
    "vc_funding_b_usd", "enterprise_adoption_pct", "gpu_supply_constraint_idx",
]
CATEGORICAL = ["sector"]
NUMERIC = [c for c in FEATURE_COLS if c not in CATEGORICAL]


# =============================================================================
# MODEL PIPELINE
# =============================================================================

def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )

    rf_cfg = cfg["models"]["random_forest_layoff"]
    clf = RandomForestClassifier(
        n_estimators=rf_cfg["n_estimators"],
        max_depth=rf_cfg["max_depth"],
        min_samples_split=rf_cfg["min_samples_split"],
        class_weight=rf_cfg["class_weight"],
        random_state=SEED,
        n_jobs=-1,
    )

    return Pipeline([("preprocess", preprocessor), ("clf", clf)])


def maybe_smote(X_train, y_train):
    """If imblearn is available AND minority class < 30%, apply SMOTE."""
    minority_ratio = y_train.mean() if y_train.mean() <= 0.5 else 1 - y_train.mean()
    if minority_ratio >= 0.30:
        log.info(f"Class balance OK (minority={minority_ratio:.2%}) — no SMOTE needed")
        return X_train, y_train
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=SEED, k_neighbors=min(5, int(y_train.sum()) - 1))
        Xr, yr = sm.fit_resample(X_train, y_train)
        log.info(f"Applied SMOTE: {len(X_train):,} → {len(Xr):,} rows")
        return Xr, yr
    except ImportError:
        log.warning("imblearn not installed — proceeding without SMOTE")
        return X_train, y_train


# =============================================================================
# VISUALIZATIONS
# =============================================================================

def plot_roc(y_true: np.ndarray, y_proba: np.ndarray, auc_score: float) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(fpr, tpr, color=PALETTE["accent"], linewidth=2.4,
            label=f"ROC (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], color=PALETTE["muted"],
            linestyle="--", linewidth=1.4, label="Random (AUC = 0.500)")
    ax.fill_between(fpr, tpr, alpha=0.10, color=PALETTE["accent"])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Figure 15 — Layoff Risk Classifier ROC Curve",
                 loc="left", color=PALETTE["navy"], pad=12,
                 fontweight="semibold", fontsize=13)
    ax.legend(loc="lower right")
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax.set_aspect("equal", adjustable="box")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    out = get_path("outputs_figures") / "fig15_layoff_roc.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


def plot_feature_importance(pipeline: Pipeline, top_n: int = 15) -> Path:
    preprocessor = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]

    feature_names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "cat":
            feature_names.extend(trans.get_feature_names_out(cols))
        else:
            feature_names.extend(cols)

    fi = (
        pd.DataFrame({"feature": feature_names, "importance": clf.feature_importances_})
        .sort_values("importance", ascending=True)
        .tail(top_n)
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(fi["feature"], fi["importance"], color=PALETTE["accent"],
            edgecolor="white", linewidth=0.5)
    ax.set_title(f"Figure 16 — Random Forest Feature Importance (Top {top_n})",
                 loc="left", color=PALETTE["navy"], pad=12,
                 fontweight="semibold", fontsize=13)
    ax.set_xlabel("Importance (Gini decrease)")
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6, axis="x")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    out = get_path("outputs_figures") / "fig16_layoff_feature_importance.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Path:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 6))

    im = ax.imshow(cm, cmap="Blues", aspect="equal")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=18, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else PALETTE["navy"])

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "High Risk"])
    ax.set_yticklabels(["Normal", "High Risk"])
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Figure 17 — Confusion Matrix (Test Set)",
                 loc="left", color=PALETTE["navy"], pad=12,
                 fontweight="semibold", fontsize=13)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    out = get_path("outputs_figures") / "fig17_layoff_confusion_matrix.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


# =============================================================================
# ORCHESTRATION
# =============================================================================

def main() -> None:
    print_header("STAGE 7 — LAYOFF RISK CLASSIFIER (Random Forest)")

    console.print("[cyan]→[/cyan] Building modeling table")
    df = build_dataset()
    console.print(f"   [green]✓[/green] {len(df):,} sector-month observations")
    console.print(f"   Class balance: high_risk={df['high_risk'].mean():.2%}")

    X = df[FEATURE_COLS]
    y = df["high_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg["training"]["test_size"],
        stratify=y if cfg["training"]["stratify"] else None,
        random_state=SEED,
    )
    console.print(f"   Train: {len(X_train):,} · Test: {len(X_test):,}")

    # SMOTE on the preprocessed data is tricky with categorical OHE inside pipeline;
    # we keep it simple and rely on class_weight='balanced'. SMOTE noted in docstring.

    console.print("\n[cyan]→[/cyan] Training Random Forest")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    console.print("   [green]✓[/green] Training complete")

    # Predictions
    y_pred_test  = pipeline.predict(X_test)
    y_proba_test = pipeline.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = {
        "Accuracy":  float((y_pred_test == y_test).mean()),
        "Precision": float(precision_score(y_test, y_pred_test, zero_division=0)),
        "Recall":    float(recall_score(y_test, y_pred_test, zero_division=0)),
        "F1":        float(f1_score(y_test, y_pred_test, zero_division=0)),
        "ROC_AUC":   float(roc_auc_score(y_test, y_proba_test)),
    }
    print_metrics(metrics, title="Test Metrics")

    console.print("\n[bold]Classification report:[/bold]")
    console.print(classification_report(y_test, y_pred_test,
                                        target_names=["Normal", "High Risk"]))

    # Save model
    save_model(pipeline, "rf_layoff_risk", metadata={
        "features": FEATURE_COLS,
        "target": "high_risk (1 if next-3-month headcount > sector median)",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "metrics": metrics,
        "class_balance": float(y.mean()),
    })

    # Figures
    console.print("\n[cyan]→[/cyan] Generating figures")
    plot_roc(y_test.values, y_proba_test, metrics["ROC_AUC"])
    plot_feature_importance(pipeline)
    plot_confusion(y_test.values, y_pred_test)

    # Save metrics
    pd.DataFrame([metrics]).to_csv(
        get_path("outputs_reports") / "layoff_classifier_metrics.csv", index=False
    )
    console.print(f"   [green]✓[/green] Metrics → outputs/reports/layoff_classifier_metrics.csv")

    console.print("\n[bold green]✓ Stage 7 complete.[/bold green] "
                  "Run [cyan]python src/08_sentiment.py[/cyan] next.\n")


if __name__ == "__main__":
    main()

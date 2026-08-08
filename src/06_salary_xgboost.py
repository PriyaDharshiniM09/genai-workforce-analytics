"""
06_salary_xgboost.py
====================
Stage 6 of the pipeline. XGBoost regression to predict compensation given
respondent features (role, experience, country, skill set, employer size,
education). Powers the Career Pivot Simulator in the dashboard.

Inputs:
    stackoverflow_survey (respondent-level)

Features used:
    - role (one-hot encoded)
    - experience_years (numeric)
    - country (target encoded)
    - employer_size (ordinal)
    - education (one-hot)
    - skill flags (binary indicators for top skill categories)
    - has_genai_skill, has_mlops_skill, has_legacy_skill (engineered)
    - survey_year (numeric)

Target: log(salary_usd)  (log-transform for skewed compensation distribution)

Outputs:
    data/models/xgboost_salary.pkl
    data/models/xgboost_salary_preprocessor.pkl
    outputs/figures/fig13_salary_feature_importance.png
    outputs/figures/fig14_salary_predicted_vs_actual.png
    outputs/reports/salary_model_metrics.csv

Run:
    python src/06_salary_xgboost.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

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

log = get_logger("salary_xgb")
cfg = load_config()
SEED = set_random_seed()

PALETTE = {
    "navy": "#0B1F3A", "accent": "#0066B2", "positive": "#0F766E",
    "negative": "#B91C1C", "muted": "#9CA3AF", "grid": "#E5E7EB",
}


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

GENAI_TOKENS = {"llm", "gpt", "rag", "agentic", "langchain", "prompt engineering",
                "vector db", "multi-modal", "ai governance"}
MLOPS_TOKENS = {"mlops", "mlflow", "kubeflow", "airflow", "kubernetes", "docker"}
LEGACY_TOKENS = {"jquery", "perl", "flash", "as3", "vb6", "cobol"}
AI_ML_TOKENS = {"python", "pytorch", "tensorflow", "scikit-learn", "huggingface"}


def _has_any(skills_text: str, tokens: set[str]) -> int:
    if not isinstance(skills_text, str):
        return 0
    parts = {p.strip().lower() for p in skills_text.split(",")}
    return int(bool(parts & tokens))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the feature matrix from the raw survey data."""
    df = df.copy()

    # Skill-category flags
    df["has_genai"] = df["skills"].apply(lambda s: _has_any(s, GENAI_TOKENS))
    df["has_mlops"] = df["skills"].apply(lambda s: _has_any(s, MLOPS_TOKENS))
    df["has_legacy"] = df["skills"].apply(lambda s: _has_any(s, LEGACY_TOKENS))
    df["has_ai_ml"] = df["skills"].apply(lambda s: _has_any(s, AI_ML_TOKENS))

    # Employer size ordinal
    size_map = {"<50": 1, "50-500": 2, "500-5000": 3, "5000+": 4}
    df["employer_size_ord"] = df["employer_size"].map(size_map).fillna(2)

    # Country: lump rare categories
    top_countries = df["country"].value_counts().head(6).index.tolist()
    df["country"] = df["country"].where(df["country"].isin(top_countries), "Other")

    # Remote flag
    df["is_remote"] = (df.get("remote", pd.Series()) == "Remote").astype(int)

    # Target: log-transform
    df = df[df["salary_usd"].between(15_000, 800_000)].copy()
    df["log_salary"] = np.log(df["salary_usd"])

    return df


# =============================================================================
# MODEL PIPELINE
# =============================================================================

FEATURE_COLS = [
    "role", "experience_years", "country", "education", "survey_year",
    "employer_size_ord", "has_genai", "has_mlops", "has_legacy", "has_ai_ml",
    "is_remote",
]
CATEGORICAL = ["role", "country", "education"]
NUMERIC = [c for c in FEATURE_COLS if c not in CATEGORICAL]


def build_pipeline() -> Pipeline:
    """One-hot for categoricals, pass-through for numerics, XGBoost on top."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )

    xgb_cfg = cfg["models"]["xgboost_salary"]
    regressor = XGBRegressor(
        n_estimators=xgb_cfg["n_estimators"],
        max_depth=xgb_cfg["max_depth"],
        learning_rate=xgb_cfg["learning_rate"],
        subsample=xgb_cfg["subsample"],
        colsample_bytree=xgb_cfg["colsample_bytree"],
        objective=xgb_cfg["objective"],
        eval_metric=xgb_cfg["eval_metric"],
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )

    return Pipeline([("preprocess", preprocessor), ("model", regressor)])


# =============================================================================
# METRICS
# =============================================================================

def evaluate(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    """Compute metrics on both log and original (USD) scales."""
    y_true_usd = np.exp(y_true_log)
    y_pred_usd = np.exp(y_pred_log)
    return {
        "MAE_USD":        float(mean_absolute_error(y_true_usd, y_pred_usd)),
        "RMSE_USD":       float(np.sqrt(mean_squared_error(y_true_usd, y_pred_usd))),
        "MAPE_%":         float(mean_absolute_percentage_error(y_true_usd, y_pred_usd) * 100),
        "R2_log_space":   float(r2_score(y_true_log, y_pred_log)),
        "R2_USD_space":   float(r2_score(y_true_usd, y_pred_usd)),
    }


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_feature_importance(pipeline: Pipeline, top_n: int = 20) -> Path:
    """Bar chart of XGBoost feature importances (post one-hot)."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocess"]
    model: XGBRegressor = pipeline.named_steps["model"]

    # Get feature names after one-hot
    feature_names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "cat":
            feature_names.extend(trans.get_feature_names_out(cols))
        else:
            feature_names.extend(cols)

    importances = model.feature_importances_
    fi = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=True)
        .tail(top_n)
    )

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(fi["feature"], fi["importance"], color=PALETTE["accent"],
            edgecolor="white", linewidth=0.5)
    ax.set_title(f"Figure 13 — XGBoost Feature Importance (Top {top_n})",
                 loc="left", color=PALETTE["navy"], pad=12,
                 fontweight="semibold", fontsize=13)
    ax.set_xlabel("Importance (Gini gain)")
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6, axis="x")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    out = get_path("outputs_figures") / "fig13_salary_feature_importance.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


def plot_predicted_vs_actual(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> Path:
    y_true = np.exp(y_true_log) / 1000
    y_pred = np.exp(y_pred_log) / 1000

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true, y_pred, alpha=0.30, color=PALETTE["accent"], s=14,
               edgecolor="white", linewidth=0.3)

    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], color=PALETTE["negative"],
            linestyle="--", linewidth=1.6, label="Perfect prediction")

    ax.set_xlabel("Actual Salary (USD, thousands)")
    ax.set_ylabel("Predicted Salary (USD, thousands)")
    ax.set_title("Figure 14 — Predicted vs Actual Salary (test set)",
                 loc="left", color=PALETTE["navy"], pad=12,
                 fontweight="semibold", fontsize=13)
    ax.legend(loc="upper left")
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax.set_aspect("equal", adjustable="box")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    out = get_path("outputs_figures") / "fig14_salary_predicted_vs_actual.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


# =============================================================================
# ORCHESTRATION
# =============================================================================

def main() -> None:
    print_header("STAGE 6 — SALARY PREDICTION (XGBoost)")

    # ---- Load + engineer ----
    console.print("[cyan]→[/cyan] Loading and engineering features")
    df = load_parquet("stackoverflow_survey")
    df = engineer_features(df)
    df = df.dropna(subset=FEATURE_COLS + ["log_salary"])
    console.print(f"   [green]✓[/green] {len(df):,} respondents after cleaning")

    X = df[FEATURE_COLS]
    y = df["log_salary"]

    # ---- Train/test split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["training"]["test_size"], random_state=SEED,
    )
    console.print(f"   Train: {len(X_train):,} · Test: {len(X_test):,}")

    # ---- Fit ----
    console.print("\n[cyan]→[/cyan] Training XGBoost regressor")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    console.print("   [green]✓[/green] Training complete")

    # ---- Evaluate ----
    y_pred_train = pipeline.predict(X_train)
    y_pred_test  = pipeline.predict(X_test)
    train_metrics = evaluate(y_train.values, y_pred_train)
    test_metrics  = evaluate(y_test.values,  y_pred_test)

    print_metrics(train_metrics, title="Training Metrics")
    print_metrics(test_metrics,  title="Test Metrics")

    # ---- Cross-validation ----
    console.print("\n[cyan]→[/cyan] 5-fold cross-validation (R² on log-scale)")
    cv_scores = cross_val_score(
        pipeline, X, y,
        cv=KFold(n_splits=cfg["training"]["cv_folds"], shuffle=True, random_state=SEED),
        scoring="r2", n_jobs=-1,
    )
    console.print(f"   [green]✓[/green] CV R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ---- Save model ----
    save_model(pipeline, "xgboost_salary", metadata={
        "features": FEATURE_COLS,
        "target": "log(salary_usd)",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_metrics": test_metrics,
        "cv_r2_mean": float(cv_scores.mean()),
        "cv_r2_std": float(cv_scores.std()),
    })

    # ---- Visualize ----
    console.print("\n[cyan]→[/cyan] Generating figures")
    plot_feature_importance(pipeline)
    plot_predicted_vs_actual(y_test.values, y_pred_test)

    # ---- Save metrics CSV ----
    metrics_path = get_path("outputs_reports") / "salary_model_metrics.csv"
    pd.DataFrame([
        {"split": "train", **train_metrics},
        {"split": "test",  **test_metrics},
        {"split": "cv_mean", "R2_log_space": float(cv_scores.mean()),
         "R2_USD_space": np.nan, "MAE_USD": np.nan, "RMSE_USD": np.nan, "MAPE_%": np.nan},
    ]).to_csv(metrics_path, index=False)
    console.print(f"   [green]✓[/green] Metrics → {metrics_path}")

    console.print("\n[bold green]✓ Stage 6 complete.[/bold green] "
                  "Run [cyan]python src/07_layoff_risk_rf.py[/cyan] next.\n")


if __name__ == "__main__":
    main()

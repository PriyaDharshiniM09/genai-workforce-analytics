"""
05_forecast_prophet.py
======================
Stage 5 of the pipeline. Time-series forecasting using Meta's Prophet.

Two forecasts:
    1. Monthly tech layoffs — 24 months forward from latest observed month
    2. Skill prevalence (top 5 rising skills) — yearly trajectory through 2028

Outputs:
    data/models/prophet_layoffs.pkl
    data/models/prophet_skills_<skill>.pkl
    outputs/figures/fig11_layoff_forecast.png
    outputs/figures/fig12_skill_forecast.png
    outputs/reports/forecast_metrics.csv

Notes for viva:
    - Prophet decomposes series into trend + seasonality + holidays
    - We use yearly seasonality (no weekly/daily — monthly data)
    - Changepoint prior of 0.05 (default-ish; allows trend flexibility without overfitting)
    - Evaluation: MAE + MAPE on the last 6 months held out

Run:
    python src/05_forecast_prophet.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (
    console,
    get_logger,
    get_path,
    load_config,
    load_parquet,
    print_header,
    print_metrics,
    save_model,
)

# Suppress Prophet's noisy cmdstanpy logging
warnings.filterwarnings("ignore", category=FutureWarning)
import logging as _logging
_logging.getLogger("prophet").setLevel(_logging.WARNING)
_logging.getLogger("cmdstanpy").setLevel(_logging.WARNING)

log = get_logger("forecast")
cfg = load_config()

PALETTE = {
    "navy":     "#0B1F3A",
    "accent":   "#0066B2",
    "soft":     "#D6E4F2",
    "muted":    "#9CA3AF",
    "negative": "#B91C1C",
    "grid":     "#E5E7EB",
}

# Prophet model params from config
PROPHET_CFG = cfg["models"]["prophet"]
HORIZON = PROPHET_CFG["forecast_horizon_months"]


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, MAPE — the holy trinity of forecast evaluation."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else np.nan
    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape}


# =============================================================================
# FORECAST 1 — MONTHLY LAYOFFS
# =============================================================================

def forecast_layoffs() -> tuple[object, pd.DataFrame, dict]:
    """Fit Prophet on monthly layoff totals, forecast HORIZON months ahead."""
    from prophet import Prophet

    log.info("Forecasting monthly layoffs")
    monthly = load_parquet("fact_layoffs_monthly")
    series = (
        monthly.groupby("month_dt", as_index=False)["total_headcount"].sum()
        .rename(columns={"month_dt": "ds", "total_headcount": "y"})
        .sort_values("ds")
    )

    # Hold out last 6 months for evaluation
    cutoff = series["ds"].max() - pd.DateOffset(months=6)
    train = series[series["ds"] <= cutoff].copy()
    test  = series[series["ds"] >  cutoff].copy()

    model = Prophet(
        yearly_seasonality=PROPHET_CFG["yearly_seasonality"],
        weekly_seasonality=PROPHET_CFG["weekly_seasonality"],
        daily_seasonality=PROPHET_CFG["daily_seasonality"],
        changepoint_prior_scale=PROPHET_CFG["changepoint_prior_scale"],
        interval_width=0.85,
    )
    model.fit(train)

    # Evaluate on held-out
    future_test = test[["ds"]]
    pred_test = model.predict(future_test)
    metrics = compute_metrics(test["y"].values, pred_test["yhat"].clip(0).values)

    # Refit on full data for production forecast
    full_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=PROPHET_CFG["changepoint_prior_scale"],
        interval_width=0.85,
    )
    full_model.fit(series)

    # Forward forecast
    future = full_model.make_future_dataframe(periods=HORIZON, freq="MS")
    forecast = full_model.predict(future)
    forecast[["yhat", "yhat_lower", "yhat_upper"]] = forecast[
        ["yhat", "yhat_lower", "yhat_upper"]
    ].clip(lower=0)

    save_model(full_model, "prophet_layoffs", metadata={
        "horizon_months": HORIZON,
        "training_rows": int(len(series)),
        "holdout_metrics": metrics,
        "changepoint_prior_scale": PROPHET_CFG["changepoint_prior_scale"],
    })

    return full_model, forecast, metrics


def plot_layoff_forecast(forecast: pd.DataFrame, actual: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5))

    cutoff = actual["ds"].max()
    hist = forecast[forecast["ds"] <= cutoff]
    future = forecast[forecast["ds"] > cutoff]

    # Actual
    ax.plot(actual["ds"], actual["y"], "o-", color=PALETTE["navy"],
            markersize=4, linewidth=1.4, label="Actual", alpha=0.9)

    # Historical fit
    ax.plot(hist["ds"], hist["yhat"], color=PALETTE["accent"],
            linewidth=1.6, label="Model fit", alpha=0.85)

    # Forecast
    ax.plot(future["ds"], future["yhat"], color=PALETTE["accent"],
            linewidth=2.2, linestyle="--", label="Forecast")

    # CI band
    ax.fill_between(future["ds"], future["yhat_lower"], future["yhat_upper"],
                    color=PALETTE["accent"], alpha=0.15, label="85% Confidence")

    # Cutoff marker
    ax.axvline(cutoff, color=PALETTE["muted"], linestyle=":",
               linewidth=1, alpha=0.7)
    ax.text(cutoff, ax.get_ylim()[1] * 0.95, "  forecast →",
            fontsize=9, color=PALETTE["muted"], fontweight="semibold")

    ax.set_title("Figure 11 — Monthly Layoff Forecast (Prophet, 24-month horizon)",
                 loc="left", color=PALETTE["navy"], pad=12,
                 fontweight="semibold", fontsize=13)
    ax.set_ylabel("Employees Affected per Month")
    ax.set_xlabel("Month")
    ax.legend(loc="upper right")
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    fig.autofmt_xdate()
    fig.text(0.01, -0.04,
             "Model: Prophet · yearly seasonality · 85% CI · trained on cleaned Layoffs.fyi data",
             fontsize=8, color=PALETTE["muted"], style="italic")

    out = get_path("outputs_figures") / "fig11_layoff_forecast.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


# =============================================================================
# FORECAST 2 — SKILL PREVALENCE
# =============================================================================

def forecast_skills(top_n: int = 5) -> tuple[dict, dict]:
    """
    Fit a Prophet model per top rising skill and forecast 2026-2028 prevalence.
    Returns dict of {skill: model} and {skill: forecast_df}.
    """
    from prophet import Prophet

    log.info(f"Forecasting top {top_n} rising skills")
    df = load_parquet("fact_skill_evolution")

    if df.empty:
        log.warning("No skill evolution data — skipping skill forecasts")
        return {}, {}

    rising = df[df["trend"] == "Rising"]
    if rising.empty:
        log.warning("No skills classified as Rising — skipping")
        return {}, {}

    # Top N by latest-year prevalence
    latest = rising["year"].max()
    top_skills = (
        rising[rising["year"] == latest]
        .nlargest(top_n, "prevalence_pct")["skill"].tolist()
    )

    models, forecasts = {}, {}
    for skill in top_skills:
        ts = (
            rising[rising["skill"] == skill]
            .groupby("year", as_index=False)["prevalence_pct"].mean()
            .rename(columns={"year": "ds", "prevalence_pct": "y"})
            .assign(ds=lambda d: pd.to_datetime(d["ds"], format="%Y"))
            .sort_values("ds")
        )

        if len(ts) < 3:
            log.warning(f"Too few points for '{skill}' ({len(ts)} years) — skipping")
            continue

        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            interval_width=0.80,
        )
        model.fit(ts)
        future = model.make_future_dataframe(periods=3, freq="YS")
        forecast = model.predict(future)
        forecast["yhat"] = forecast["yhat"].clip(0, 100)
        forecast["yhat_lower"] = forecast["yhat_lower"].clip(0, 100)
        forecast["yhat_upper"] = forecast["yhat_upper"].clip(0, 100)

        models[skill] = model
        forecasts[skill] = forecast
        save_model(model, f"prophet_skill_{skill.replace(' ', '_').lower()}",
                   metadata={"skill": skill, "training_points": int(len(ts))})

    return models, forecasts


def plot_skill_forecast(forecasts: dict, actuals: pd.DataFrame) -> Path:
    if not forecasts:
        return None

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(forecasts)))

    for (skill, fc), color in zip(forecasts.items(), colors):
        ts = (
            actuals[actuals["skill"] == skill]
            .groupby("year", as_index=False)["prevalence_pct"].mean()
        )
        ts["year"] = pd.to_datetime(ts["year"], format="%Y")

        ax.plot(ts["year"], ts["prevalence_pct"], "o", color=color,
                markersize=7, label=f"{skill} (actual)", markeredgecolor="white",
                markeredgewidth=1)
        ax.plot(fc["ds"], fc["yhat"], color=color, linewidth=2, alpha=0.75)
        ax.fill_between(fc["ds"], fc["yhat_lower"], fc["yhat_upper"],
                        color=color, alpha=0.10)

    cutoff = actuals["year"].max()
    cutoff_dt = pd.to_datetime(cutoff, format="%Y")
    ax.axvline(cutoff_dt, color=PALETTE["muted"], linestyle=":", linewidth=1)
    ax.text(cutoff_dt, ax.get_ylim()[1] * 0.95, "  forecast →",
            fontsize=9, color=PALETTE["muted"], fontweight="semibold")

    ax.set_title("Figure 12 — Rising Skill Prevalence Forecast (2026–2028)",
                 loc="left", color=PALETTE["navy"], pad=12,
                 fontweight="semibold", fontsize=13)
    ax.set_ylabel("Prevalence in Job Postings (%)")
    ax.set_xlabel("Year")
    ax.legend(loc="upper left", ncol=1, frameon=False, fontsize=9)
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_ylim(0, 100)

    out = get_path("outputs_figures") / "fig12_skill_forecast.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


# =============================================================================
# ORCHESTRATION
# =============================================================================

def main() -> None:
    print_header("STAGE 5 — TIME-SERIES FORECASTING (PROPHET)")

    # ---- 1. Layoffs ----
    console.print("[cyan]→[/cyan] Forecasting monthly layoffs (24-month horizon)")
    try:
        _, layoff_forecast, metrics = forecast_layoffs()
        actual = (
            load_parquet("fact_layoffs_monthly")
            .groupby("month_dt", as_index=False)["total_headcount"].sum()
            .rename(columns={"month_dt": "ds", "total_headcount": "y"})
        )
        plot_layoff_forecast(layoff_forecast, actual)
        print_metrics(metrics, title="Layoff Forecast — Hold-out Metrics")
    except Exception as e:
        log.exception(f"Layoff forecast failed: {e}")
        console.print(f"   [red]✗ failed: {e}[/red]")

    # ---- 2. Skills ----
    console.print("\n[cyan]→[/cyan] Forecasting top 5 rising skills")
    try:
        _, skill_forecasts = forecast_skills(top_n=5)
        if skill_forecasts:
            actuals = load_parquet("fact_skill_evolution")
            actuals = actuals[actuals["trend"] == "Rising"]
            plot_skill_forecast(skill_forecasts, actuals)
            console.print(f"   [green]✓[/green] Fit {len(skill_forecasts)} skill models")
    except Exception as e:
        log.exception(f"Skill forecast failed: {e}")
        console.print(f"   [red]✗ failed: {e}[/red]")

    # ---- 3. Save metrics ----
    metrics_path = get_path("outputs_reports") / "forecast_metrics.csv"
    try:
        pd.DataFrame([{
            "model": "prophet_layoffs",
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "MAPE_%": metrics["MAPE_%"],
            "horizon_months": HORIZON,
        }]).to_csv(metrics_path, index=False)
        console.print(f"\n   [green]✓[/green] Metrics → {metrics_path}")
    except (NameError, Exception):
        pass

    console.print("\n[bold green]✓ Stage 5 complete.[/bold green] "
                  "Run [cyan]python src/06_salary_xgboost.py[/cyan] next.\n")


if __name__ == "__main__":
    main()

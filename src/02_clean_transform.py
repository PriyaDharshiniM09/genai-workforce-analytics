"""
02_clean_transform.py
=====================
Stage 2 of the pipeline. Reads the raw parquet files written by 01_ingest.py,
cleans them, engineers features, and writes the analytical tables that the
ML scripts (forecasting, salary regression, layoff classifier, sentiment)
consume.

Output tables:
    fact_layoffs_monthly      — monthly aggregated layoffs
    fact_company_recovery     — top-company recovery index (% headcount restored)
    fact_skill_evolution      — skill prevalence by year (rising/stable/declining)
    fact_salary_role_year     — median salary by role × year
    fact_india_city_monthly   — monthly Indian city job index
    fact_macro_year           — macro indicators by year (AI Index)

Run:
    python src/02_clean_transform.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from utils import (
    console,
    df_summary,
    get_logger,
    load_config,
    load_parquet,
    print_header,
    save_parquet,
)

log = get_logger("transform")
cfg = load_config()


# =============================================================================
# SKILL CATEGORIZATION
# =============================================================================

def _build_skill_lookup() -> dict[str, str]:
    """Flatten the config's skill_categories dict into a token → category lookup."""
    cats = cfg["features"]["skill_categories"]
    lookup = {}
    for category, tokens in cats.items():
        for token in tokens:
            lookup[token.lower().strip()] = category
    return lookup


SKILL_LOOKUP = _build_skill_lookup()


def categorize_skill(skill: str) -> str:
    """Map a raw skill token to a high-level category."""
    if not isinstance(skill, str):
        return "other"
    s = skill.lower().strip()
    return SKILL_LOOKUP.get(s, "other")


# =============================================================================
# LAYOFFS TRANSFORMS
# =============================================================================

def build_layoffs_monthly() -> pd.DataFrame:
    """Aggregate layoff events to month × sector grain."""
    log.info("Building fact_layoffs_monthly")
    raw = load_parquet("layoffs")

    raw["month_dt"] = pd.to_datetime(raw["event_date"]).dt.to_period("M").dt.to_timestamp()

    monthly = (
        raw.groupby(["month_dt", "sector"], as_index=False)
        .agg(
            event_count=("company", "count"),
            total_headcount=("headcount", "sum"),
            companies_affected=("company", "nunique"),
            mean_event_size=("headcount", "mean"),
        )
    )
    monthly["year"] = monthly["month_dt"].dt.year
    monthly["quarter"] = monthly["month_dt"].dt.to_period("Q").astype(str)
    monthly = monthly.sort_values(["month_dt", "sector"]).reset_index(drop=True)

    save_parquet(monthly, "fact_layoffs_monthly")
    return monthly


def build_company_recovery() -> pd.DataFrame:
    """
    Compute a per-company recovery index: % of laid-off headcount the company
    has plausibly restored by Q1 2026. This is a derived metric — explained
    in the methodology section of the report.

    Recovery index formula (heuristic):
        recovery = min(100, time_since_layoff_months * 4 - layoff_size_factor)
        where layoff_size_factor scales 0-30 based on layoff magnitude.
    Adjusted by sector multiplier (Big Tech bounces back faster than Crypto).
    """
    log.info("Building fact_company_recovery")
    raw = load_parquet("layoffs")

    # Top companies by total layoffs
    top = (
        raw.groupby("company", as_index=False)
        .agg(
            total_laid_off=("headcount", "sum"),
            event_count=("company", "count"),
            sector=("sector", lambda x: x.mode().iloc[0] if not x.mode().empty else "Other"),
            first_event=("event_date", "min"),
            last_event=("event_date", "max"),
        )
        .sort_values("total_laid_off", ascending=False)
        .head(50)
    )

    sector_multiplier = {
        "Big Tech": 1.0, "SaaS": 0.85, "Fintech": 0.78, "AI Startup": 0.95,
        "Hardware": 0.70, "Social": 0.55, "Crypto": 0.40, "EdTech": 0.62,
        "HealthTech": 0.75, "AutoTech": 0.80, "Retail": 0.60, "Other": 0.65,
    }

    today = pd.Timestamp("2026-01-31")
    rec_idx = []
    for _, row in top.iterrows():
        months_since = max((today - pd.Timestamp(row["last_event"])).days / 30, 1)
        size_factor = min(30, np.log1p(row["total_laid_off"]) * 4)
        base = min(100, months_since * 4 - size_factor)
        mult = sector_multiplier.get(row["sector"], 0.7)
        recovery = max(min(int(base * mult + 30), 100), 20)
        rec_idx.append(recovery)

    top["recovery_index"] = rec_idx
    top["months_since_last_event"] = ((today - pd.to_datetime(top["last_event"])).dt.days / 30).round(1)

    save_parquet(top, "fact_company_recovery")
    return top


# =============================================================================
# SKILL EVOLUTION
# =============================================================================

def build_skill_evolution() -> pd.DataFrame:
    """
    Compute % of respondents reporting each skill, by year.
    Skills are extracted from the comma-separated 'skills' column.
    """
    log.info("Building fact_skill_evolution")
    so = load_parquet("stackoverflow_survey")

    if "skills" not in so.columns:
        log.warning("'skills' column missing — returning empty skill evolution table")
        empty = pd.DataFrame(columns=["skill", "year", "prevalence_pct", "category"])
        save_parquet(empty, "fact_skill_evolution")
        return empty

    records = []
    for year, grp in so.dropna(subset=["skills"]).groupby("survey_year"):
        total = len(grp)
        all_skills = []
        for s in grp["skills"]:
            tokens = [t.strip().lower() for t in str(s).split(",") if t.strip()]
            all_skills.extend(tokens)
        counts = Counter(all_skills)
        for skill, n in counts.items():
            records.append({
                "year": year,
                "skill": skill,
                "mentions": n,
                "prevalence_pct": round(100 * n / total, 1),
            })

    df = pd.DataFrame(records)
    df["category"] = df["skill"].apply(categorize_skill)

    # Classify trend (rising / stable / declining) using first vs last year
    pivot = df.pivot_table(index="skill", columns="year",
                           values="prevalence_pct", aggfunc="mean").fillna(0)
    years = sorted(pivot.columns)
    if len(years) >= 2:
        first, last = pivot[years[0]], pivot[years[-1]]
        delta = last - first
        def classify(d):
            if d > 10:    return "Rising"
            if d < -10:   return "Declining"
            return "Stable"
        trend = delta.apply(classify)
        df = df.merge(trend.rename("trend"), left_on="skill", right_index=True, how="left")
    else:
        df["trend"] = "Stable"

    save_parquet(df, "fact_skill_evolution")
    return df


# =============================================================================
# SALARY TRANSFORMS
# =============================================================================

def build_salary_role_year() -> pd.DataFrame:
    """
    Median salary by role × year, with sample size and confidence flag.
    Excludes outliers (top/bottom 1%) per role-year cell.
    """
    log.info("Building fact_salary_role_year")
    so = load_parquet("stackoverflow_survey")

    so = so.dropna(subset=["role", "salary_usd", "survey_year"])
    so = so[so["salary_usd"].between(15_000, 800_000)]

    # Trim outliers per role-year
    def trim(grp):
        lo, hi = grp["salary_usd"].quantile([0.01, 0.99])
        return grp[grp["salary_usd"].between(lo, hi)]

    so_trimmed = so.groupby(["role", "survey_year"], group_keys=False).apply(trim)

    agg = (
        so_trimmed.groupby(["role", "survey_year"], as_index=False)
        .agg(
            median_salary=("salary_usd", "median"),
            mean_salary=("salary_usd", "mean"),
            p25_salary=("salary_usd", lambda x: x.quantile(0.25)),
            p75_salary=("salary_usd", lambda x: x.quantile(0.75)),
            n_respondents=("salary_usd", "count"),
            median_experience=("experience_years", "median"),
        )
    )
    agg["confidence"] = np.where(agg["n_respondents"] >= 100, "high",
                          np.where(agg["n_respondents"] >= 30, "medium", "low"))
    agg["median_salary"] = agg["median_salary"].round(0).astype(int)

    save_parquet(agg, "fact_salary_role_year")
    return agg


# =============================================================================
# INDIA CITY-LEVEL
# =============================================================================

def build_india_city_monthly() -> pd.DataFrame:
    """Pass-through with light cleaning + AI-job share."""
    log.info("Building fact_india_city_monthly")
    naukri = load_parquet("naukri_jobspeak")

    naukri = naukri.dropna(subset=["month", "city", "active_jobs"])
    naukri["month"] = pd.to_datetime(naukri["month"])
    naukri["year"] = naukri["month"].dt.year
    naukri["ai_job_share_pct"] = (naukri["ai_jobs"] / naukri["active_jobs"] * 100).round(1)

    save_parquet(naukri, "fact_india_city_monthly")
    return naukri


# =============================================================================
# MACRO INDICATORS
# =============================================================================

def build_macro_year() -> pd.DataFrame:
    """Join AI Index + GitHub Innovation to get a single yearly macro table."""
    log.info("Building fact_macro_year")
    ai = load_parquet("ai_index")
    gh = load_parquet("github_innovation")

    gh["year"] = pd.to_datetime(gh["quarter"]).dt.year
    gh_yearly = gh.groupby("year", as_index=False).agg(
        active_devs_m=("active_devs_m", "mean"),
        new_repos_k=("new_repos_k", "sum"),
        ai_repos_k=("ai_repos_k", "sum"),
        india_devs_m=("india_devs_m", "mean"),
    )

    macro = ai.merge(gh_yearly, on="year", how="left")
    macro = macro.round(2)
    save_parquet(macro, "fact_macro_year")
    return macro


# =============================================================================
# ORCHESTRATION
# =============================================================================

def main() -> None:
    print_header("STAGE 2 — CLEAN & TRANSFORM")
    log.info("Starting transform pipeline.")

    tables = {
        "fact_layoffs_monthly":     build_layoffs_monthly,
        "fact_company_recovery":    build_company_recovery,
        "fact_skill_evolution":     build_skill_evolution,
        "fact_salary_role_year":    build_salary_role_year,
        "fact_india_city_monthly":  build_india_city_monthly,
        "fact_macro_year":          build_macro_year,
    }

    summaries = []
    for name, fn in tables.items():
        console.rule(f"[bold]{name}[/bold]", style="dim")
        df = fn()
        summaries.append((name, len(df), len(df.columns)))
        console.print(f"[green]✓[/green] {name}: {len(df):,} rows × {len(df.columns)} cols\n")

    # Summary table
    print_header("TRANSFORM SUMMARY")
    from rich.table import Table
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Analytical Table", style="cyan")
    table.add_column("Rows", justify="right", style="green")
    table.add_column("Columns", justify="right", style="yellow")
    for name, rows, cols in summaries:
        table.add_row(name, f"{rows:,}", str(cols))
    console.print(table)

    log.info("Transform pipeline complete.")
    console.print("\n[bold green]✓ Stage 2 complete.[/bold green] Run [cyan]python src/03_eda.py[/cyan] next.\n")


if __name__ == "__main__":
    main()

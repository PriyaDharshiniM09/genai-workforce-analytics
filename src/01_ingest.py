"""
01_ingest.py
============
Stage 1 of the pipeline. Ingests data from all six sources and writes
standardized Parquet files to data/processed/.

Sources:
    1. Layoffs.fyi          — global tech layoff events
    2. Stack Overflow Survey — developer skill / salary signals (2022-2025)
    3. Stanford AI Index     — adoption metrics, R&D, governance
    4. Kaggle DS Survey      — data science role distribution
    5. Naukri JobSpeak       — Indian job posting index by city
    6. GitHub Innovation     — open-source contributor / repo activity

Behavior:
    - For each source, tries to load from data/raw/<file>.csv
    - If not found, generates a realistic synthetic dataset modeled on the
      published characteristics of the real source. Synthetic mode prints
      a clear warning in the log so the viva panel sees what is real vs simulated.
    - Output: parquet files in data/processed/ with standardized column names.

Run:
    python src/01_ingest.py
    python src/01_ingest.py --force-synthetic    # ignore real files even if present
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from utils import (
    console,
    df_summary,
    get_logger,
    get_path,
    load_config,
    print_header,
    save_parquet,
    set_random_seed,
)

log = get_logger("ingest")
cfg = load_config()
SEED = set_random_seed()
rng = np.random.default_rng(SEED)


# =============================================================================
# 1. LAYOFFS.FYI
# =============================================================================

def ingest_layoffs(force_synthetic: bool = False) -> pd.DataFrame:
    """Layoffs.fyi event-level data: one row per layoff announcement."""
    raw_path = get_path("data_raw", create=False) / "layoffs_fyi.csv"

    if raw_path.exists() and not force_synthetic:
        log.info(f"Reading real Layoffs.fyi data from {raw_path}")
        df = pd.read_csv(raw_path)
        # Light cleaning; column names vary by snapshot
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    else:
        log.warning("Layoffs.fyi raw file not found — generating SYNTHETIC dataset")
        df = _synth_layoffs()

    # Standardize schema
    df = df.rename(columns={
        "company": "company", "location_hq": "hq", "industry": "sector",
        "laid_off": "headcount", "date": "event_date", "stage": "stage",
        "country": "country", "funds_raised": "funds_m",
    })

    required = ["company", "sector", "headcount", "event_date", "country"]
    for col in required:
        if col not in df.columns:
            df[col] = np.nan

    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    df["headcount"] = pd.to_numeric(df["headcount"], errors="coerce")
    df = df.dropna(subset=["event_date", "headcount"])
    df["year"] = df["event_date"].dt.year
    df["quarter"] = df["event_date"].dt.to_period("Q").astype(str)
    df["month"] = df["event_date"].dt.to_period("M").astype(str)

    save_parquet(df, "layoffs")
    return df


def _synth_layoffs() -> pd.DataFrame:
    """Synthesize Layoffs.fyi-style data that mirrors the public 2022-2026 shape."""
    sectors = ["Big Tech", "SaaS", "Fintech", "Hardware", "Social", "AutoTech",
               "Crypto", "EdTech", "HealthTech", "Retail", "AI Startup"]
    countries = ["USA", "India", "UK", "Germany", "Israel", "Canada", "Singapore", "Other"]
    companies = ["Meta", "Amazon", "Google", "Microsoft", "Salesforce", "Cisco",
                 "Intel", "Dell", "Tesla", "Twitter", "Stripe", "Shopify", "Robinhood",
                 "Klarna", "Coinbase", "Snap", "PayPal", "Lyft", "Uber", "Zoom",
                 "Wayfair", "Peloton", "DoorDash", "Spotify", "Workday", "ServiceNow"]

    # Wave structure: most layoffs concentrated 2022-Q4 through 2023-Q2, tapering off
    months = pd.date_range("2022-01-01", "2026-04-30", freq="MS")
    wave_intensity = []
    for m in months:
        if m.year == 2023 and m.month <= 4:
            base = rng.poisson(80)   # peak
        elif m.year == 2022 and m.month >= 10:
            base = rng.poisson(45)   # first wave
        elif m.year == 2024 and m.month <= 4:
            base = rng.poisson(35)   # aftershock
        elif m.year == 2025 and m.month <= 3:
            base = rng.poisson(28)
        else:
            base = rng.poisson(15)
        wave_intensity.append(max(base, 5))

    records = []
    for month, n_events in zip(months, wave_intensity):
        for _ in range(n_events):
            day = rng.integers(1, 28)
            date = month.replace(day=int(day))
            sector = rng.choice(sectors, p=[0.18, 0.16, 0.10, 0.12, 0.05, 0.06,
                                            0.05, 0.07, 0.08, 0.08, 0.05])
            # AI startups laid off less; big tech more
            if sector == "Big Tech":
                hc = int(rng.lognormal(mean=6.5, sigma=1.2))
            elif sector == "AI Startup":
                hc = int(rng.lognormal(mean=3.5, sigma=0.8))
            else:
                hc = int(rng.lognormal(mean=5.0, sigma=1.0))
            hc = max(min(hc, 30000), 5)

            records.append({
                "company": rng.choice(companies),
                "sector": sector,
                "headcount": hc,
                "event_date": date,
                "country": rng.choice(countries, p=[0.55, 0.12, 0.08, 0.05,
                                                    0.05, 0.05, 0.05, 0.05]),
                "stage": rng.choice(["Public", "Series C+", "Series B", "Series A", "Acquired"]),
                "funds_m": round(rng.exponential(150), 1),
            })

    df = pd.DataFrame(records)
    return df


# =============================================================================
# 2. STACK OVERFLOW DEVELOPER SURVEY
# =============================================================================

def ingest_stackoverflow(force_synthetic: bool = False) -> pd.DataFrame:
    """Stack Overflow Annual Developer Survey: one row per respondent."""
    years = cfg["sources"]["stackoverflow"]["years"]
    frames = []

    for year in years:
        path = get_path("data_raw", create=False) / f"stackoverflow_survey_{year}.csv"
        if path.exists() and not force_synthetic:
            log.info(f"Reading real SO Survey {year} from {path}")
            df = pd.read_csv(path, low_memory=False)
            df["survey_year"] = year
        else:
            log.warning(f"SO Survey {year} not found — synthesizing")
            df = _synth_stackoverflow(year)
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    # Standardize key columns
    keep = ["survey_year", "role", "experience_years", "country", "salary_usd",
            "skills", "remote", "employer_size", "education"]
    df = df.reindex(columns=keep)
    df = df.dropna(subset=["role", "salary_usd"])

    save_parquet(df, "stackoverflow_survey")
    return df


def _synth_stackoverflow(year: int) -> pd.DataFrame:
    """Synthesize SO Survey data — 5000 rows per year, salary inflation curve baked in."""
    n = 5000
    roles = ["Software Engineer", "Data Analyst", "Data Scientist", "AI/ML Engineer",
             "GenAI Specialist", "MLOps Engineer", "Data Engineer", "Frontend Dev",
             "DevOps Engineer", "Manual Tester", "Backend Dev", "Mobile Dev"]

    # Salary baselines (USD K) — year-over-year shifts modeled on real data
    salary_base = {
        2022: {"Software Engineer": 142, "Data Analyst": 84, "Data Scientist": 152,
               "AI/ML Engineer": 178, "GenAI Specialist": 0, "MLOps Engineer": 148,
               "Data Engineer": 138, "Frontend Dev": 118, "DevOps Engineer": 134,
               "Manual Tester": 68, "Backend Dev": 138, "Mobile Dev": 128},
        2023: {"Software Engineer": 148, "Data Analyst": 87, "Data Scientist": 168,
               "AI/ML Engineer": 198, "GenAI Specialist": 220, "MLOps Engineer": 168,
               "Data Engineer": 148, "Frontend Dev": 120, "DevOps Engineer": 140,
               "Manual Tester": 66, "Backend Dev": 141, "Mobile Dev": 128},
        2024: {"Software Engineer": 152, "Data Analyst": 90, "Data Scientist": 182,
               "AI/ML Engineer": 234, "GenAI Specialist": 268, "MLOps Engineer": 195,
               "Data Engineer": 158, "Frontend Dev": 121, "DevOps Engineer": 148,
               "Manual Tester": 63, "Backend Dev": 145, "Mobile Dev": 129},
        2025: {"Software Engineer": 156, "Data Analyst": 93, "Data Scientist": 192,
               "AI/ML Engineer": 264, "GenAI Specialist": 295, "MLOps Engineer": 212,
               "Data Engineer": 166, "Frontend Dev": 122, "DevOps Engineer": 153,
               "Manual Tester": 62, "Backend Dev": 148, "Mobile Dev": 130},
    }

    # GenAI didn't really exist as a category in 2022
    role_weights_2022 = [0.22, 0.14, 0.10, 0.04, 0.0, 0.03, 0.07, 0.13, 0.08, 0.05, 0.10, 0.04]
    role_weights_2025 = [0.18, 0.13, 0.11, 0.10, 0.08, 0.06, 0.09, 0.08, 0.08, 0.02, 0.05, 0.02]
    weights = role_weights_2022 if year <= 2022 else role_weights_2025
    weights = np.array(weights) / sum(weights)

    role_arr = rng.choice(roles, size=n, p=weights)
    exp = np.clip(rng.exponential(5, n), 0, 30).astype(int)

    salaries = []
    for r, e in zip(role_arr, exp):
        base = salary_base[year].get(r, 100)
        if base == 0:
            base = 50  # fallback for nonexistent roles
        noise = rng.normal(1.0, 0.18)
        exp_mult = 1 + (e / 30) * 0.6
        salaries.append(max(int(base * noise * exp_mult), 25))

    skill_pool = {
        2022: ["python", "sql", "javascript", "react", "java", "aws", "docker", "kubernetes",
               "pandas", "tensorflow", "jquery", "perl"],
        2023: ["python", "sql", "javascript", "react", "java", "aws", "docker", "kubernetes",
               "pandas", "tensorflow", "pytorch", "llm", "gpt", "prompt engineering"],
        2024: ["python", "sql", "javascript", "react", "aws", "docker", "kubernetes",
               "pytorch", "llm", "rag", "vector db", "langchain", "prompt engineering", "mlops"],
        2025: ["python", "sql", "javascript", "aws", "kubernetes", "pytorch", "llm",
               "rag", "agentic", "langchain", "prompt engineering", "mlops", "vector db",
               "multi-modal", "ai governance"],
    }
    skills = skill_pool.get(year, skill_pool[2025])

    def sample_skills():
        k = rng.integers(3, 8)
        return ", ".join(rng.choice(skills, size=k, replace=False))

    return pd.DataFrame({
        "survey_year": year,
        "role": role_arr,
        "experience_years": exp,
        "country": rng.choice(["USA", "India", "UK", "Germany", "Canada", "Other"],
                              size=n, p=[0.35, 0.22, 0.10, 0.08, 0.06, 0.19]),
        "salary_usd": [s * 1000 for s in salaries],
        "skills": [sample_skills() for _ in range(n)],
        "remote": rng.choice(["Remote", "Hybrid", "Onsite"], size=n, p=[0.42, 0.41, 0.17]),
        "employer_size": rng.choice(["<50", "50-500", "500-5000", "5000+"],
                                    size=n, p=[0.18, 0.28, 0.24, 0.30]),
        "education": rng.choice(["Bachelors", "Masters", "PhD", "Bootcamp", "Self-taught"],
                                size=n, p=[0.48, 0.30, 0.06, 0.08, 0.08]),
    })


# =============================================================================
# 3. STANFORD AI INDEX
# =============================================================================

def ingest_ai_index(force_synthetic: bool = False) -> pd.DataFrame:
    """AI Index annual metrics: macro adoption and investment indicators."""
    raw_path = get_path("data_raw", create=False) / "ai_index.csv"

    if raw_path.exists() and not force_synthetic:
        log.info(f"Reading real AI Index data from {raw_path}")
        df = pd.read_csv(raw_path)
    else:
        log.warning("AI Index raw file not found — generating synthetic")
        df = pd.DataFrame({
            "year": [2022, 2023, 2024, 2025, 2026],
            "vc_funding_b_usd": [681, 285, 412, 538, 624],     # AI VC funding, $B
            "papers_published_k": [320, 412, 528, 671, 798],    # AI research papers, K
            "enterprise_adoption_pct": [12, 34, 61, 79, 87],
            "gpu_supply_constraint_idx": [82, 96, 88, 71, 58],  # 0-100, higher = tighter
            "ai_workforce_m": [1.2, 1.8, 2.6, 3.4, 4.2],        # global AI workforce, millions
            "model_param_count_b": [175, 540, 1200, 1800, 2400],   # frontier model, billions
            "governance_frameworks": [3, 8, 17, 28, 42],
        })

    save_parquet(df, "ai_index")
    return df


# =============================================================================
# 4. KAGGLE DS SURVEY
# =============================================================================

def ingest_kaggle(force_synthetic: bool = False) -> pd.DataFrame:
    """Kaggle Data Science survey: tool usage, role distribution, geography."""
    raw_path = get_path("data_raw", create=False) / "kaggle_ds_survey.csv"

    if raw_path.exists() and not force_synthetic:
        log.info(f"Reading real Kaggle DS Survey from {raw_path}")
        df = pd.read_csv(raw_path, low_memory=False)
    else:
        log.warning("Kaggle DS Survey raw file not found — generating synthetic")
        n = 8000
        df = pd.DataFrame({
            "respondent_id": range(n),
            "role": rng.choice(
                ["Data Analyst", "Data Scientist", "ML Engineer", "Data Engineer",
                 "Software Engineer", "Researcher", "Student", "Other"],
                size=n, p=[0.18, 0.20, 0.12, 0.10, 0.15, 0.08, 0.12, 0.05]),
            "country": rng.choice(
                ["India", "USA", "Brazil", "China", "Russia", "UK", "Germany", "Other"],
                size=n, p=[0.28, 0.22, 0.06, 0.08, 0.05, 0.05, 0.04, 0.22]),
            "experience_years": np.clip(rng.exponential(3.5, n), 0, 25).astype(int),
            "uses_python": rng.choice([True, False], size=n, p=[0.91, 0.09]),
            "uses_sql": rng.choice([True, False], size=n, p=[0.78, 0.22]),
            "uses_llm": rng.choice([True, False], size=n, p=[0.74, 0.26]),
            "uses_genai_at_work": rng.choice([True, False], size=n, p=[0.68, 0.32]),
            "compensation_band": rng.choice(
                ["<25K", "25-50K", "50-100K", "100-200K", "200K+"],
                size=n, p=[0.24, 0.21, 0.24, 0.20, 0.11]),
        })

    save_parquet(df, "kaggle_ds_survey")
    return df


# =============================================================================
# 5. NAUKRI JOBSPEAK (India focus)
# =============================================================================

def ingest_naukri(force_synthetic: bool = False) -> pd.DataFrame:
    """Naukri JobSpeak: monthly job posting index by city / function / India."""
    raw_path = get_path("data_raw", create=False) / "naukri_jobspeak.csv"

    if raw_path.exists() and not force_synthetic:
        log.info(f"Reading real Naukri JobSpeak from {raw_path}")
        df = pd.read_csv(raw_path)
    else:
        log.warning("Naukri JobSpeak raw file not found — generating synthetic")
        df = _synth_naukri()

    df["month"] = pd.to_datetime(df["month"])
    save_parquet(df, "naukri_jobspeak")
    return df


def _synth_naukri() -> pd.DataFrame:
    """Synthetic monthly job-posting index for 8 Indian cities, 2022-2026."""
    cities = {
        "Bengaluru":  {"base": 142000, "growth": 0.34},
        "Hyderabad":  {"base":  89000, "growth": 0.41},
        "Pune":       {"base":  76000, "growth": 0.28},
        "Mumbai":     {"base":  68000, "growth": 0.22},
        "Chennai":    {"base":  54000, "growth": 0.19},
        "Delhi NCR":  {"base":  82000, "growth": 0.26},
        "Kolkata":    {"base":  21000, "growth": 0.14},
        "Ahmedabad":  {"base":  18000, "growth": 0.31},
    }

    months = pd.date_range("2022-01-01", "2026-04-30", freq="MS")
    records = []
    for city, p in cities.items():
        for m in months:
            t = (m.year - 2022) + m.month / 12
            yoy_factor = (1 + p["growth"]) ** t
            seasonal = 1 + 0.08 * np.sin(2 * np.pi * m.month / 12)
            noise = rng.normal(1.0, 0.05)
            jobs = int(p["base"] * yoy_factor * seasonal * noise / 12)
            records.append({
                "month": m,
                "city": city,
                "active_jobs": jobs,
                "ai_jobs": int(jobs * min(0.05 + t * 0.07, 0.55)),
                "avg_lpa": round(8 + t * 2.5 + rng.normal(0, 0.5), 1),
            })

    return pd.DataFrame(records)


# =============================================================================
# 6. GITHUB INNOVATION GRAPH
# =============================================================================

def ingest_github(force_synthetic: bool = False) -> pd.DataFrame:
    """GitHub Innovation Graph: quarterly developer / repo metrics."""
    raw_path = get_path("data_raw", create=False) / "github_innovation.csv"

    if raw_path.exists() and not force_synthetic:
        log.info(f"Reading real GitHub Innovation data from {raw_path}")
        df = pd.read_csv(raw_path)
    else:
        log.warning("GitHub Innovation raw file not found — generating synthetic")
        quarters = pd.date_range("2022-01-01", "2026-04-01", freq="QS")
        df = pd.DataFrame({
            "quarter": quarters,
            "active_devs_m": np.linspace(94, 152, len(quarters)) + rng.normal(0, 2, len(quarters)),
            "new_repos_k": np.linspace(8200, 18400, len(quarters)) + rng.normal(0, 300, len(quarters)),
            "ai_repos_k": np.linspace(180, 2400, len(quarters)) + rng.normal(0, 80, len(quarters)),
            "india_devs_m": np.linspace(11, 24, len(quarters)) + rng.normal(0, 0.4, len(quarters)),
        })
        df = df.round(2)

    df["quarter"] = pd.to_datetime(df["quarter"])
    save_parquet(df, "github_innovation")
    return df


# =============================================================================
# ORCHESTRATION
# =============================================================================

def main(force_synthetic: bool = False) -> None:
    print_header("STAGE 1 — DATA INGESTION")

    if force_synthetic:
        console.print("[yellow]⚠  Running in FORCE-SYNTHETIC mode — ignoring any real files in data/raw/[/yellow]")
        console.print()

    log.info("Starting ingestion pipeline.")

    datasets = {
        "Layoffs.fyi":              ingest_layoffs,
        "Stack Overflow Survey":     ingest_stackoverflow,
        "Stanford AI Index":         ingest_ai_index,
        "Kaggle DS Survey":          ingest_kaggle,
        "Naukri JobSpeak":           ingest_naukri,
        "GitHub Innovation Graph":   ingest_github,
    }

    summaries = {}
    for name, fn in datasets.items():
        console.rule(f"[bold]{name}[/bold]", style="dim")
        df = fn(force_synthetic=force_synthetic)
        summaries[name] = (len(df), len(df.columns))
        console.print(f"[green]✓[/green] {name}: {len(df):,} rows × {len(df.columns)} cols\n")

    # Final summary table
    print_header("INGESTION SUMMARY")
    from rich.table import Table
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Source", style="cyan")
    table.add_column("Rows", justify="right", style="green")
    table.add_column("Columns", justify="right", style="yellow")
    for src, (rows, cols) in summaries.items():
        table.add_row(src, f"{rows:,}", str(cols))
    console.print(table)

    log.info("Ingestion pipeline complete.")
    console.print("\n[bold green]✓ Stage 1 complete.[/bold green] Run [cyan]python src/02_clean_transform.py[/cyan] next.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest raw data for the workforce analytics pipeline.")
    parser.add_argument("--force-synthetic", action="store_true",
                        help="Ignore real files in data/raw/ and synthesize all sources")
    args = parser.parse_args()
    main(force_synthetic=args.force_synthetic)

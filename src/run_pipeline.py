"""
run_pipeline.py
===============
End-to-end pipeline orchestrator. Runs all 8 stages in sequence and produces
a consolidated summary report.

Stages:
    1. Ingest         — pull raw data from 6 sources (synthetic fallback)
    2. Transform      — clean + build analytical fact tables
    3. EDA            — generate 8 publication figures
    4. NLP Skills     — TF-IDF + co-occurrence on job-post skills
    5. Forecast       — Prophet time-series (layoffs + skills)
    6. Salary XGBoost — compensation regression model
    7. Layoff RF      — risk classifier
    8. Sentiment      — VADER + TextBlob ensemble on workforce quotes

Usage:
    python src/run_pipeline.py                # run everything
    python src/run_pipeline.py --skip 3 7     # skip EDA and layoff RF stages
    python src/run_pipeline.py --only 5 6     # run only stages 5 and 6
    python src/run_pipeline.py --force-synthetic   # force synthetic data even if real files present

This is the single command to run for a viva demo.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import traceback
from pathlib import Path

from rich.table import Table

from utils import console, get_logger, print_header

log = get_logger("orchestrator")


# =============================================================================
# STAGE DEFINITIONS
# =============================================================================

STAGES = [
    (1, "Ingest",         "01_ingest"),
    (2, "Transform",      "02_clean_transform"),
    (3, "EDA",            "03_eda"),
    (4, "NLP Skills",     "04_nlp_skills"),
    (5, "Forecast",       "05_forecast_prophet"),
    (6, "Salary XGBoost", "06_salary_xgboost"),
    (7, "Layoff RF",      "07_layoff_risk_rf"),
    (8, "Sentiment",      "08_sentiment"),
]


def _load_stage_module(module_name: str):
    """Dynamically import a stage's module by filename (e.g. '01_ingest')."""
    src_dir = Path(__file__).parent
    module_path = src_dir / f"{module_name}.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Stage module not found: {module_path}")

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# ORCHESTRATION
# =============================================================================

def run_stage(stage_num: int, name: str, module_name: str, **kwargs) -> dict:
    """Run a single stage. Returns timing + status dict."""
    start = time.time()
    status = "success"
    error = None

    try:
        module = _load_stage_module(module_name)
        # Stage 1 accepts force_synthetic kwarg
        if module_name == "01_ingest" and kwargs.get("force_synthetic"):
            module.main(force_synthetic=True)
        else:
            module.main()
    except Exception as e:
        status = "failed"
        error = str(e)
        log.exception(f"Stage {stage_num} ({name}) failed")
        console.print(f"\n[bold red]✗ Stage {stage_num} ({name}) FAILED:[/bold red] {e}")
        console.print(f"[dim]{traceback.format_exc()}[/dim]\n")

    elapsed = time.time() - start
    return {
        "stage": stage_num,
        "name": name,
        "status": status,
        "duration_sec": elapsed,
        "error": error,
    }


def print_pipeline_summary(results: list[dict]) -> None:
    """Print a final summary table after all stages finish."""
    print_header("PIPELINE EXECUTION SUMMARY")

    table = Table(show_header=True, header_style="bold magenta", title_style="bold")
    table.add_column("#",        style="cyan",   justify="right", width=4)
    table.add_column("Stage",    style="white")
    table.add_column("Status",                   justify="center", width=10)
    table.add_column("Duration", style="yellow", justify="right",  width=12)

    total = 0.0
    for r in results:
        status_str = (
            "[green]✓ success[/green]" if r["status"] == "success"
            else "[red]✗ failed[/red]"
        )
        table.add_row(
            str(r["stage"]),
            r["name"],
            status_str,
            f"{r['duration_sec']:.1f}s",
        )
        total += r["duration_sec"]

    console.print(table)

    n_pass = sum(1 for r in results if r["status"] == "success")
    n_fail = sum(1 for r in results if r["status"] == "failed")

    console.print(f"\n[bold]Total runtime:[/bold] {total:.1f}s "
                  f"({total / 60:.1f} min)")
    console.print(f"[bold green]Passed:[/bold green] {n_pass}/{len(results)}  "
                  f"[bold red]Failed:[/bold red] {n_fail}/{len(results)}")

    if n_fail == 0:
        console.print("\n[bold green]✓ PIPELINE COMPLETE[/bold green]")
        console.print("\n[bold]Artifacts produced:[/bold]")
        console.print("  • [cyan]data/processed/[/cyan]      — 8 analytical fact tables (parquet)")
        console.print("  • [cyan]data/models/[/cyan]         — Prophet, XGBoost, Random Forest models (pickle)")
        console.print("  • [cyan]outputs/figures/[/cyan]     — 18 publication-quality figures (png)")
        console.print("  • [cyan]outputs/reports/[/cyan]     — model metrics + TF-IDF + sentiment CSVs")
        console.print("  • [cyan]outputs/pipeline.log[/cyan] — full execution log")
        console.print("\n[dim]Open notebooks/exploration.ipynb for the viva demo.[/dim]\n")
    else:
        console.print("\n[bold red]✗ PIPELINE INCOMPLETE — see errors above[/bold red]\n")


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the full GenAI Workforce Analytics pipeline end-to-end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--skip", type=int, nargs="*", default=[],
                        help="Stage numbers to skip (e.g. --skip 3 7)")
    parser.add_argument("--only", type=int, nargs="*", default=[],
                        help="Run only these stage numbers (e.g. --only 5 6)")
    parser.add_argument("--force-synthetic", action="store_true",
                        help="Force synthetic data ingestion (ignore data/raw/)")
    args = parser.parse_args()

    print_header("GENAI WORKFORCE TRANSFORMATION ANALYTICS — PIPELINE START")
    console.print("[dim]MCA Final Year · Data Analytics · Full ML Pipeline[/dim]\n")

    if args.only:
        stages_to_run = [s for s in STAGES if s[0] in args.only]
        console.print(f"[yellow]Running ONLY stages: {args.only}[/yellow]\n")
    else:
        stages_to_run = [s for s in STAGES if s[0] not in args.skip]
        if args.skip:
            console.print(f"[yellow]Skipping stages: {args.skip}[/yellow]\n")

    if args.force_synthetic:
        console.print("[yellow]⚠  --force-synthetic enabled (Stage 1 will ignore real files)[/yellow]\n")

    results = []
    for stage_num, name, module_name in stages_to_run:
        console.rule(f"[bold cyan]Stage {stage_num} — {name}[/bold cyan]", style="cyan")
        result = run_stage(stage_num, name, module_name,
                           force_synthetic=args.force_synthetic)
        results.append(result)

    print_pipeline_summary(results)
    return 0 if all(r["status"] == "success" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

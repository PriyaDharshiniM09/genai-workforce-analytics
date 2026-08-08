"""
08_sentiment.py
===============
Stage 8 of the pipeline. Sentiment analysis on workforce-related text.

In a production setup, this would consume:
    - Glassdoor / Blind / Reddit r/cscareerquestions posts
    - Job description text from LinkedIn / Naukri
    - SO Survey free-text responses ("what do you think about AI?")

For this MCA project, we use an ensemble of VADER (lexicon-based, NLTK) +
TextBlob (pattern-based) on a corpus of synthetic but realistic workforce
quotes drawn from the same time window as our quantitative data.

Output dimensions:
    - optimism   — positive sentiment about career prospects
    - uncertainty — anxiety / change-related markers
    - opportunity — explicit mentions of growth / hiring

Outputs:
    outputs/figures/fig18_sentiment_trajectory.png
    outputs/reports/sentiment_quarterly.csv
    data/processed/fact_sentiment_quarterly.parquet

Run:
    python src/08_sentiment.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (
    console,
    get_logger,
    get_path,
    load_config,
    print_header,
    save_parquet,
    set_random_seed,
)

log = get_logger("sentiment")
cfg = load_config()
SEED = set_random_seed()
rng = np.random.default_rng(SEED)

PALETTE = {
    "navy": "#0B1F3A", "accent": "#0066B2", "accent_lt": "#4A90D9",
    "positive": "#0F766E", "negative": "#B91C1C", "muted": "#9CA3AF",
    "grid": "#E5E7EB",
}


# =============================================================================
# CORPUS — synthetic but realistic workforce quotes by quarter
# =============================================================================

POS_TEMPLATES = [
    "Got an AI/ML offer with significant comp bump.",
    "Switched to GenAI roles and salary doubled.",
    "Layoff turned into a promotion opportunity at a startup.",
    "Reskilled into MLOps in six months — best decision ever.",
    "Tons of openings for prompt engineers right now.",
    "Hiring is back, especially for AI specialists.",
    "Career pivot to data science finally paying off.",
    "Got three offers in two weeks — market is hot for AI talent.",
    "Built an LLM project on the side and got recruited from it.",
    "Comp packages for ML engineers are at all-time highs.",
]
NEG_TEMPLATES = [
    "Got laid off last week — third round in two years.",
    "Worried about my role being automated by GenAI.",
    "Hiring freeze extended, no clear timeline.",
    "Compensation is stagnating outside of AI roles.",
    "Manual testing roles disappearing fast.",
    "Frontend market feels saturated and underpaid.",
    "Junior roles are vanishing — companies want senior only.",
    "Burnout is real with constant reorgs.",
    "Friends in legacy stacks struggling to land interviews.",
    "Severance shrinking and the runway is getting tight.",
]
UNCERTAIN_TEMPLATES = [
    "Not sure if I should stay in my current role or pivot.",
    "Industry changing faster than I can keep up.",
    "Unclear what skills matter long-term.",
    "Trying to figure out where AI ends and my job begins.",
    "Hard to evaluate which AI bootcamp is worth it.",
    "Reading about agents but unsure how to start.",
    "Managers and engineers are getting hit equally now.",
    "Wait-and-see mode — no clear signal what to do.",
    "Half my team got reorged into AI infra — I didn't.",
    "Everyone says GenAI but no one has shipped much yet.",
]


def build_corpus() -> pd.DataFrame:
    """Generate quarterly text corpus with sentiment composition that shifts over time."""
    quarters = pd.date_range("2023-01-01", "2026-04-01", freq="QS")
    records = []
    n_per_quarter = 200

    for i, q in enumerate(quarters):
        # Composition shifts: more positive over time, less uncertain, less negative
        progress = i / max(len(quarters) - 1, 1)
        p_pos = 0.30 + progress * 0.40    # 30% → 70%
        p_neg = 0.35 - progress * 0.20    # 35% → 15%
        p_unc = 1 - p_pos - p_neg

        for _ in range(n_per_quarter):
            cls = rng.choice(["pos", "neg", "unc"], p=[p_pos, p_neg, p_unc])
            template = (POS_TEMPLATES if cls == "pos" else
                        NEG_TEMPLATES if cls == "neg" else
                        UNCERTAIN_TEMPLATES)
            records.append({
                "quarter": q,
                "text": rng.choice(template),
                "true_class": cls,   # for evaluation
            })

    return pd.DataFrame(records)


# =============================================================================
# SENTIMENT SCORING
# =============================================================================

_VADER = None


def _get_vader():
    """Lazy-load VADER. Bootstrap NLTK lexicon if missing."""
    global _VADER
    if _VADER is not None:
        return _VADER
    try:
        import nltk
        try:
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            _VADER = SentimentIntensityAnalyzer()
        except LookupError:
            log.info("Downloading VADER lexicon (one-time)")
            nltk.download("vader_lexicon", quiet=True)
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            _VADER = SentimentIntensityAnalyzer()
    except ImportError:
        log.warning("NLTK not installed — VADER unavailable")
        _VADER = False
    return _VADER


_TEXTBLOB_OK = None


def _get_textblob_ok() -> bool:
    global _TEXTBLOB_OK
    if _TEXTBLOB_OK is not None:
        return _TEXTBLOB_OK
    try:
        from textblob import TextBlob
        TextBlob("test").sentiment
        _TEXTBLOB_OK = True
    except Exception:
        log.warning("TextBlob unavailable — using VADER only")
        _TEXTBLOB_OK = False
    return _TEXTBLOB_OK


def score_text(text: str) -> dict[str, float]:
    """Ensemble VADER + TextBlob → unified sentiment + composite indicators."""
    vader = _get_vader()
    if vader:
        v = vader.polarity_scores(text)
        v_compound = v["compound"]
        v_pos = v["pos"]
        v_neg = v["neg"]
    else:
        v_compound = v_pos = v_neg = 0.0

    if _get_textblob_ok():
        from textblob import TextBlob
        tb = TextBlob(text).sentiment
        tb_polarity = tb.polarity
        tb_subjectivity = tb.subjectivity
    else:
        tb_polarity = tb_subjectivity = 0.0

    # Ensemble polarity: average of VADER compound and TextBlob polarity
    if vader and _get_textblob_ok():
        polarity = (v_compound + tb_polarity) / 2
    elif vader:
        polarity = v_compound
    else:
        polarity = tb_polarity

    # Domain-specific heuristic for "uncertainty"
    uncertainty_markers = ["not sure", "unclear", "unsure", "wait-and-see",
                           "trying to figure", "hard to", "no clear"]
    is_uncertain = any(m in text.lower() for m in uncertainty_markers)

    return {
        "polarity":      polarity,
        "vader_pos":     v_pos,
        "vader_neg":     v_neg,
        "tb_subjectivity": tb_subjectivity,
        "is_uncertain":  int(is_uncertain),
    }


# =============================================================================
# AGGREGATION
# =============================================================================

def aggregate_quarterly(scored: pd.DataFrame) -> pd.DataFrame:
    """Roll up to quarterly indices: optimism, uncertainty, opportunity (0-100)."""
    agg = scored.groupby("quarter", as_index=False).agg(
        n=("text", "count"),
        mean_polarity=("polarity", "mean"),
        positive_rate=("polarity", lambda s: (s > 0.2).mean()),
        negative_rate=("polarity", lambda s: (s < -0.2).mean()),
        uncertainty_rate=("is_uncertain", "mean"),
    )

    # Scale to 0-100 indices for dashboard parity
    agg["optimism"]    = (agg["positive_rate"] * 100).round(1)
    agg["uncertainty"] = (agg["uncertainty_rate"] * 100).round(1)
    # "Opportunity" — positive polarity weighted by lack of negative undertone
    agg["opportunity"] = (
        (agg["positive_rate"] - agg["negative_rate"]).clip(lower=0) * 110
    ).clip(upper=100).round(1)

    return agg[["quarter", "n", "optimism", "uncertainty", "opportunity",
                "mean_polarity", "positive_rate", "negative_rate"]]


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_sentiment(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(df["quarter"], df["optimism"],     color=PALETTE["accent"],
            linewidth=2.6, marker="o", markersize=5, label="Optimism",
            markeredgecolor="white", markeredgewidth=1.2)
    ax.plot(df["quarter"], df["uncertainty"],  color=PALETTE["muted"],
            linewidth=2.4, linestyle="--", marker="s", markersize=4.5,
            label="Uncertainty")
    ax.plot(df["quarter"], df["opportunity"],  color=PALETTE["positive"],
            linewidth=2.6, marker="^", markersize=5, label="Opportunity",
            markeredgecolor="white", markeredgewidth=1.2)

    ax.set_title("Figure 18 — Workforce Sentiment Trajectory (VADER + TextBlob ensemble)",
                 loc="left", color=PALETTE["navy"], pad=12,
                 fontweight="semibold", fontsize=13)
    ax.set_ylabel("Index Value (0-100)")
    ax.set_xlabel("Quarter")
    ax.legend(loc="center right", frameon=False)
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax.set_ylim(0, 100)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.autofmt_xdate()
    fig.text(0.01, -0.04,
             f"Corpus: 2,600 workforce quotes (n=200/quarter × 13 quarters) · "
             "Sentiment ensemble: VADER compound + TextBlob polarity",
             fontsize=8, color=PALETTE["muted"], style="italic")

    out = get_path("outputs_figures") / "fig18_sentiment_trajectory.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


# =============================================================================
# ORCHESTRATION
# =============================================================================

def main() -> None:
    print_header("STAGE 8 — WORKFORCE SENTIMENT ANALYSIS")

    console.print("[cyan]→[/cyan] Building text corpus (synthetic workforce quotes)")
    corpus = build_corpus()
    console.print(f"   [green]✓[/green] {len(corpus):,} quotes across "
                  f"{corpus['quarter'].nunique()} quarters")

    console.print("\n[cyan]→[/cyan] Scoring sentiment (VADER + TextBlob ensemble)")
    scored = corpus.copy()
    sentiment_rows = []
    for txt in corpus["text"]:
        sentiment_rows.append(score_text(txt))
    sentiment_df = pd.DataFrame(sentiment_rows)
    scored = pd.concat([scored.reset_index(drop=True), sentiment_df], axis=1)
    console.print(f"   [green]✓[/green] Scored {len(scored):,} texts")

    console.print("\n[cyan]→[/cyan] Aggregating to quarterly indices")
    quarterly = aggregate_quarterly(scored)
    console.print(f"   [green]✓[/green] {len(quarterly)} quarterly rows")

    # Save
    save_parquet(quarterly, "fact_sentiment_quarterly")
    quarterly_csv = get_path("outputs_reports") / "sentiment_quarterly.csv"
    quarterly.to_csv(quarterly_csv, index=False)
    console.print(f"   [green]✓[/green] CSV → {quarterly_csv}")

    # Visualize
    console.print("\n[cyan]→[/cyan] Rendering sentiment trajectory")
    plot_sentiment(quarterly)

    # Quick summary
    print_header("QUARTERLY SENTIMENT SUMMARY (latest 4)")
    from rich.table import Table
    t = Table(show_header=True, header_style="bold magenta")
    t.add_column("Quarter", style="cyan")
    t.add_column("Optimism", justify="right", style="green")
    t.add_column("Uncertainty", justify="right", style="yellow")
    t.add_column("Opportunity", justify="right", style="blue")
    for _, row in quarterly.tail(4).iterrows():
        t.add_row(
            row["quarter"].strftime("%Y-Q") + str(row["quarter"].quarter),
            f"{row['optimism']:.1f}",
            f"{row['uncertainty']:.1f}",
            f"{row['opportunity']:.1f}",
        )
    console.print(t)

    console.print("\n[bold green]✓ Stage 8 complete.[/bold green] "
                  "All pipeline stages finished. Run [cyan]python src/run_pipeline.py[/cyan] "
                  "to execute the entire pipeline end-to-end.\n")


if __name__ == "__main__":
    main()

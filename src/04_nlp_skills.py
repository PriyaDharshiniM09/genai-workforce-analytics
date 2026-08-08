"""
04_nlp_skills.py
================
Stage 4 of the pipeline. NLP-based skill extraction and analysis.

Pipeline:
    1. Load free-text skill descriptions from Stack Overflow survey
    2. Clean and tokenize via spaCy (lemmatization + stopword removal)
    3. TF-IDF vectorize to surface distinctive tokens per role / year
    4. Build skill co-occurrence matrix
    5. Categorize each skill using the config's skill_categories taxonomy
    6. Output: outputs/reports/skill_tfidf_top.csv, outputs/figures/fig09_skill_cooccurrence.png

If spaCy or its model is not installed, falls back gracefully to a regex-based
tokenizer so the pipeline still runs end-to-end.

Run:
    python src/04_nlp_skills.py
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import (
    console,
    get_logger,
    get_path,
    load_config,
    load_parquet,
    print_header,
    save_parquet,
)

log = get_logger("nlp")
cfg = load_config()

# =============================================================================
# spaCy with graceful fallback
# =============================================================================

_NLP = None


def _get_nlp():
    """Lazy-load spaCy; fall back to None if unavailable. Don't crash the pipeline."""
    global _NLP
    if _NLP is not None:
        return _NLP
    try:
        import spacy
        try:
            _NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
            log.info("spaCy en_core_web_sm loaded")
        except OSError:
            log.warning("spaCy installed but en_core_web_sm not downloaded. "
                        "Run: python -m spacy download en_core_web_sm")
            _NLP = False
    except ImportError:
        log.warning("spaCy not installed — falling back to regex tokenizer")
        _NLP = False
    return _NLP


_TOKEN_RE = re.compile(r"[a-z][a-z0-9\+\#\.\-]{1,}")
_STOPWORDS = {
    "and", "or", "the", "a", "an", "of", "to", "for", "in", "on", "with",
    "is", "are", "be", "as", "by", "at", "from", "this", "that", "have",
    "has", "had", "use", "using", "used", "work", "working", "experience",
}


def tokenize(text: str) -> list[str]:
    """Tokenize → lowercase → lemmatize via spaCy if available, else regex."""
    if not isinstance(text, str):
        return []
    text = text.lower()

    nlp = _get_nlp()
    if nlp:
        doc = nlp(text)
        return [t.lemma_ for t in doc
                if not t.is_stop and not t.is_punct and t.lemma_.strip()
                and len(t.lemma_) > 1]
    else:
        # Regex fallback
        return [t for t in _TOKEN_RE.findall(text) if t not in _STOPWORDS]


# =============================================================================
# CATEGORIZATION
# =============================================================================

def _build_skill_lookup() -> dict[str, str]:
    cats = cfg["features"]["skill_categories"]
    lookup = {}
    for category, tokens in cats.items():
        for token in tokens:
            lookup[token.lower().strip()] = category
    return lookup


SKILL_LOOKUP = _build_skill_lookup()


def categorize(token: str) -> str:
    """Match a token against the taxonomy; substring match for multi-word skills."""
    t = token.lower().strip()
    if t in SKILL_LOOKUP:
        return SKILL_LOOKUP[t]
    # Substring fallback (e.g. "pytorch" matches under ai_ml category indirectly)
    for known, cat in SKILL_LOOKUP.items():
        if known in t or t in known:
            return cat
    return "other"


# =============================================================================
# TF-IDF
# =============================================================================

def compute_tfidf(df: pd.DataFrame, year_col: str = "survey_year",
                  text_col: str = "skills", top_k: int = 30) -> pd.DataFrame:
    """
    Compute TF-IDF per year and return top-K tokens with their score.
    Treats all respondents within a year as a single 'document'.
    """
    docs_by_year = (
        df.dropna(subset=[text_col])
        .groupby(year_col)[text_col]
        .apply(lambda series: " ".join(series.astype(str)))
        .to_dict()
    )

    years = sorted(docs_by_year.keys())
    corpus = [docs_by_year[y] for y in years]

    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        max_features=2000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    vocab = vectorizer.get_feature_names_out()

    records = []
    for i, year in enumerate(years):
        row = tfidf_matrix[i].toarray().flatten()
        top_idx = np.argsort(row)[::-1][:top_k]
        for rank, idx in enumerate(top_idx):
            if row[idx] > 0:
                records.append({
                    "year": year,
                    "rank": rank + 1,
                    "token": vocab[idx],
                    "tfidf_score": round(float(row[idx]), 4),
                    "category": categorize(vocab[idx]),
                })

    return pd.DataFrame(records)


# =============================================================================
# CO-OCCURRENCE
# =============================================================================

def compute_cooccurrence(df: pd.DataFrame, text_col: str = "skills",
                         min_count: int = 30, top_n: int = 25) -> pd.DataFrame:
    """
    Build a skill co-occurrence matrix: rows where both skills appear in the
    same respondent's skill list. Returns long-format edge list filtered to
    pairs with at least min_count co-occurrences, top_n nodes by frequency.
    """
    skill_sets = []
    individual_counts = Counter()
    for row in df.dropna(subset=[text_col])[text_col]:
        tokens = [t.strip().lower() for t in str(row).split(",") if t.strip()]
        tokens = list(set(tokens))
        skill_sets.append(tokens)
        individual_counts.update(tokens)

    top_skills = {s for s, _ in individual_counts.most_common(top_n)}

    pair_counter = Counter()
    for tokens in skill_sets:
        relevant = [t for t in tokens if t in top_skills]
        for a, b in combinations(sorted(relevant), 2):
            pair_counter[(a, b)] += 1

    records = [
        {"skill_a": a, "skill_b": b, "cooccurrences": c}
        for (a, b), c in pair_counter.items()
        if c >= min_count
    ]
    return pd.DataFrame(records).sort_values("cooccurrences", ascending=False)


# =============================================================================
# VISUALIZATION
# =============================================================================

PALETTE = {"navy": "#0B1F3A", "accent": "#0066B2",
           "grid": "#E5E7EB", "muted": "#9CA3AF"}


def plot_cooccurrence_heatmap(cooc: pd.DataFrame, top_n: int = 20) -> Path:
    """Render co-occurrence as a symmetric heatmap."""
    if cooc.empty:
        log.warning("Co-occurrence matrix empty — skipping heatmap")
        return None

    skills = sorted(set(cooc["skill_a"]) | set(cooc["skill_b"]))[:top_n]
    matrix = pd.DataFrame(0, index=skills, columns=skills)
    for _, row in cooc.iterrows():
        if row["skill_a"] in skills and row["skill_b"] in skills:
            matrix.loc[row["skill_a"], row["skill_b"]] = row["cooccurrences"]
            matrix.loc[row["skill_b"], row["skill_a"]] = row["cooccurrences"]

    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(matrix, cmap="Blues", linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Co-occurrences"}, ax=ax,
                square=True, annot=False)
    ax.set_title("Figure 9 — Skill Co-occurrence Network (top 20 skills)",
                 loc="left", color=PALETTE["navy"], pad=12, fontweight="semibold")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)

    out = get_path("outputs_figures") / "fig09_skill_cooccurrence.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


def plot_tfidf_evolution(tfidf_df: pd.DataFrame, top_k: int = 10) -> Path:
    """Show how the top-K TF-IDF skills shift in rank across years."""
    if tfidf_df.empty:
        return None

    latest = tfidf_df["year"].max()
    top_tokens = tfidf_df[
        (tfidf_df["year"] == latest) & (tfidf_df["rank"] <= top_k)
    ]["token"].tolist()

    sub = tfidf_df[tfidf_df["token"].isin(top_tokens)]
    pivot = sub.pivot_table(index="token", columns="year",
                            values="tfidf_score", aggfunc="mean").fillna(0)

    fig, ax = plt.subplots(figsize=(9, 6))
    for token in pivot.index:
        ax.plot(pivot.columns, pivot.loc[token], marker="o",
                linewidth=2, label=token, alpha=0.9)

    ax.set_title("Figure 10 — TF-IDF Score Evolution for Top Skills",
                 loc="left", color=PALETTE["navy"], pad=12, fontweight="semibold")
    ax.set_xlabel("Year")
    ax.set_ylabel("TF-IDF Score")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = get_path("outputs_figures") / "fig10_tfidf_evolution.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")
    return out


# =============================================================================
# ORCHESTRATION
# =============================================================================

def main() -> None:
    print_header("STAGE 4 — NLP SKILL EXTRACTION")

    so = load_parquet("stackoverflow_survey")
    if "skills" not in so.columns:
        console.print("[red]✗ 'skills' column not in stackoverflow_survey — aborting[/red]")
        return

    # --- TF-IDF ---
    console.print("[cyan]→[/cyan] Computing TF-IDF top tokens per year")
    tfidf_df = compute_tfidf(so, top_k=30)
    tfidf_path = get_path("outputs_reports") / "skill_tfidf_top.csv"
    tfidf_df.to_csv(tfidf_path, index=False)
    console.print(f"   [green]✓[/green] Saved {len(tfidf_df)} TF-IDF rows → {tfidf_path}")

    # --- Co-occurrence ---
    console.print("[cyan]→[/cyan] Computing skill co-occurrence")
    cooc_df = compute_cooccurrence(so, top_n=25)
    cooc_path = get_path("outputs_reports") / "skill_cooccurrence.csv"
    cooc_df.to_csv(cooc_path, index=False)
    console.print(f"   [green]✓[/green] Saved {len(cooc_df)} co-occurrence pairs → {cooc_path}")

    # --- Save the cleaned skill-feature table ---
    save_parquet(tfidf_df, "fact_skill_tfidf")

    # --- Visualizations ---
    console.print("[cyan]→[/cyan] Rendering visualizations")
    plot_cooccurrence_heatmap(cooc_df, top_n=20)
    plot_tfidf_evolution(tfidf_df, top_k=10)
    console.print(f"   [green]✓[/green] Figures saved to outputs/figures/")

    # --- Console summary ---
    print_header("TOP TF-IDF TOKENS — LATEST YEAR")
    latest_year = tfidf_df["year"].max()
    latest = tfidf_df[tfidf_df["year"] == latest_year].head(15)

    from rich.table import Table
    t = Table(show_header=True, header_style="bold magenta")
    t.add_column("Rank", justify="right", style="cyan", width=6)
    t.add_column("Token", style="white")
    t.add_column("Category", style="yellow")
    t.add_column("TF-IDF", justify="right", style="green")
    for _, row in latest.iterrows():
        t.add_row(str(row["rank"]), row["token"], row["category"], f"{row['tfidf_score']:.4f}")
    console.print(t)

    console.print("\n[bold green]✓ Stage 4 complete.[/bold green] "
                  "Run [cyan]python src/05_forecast_prophet.py[/cyan] next.\n")


if __name__ == "__main__":
    main()

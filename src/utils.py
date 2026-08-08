"""
utils.py
========
Shared utilities for the GenAI Workforce Transformation Analytics pipeline.

Provides:
    - Config loading (config.yaml)
    - Centralized logging setup
    - Path resolution
    - Model save / load
    - Data validation helpers
    - Pretty printing for viva demos

Every pipeline script imports from here to keep code DRY.

Author: MCA Final Year · Data Analytics
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
import yaml
from rich.console import Console
from rich.table import Table

# =============================================================================
# CONFIG
# =============================================================================

_PROJECT_ROOT: Optional[Path] = None
_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def project_root() -> Path:
    """Return the project root directory (where config.yaml lives)."""
    global _PROJECT_ROOT
    if _PROJECT_ROOT is not None:
        return _PROJECT_ROOT

    current = Path(__file__).resolve()
    for parent in [current.parent] + list(current.parents):
        if (parent / "config.yaml").exists():
            _PROJECT_ROOT = parent
            return parent

    raise FileNotFoundError(
        "Could not locate project root (no config.yaml found in ancestors)."
    )


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load and cache config.yaml. Pass an explicit path to override discovery."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and config_path is None:
        return _CONFIG_CACHE

    path = Path(config_path) if config_path else project_root() / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if config_path is None:
        _CONFIG_CACHE = cfg
    return cfg


def get_path(key: str, create: bool = True) -> Path:
    """
    Resolve a path from config.paths.<key> to an absolute Path.
    If create=True, the directory is created if missing.
    """
    cfg = load_config()
    rel = cfg["paths"].get(key)
    if rel is None:
        raise KeyError(f"Path '{key}' not defined in config.paths")

    path = project_root() / rel
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


# =============================================================================
# LOGGING
# =============================================================================

_LOGGER_CACHE: Dict[str, logging.Logger] = {}


def get_logger(name: str = "pipeline") -> logging.Logger:
    """
    Return a configured logger. Logs to both console and file (outputs/pipeline.log).
    Idempotent — calling twice with the same name returns the cached logger.
    """
    if name in _LOGGER_CACHE:
        return _LOGGER_CACHE[name]

    cfg = load_config()
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO"))
    fmt = log_cfg.get("format", "%(asctime)s | %(name)s | %(levelname)s | %(message)s")

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    log_file = project_root() / log_cfg.get("log_file", "outputs/pipeline.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    _LOGGER_CACHE[name] = logger
    return logger


# =============================================================================
# MODEL I/O
# =============================================================================

def save_model(model: Any, name: str, metadata: Optional[Dict[str, Any]] = None) -> Path:
    """
    Persist a model (and optional metadata) to data/models/<name>.pkl.
    Metadata is saved as a sibling YAML for traceability.
    """
    models_dir = get_path("data_models")
    model_path = models_dir / f"{name}.pkl"
    joblib.dump(model, model_path)

    if metadata:
        meta_path = models_dir / f"{name}.meta.yaml"
        with open(meta_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(metadata, f, default_flow_style=False)

    get_logger().info(f"Saved model '{name}' → {model_path}")
    return model_path


def load_model(name: str) -> Any:
    """Load a previously-saved model by name."""
    model_path = get_path("data_models", create=False) / f"{name}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


# =============================================================================
# DATA HELPERS
# =============================================================================

def save_parquet(df: pd.DataFrame, name: str, subdir: str = "data_processed") -> Path:
    """Save a DataFrame as Parquet under data/<subdir>/<name>.parquet."""
    out_dir = get_path(subdir)
    path = out_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    get_logger().info(f"Wrote {len(df):,} rows → {path}")
    return path


def load_parquet(name: str, subdir: str = "data_processed") -> pd.DataFrame:
    """Load a Parquet file by name from data/<subdir>/."""
    path = get_path(subdir, create=False) / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_parquet(path)
    get_logger().info(f"Loaded {len(df):,} rows ← {path}")
    return df


def validate_schema(
    df: pd.DataFrame,
    required_cols: list[str],
    dataset_name: str = "dataset",
) -> None:
    """Assert that a DataFrame has all required columns; raise if missing."""
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(
            f"Schema validation failed for '{dataset_name}'. "
            f"Missing columns: {sorted(missing)}"
        )


# =============================================================================
# VIVA / DEMO HELPERS
# =============================================================================

console = Console()


def print_header(title: str) -> None:
    """Print a nicely formatted section header. Used by every script."""
    console.print()
    console.rule(f"[bold cyan]{title}[/bold cyan]", style="cyan")
    console.print()


def print_metrics(metrics: Dict[str, float], title: str = "Model Metrics") -> None:
    """Render a metrics dict as a clean Rich table — great for screen-recording the viva."""
    table = Table(title=title, show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", justify="right", style="green")

    for k, v in metrics.items():
        if isinstance(v, float):
            table.add_row(k, f"{v:.4f}")
        else:
            table.add_row(k, str(v))

    console.print(table)


def df_summary(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """Print a quick summary of a DataFrame (shape, dtypes, nulls)."""
    table = Table(title=f"{name} Summary", show_header=True, header_style="bold magenta")
    table.add_column("Column", style="cyan")
    table.add_column("Dtype", style="yellow")
    table.add_column("Nulls", justify="right", style="red")
    table.add_column("Unique", justify="right", style="green")

    for col in df.columns:
        table.add_row(
            str(col),
            str(df[col].dtype),
            f"{df[col].isna().sum():,}",
            f"{df[col].nunique():,}",
        )

    console.print(table)
    console.print(f"[dim]Shape: {df.shape[0]:,} rows × {df.shape[1]} cols[/dim]")


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def set_random_seed(seed: Optional[int] = None) -> int:
    """Set seeds across numpy, random, and (if installed) torch / tensorflow."""
    import random
    import numpy as np

    if seed is None:
        seed = load_config().get("project", {}).get("random_seed", 42)

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch  # noqa: F401
        torch.manual_seed(seed)
    except ImportError:
        pass

    return seed


# =============================================================================
# ENTRY GUARD
# =============================================================================

if __name__ == "__main__":
    # Smoke test — verifies imports work and prints config summary
    print_header("utils.py — smoke test")
    cfg = load_config()
    console.print(f"[green]✓[/green] Loaded config: {cfg['project']['name']} v{cfg['project']['version']}")
    console.print(f"[green]✓[/green] Project root: {project_root()}")
    console.print(f"[green]✓[/green] Logger initialized.")
    get_logger().info("utils.py self-test complete.")

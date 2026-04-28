"""Reporting helpers for summaries, tables, and manifests."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def compute_stats(values: np.ndarray) -> dict[str, float | int | None]:
    """Compute basic descriptive statistics for one numeric vector."""
    arr = np.asarray(values, dtype=float)
    n_total = int(arr.size)
    n_missing = int(np.isnan(arr).sum())
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": n_total,
            "missing": n_missing,
            "mean": None,
            "median": None,
            "std": None,
            "variance": None,
            "min": None,
            "max": None,
            "q25": None,
            "q75": None,
            "iqr": None,
        }
    q25 = float(np.quantile(arr, 0.25))
    q75 = float(np.quantile(arr, 0.75))
    return {
        "count": n_total,
        "missing": n_missing,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "variance": float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "q25": q25,
        "q75": q75,
        "iqr": float(q75 - q25),
    }


def dataset_summary(
    *,
    r_mag: np.ndarray,
    redshift: np.ndarray,
    redshift_error: np.ndarray,
    label: str,
    outlier_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build machine-readable summary for a dataset state."""
    corr = np.corrcoef(np.asarray(r_mag, dtype=float), np.asarray(redshift, dtype=float))
    corr_val = float(corr[0, 1]) if corr.shape == (2, 2) and np.isfinite(corr[0, 1]) else None
    return {
        "label": label,
        "n_rows": int(len(r_mag)),
        "columns": {
            "r_mag": compute_stats(r_mag),
            "redshift": compute_stats(redshift),
            "redshift_error": compute_stats(redshift_error),
        },
        "correlations": {"r_mag_vs_redshift": corr_val},
        "outlier_counts": outlier_counts or {},
    }


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("Parquet output requires pandas and a parquet engine (for example pyarrow).") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def write_rows(
    path_stem: str | Path,
    rows: list[dict[str, Any]],
    table_format: str,
) -> list[Path]:
    """Write rows as csv/parquet/all and return created paths."""
    path_stem = Path(path_stem)
    created: list[Path] = []
    if table_format in {"csv", "both"}:
        csv_path = path_stem.with_suffix(".csv")
        _write_csv(csv_path, rows)
        created.append(csv_path)
    if table_format in {"parquet", "both"}:
        pq_path = path_stem.with_suffix(".parquet")
        _write_parquet(pq_path, rows)
        created.append(pq_path)
    return created


def write_run_manifest(
    path: str | Path,
    *,
    source_path: str,
    params: dict[str, Any],
    outputs: list[str],
) -> None:
    source = Path(source_path)
    digest = hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else "missing"
    payload = {
        "source_path": source_path,
        "source_sha256": digest,
        "parameters": params,
        "outputs": outputs,
    }
    write_json(path, payload)

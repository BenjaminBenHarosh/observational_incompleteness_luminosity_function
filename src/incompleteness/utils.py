"""Data cleaning and binning utilities."""

from __future__ import annotations

import numpy as np


def filter_assignment_quality(
    r_mag: np.ndarray,
    redshift: np.ndarray,
    redshift_error: np.ndarray,
    min_r_mag: float = 0.0,
    max_r_mag: float = 21.0,
    min_redshift: float = 0.01,
    max_redshift_error: float = 0.001,
) -> np.ndarray:
    """
    Apply assignment selection criteria.

    Keeps galaxies with:
    - r_mag >= min_r_mag
    - r_mag <= 21
    - redshift >= 0.01
    - redshift_error >= 0
    - redshift_error <= max_redshift_error
    """
    return (
        (r_mag >= min_r_mag)
        & (r_mag <= max_r_mag)
        & (redshift >= min_redshift)
        & (redshift_error >= 0.0)
        & (redshift_error <= max_redshift_error)
    )


def redshift_bin_edges(n_bins: int = 10, z_min: float = 0.0, z_max: float = 0.5) -> np.ndarray:
    """Evenly spaced redshift edges for assignment binning."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if z_max <= z_min:
        raise ValueError("z_max must be greater than z_min")
    return np.linspace(z_min, z_max, n_bins + 1)


def parse_bin_edges_csv(edges_csv: str) -> np.ndarray:
    """Parse comma-separated redshift bin edges."""
    parts = [p.strip() for p in edges_csv.split(",") if p.strip()]
    if len(parts) < 2:
        raise ValueError("At least two redshift bin edges are required.")
    try:
        edges = np.array([float(p) for p in parts], dtype=float)
    except ValueError as exc:
        raise ValueError("Could not parse z-bin-edges as floats.") from exc
    validate_bin_edges(edges)
    return edges


def validate_bin_edges(edges: np.ndarray) -> None:
    """Validate explicit redshift edges are finite and strictly increasing."""
    if edges.ndim != 1:
        raise ValueError("Bin edges must be a one-dimensional array.")
    if len(edges) < 2:
        raise ValueError("At least two bin edges are required.")
    if not np.all(np.isfinite(edges)):
        raise ValueError("All bin edges must be finite.")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("Bin edges must be strictly increasing.")


def resolve_redshift_edges(
    n_bins: int,
    z_min: float,
    z_max: float,
    z_bin_edges: str | None,
) -> np.ndarray:
    """Resolve bin edges from explicit list or equal-width bin count."""
    if z_bin_edges:
        return parse_bin_edges_csv(z_bin_edges)
    return redshift_bin_edges(n_bins=n_bins, z_min=z_min, z_max=z_max)


def split_by_redshift_bins(
    magnitudes: np.ndarray,
    redshift: np.ndarray,
    edges: np.ndarray,
) -> list[np.ndarray]:
    """Split magnitudes by redshift intervals [z_k, z_{k+1})."""
    subsets: list[np.ndarray] = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (redshift >= lo) & (redshift <= hi)
        else:
            mask = (redshift >= lo) & (redshift < hi)
        subsets.append(magnitudes[mask])
    return subsets


def redshift_bin_masks(redshift: np.ndarray, edges: np.ndarray) -> list[np.ndarray]:
    """Boolean masks for each interval [z_k, z_{k+1}), last bin right-inclusive."""
    validate_bin_edges(edges)
    masks: list[np.ndarray] = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            masks.append((redshift >= lo) & (redshift <= hi))
        else:
            masks.append((redshift >= lo) & (redshift < hi))
    return masks


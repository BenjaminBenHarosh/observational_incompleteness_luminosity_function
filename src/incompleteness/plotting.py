"""Plot helpers for assignment-style figures."""

from __future__ import annotations

import os
from pathlib import Path

_MPL_CACHE = Path(".mpl_cache")
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE.resolve()))

import matplotlib.pyplot as plt
import numpy as np

from .models import incomplete_schechter_mag_pdf, schechter_mag_pdf


def resolve_hist_bins(values: np.ndarray, bin_rule: str | int = "sturges") -> int:
    """Resolve histogram bin count using rule name or explicit integer."""
    n = int(np.asarray(values).size)
    if isinstance(bin_rule, int):
        return max(1, bin_rule)
    if bin_rule == "sturges":
        if n <= 1:
            return 1
        return max(1, int(np.ceil(np.log2(n) + 1)))
    raise ValueError(f"Unsupported histogram bin rule: {bin_rule}")


def plot_bin_hist_with_fits(
    magnitudes: np.ndarray,
    alpha_plain: float,
    mstar_plain: float,
    alpha_inc: float,
    mstar_inc: float,
    m0: float,
    output_path: str | Path,
    title: str,
    m_min: float = 11.0,
    m_max: float = 21.0,
    hist_bin_rule: str | int = "sturges",
    connect_bin_points: bool = True,
    show_bin_errorbars: bool = True,
    annotation_text: str | None = None,
) -> None:
    """Histogram of bin magnitudes with two fitted curves and midpoint points."""
    output_path = Path(output_path)
    grid = np.linspace(m_min, m_max, 500)
    n_bins = resolve_hist_bins(magnitudes, hist_bin_rule)
    hist_density, hist_edges = np.histogram(magnitudes, bins=n_bins, range=(m_min, m_max), density=True)
    hist_counts, _ = np.histogram(magnitudes, bins=hist_edges)
    hist_midpoints = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    widths = np.diff(hist_edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        hist_err = np.sqrt(hist_counts) / (max(len(magnitudes), 1) * widths)
    hist_err = np.where(np.isfinite(hist_err), hist_err, 0.0)

    plt.figure(figsize=(7, 4.5))
    plt.hist(
        magnitudes,
        bins=n_bins,
        range=(m_min, m_max),
        density=True,
        alpha=0.25,
        label=f"Histogram (Sturges: {n_bins} bins)" if hist_bin_rule == "sturges" else f"Histogram ({n_bins} bins)",
    )
    if connect_bin_points:
        plt.plot(hist_midpoints, hist_density, "k.-", linewidth=1.0, markersize=4.0, label="Bin-point density")
    else:
        plt.plot(hist_midpoints, hist_density, "ko", markersize=3.0, label="Bin-point density")
    if show_bin_errorbars:
        plt.errorbar(hist_midpoints, hist_density, yerr=hist_err, fmt="none", ecolor="black", alpha=0.45, capsize=2)
    plt.plot(grid, schechter_mag_pdf(grid, alpha=alpha_plain, m_star=mstar_plain, m_min=m_min, m_max=m_max), label="MLE plain")
    plt.plot(
        grid,
        incomplete_schechter_mag_pdf(grid, alpha=alpha_inc, m_star=mstar_inc, m0=m0, m_min=m_min, m_max=m_max),
        label="MLE incomplete",
    )
    plt.xlabel("Apparent magnitude r")
    plt.ylabel("Density")
    plt.title(title)
    if annotation_text:
        plt.text(
            0.02,
            0.98,
            annotation_text,
            transform=plt.gca().transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.75, "edgecolor": "0.7"},
        )
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_parameter_evolution(
    z_centers: np.ndarray,
    values: np.ndarray,
    ci_low: np.ndarray,
    ci_high: np.ndarray,
    ylabel: str,
    output_path: str | Path,
    title: str,
) -> None:
    """Plot parameter as function of redshift with confidence intervals."""
    output_path = Path(output_path)
    # Numerical/bootstrapping noise can occasionally invert CI bounds.
    # Matplotlib requires non-negative error bars.
    lower = np.maximum(values - ci_low, 0.0)
    upper = np.maximum(ci_high - values, 0.0)
    yerr = np.vstack([lower, upper])
    plt.figure(figsize=(7, 4.5))
    plt.errorbar(z_centers, values, yerr=yerr, fmt="o-", capsize=4)
    plt.xlabel("Redshift")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_combined_confidence_panels(
    z_centers: np.ndarray,
    plain_values: np.ndarray,
    plain_ci_low: np.ndarray,
    plain_ci_high: np.ndarray,
    inc_values: np.ndarray,
    inc_ci_low: np.ndarray,
    inc_ci_high: np.ndarray,
    *,
    ylabel: str,
    output_path: str | Path,
    title: str,
) -> None:
    """Create report-style two-panel confidence figure (plain vs incompleteness)."""
    output_path = Path(output_path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, vals, low, high, panel_title in [
        (axes[0], plain_values, plain_ci_low, plain_ci_high, "Plain Schechter"),
        (axes[1], inc_values, inc_ci_low, inc_ci_high, "Incompleteness-corrected"),
    ]:
        ax.plot(z_centers, vals, "o-", linewidth=1.5, markersize=3)
        ax.fill_between(z_centers, low, high, alpha=0.2)
        ax.set_xlabel("Redshift (z)")
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_eda_histogram(
    values: np.ndarray,
    *,
    xlabel: str,
    title: str,
    output_path: str | Path,
    bins: int = 20,
    bin_rule: str | int | None = None,
) -> None:
    output_path = Path(output_path)
    bins_to_use = resolve_hist_bins(values, bin_rule) if bin_rule is not None else bins
    plt.figure(figsize=(7, 4.5))
    plt.hist(values, bins=bins_to_use, alpha=0.8)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_eda_scatter(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    plt.figure(figsize=(7, 4.5))
    plt.scatter(x, y, s=5, alpha=0.5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_model_sweeps(
    *,
    output_dir: str | Path,
    m0: float,
    m_min: float = 11.0,
    m_max: float = 21.0,
) -> list[Path]:
    """Create model illustration plots for report-style interpretation."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(m_min, m_max, 500)
    created: list[Path] = []

    alpha_values = [-2.0, -1.0, 0.0, 1.0, 2.0]
    mstar_values = [13.0, 14.0, 15.0, 16.0, 17.0]
    ref_alpha = -1.0
    ref_mstar = 15.0

    plain_alpha_path = output_dir / "plain_vary_alpha.png"
    plt.figure(figsize=(7, 4.5))
    for alpha in alpha_values:
        plt.plot(grid, schechter_mag_pdf(grid, alpha=alpha, m_star=ref_mstar, m_min=m_min, m_max=m_max), label=f"alpha={alpha:g}")
    plt.xlabel("R magnitude")
    plt.ylabel("Probability density")
    plt.title("Schechter model (varying alpha)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plain_alpha_path, dpi=160)
    plt.close()
    created.append(plain_alpha_path)

    plain_mstar_path = output_dir / "plain_vary_mstar.png"
    plt.figure(figsize=(7, 4.5))
    for m_star in mstar_values:
        plt.plot(grid, schechter_mag_pdf(grid, alpha=ref_alpha, m_star=m_star, m_min=m_min, m_max=m_max), label=f"m_star={m_star:g}")
    plt.xlabel("R magnitude")
    plt.ylabel("Probability density")
    plt.title("Schechter model (varying m_star)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plain_mstar_path, dpi=160)
    plt.close()
    created.append(plain_mstar_path)

    inc_alpha_path = output_dir / "incomplete_vary_alpha.png"
    plt.figure(figsize=(7, 4.5))
    for alpha in alpha_values:
        plt.plot(
            grid,
            incomplete_schechter_mag_pdf(grid, alpha=alpha, m_star=ref_mstar, m0=m0, m_min=m_min, m_max=m_max),
            label=f"alpha={alpha:g}",
        )
    plt.xlabel("R magnitude")
    plt.ylabel("Probability density")
    plt.title("Incompleteness model (varying alpha)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(inc_alpha_path, dpi=160)
    plt.close()
    created.append(inc_alpha_path)

    inc_mstar_path = output_dir / "incomplete_vary_mstar.png"
    plt.figure(figsize=(7, 4.5))
    for m_star in mstar_values:
        plt.plot(
            grid,
            incomplete_schechter_mag_pdf(grid, alpha=ref_alpha, m_star=m_star, m0=m0, m_min=m_min, m_max=m_max),
            label=f"m_star={m_star:g}",
        )
    plt.xlabel("R magnitude")
    plt.ylabel("Probability density")
    plt.title("Incompleteness model (varying m_star)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(inc_mstar_path, dpi=160)
    plt.close()
    created.append(inc_mstar_path)
    return created


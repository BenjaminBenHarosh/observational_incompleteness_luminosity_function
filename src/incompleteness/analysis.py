"""End-to-end analysis pipeline for report-aligned workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from loguru import logger

from .fitting import FitQuality, bootstrap_ci, fit_quality_metrics, fit_schechter_bin, fit_schechter_bin_with_m0
from .io import load_cleaned_table, load_sdss_csv
from .plotting import (
    plot_bin_hist_with_fits,
    plot_eda_histogram,
    plot_eda_scatter,
    plot_model_sweeps,
    plot_parameter_evolution,
    resolve_hist_bins,
)
from .propagation import propagated_abs_mag_sigma_from_redshift, representative_bin_redshift_error
from .reporting import dataset_summary, write_json, write_rows, write_run_manifest
from .utils import redshift_bin_masks, resolve_redshift_edges


@dataclass
class BinSummary:
    bin_index: int
    z_low: float
    z_high: float
    n: int
    alpha_plain: float
    mstar_plain: float
    alpha_inc: float
    mstar_inc: float
    alpha_plain_ci_low: float
    alpha_plain_ci_high: float
    mstar_plain_ci_low: float
    mstar_plain_ci_high: float
    alpha_inc_ci_low: float
    alpha_inc_ci_high: float
    mstar_inc_ci_low: float
    mstar_inc_ci_high: float
    m0_used: float
    z_median: float
    zerr_median: float
    nll_plain: float
    aic_plain: float
    bic_plain: float
    ks_plain: float
    rmse_plain: float
    nll_inc: float
    aic_inc: float
    bic_inc: float
    ks_inc: float
    rmse_inc: float
    delta_aic_inc_minus_plain: float
    delta_bic_inc_minus_plain: float


def _adaptive_m0(z_mid: float, base_m0: float, highz_m0: float, threshold: float = 0.3) -> float:
    return highz_m0 if z_mid > threshold else base_m0


def run_pipeline(
    data_csv: str | Path,
    output_dir: str | Path = "results",
    n_boot: int = 200,
    base_m0: float = 17.6,
    highz_m0: float = 19.1,
    use_adaptive_m0: bool = True,
    n_bins: int = 10,
    z_min: float = 0.0,
    z_max: float = 0.5,
    z_bin_edges: str | None = None,
    min_r_mag: float = 0.0,
    max_r_mag: float = 21.0,
    min_redshift: float = 0.01,
    max_redshift_error: float = 0.001,
    run_mode: str = "from-raw",
    cleaned_data: str | Path | None = None,
    output_table_format: str = "both",
    random_seed: int = 7,
    generate_eda: bool = True,
    generate_model_plots: bool = True,
    incompleteness_mode: str = "adaptive",
    m0_bounds: tuple[float, float] = (15.0, 21.0),
    hist_bin_rule: str = "sturges",
) -> list[BinSummary]:
    """Run full report-aligned pipeline and export tables/plots."""
    logger.info("Loading data from {}", data_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_table_format not in {"csv", "parquet", "both"}:
        raise ValueError("output_table_format must be one of: csv, parquet, both")

    created_outputs: list[str] = []
    eda_dir = output_dir / "eda"
    fits_dir = output_dir / "fits"
    model_dir = output_dir / "models"
    summary_dir = output_dir / "summaries"
    intermediate_dir = output_dir / "intermediate"
    fits_dir.mkdir(parents=True, exist_ok=True)

    if run_mode not in {"from-raw", "from-cleaned"}:
        raise ValueError("run_mode must be one of: from-raw, from-cleaned")
    if incompleteness_mode not in {"fixed", "adaptive", "fit-m0"}:
        raise ValueError("incompleteness_mode must be one of: fixed, adaptive, fit-m0")

    if run_mode == "from-cleaned":
        cleaned_path = Path(cleaned_data) if cleaned_data else intermediate_dir / "cleaned_data.csv"
        cleaned = load_cleaned_table(cleaned_path)
        r_mag_clean = np.asarray(cleaned["r_mag"], dtype=float)
        z_clean = np.asarray(cleaned["redshift"], dtype=float)
        redshift_error_clean = np.asarray(cleaned["redshift_error"], dtype=float)
        logger.info("Loaded cleaned dataset from {}", cleaned_path)
        outlier_counts = {}
    else:
        data = load_sdss_csv(data_csv)
        r_mag = np.asarray(data["r_mag"], dtype=float)
        redshift = np.asarray(data["redshift"], dtype=float)
        redshift_error = np.asarray(data["redshift_error"], dtype=float)

        if generate_eda:
            plot_eda_histogram(
                r_mag,
                xlabel="R magnitude",
                title="Magnitude histogram before filtering",
                output_path=eda_dir / "magnitude_before.png",
                bin_rule=hist_bin_rule,
            )
            plot_eda_histogram(
                redshift,
                xlabel="Redshift",
                title="Redshift histogram before filtering",
                output_path=eda_dir / "redshift_before.png",
                bin_rule=hist_bin_rule,
            )
            plot_eda_scatter(
                redshift,
                r_mag,
                xlabel="Redshift",
                ylabel="R magnitude",
                title="Magnitude vs redshift before filtering",
                output_path=eda_dir / "scatter_before.png",
            )
            created_outputs.extend(
                [
                    str(eda_dir / "magnitude_before.png"),
                    str(eda_dir / "redshift_before.png"),
                    str(eda_dir / "scatter_before.png"),
                ]
            )

        keep_r_min = r_mag >= min_r_mag
        keep_r_max = r_mag <= max_r_mag
        keep_z = redshift >= min_redshift
        keep_zerr = redshift_error <= max_redshift_error
        mask = keep_r_min & keep_r_max & keep_z & keep_zerr
        outlier_counts = {
            "removed_r_mag_lt_min": int((~keep_r_min).sum()),
            "removed_r_mag_gt_max": int((~keep_r_max).sum()),
            "removed_redshift_lt_min": int((~keep_z).sum()),
            "removed_redshift_error_gt_max": int((~keep_zerr).sum()),
            "removed_total": int((~mask).sum()),
            "kept_total": int(mask.sum()),
        }
        r_mag_clean = r_mag[mask]
        z_clean = redshift[mask]
        redshift_error_clean = redshift_error[mask]
        logger.info("Quality filter kept {} / {} galaxies", len(r_mag_clean), len(r_mag))

        raw_summary = dataset_summary(
            r_mag=r_mag,
            redshift=redshift,
            redshift_error=redshift_error,
            label="raw",
            outlier_counts=outlier_counts,
        )
        cleaned_summary = dataset_summary(
            r_mag=r_mag_clean,
            redshift=z_clean,
            redshift_error=redshift_error_clean,
            label="cleaned",
            outlier_counts=outlier_counts,
        )
        write_json(summary_dir / "raw_summary.json", raw_summary)
        write_json(summary_dir / "cleaned_summary.json", cleaned_summary)
        created_outputs.extend([str(summary_dir / "raw_summary.json"), str(summary_dir / "cleaned_summary.json")])

        cleaned_rows = [
            {
                "r_mag": float(mm),
                "redshift": float(zz),
                "redshift_error": float(ee),
            }
            for mm, zz, ee in zip(r_mag_clean, z_clean, redshift_error_clean)
        ]
        created_outputs.extend(
            str(p) for p in write_rows(intermediate_dir / "cleaned_data", cleaned_rows, output_table_format)
        )

        if generate_eda:
            plot_eda_histogram(
                r_mag_clean,
                xlabel="R magnitude",
                title="Magnitude histogram after filtering",
                output_path=eda_dir / "magnitude_after.png",
                bin_rule=hist_bin_rule,
            )
            plot_eda_histogram(
                z_clean,
                xlabel="Redshift",
                title="Redshift histogram after filtering",
                output_path=eda_dir / "redshift_after.png",
                bin_rule=hist_bin_rule,
            )
            plot_eda_scatter(
                z_clean,
                r_mag_clean,
                xlabel="Redshift",
                ylabel="R magnitude",
                title="Magnitude vs redshift after filtering",
                output_path=eda_dir / "scatter_after.png",
            )
            created_outputs.extend(
                [
                    str(eda_dir / "magnitude_after.png"),
                    str(eda_dir / "redshift_after.png"),
                    str(eda_dir / "scatter_after.png"),
                ]
            )

    if generate_model_plots:
        created_outputs.extend(str(p) for p in plot_model_sweeps(output_dir=model_dir, m0=base_m0))

    edges = resolve_redshift_edges(n_bins=n_bins, z_min=z_min, z_max=z_max, z_bin_edges=z_bin_edges)
    masks = redshift_bin_masks(z_clean, edges)
    mag_subsets = [r_mag_clean[m] for m in masks]
    z_subsets = [z_clean[m] for m in masks]
    zerr_subsets = [redshift_error_clean[m] for m in masks]

    summaries: list[BinSummary] = []

    for i, (mags, zvals, zerrs) in enumerate(zip(mag_subsets, z_subsets, zerr_subsets)):
        z_low, z_high = float(edges[i]), float(edges[i + 1])
        z_mid = (z_low + z_high) / 2.0
        if incompleteness_mode == "fixed":
            m0 = base_m0
        elif incompleteness_mode == "adaptive":
            m0 = _adaptive_m0(z_mid, base_m0=base_m0, highz_m0=highz_m0) if use_adaptive_m0 else base_m0
        else:
            m0 = base_m0

        fit_plain = fit_schechter_bin(mags, with_incompleteness=False, m0=m0)
        if incompleteness_mode == "fit-m0":
            fit_inc = fit_schechter_bin_with_m0(mags, m0_init=m0, m0_bounds=m0_bounds)
            m0 = fit_inc.m0
        else:
            fit_inc = fit_schechter_bin(mags, with_incompleteness=True, m0=m0)
        logger.debug(
            "Bin {} [{:.2f}, {:.2f}] n={} m0={:.1f} plain_ok={} inc_ok={}",
            i,
            z_low,
            z_high,
            len(mags),
            m0,
            fit_plain.success,
            fit_inc.success,
        )
        ci_plain = bootstrap_ci(mags, with_incompleteness=False, m0=m0, n_boot=n_boot, random_seed=random_seed)
        ci_inc = bootstrap_ci(mags, with_incompleteness=True, m0=m0, n_boot=n_boot, random_seed=random_seed)
        quality_plain = _safe_quality(
            mags,
            alpha=fit_plain.alpha,
            m_star=fit_plain.m_star,
            with_incompleteness=False,
            m0=m0,
            n_params=2,
            n_bins_hist=resolve_hist_bins(mags, hist_bin_rule),
        )
        quality_inc = _safe_quality(
            mags,
            alpha=fit_inc.alpha,
            m_star=fit_inc.m_star,
            with_incompleteness=True,
            m0=m0,
            n_params=(3 if incompleteness_mode == "fit-m0" else 2),
            n_bins_hist=resolve_hist_bins(mags, hist_bin_rule),
        )

        if fit_plain.success and fit_inc.success and len(mags) > 0:
            plot_bin_hist_with_fits(
                mags,
                alpha_plain=fit_plain.alpha,
                mstar_plain=fit_plain.m_star,
                alpha_inc=fit_inc.alpha,
                mstar_inc=fit_inc.m_star,
                m0=m0,
                output_path=fits_dir / f"bin_{i:02d}_fit.png",
                title=f"z in [{z_low:.2f}, {z_high:.2f}]  n={len(mags)}  m0={m0:.1f}",
                hist_bin_rule=hist_bin_rule,
            )

        z_med, zerr_med = representative_bin_redshift_error(zvals, zerrs)

        summaries.append(
            BinSummary(
                bin_index=i,
                z_low=z_low,
                z_high=z_high,
                n=len(mags),
                alpha_plain=fit_plain.alpha,
                mstar_plain=fit_plain.m_star,
                alpha_inc=fit_inc.alpha,
                mstar_inc=fit_inc.m_star,
                alpha_plain_ci_low=ci_plain["alpha"][0],
                alpha_plain_ci_high=ci_plain["alpha"][1],
                mstar_plain_ci_low=ci_plain["m_star"][0],
                mstar_plain_ci_high=ci_plain["m_star"][1],
                alpha_inc_ci_low=ci_inc["alpha"][0],
                alpha_inc_ci_high=ci_inc["alpha"][1],
                mstar_inc_ci_low=ci_inc["m_star"][0],
                mstar_inc_ci_high=ci_inc["m_star"][1],
                m0_used=m0,
                z_median=z_med,
                zerr_median=zerr_med,
                nll_plain=quality_plain.nll,
                aic_plain=quality_plain.aic,
                bic_plain=quality_plain.bic,
                ks_plain=quality_plain.ks_stat,
                rmse_plain=quality_plain.rmse_density,
                nll_inc=quality_inc.nll,
                aic_inc=quality_inc.aic,
                bic_inc=quality_inc.bic,
                ks_inc=quality_inc.ks_stat,
                rmse_inc=quality_inc.rmse_density,
                delta_aic_inc_minus_plain=(quality_inc.aic - quality_plain.aic),
                delta_bic_inc_minus_plain=(quality_inc.bic - quality_plain.bic),
            )
        )
    created_outputs.extend(str(p) for p in _write_summary_tables(output_dir, summaries, output_table_format))
    created_outputs.extend(str(p) for p in _write_confidence_tables(output_dir, summaries, output_table_format))
    created_outputs.extend(str(p) for p in _write_fit_quality_tables(output_dir, summaries, output_table_format))
    created_outputs.extend(str(p) for p in _write_absolute_tables(output_dir, summaries, output_table_format))
    created_outputs.extend(str(p) for p in _plot_summary_parameters(output_dir, summaries))
    write_run_manifest(
        output_dir / "run_manifest.json",
        source_path=str(data_csv),
        params={
            "n_boot": n_boot,
            "base_m0": base_m0,
            "highz_m0": highz_m0,
            "use_adaptive_m0": use_adaptive_m0,
            "n_bins": n_bins,
            "z_min": z_min,
            "z_max": z_max,
            "z_bin_edges": z_bin_edges,
            "min_r_mag": min_r_mag,
            "run_mode": run_mode,
            "output_table_format": output_table_format,
            "random_seed": random_seed,
            "incompleteness_mode": incompleteness_mode,
            "m0_bounds": [float(m0_bounds[0]), float(m0_bounds[1])],
            "hist_bin_rule": hist_bin_rule,
        },
        outputs=created_outputs,
    )
    created_outputs.append(str(output_dir / "run_manifest.json"))
    logger.info("Generated {} output artifacts", len(created_outputs))
    return summaries


def _write_summary_tables(path: Path, summaries: list[BinSummary], table_format: str) -> list[Path]:
    rows = [asdict(r) for r in summaries]
    return write_rows(path / "bin_fit_summary", rows, table_format)


def _write_confidence_tables(path: Path, summaries: list[BinSummary], table_format: str) -> list[Path]:
    rows: list[dict[str, float | int]] = []
    for r in summaries:
        rows.append(
            {
                "bin_index": r.bin_index,
                "z_low": r.z_low,
                "z_high": r.z_high,
                "alpha_plain_ci_low": r.alpha_plain_ci_low,
                "alpha_plain_ci_high": r.alpha_plain_ci_high,
                "mstar_plain_ci_low": r.mstar_plain_ci_low,
                "mstar_plain_ci_high": r.mstar_plain_ci_high,
                "alpha_inc_ci_low": r.alpha_inc_ci_low,
                "alpha_inc_ci_high": r.alpha_inc_ci_high,
                "mstar_inc_ci_low": r.mstar_inc_ci_low,
                "mstar_inc_ci_high": r.mstar_inc_ci_high,
            }
        )
    return write_rows(path / "bin_confidence_summary", rows, table_format)


def _write_fit_quality_tables(path: Path, summaries: list[BinSummary], table_format: str) -> list[Path]:
    rows: list[dict[str, float | int]] = []
    for r in summaries:
        rows.append(
            {
                "bin_index": r.bin_index,
                "z_low": r.z_low,
                "z_high": r.z_high,
                "n": r.n,
                "nll_plain": r.nll_plain,
                "aic_plain": r.aic_plain,
                "bic_plain": r.bic_plain,
                "ks_plain": r.ks_plain,
                "rmse_plain": r.rmse_plain,
                "nll_inc": r.nll_inc,
                "aic_inc": r.aic_inc,
                "bic_inc": r.bic_inc,
                "ks_inc": r.ks_inc,
                "rmse_inc": r.rmse_inc,
                "delta_aic_inc_minus_plain": r.delta_aic_inc_minus_plain,
                "delta_bic_inc_minus_plain": r.delta_bic_inc_minus_plain,
            }
        )
    return write_rows(path / "bin_fit_quality_summary", rows, table_format)


def _safe_quality(
    magnitudes: np.ndarray,
    *,
    alpha: float,
    m_star: float,
    with_incompleteness: bool,
    m0: float,
    n_params: int,
    n_bins_hist: int,
) -> FitQuality:
    if len(magnitudes) == 0 or not np.isfinite(alpha) or not np.isfinite(m_star):
        return FitQuality(nll=np.nan, aic=np.nan, bic=np.nan, ks_stat=np.nan, rmse_density=np.nan)
    return fit_quality_metrics(
        magnitudes,
        alpha=alpha,
        m_star=m_star,
        with_incompleteness=with_incompleteness,
        m0=m0,
        n_params=n_params,
        n_bins_hist=n_bins_hist,
    )


def _to_absolute_mstar(apparent_mstar: float, z_mid: float, h0: float = 70.0, c_km_s: float = 299792.458) -> float:
    if not np.isfinite(apparent_mstar) or z_mid <= 0:
        return np.nan
    d_mpc = (c_km_s / h0) * z_mid
    d_pc = d_mpc * 1e6
    distance_modulus = 5.0 * np.log10(d_pc / 10.0)
    return float(apparent_mstar - distance_modulus)


def _write_absolute_tables(path: Path, summaries: list[BinSummary], table_format: str) -> list[Path]:
    rows: list[dict[str, float | int]] = []
    for r in summaries:
        z_mid = (r.z_low + r.z_high) / 2.0
        rows.append(
            {
                "bin_index": r.bin_index,
                "z_mid": z_mid,
                "z_median": r.z_median,
                "zerr_median": r.zerr_median,
                "mstar_plain_abs": _to_absolute_mstar(r.mstar_plain, z_mid),
                "mstar_inc_abs": _to_absolute_mstar(r.mstar_inc, z_mid),
                "mstar_plain_abs_ci_low": _to_absolute_mstar(r.mstar_plain_ci_low, z_mid),
                "mstar_plain_abs_ci_high": _to_absolute_mstar(r.mstar_plain_ci_high, z_mid),
                "mstar_inc_abs_ci_low": _to_absolute_mstar(r.mstar_inc_ci_low, z_mid),
                "mstar_inc_abs_ci_high": _to_absolute_mstar(r.mstar_inc_ci_high, z_mid),
                "mstar_abs_sigma_from_zerr": propagated_abs_mag_sigma_from_redshift(
                    z_mid,
                    r.zerr_median,
                ),
            }
        )
    return write_rows(path / "bin_absolute_summary", rows, table_format)


def _plot_summary_parameters(output_dir: Path, summaries: list[BinSummary]) -> list[Path]:
    arr = summaries
    z_centers = np.array([(r.z_low + r.z_high) / 2.0 for r in arr], dtype=float)
    created: list[Path] = []

    plain_alpha = np.array([r.alpha_plain for r in arr], dtype=float)
    plain_alpha_lo = np.array([r.alpha_plain_ci_low for r in arr], dtype=float)
    plain_alpha_hi = np.array([r.alpha_plain_ci_high for r in arr], dtype=float)
    inc_alpha = np.array([r.alpha_inc for r in arr], dtype=float)
    inc_alpha_lo = np.array([r.alpha_inc_ci_low for r in arr], dtype=float)
    inc_alpha_hi = np.array([r.alpha_inc_ci_high for r in arr], dtype=float)

    plain_m = np.array([r.mstar_plain for r in arr], dtype=float)
    plain_m_lo = np.array([r.mstar_plain_ci_low for r in arr], dtype=float)
    plain_m_hi = np.array([r.mstar_plain_ci_high for r in arr], dtype=float)
    inc_m = np.array([r.mstar_inc for r in arr], dtype=float)
    inc_m_lo = np.array([r.mstar_inc_ci_low for r in arr], dtype=float)
    inc_m_hi = np.array([r.mstar_inc_ci_high for r in arr], dtype=float)

    plot_parameter_evolution(
        z_centers,
        plain_alpha,
        plain_alpha_lo,
        plain_alpha_hi,
        ylabel="alpha",
        output_path=output_dir / "alpha_vs_z_plain.png",
        title="alpha vs redshift (plain Schechter)",
    )
    created.append(output_dir / "alpha_vs_z_plain.png")
    plot_parameter_evolution(
        z_centers,
        inc_alpha,
        inc_alpha_lo,
        inc_alpha_hi,
        ylabel="alpha",
        output_path=output_dir / "alpha_vs_z_incomplete.png",
        title="alpha vs redshift (incompleteness corrected)",
    )
    created.append(output_dir / "alpha_vs_z_incomplete.png")
    plot_parameter_evolution(
        z_centers,
        plain_m,
        plain_m_lo,
        plain_m_hi,
        ylabel="m_star",
        output_path=output_dir / "mstar_vs_z_plain.png",
        title="m_star vs redshift (plain Schechter)",
    )
    created.append(output_dir / "mstar_vs_z_plain.png")
    plot_parameter_evolution(
        z_centers,
        inc_m,
        inc_m_lo,
        inc_m_hi,
        ylabel="m_star",
        output_path=output_dir / "mstar_vs_z_incomplete.png",
        title="m_star vs redshift (incompleteness corrected)",
    )
    created.append(output_dir / "mstar_vs_z_incomplete.png")

    plain_abs = np.array([_to_absolute_mstar(r.mstar_plain, z) for r, z in zip(arr, z_centers)], dtype=float)
    plain_abs_lo = np.array([_to_absolute_mstar(r.mstar_plain_ci_low, z) for r, z in zip(arr, z_centers)], dtype=float)
    plain_abs_hi = np.array([_to_absolute_mstar(r.mstar_plain_ci_high, z) for r, z in zip(arr, z_centers)], dtype=float)
    inc_abs = np.array([_to_absolute_mstar(r.mstar_inc, z) for r, z in zip(arr, z_centers)], dtype=float)
    inc_abs_lo = np.array([_to_absolute_mstar(r.mstar_inc_ci_low, z) for r, z in zip(arr, z_centers)], dtype=float)
    inc_abs_hi = np.array([_to_absolute_mstar(r.mstar_inc_ci_high, z) for r, z in zip(arr, z_centers)], dtype=float)

    plot_parameter_evolution(
        z_centers,
        plain_abs,
        plain_abs_lo,
        plain_abs_hi,
        ylabel="M_star",
        output_path=output_dir / "mstar_absolute_vs_z_plain.png",
        title="M_star vs redshift (plain, absolute magnitude)",
    )
    created.append(output_dir / "mstar_absolute_vs_z_plain.png")
    plot_parameter_evolution(
        z_centers,
        inc_abs,
        inc_abs_lo,
        inc_abs_hi,
        ylabel="M_star",
        output_path=output_dir / "mstar_absolute_vs_z_incomplete.png",
        title="M_star vs redshift (incompleteness corrected, absolute magnitude)",
    )
    created.append(output_dir / "mstar_absolute_vs_z_incomplete.png")
    return created


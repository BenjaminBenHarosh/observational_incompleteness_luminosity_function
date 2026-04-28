"""Command line interface for incompleteness pipeline."""

from __future__ import annotations

from pathlib import Path

import click
from loguru import logger

from .analysis import run_pipeline


def _configure_logging(verbose: bool) -> None:
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        lambda msg: click.echo(msg, nl=False, err=False),
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )


@click.command(help="Run Schechter luminosity fitting with observational incompleteness.")
@click.option(
    "--data",
    type=click.Path(path_type=Path),
    default=Path("data/SDSS_16_r-band_galaxy_data.csv"),
    show_default=True,
    help="Path to SDSS CSV file.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("results"),
    show_default=True,
    help="Directory for plots/tables.",
)
@click.option(
    "--n-boot",
    type=int,
    default=100,
    show_default=True,
    help="Bootstrap iterations per bin.",
)
@click.option(
    "--m0",
    type=float,
    default=17.6,
    show_default=True,
    help="Base incompleteness m0 for low-redshift bins.",
)
@click.option(
    "--highz-m0",
    type=float,
    default=19.1,
    show_default=True,
    help="Alternative m0 for z > 0.3 bins.",
)
@click.option(
    "--fixed-m0",
    is_flag=True,
    default=False,
    help="Use only --m0 for all bins (disables z-dependent m0).",
)
@click.option(
    "--verbose",
    is_flag=True,
    default=False,
    help="Enable debug-level logging.",
)
@click.option("--n-bins", type=int, default=10, show_default=True, help="Number of equal-width redshift bins.")
@click.option(
    "--z-bin-edges",
    type=str,
    default=None,
    help="Optional comma-separated custom redshift bin edges (overrides --n-bins).",
)
@click.option("--z-min", type=float, default=0.0, show_default=True, help="Minimum redshift for equal-width bins.")
@click.option("--z-max", type=float, default=0.5, show_default=True, help="Maximum redshift for equal-width bins.")
@click.option("--min-r-mag", type=float, default=0.0, show_default=True, help="Outlier cutoff: keep r_mag >= min-r-mag.")
@click.option("--max-r-mag", type=float, default=21.0, show_default=True, help="Outlier cutoff: keep r_mag <= max-r-mag.")
@click.option("--min-redshift", type=float, default=0.01, show_default=True, help="Outlier cutoff: keep redshift >= min-redshift.")
@click.option(
    "--max-redshift-error",
    type=float,
    default=0.001,
    show_default=True,
    help="Outlier cutoff: keep redshift_error <= max-redshift-error.",
)
@click.option(
    "--run-mode",
    type=click.Choice(["from-raw", "from-cleaned"]),
    default="from-raw",
    show_default=True,
    help="Use raw input (with cleaning) or previously cleaned artifact.",
)
@click.option(
    "--cleaned-data",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to cleaned CSV artifact when --run-mode=from-cleaned.",
)
@click.option(
    "--output-table-format",
    type=click.Choice(["csv", "parquet", "both"]),
    default="both",
    show_default=True,
    help="Tabular output format.",
)
@click.option("--random-seed", type=int, default=7, show_default=True, help="Random seed for bootstrap reproducibility.")
@click.option(
    "--incompleteness-mode",
    type=click.Choice(["fixed", "adaptive", "fit-m0"]),
    default="adaptive",
    show_default=True,
    help="How to set incompleteness m0 during fitting.",
)
@click.option("--m0-min", type=float, default=15.0, show_default=True, help="Lower bound for fitted m0 in fit-m0 mode.")
@click.option("--m0-max", type=float, default=21.0, show_default=True, help="Upper bound for fitted m0 in fit-m0 mode.")
@click.option(
    "--hist-bin-rule",
    type=click.Choice(["sturges"]),
    default="sturges",
    show_default=True,
    help="Histogram bin rule for report-style visual diagnostics.",
)
@click.option("--no-eda", is_flag=True, default=False, help="Skip EDA plot generation.")
@click.option("--no-model-plots", is_flag=True, default=False, help="Skip model sweep plot generation.")
@click.option("--progress/--no-progress", default=True, show_default=True, help="Show progress bars during fitting.")
def cli(
    data: Path,
    output: Path,
    n_boot: int,
    m0: float,
    highz_m0: float,
    fixed_m0: bool,
    verbose: bool,
    n_bins: int,
    z_bin_edges: str | None,
    z_min: float,
    z_max: float,
    min_r_mag: float,
    max_r_mag: float,
    min_redshift: float,
    max_redshift_error: float,
    run_mode: str,
    cleaned_data: Path | None,
    output_table_format: str,
    random_seed: int,
    incompleteness_mode: str,
    m0_min: float,
    m0_max: float,
    hist_bin_rule: str,
    no_eda: bool,
    no_model_plots: bool,
    progress: bool,
) -> None:
    _configure_logging(verbose)
    logger.info("Starting incompleteness pipeline")
    logger.debug(
        "Options: data={}, output={}, n_boot={}, m0={}, highz_m0={}, fixed_m0={}, n_bins={}, z_bin_edges={}",
        data,
        output,
        n_boot,
        m0,
        highz_m0,
        fixed_m0,
        n_bins,
        z_bin_edges,
    )

    summaries = run_pipeline(
        data_csv=data,
        output_dir=output,
        n_boot=n_boot,
        base_m0=m0,
        highz_m0=highz_m0,
        use_adaptive_m0=(not fixed_m0),
        n_bins=n_bins,
        z_min=z_min,
        z_max=z_max,
        z_bin_edges=z_bin_edges,
        min_r_mag=min_r_mag,
        max_r_mag=max_r_mag,
        min_redshift=min_redshift,
        max_redshift_error=max_redshift_error,
        run_mode=run_mode,
        cleaned_data=cleaned_data,
        output_table_format=output_table_format,
        random_seed=random_seed,
        incompleteness_mode=incompleteness_mode,
        m0_bounds=(m0_min, m0_max),
        hist_bin_rule=hist_bin_rule,
        generate_eda=(not no_eda),
        generate_model_plots=(not no_model_plots),
        show_progress=progress,
    )
    successful = sum(int(not (s.alpha_plain != s.alpha_plain or s.alpha_inc != s.alpha_inc)) for s in summaries)
    logger.info("Completed pipeline. Bins processed: {}; bins with fitted parameters: {}.", len(summaries), successful)
    logger.info("Outputs written to: {}", output)


def main() -> None:
    cli()


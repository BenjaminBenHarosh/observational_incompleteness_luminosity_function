"""Parameter fitting and bootstrap confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kstest

from .models import incomplete_schechter_mag_pdf, schechter_mag_pdf

ALPHA_BOUNDS = (-3.5, 1.0)
MSTAR_BOUNDS = (10.0, 25.0)
DEFAULT_M0_BOUNDS = (15.0, 21.0)
SOFT_PENALTY_SCALE = 1e6


@dataclass
class FitResult:
    alpha: float
    m_star: float
    success: bool
    n: int
    m0: float = np.nan


@dataclass
class FitQuality:
    nll: float
    aic: float
    bic: float
    ks_stat: float
    rmse_density: float


def _soft_bound_penalty(value: float, lower: float, upper: float, scale: float = SOFT_PENALTY_SCALE) -> float:
    """Quadratic penalty outside [lower, upper], zero inside."""
    if value < lower:
        d = lower - value
        return scale * d * d
    if value > upper:
        d = value - upper
        return scale * d * d
    return 0.0


def _safe_pdf_logloss(pdf_values: np.ndarray) -> tuple[float, float]:
    """Return finite NLL and finite-value penalty."""
    finite_mask = np.isfinite(pdf_values)
    invalid_count = int((~finite_mask).sum())
    if invalid_count > 0:
        # Replace invalid values with tiny density so objective stays finite.
        pdf_values = np.where(finite_mask, pdf_values, 1e-300)
    p = np.clip(pdf_values, 1e-300, None)
    nll = float(-np.sum(np.log(p)))
    penalty = float(invalid_count) * SOFT_PENALTY_SCALE
    return nll, penalty


def _neg_log_likelihood(
    params: np.ndarray,
    m: np.ndarray,
    with_incompleteness: bool,
    m0: float,
    m_min: float,
    m_max: float,
) -> float:
    alpha, m_star = params
    penalty = 0.0
    penalty += _soft_bound_penalty(alpha, *ALPHA_BOUNDS)
    penalty += _soft_bound_penalty(m_star, *MSTAR_BOUNDS)

    if with_incompleteness:
        p = incomplete_schechter_mag_pdf(m, alpha=alpha, m_star=m_star, m0=m0, m_min=m_min, m_max=m_max)
    else:
        p = schechter_mag_pdf(m, alpha=alpha, m_star=m_star, m_min=m_min, m_max=m_max)

    nll, pdf_penalty = _safe_pdf_logloss(p)
    return nll + penalty + pdf_penalty


def fit_schechter_bin(
    magnitudes: np.ndarray,
    with_incompleteness: bool,
    m0: float,
    m_min: float = 11.0,
    m_max: float = 21.0,
    init_alpha: float = -1.0,
    init_m_star: float = 15.0,
) -> FitResult:
    """Fit Schechter parameters by MLE for one redshift bin."""
    if len(magnitudes) < 5:
        return FitResult(alpha=np.nan, m_star=np.nan, success=False, n=len(magnitudes))

    res = minimize(
        _neg_log_likelihood,
        x0=np.array([init_alpha, init_m_star]),
        args=(magnitudes, with_incompleteness, m0, m_min, m_max),
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-4},
    )
    return FitResult(
        alpha=float(res.x[0]),
        m_star=float(res.x[1]),
        success=bool(res.success),
        n=len(magnitudes),
        m0=float(m0),
    )


def fit_schechter_bin_with_m0(
    magnitudes: np.ndarray,
    *,
    m0_init: float = 17.6,
    m0_bounds: tuple[float, float] = (15.0, 21.0),
    m_min: float = 11.0,
    m_max: float = 21.0,
    init_alpha: float = -1.0,
    init_m_star: float = 15.0,
) -> FitResult:
    """Fit Schechter+incompleteness with free m0 for one bin."""
    if len(magnitudes) < 5:
        return FitResult(alpha=np.nan, m_star=np.nan, success=False, n=len(magnitudes), m0=np.nan)

    def objective(params: np.ndarray) -> float:
        alpha, m_star, m0 = params
        penalty = 0.0
        penalty += _soft_bound_penalty(alpha, *ALPHA_BOUNDS)
        penalty += _soft_bound_penalty(m_star, *MSTAR_BOUNDS)
        penalty += _soft_bound_penalty(m0, float(m0_bounds[0]), float(m0_bounds[1]))
        p = incomplete_schechter_mag_pdf(
            np.asarray(magnitudes, dtype=float),
            alpha=alpha,
            m_star=m_star,
            m0=m0,
            m_min=m_min,
            m_max=m_max,
        )
        nll, pdf_penalty = _safe_pdf_logloss(p)
        return nll + penalty + pdf_penalty

    x0 = np.array([init_alpha, init_m_star, float(np.clip(m0_init, m0_bounds[0], m0_bounds[1]))], dtype=float)
    res = minimize(
        objective,
        x0=x0,
        method="Nelder-Mead",
        options={"maxiter": 3000, "xatol": 1e-4, "fatol": 1e-4},
    )
    return FitResult(
        alpha=float(res.x[0]),
        m_star=float(res.x[1]),
        success=bool(res.success),
        n=len(magnitudes),
        m0=float(res.x[2]),
    )


def bootstrap_ci(
    magnitudes: np.ndarray,
    with_incompleteness: bool,
    m0: float,
    n_boot: int = 200,
    ci_level: float = 0.90,
    random_seed: int = 7,
    show_progress: bool = False,
    progress_desc: str | None = None,
) -> dict[str, tuple[float, float]]:
    """Bootstrap confidence intervals for alpha and m_star."""
    rng = np.random.default_rng(random_seed)
    alpha_samples: list[float] = []
    m_star_samples: list[float] = []

    if len(magnitudes) < 5:
        return {"alpha": (np.nan, np.nan), "m_star": (np.nan, np.nan)}

    iterator = range(n_boot)
    if show_progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, desc=progress_desc or "bootstrap", leave=False)
        except Exception:
            pass

    for _ in iterator:
        sample = rng.choice(magnitudes, size=len(magnitudes), replace=True)
        fit = fit_schechter_bin(sample, with_incompleteness=with_incompleteness, m0=m0)
        if fit.success:
            alpha_samples.append(fit.alpha)
            m_star_samples.append(fit.m_star)

    if len(alpha_samples) < 5:
        return {"alpha": (np.nan, np.nan), "m_star": (np.nan, np.nan)}

    low = (1.0 - ci_level) / 2.0
    high = 1.0 - low
    return {
        "alpha": (float(np.quantile(alpha_samples, low)), float(np.quantile(alpha_samples, high))),
        "m_star": (float(np.quantile(m_star_samples, low)), float(np.quantile(m_star_samples, high))),
    }


def fit_quality_metrics(
    magnitudes: np.ndarray,
    *,
    alpha: float,
    m_star: float,
    with_incompleteness: bool,
    m0: float,
    m_min: float = 11.0,
    m_max: float = 21.0,
    n_bins_hist: int = 20,
    n_params: int = 2,
) -> FitQuality:
    """Compute likelihood and diagnostic fit-quality metrics for one bin."""
    mags = np.asarray(magnitudes, dtype=float)
    mags = mags[np.isfinite(mags)]
    n = int(mags.size)
    if n == 0 or not np.isfinite(alpha) or not np.isfinite(m_star):
        return FitQuality(nll=np.nan, aic=np.nan, bic=np.nan, ks_stat=np.nan, rmse_density=np.nan)

    if with_incompleteness:
        pdf_vals = incomplete_schechter_mag_pdf(mags, alpha=alpha, m_star=m_star, m0=m0, m_min=m_min, m_max=m_max)
        model_pdf = lambda x: incomplete_schechter_mag_pdf(  # noqa: E731
            np.asarray(x, dtype=float),
            alpha=alpha,
            m_star=m_star,
            m0=m0,
            m_min=m_min,
            m_max=m_max,
        )
    else:
        pdf_vals = schechter_mag_pdf(mags, alpha=alpha, m_star=m_star, m_min=m_min, m_max=m_max)
        model_pdf = lambda x: schechter_mag_pdf(  # noqa: E731
            np.asarray(x, dtype=float),
            alpha=alpha,
            m_star=m_star,
            m_min=m_min,
            m_max=m_max,
        )

    pdf_vals = np.clip(pdf_vals, 1e-14, None)
    nll = float(-np.sum(np.log(pdf_vals)))
    k = float(n_params)
    aic = float(2.0 * k + 2.0 * nll)
    bic = float(k * np.log(max(n, 1)) + 2.0 * nll)

    grid = np.linspace(m_min, m_max, 1200)
    model_on_grid = model_pdf(grid)
    cdf_grid = np.cumsum(model_on_grid)
    cdf_grid = cdf_grid / max(cdf_grid[-1], 1e-14)

    def model_cdf(x):
        arr = np.asarray(x, dtype=float)
        return np.interp(arr, grid, cdf_grid, left=0.0, right=1.0)

    ks_stat = float(kstest(mags, model_cdf).statistic)

    hist_density, hist_edges = np.histogram(mags, bins=n_bins_hist, range=(m_min, m_max), density=True)
    hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    model_density = model_pdf(hist_centers)
    rmse_density = float(np.sqrt(np.mean((hist_density - model_density) ** 2)))

    return FitQuality(
        nll=nll,
        aic=aic,
        bic=bic,
        ks_stat=ks_stat,
        rmse_density=rmse_density,
    )


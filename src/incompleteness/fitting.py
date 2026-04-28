"""Parameter fitting and bootstrap confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .models import incomplete_schechter_mag_pdf, schechter_mag_pdf


@dataclass
class FitResult:
    alpha: float
    m_star: float
    success: bool
    n: int


def _neg_log_likelihood(
    params: np.ndarray,
    m: np.ndarray,
    with_incompleteness: bool,
    m0: float,
    m_min: float,
    m_max: float,
) -> float:
    alpha, m_star = params
    if not (-3.5 < alpha < 1.0 and 10.0 < m_star < 25.0):
        return np.inf

    if with_incompleteness:
        p = incomplete_schechter_mag_pdf(m, alpha=alpha, m_star=m_star, m0=m0, m_min=m_min, m_max=m_max)
    else:
        p = schechter_mag_pdf(m, alpha=alpha, m_star=m_star, m_min=m_min, m_max=m_max)

    if np.any(~np.isfinite(p)):
        return np.inf

    p = np.clip(p, 1e-14, None)
    return -np.sum(np.log(p))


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
        bounds=[(-3.5, 1.0), (10.0, 25.0)],
        method="L-BFGS-B",
    )
    return FitResult(
        alpha=float(res.x[0]),
        m_star=float(res.x[1]),
        success=bool(res.success),
        n=len(magnitudes),
    )


def bootstrap_ci(
    magnitudes: np.ndarray,
    with_incompleteness: bool,
    m0: float,
    n_boot: int = 200,
    ci_level: float = 0.90,
    random_seed: int = 7,
) -> dict[str, tuple[float, float]]:
    """Bootstrap confidence intervals for alpha and m_star."""
    rng = np.random.default_rng(random_seed)
    alpha_samples: list[float] = []
    m_star_samples: list[float] = []

    if len(magnitudes) < 5:
        return {"alpha": (np.nan, np.nan), "m_star": (np.nan, np.nan)}

    for _ in range(n_boot):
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


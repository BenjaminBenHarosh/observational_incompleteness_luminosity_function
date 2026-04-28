"""Schechter luminosity models with and without incompleteness."""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad


def completeness_probability(m: np.ndarray, m0: float) -> np.ndarray:
    """Assignment completeness model: p(m) = min(exp(-(m-m0)), 1)."""
    expo = np.clip(-(m - m0), -700.0, 700.0)
    return np.minimum(np.exp(expo), 1.0)


def _unnormalized_schechter_mag(m: np.ndarray, alpha: float, m_star: float) -> np.ndarray:
    ln10 = np.log(10.0)
    log_x = 0.4 * (m_star - m) * ln10
    x = np.exp(np.clip(log_x, -700.0, 700.0))
    log_raw = (alpha + 1.0) * log_x - x
    return np.exp(np.clip(log_raw, -745.0, 700.0))


def _normalize_density(
    fn,
    alpha: float,
    m_star: float,
    m_min: float,
    m_max: float,
    m0: float | None = None,
) -> float:
    if m0 is None:
        integral, _ = quad(lambda mm: fn(np.array([mm]), alpha, m_star)[0], m_min, m_max)
    else:
        integral, _ = quad(
            lambda mm: fn(np.array([mm]), alpha, m_star, m0)[0],
            m_min,
            m_max,
        )
    return integral


def schechter_mag_pdf(
    m: np.ndarray,
    alpha: float,
    m_star: float,
    m_min: float = 11.0,
    m_max: float = 21.0,
) -> np.ndarray:
    """Normalized Schechter pdf in apparent magnitude space."""
    raw = _unnormalized_schechter_mag(m, alpha=alpha, m_star=m_star)
    z = _normalize_density(_unnormalized_schechter_mag, alpha, m_star, m_min, m_max)
    return raw / z


def incomplete_schechter_mag_pdf(
    m: np.ndarray,
    alpha: float,
    m_star: float,
    m0: float,
    m_min: float = 11.0,
    m_max: float = 21.0,
) -> np.ndarray:
    """Schechter pdf weighted by observational completeness and normalized."""
    raw = _unnormalized_schechter_mag(m, alpha=alpha, m_star=m_star) * completeness_probability(m, m0)
    z = _normalize_density(_unnormalized_with_completeness, alpha, m_star, m_min, m_max, m0=m0)
    return raw / z


def _unnormalized_with_completeness(
    m: np.ndarray,
    alpha: float,
    m_star: float,
    m0: float,
) -> np.ndarray:
    return _unnormalized_schechter_mag(m, alpha=alpha, m_star=m_star) * completeness_probability(m, m0)


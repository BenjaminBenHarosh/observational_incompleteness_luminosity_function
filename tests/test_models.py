import numpy as np
from scipy.integrate import quad

from incompleteness.analysis import _aic_evidence
from incompleteness.fitting import fit_quality_metrics, fit_schechter_bin_with_m0
from incompleteness.models import completeness_probability, incomplete_schechter_mag_pdf, schechter_mag_pdf
from incompleteness.plotting import resolve_hist_bins


def test_completeness_probability_bounds() -> None:
    m = np.array([15.0, 17.6, 19.0, 22.0])
    p = completeness_probability(m, m0=17.6)
    assert np.all(p <= 1.0)
    assert np.all(p > 0.0)


def test_schechter_pdf_is_approximately_normalized() -> None:
    alpha, m_star = -1.0, 15.0
    m_min, m_max = 11.0, 21.0
    integral, _ = quad(
        lambda x: schechter_mag_pdf(np.array([x]), alpha=alpha, m_star=m_star, m_min=m_min, m_max=m_max)[0],
        m_min,
        m_max,
    )
    assert abs(integral - 1.0) < 1e-3


def test_incomplete_schechter_pdf_is_approximately_normalized() -> None:
    alpha, m_star, m0 = -1.0, 15.0, 17.6
    m_min, m_max = 11.0, 21.0
    integral, _ = quad(
        lambda x: incomplete_schechter_mag_pdf(
            np.array([x]), alpha=alpha, m_star=m_star, m0=m0, m_min=m_min, m_max=m_max
        )[0],
        m_min,
        m_max,
    )
    assert abs(integral - 1.0) < 1e-3


def test_fit_quality_metrics_returns_finite_values() -> None:
    rng = np.random.default_rng(1)
    mags = rng.uniform(12.0, 20.0, size=300)
    quality = fit_quality_metrics(
        mags,
        alpha=-1.0,
        m_star=15.0,
        with_incompleteness=False,
        m0=17.6,
    )
    assert np.isfinite(quality.nll)
    assert np.isfinite(quality.aic)
    assert np.isfinite(quality.bic)
    assert np.isfinite(quality.ks_stat)
    assert np.isfinite(quality.rmse_density)


def test_fit_schechter_bin_with_m0_returns_bounded_m0() -> None:
    rng = np.random.default_rng(4)
    mags = rng.uniform(12.0, 20.0, size=300)
    fit = fit_schechter_bin_with_m0(mags, m0_init=17.6, m0_bounds=(16.0, 20.0))
    assert fit.success
    assert 16.0 <= fit.m0 <= 20.0


def test_sturges_bin_rule_produces_positive_bin_count() -> None:
    bins = resolve_hist_bins(np.arange(1, 129), "sturges")
    assert bins > 0


def test_aic_evidence_labels() -> None:
    assert _aic_evidence(-12.0) == "very_strong"
    assert _aic_evidence(-5.0) == "moderate"
    assert _aic_evidence(-1.0) == "weak"

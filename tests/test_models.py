import numpy as np
from scipy.integrate import quad

from incompleteness.models import completeness_probability, incomplete_schechter_mag_pdf, schechter_mag_pdf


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

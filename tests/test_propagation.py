import numpy as np

from incompleteness.propagation import (
    distance_modulus_from_redshift,
    propagated_abs_mag_sigma_from_redshift,
    representative_bin_redshift_error,
)


def test_distance_modulus_increases_with_redshift() -> None:
    dm_low = distance_modulus_from_redshift(0.1)
    dm_high = distance_modulus_from_redshift(0.2)
    assert dm_high > dm_low


def test_propagated_sigma_positive() -> None:
    sigma = propagated_abs_mag_sigma_from_redshift(0.2, 1e-3)
    assert sigma > 0.0


def test_representative_bin_redshift_error_uses_medians() -> None:
    z_mid, zerr = representative_bin_redshift_error(
        np.array([0.1, 0.2, 0.3]),
        np.array([1e-4, 2e-4, 3e-4]),
    )
    assert np.isclose(z_mid, 0.2)
    assert np.isclose(zerr, 2e-4)

"""Uncertainty propagation helpers for redshift-derived luminosity quantities."""

from __future__ import annotations

import numpy as np

LN10 = np.log(10.0)


def distance_modulus_from_redshift(
    redshift: float,
    *,
    h0: float = 70.0,
    c_km_s: float = 299792.458,
) -> float:
    """Approximate distance modulus using low-z Hubble law d ~= c*z/H0."""
    if redshift <= 0:
        return np.nan
    d_mpc = (c_km_s / h0) * redshift
    d_pc = d_mpc * 1e6
    return float(5.0 * np.log10(d_pc / 10.0))


def propagated_abs_mag_sigma_from_redshift(
    redshift: float,
    sigma_redshift: float,
    *,
    sigma_apparent_mag: float = 0.0,
) -> float:
    """Propagate redshift error into absolute-magnitude uncertainty.

    For M = m - DM(z), with DM(z) = 5*log10(z) + const in low-z approximation:
      dDM/dz = 5 / (ln(10) * z)
      sigma_DM ~= |dDM/dz| * sigma_z
      sigma_M = sqrt(sigma_m^2 + sigma_DM^2)
    """
    if redshift <= 0 or sigma_redshift < 0:
        return np.nan
    d_dm_dz = 5.0 / (LN10 * redshift)
    sigma_dm = abs(d_dm_dz) * sigma_redshift
    return float(np.sqrt(sigma_apparent_mag**2 + sigma_dm**2))


def representative_bin_redshift_error(
    redshift_values: np.ndarray,
    redshift_errors: np.ndarray,
) -> tuple[float, float]:
    """Return representative (z_mid, sigma_z) for one bin using medians."""
    z = np.asarray(redshift_values, dtype=float)
    zerr = np.asarray(redshift_errors, dtype=float)
    z = z[np.isfinite(z)]
    zerr = zerr[np.isfinite(zerr)]
    if z.size == 0 or zerr.size == 0:
        return (np.nan, np.nan)
    return (float(np.median(z)), float(np.median(zerr)))

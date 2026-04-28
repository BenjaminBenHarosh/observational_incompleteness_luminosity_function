import numpy as np

from incompleteness.utils import (
    filter_assignment_quality,
    parse_bin_edges_csv,
    redshift_bin_edges,
    resolve_redshift_edges,
    split_by_redshift_bins,
)


def test_filter_assignment_quality_applies_all_rules() -> None:
    r_mag = np.array([20.0, 21.1, -0.5, 20.5])
    redshift = np.array([0.02, 0.03, 0.009, 0.2])
    redshift_error = np.array([1e-4, -1e-4, 1e-4, 2e-3])
    mask = filter_assignment_quality(r_mag, redshift, redshift_error, min_r_mag=0.0, max_redshift_error=0.001)
    assert mask.tolist() == [True, False, False, False]


def test_redshift_splitting_uses_edges() -> None:
    mags = np.array([15.0, 16.0, 17.0, 18.0])
    z = np.array([0.01, 0.10, 0.26, 0.49])
    edges = redshift_bin_edges(n_bins=2, z_min=0.0, z_max=0.5)
    subsets = split_by_redshift_bins(mags, z, edges)
    assert len(subsets) == 2
    assert np.allclose(subsets[0], np.array([15.0, 16.0]))
    assert np.allclose(subsets[1], np.array([17.0, 18.0]))


def test_last_redshift_bin_is_right_inclusive() -> None:
    mags = np.array([14.0, 19.0])
    z = np.array([0.25, 0.50])
    edges = redshift_bin_edges(n_bins=2, z_min=0.0, z_max=0.5)
    subsets = split_by_redshift_bins(mags, z, edges)
    assert np.allclose(subsets[1], np.array([14.0, 19.0]))


def test_parse_bin_edges_csv() -> None:
    edges = parse_bin_edges_csv("0.0, 0.1,0.3,0.5")
    assert np.allclose(edges, np.array([0.0, 0.1, 0.3, 0.5]))


def test_resolve_redshift_edges_prefers_custom() -> None:
    edges = resolve_redshift_edges(n_bins=10, z_min=0.0, z_max=0.5, z_bin_edges="0.0,0.2,0.5")
    assert np.allclose(edges, np.array([0.0, 0.2, 0.5]))

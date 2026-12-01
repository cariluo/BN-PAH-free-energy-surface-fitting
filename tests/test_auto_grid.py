import numpy as np
import pytest

from bn_pah_fes.config import Parameters
from bn_pah_fes.fitting import _integration_grid, _select_n_grid


def scaled_samples(correlation, seed=10):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=500)
    y = correlation * x + np.sqrt(1 - correlation**2) * rng.normal(size=500)
    z = rng.normal(size=500)
    q = np.column_stack((x, y, z))
    return (q - q.mean(axis=0)) / q.std(axis=0)


def test_correlated_data_selects_finer_grid():
    params = Parameters()
    ordinary = scaled_samples(0.1)
    narrow = scaled_samples(0.995)
    assert _select_n_grid(ordinary, params) == 50
    assert _select_n_grid(narrow, params) > 50


def test_grid_size_override_controls_actual_quadrature():
    q = scaled_samples(0.1)
    params = Parameters(n_grid=8, model="harmonic")
    n = _select_n_grid(q, params)
    basis, weights = _integration_grid(q, params, n)
    assert n == 8
    assert basis.shape == (8**3, 10)
    assert weights.shape == (8**3,)


def test_degenerate_and_excessively_fine_grids_are_rejected():
    q = scaled_samples(0.1)
    q[:, 1] = q[:, 0]
    with pytest.raises(ValueError, match="nondegenerate"):
        _select_n_grid(q, Parameters())
    with pytest.raises(ValueError, match="above the limit"):
        _select_n_grid(scaled_samples(0.9999), Parameters())

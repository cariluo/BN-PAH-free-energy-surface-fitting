import numpy as np
import pytest

from bn_pah_fes.data import autocorrelation, load_data
from bn_pah_fes.plotting import plot_pbe0_autocorrelation


def test_autocorrelation_matches_direct_overlap_average():
    values = np.array([1.0, 2.0, 4.0, 3.0, 0.0, -1.0, 2.0, 1.0])
    centered = values - values.mean()
    direct = np.array(
        [
            np.mean(centered[: len(values) - lag] * centered[lag:])
            for lag in range(len(values))
        ]
    )
    np.testing.assert_allclose(autocorrelation(values), direct / direct[0], atol=1e-14)


def test_load_data_uses_first_crossing_for_all_trajectories_and_plots(tmp_path):
    pbe = np.array([1.0, 2.0, 4.0, 3.0, 0.0, -1.0, 2.0, 1.0])
    for name, values in [
        ("PBE0", pbe),
        ("S0", pbe + 10),
        ("qS", np.arange(8)),
        ("qT", np.arange(8) + 20),
    ]:
        np.savetxt(tmp_path / f"{name}_energies.txt", values)
    data = load_data(tmp_path, 8)
    assert data.stride == np.flatnonzero(data.pbe0_acf[1:] <= 0)[0] + 1
    assert data.stride > 1
    np.testing.assert_array_equal(data.idx, np.arange(8)[:: data.stride])
    np.testing.assert_array_equal(data.qS, np.arange(8)[data.idx])
    np.testing.assert_array_equal(data.qT, (np.arange(8) + 20)[data.idx])
    np.testing.assert_allclose(data.q0, 10)
    plot_pbe0_autocorrelation(data, tmp_path, 0.48378)
    assert (tmp_path / "energy_autocorrelation.png").is_file()


@pytest.mark.parametrize(
    "values", [[1], [2, 2, 2], [1, float("nan")], [[1, 2], [3, 4]]]
)
def test_invalid_trajectories_fail(values):
    with pytest.raises(ValueError):
        autocorrelation(values)


def test_missing_crossing_is_reported(tmp_path, monkeypatch):
    for name in ("PBE0", "S0", "qS", "qT"):
        np.savetxt(tmp_path / f"{name}_energies.txt", [1.0, 2.0, 3.0])
    monkeypatch.setattr(
        "bn_pah_fes.data.autocorrelation", lambda values: np.ones(len(values))
    )
    with pytest.raises(ValueError, match="does not reach zero"):
        load_data(tmp_path, 3)

import matplotlib
import numpy as np
from matplotlib.axes import Axes

from bn_pah_fes.data import EnergyData

matplotlib.use("Agg")

from bn_pah_fes.plotting import (
    _thermally_weighted_rms_deviation,
    plot_likelihood,
    plot_likelihood_convergence,
    plot_singlet_triplet_gap_profiles,
    plot_singlet_triplet_gap_time_series,
)


def test_likelihood_plots_multiple_models(tmp_path):
    histories = {
        "harmonic": ([10.0, 4.0, 1.0], 1.0),
        "cubic": ([12.0, 3.0, 2.0], 2.0),
    }

    plot_likelihood(histories, tmp_path)
    plot_likelihood_convergence(histories, tmp_path)

    assert (tmp_path / "likelihood.png").is_file()
    assert (tmp_path / "likelihood_convergence.png").is_file()


def test_gap_profiles_mark_both_projected_minima(tmp_path, monkeypatch):
    qS_grid = np.linspace(-1.0, 1.0, 5)
    qT_grid = np.linspace(-1.0, 1.0, 5)
    GS_surface = (qS_grid[:, None] - 0.5) ** 2 + np.zeros_like(qT_grid)
    GT_surface = (qT_grid[None, :] + 0.5) ** 2 + np.zeros_like(qS_grid)[:, None]

    minimum_markers = []
    annotations = []
    original_text = Axes.text

    original_scatter = Axes.scatter

    def capture_scatter(self, *args, **kwargs):
        if kwargs.get("marker") == "*":
            minimum_markers.append((args, kwargs))
        return original_scatter(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "scatter", capture_scatter)

    def capture_text(self, x, y, text, **kwargs):
        annotations.append((x, y, text, kwargs))
        return original_text(self, x, y, text, **kwargs)

    monkeypatch.setattr(Axes, "text", capture_text)

    plot_singlet_triplet_gap_profiles(
        qS_grid,
        qT_grid,
        GS_surface,
        GT_surface,
        beta=1.0,
        results_dir=tmp_path,
    )

    assert (tmp_path / "singlet_triplet_gap_profiles.png").is_file()
    assert len(minimum_markers) == 2
    assert all("label" not in marker[1] for marker in minimum_markers)
    assert len(annotations) == 1
    x, y, annotation, annotation_kwargs = annotations[0]
    assert (x, y) == (0.98, 0.98)
    assert annotation_kwargs["ha"] == "right"
    assert r"$G_S^{\min} - G_T^{\min} = $" in annotation
    assert r"$N_{\mathrm{wRMS}} = $" in annotation


def test_thermally_weighted_rms_is_zero_for_parallel_profiles():
    GS_gap = np.array([0.0, 0.5, 1.5])
    GT_gap = GS_gap + 0.7

    assert np.isclose(
        _thermally_weighted_rms_deviation(GS_gap, GT_gap, beta=2.0),
        0.0,
    )


def test_thermally_weighted_rms_downweights_high_energy_gap_variation():
    GS_gap = np.array([0.0, 10.0])
    GT_gap = np.array([0.0, 11.0])

    assert _thermally_weighted_rms_deviation(GS_gap, GT_gap, beta=1.0) < 0.01


def test_singlet_triplet_gap_time_series(tmp_path):
    data = EnergyData(
        E_pbe_all=np.array([0.0, 0.0, 0.0]),
        E_pbe=np.array([0.0, 0.0]),
        qS_all=np.array([0.10, 0.20, 0.30]),
        qS=np.array([0.10, 0.30]),
        qT_all=np.array([0.05, 0.10, 0.15]),
        qT=np.array([0.05, 0.15]),
        S0_all=np.array([0.0, 0.0, 0.0]),
        S0=np.array([0.0, 0.0]),
        q0_all=np.array([0.0, 0.0, 0.0]),
        q0=np.array([0.0, 0.0]),
        idx_all=np.array([0, 1, 2]),
        idx=np.array([0, 2]),
        pbe0_acf=np.array([1.0, 0.0]),
        stride=2,
    )

    plot_singlet_triplet_gap_time_series(data, tmp_path, time_step_fs=0.5)

    assert (tmp_path / "singlet_triplet_gap_time_series.png").is_file()

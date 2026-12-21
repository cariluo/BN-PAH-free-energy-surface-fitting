from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

from .data import EnergyData
from .kde import KDEResult

# Shared 3D surface plotting parameters.
SURFACE_FIGSIZE = (9, 7)
SURFACE_VIEW = (30, -60)
SURFACE_CMAP = "viridis"
SURFACE_ALPHA = 0.7
SURFACE_EDGE_COLOR = "none"
SAMPLE_SIZE = 10
SAMPLE_FACE_COLOR = "white"
SAMPLE_EDGE_COLOR = "black"
SAMPLE_ALPHA = 0.8
AXIS_LABEL_FONTSIZE = 30
AXIS_TICK_FONTSIZE = 15
AXIS_LABEL_PAD = 15
COLORBAR_SHRINK = 0.7
COLORBAR_PAD = 0.1
MINIMUM_ANNOTATION_FONTSIZE = 30
HARTREE_TO_EV = 27.211386245988
GAP_PROFILE_X_LIMITS_EV = (-2.0, 2.0)


def _to_ev(values: np.ndarray | float | list[float]) -> np.ndarray:
    """Convert scalar or array-like Hartree values to electronvolts for plotting."""
    return np.asarray(values) * HARTREE_TO_EV


def _thermally_weighted_rms_deviation(
    GS_gap: np.ndarray,
    GT_gap: np.ndarray,
    beta: float,
) -> float:
    """Return the thermally weighted RMS deviation from a constant gap."""
    GS_gap = np.asarray(GS_gap, dtype=float)
    GT_gap = np.asarray(GT_gap, dtype=float)
    if GS_gap.shape != GT_gap.shape:
        raise ValueError("GS_gap and GT_gap must have the same shape.")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be positive and finite.")

    log_weights = logsumexp(
        np.stack(
            (
                -beta * (GS_gap - GS_gap.min()),
                -beta * (GT_gap - GT_gap.min()),
            )
        ),
        axis=0,
    )
    log_weights -= logsumexp(log_weights)
    weights = np.exp(log_weights)

    profile_separation = GS_gap - GT_gap
    mean_separation = np.sum(weights * profile_separation)
    return float(np.sqrt(np.sum(weights * (profile_separation - mean_separation) ** 2)))


def _minimum_is_in_grid(
    minimum: tuple[float, float, float],
    QS: np.ndarray,
    QT: np.ndarray,
) -> bool:
    """Return whether a continuous minimum lies within the surface grid."""
    qS_minimum, qT_minimum, _ = minimum
    return QS.min() <= qS_minimum <= QS.max() and QT.min() <= qT_minimum <= QT.max()


def _bilinear_interpolate(
    qS_grid: np.ndarray,
    qT_grid: np.ndarray,
    surface_data: np.ndarray,
    qS_values: np.ndarray,
    qT_values: np.ndarray,
) -> np.ndarray:
    """Interpolate a surface at matching qS and qT coordinates."""
    qS_values = np.asarray(qS_values)
    qT_values = np.asarray(qT_values)
    if qS_values.shape != qT_values.shape:
        raise ValueError("qS_values and qT_values must have the same shape.")
    if (
        np.any(qS_values < qS_grid.min())
        or np.any(qS_values > qS_grid.max())
        or np.any(qT_values < qT_grid.min())
        or np.any(qT_values > qT_grid.max())
    ):
        raise ValueError("Interpolation coordinates must lie within the surface grid.")

    qS_indices = np.clip(
        np.searchsorted(qS_grid, qS_values, side="left"),
        1,
        len(qS_grid) - 1,
    )
    qT_indices = np.clip(
        np.searchsorted(qT_grid, qT_values, side="left"),
        1,
        len(qT_grid) - 1,
    )
    qS_lower = qS_grid[qS_indices - 1]
    qS_upper = qS_grid[qS_indices]
    qT_lower = qT_grid[qT_indices - 1]
    qT_upper = qT_grid[qT_indices]
    qS_weight = (qS_values - qS_lower) / (qS_upper - qS_lower)
    qT_weight = (qT_values - qT_lower) / (qT_upper - qT_lower)

    lower_values = (1.0 - qT_weight) * surface_data[
        qS_indices - 1, qT_indices - 1
    ] + qT_weight * surface_data[qS_indices - 1, qT_indices]
    upper_values = (1.0 - qT_weight) * surface_data[
        qS_indices, qT_indices - 1
    ] + qT_weight * surface_data[qS_indices, qT_indices]
    return (1.0 - qS_weight) * lower_values + qS_weight * upper_values


def _log_projected_boltzmann_weight(
    qS_grid: np.ndarray,
    qT_grid: np.ndarray,
    surface_data: np.ndarray,
    beta: float,
    gap: float,
    qbar_min: float,
    qbar_max: float,
    n_integration_points: int,
) -> float:
    """Return log ∫ exp[-beta G(q, qbar)] dqbar over one qbar interval."""
    if qbar_max <= qbar_min:
        return -np.inf

    qbar_grid = np.linspace(qbar_min, qbar_max, n_integration_points)
    qS_values = np.clip(qbar_grid + 0.5 * gap, qS_grid.min(), qS_grid.max())
    qT_values = np.clip(qbar_grid - 0.5 * gap, qT_grid.min(), qT_grid.max())
    surface_values = _bilinear_interpolate(
        qS_grid,
        qT_grid,
        surface_data,
        qS_values,
        qT_values,
    )

    spacing = (qbar_max - qbar_min) / (n_integration_points - 1)
    log_weights = np.full(n_integration_points, np.log(spacing))
    log_weights[[0, -1]] += np.log(0.5)

    return logsumexp(-beta * surface_values + log_weights)


def _project_gap_profile(
    qS_grid: np.ndarray,
    qT_grid: np.ndarray,
    surface_data: np.ndarray,
    beta: float,
    n_gap_points: int | None = None,
    n_integration_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a 2D surface onto q=qS-qT."""
    gap_min = qS_grid.min() - qT_grid.max()
    gap_max = qS_grid.max() - qT_grid.min()
    n_gap_points = n_gap_points or max(len(qS_grid), len(qT_grid))
    n_integration_points = n_integration_points or max(len(qS_grid), len(qT_grid))

    # Omit endpoints, whose allowed qbar intervals have zero width.
    gap_grid = np.linspace(gap_min, gap_max, n_gap_points + 2)[1:-1]
    projected_free_energy = np.empty_like(gap_grid)

    for index, gap in enumerate(gap_grid):
        # Full interval allowed by the padded surface rectangle.
        qbar_padded_min = max(
            qS_grid.min() - 0.5 * gap,
            qT_grid.min() + 0.5 * gap,
        )
        qbar_padded_max = min(
            qS_grid.max() - 0.5 * gap,
            qT_grid.max() + 0.5 * gap,
        )

        log_Z_padded = _log_projected_boltzmann_weight(
            qS_grid,
            qT_grid,
            surface_data,
            beta,
            gap,
            qbar_padded_min,
            qbar_padded_max,
            n_integration_points,
        )
        projected_free_energy[index] = -log_Z_padded / beta

    return gap_grid, projected_free_energy


MODEL_TITLE_LABELS = {
    "harmonic": r"$\mathrm{P}_2$",
    "cubic": r"$\mathrm{P}_3$",
    "squared_quadratic": r"$\mathrm{P}_2^2$",
    "squared_cubic": r"$\mathrm{P}_3^2$",
    "squared_quadratic_plus_cubic": r"$\mathrm{P}_2^2 + \mathrm{P}_3$",
}


def plot_singlet_triplet_gap_profiles(
    qS_grid: np.ndarray,
    qT_grid: np.ndarray,
    GS_surface: np.ndarray,
    GT_surface: np.ndarray,
    beta: float,
    results_dir: Path = Path("."),
    title: str = "Singlet and triplet gap profiles",
    filename: str = "singlet_triplet_gap_profiles.png",
) -> None:
    """Plot singlet and triplet free-energy profiles along the gap."""
    q_gap, GS_gap = _project_gap_profile(qS_grid, qT_grid, GS_surface, beta)
    q_gap_GT, GT_gap = _project_gap_profile(qS_grid, qT_grid, GT_surface, beta)
    if not np.allclose(q_gap, q_gap_GT):
        raise RuntimeError("Singlet and triplet gap grids do not match.")

    GS_minimum_index = np.argmin(GS_gap)
    GT_minimum_index = np.argmin(GT_gap)
    minimum_energy_difference = GS_gap[GS_minimum_index] - GT_gap[GT_minimum_index]
    q_gap_ev = _to_ev(q_gap)
    displayed_profile_mask = (GAP_PROFILE_X_LIMITS_EV[0] <= q_gap_ev) & (
        q_gap_ev <= GAP_PROFILE_X_LIMITS_EV[1]
    )
    if not np.any(displayed_profile_mask):
        raise RuntimeError("No gap-profile points lie within the displayed interval.")

    nw_rms = _thermally_weighted_rms_deviation(
        GS_gap[displayed_profile_mask],
        GT_gap[displayed_profile_mask],
        beta,
    )

    fig, ax_profile = plt.subplots(figsize=(8, 6))

    ax_profile.plot(
        _to_ev(q_gap),
        _to_ev(GS_gap),
        linewidth=2,
        label=r"$\Delta G_S$",
    )
    ax_profile.plot(
        _to_ev(q_gap),
        _to_ev(GT_gap),
        linestyle="--",
        linewidth=2,
        label=r"$\Delta G_T$",
    )

    ax_profile.scatter(
        _to_ev(q_gap[GS_minimum_index]),
        _to_ev(GS_gap[GS_minimum_index]),
        marker="*",
        s=220,
        facecolors="red",
        edgecolors="black",
        linewidths=1.0,
        zorder=5,
    )
    ax_profile.scatter(
        _to_ev(q_gap[GT_minimum_index]),
        _to_ev(GT_gap[GT_minimum_index]),
        marker="*",
        s=220,
        facecolors="red",
        edgecolors="black",
        linewidths=1.0,
        zorder=5,
    )
    ax_profile.text(
        0.98,
        0.98,
        (
            r"$G_S^{\min} - G_T^{\min} = $"
            f"{_to_ev(minimum_energy_difference):.4f} eV\n"
            r"$N_{\mathrm{wRMS}} = $"
            f"{_to_ev(nw_rms):.4f} eV"
        ),
        transform=ax_profile.transAxes,
        ha="right",
        va="top",
        fontsize=18,
    )
    ax_profile.set_ylabel(r"$\Delta G$ (eV)", fontsize=30)
    ax_profile.tick_params(axis="both", labelsize=18)
    ax_profile.legend(fontsize=20)
    ax_profile.set_title(title, fontsize=24)

    ax_profile.set_xlabel(r"$q=q_S-q_T$ (eV)", fontsize=30)
    ax_profile.set_xlim(*GAP_PROFILE_X_LIMITS_EV)
    ax_profile.set_ylim(5.0, 12.0)
    fig.tight_layout()

    fig.savefig(
        results_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Saved {results_dir / filename}")


def plot_coordinate_time_series(
    data: EnergyData,
    results_dir: Path,
) -> None:
    """Plot all and subsampled q0, qS, and qT trajectories."""
    _, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].scatter(data.idx_all, _to_ev(data.q0_all), s=2, label="All")
    axes[0].scatter(data.idx, _to_ev(data.q0), s=16, label="Subsampled")
    axes[0].set_ylabel(r"$q_0$ (eV)", fontsize=30)
    axes[0].legend(fontsize=10)
    axes[1].scatter(data.idx_all, _to_ev(data.qS_all), s=2)
    axes[1].scatter(data.idx, _to_ev(data.qS), s=16)
    axes[1].set_ylabel(r"$q_S$ (eV)", fontsize=30)
    axes[2].scatter(data.idx_all, _to_ev(data.qT_all), s=2)
    axes[2].scatter(data.idx, _to_ev(data.qT), s=16)
    axes[2].set_ylabel(r"$q_T$ (eV)", fontsize=30)
    plt.tight_layout()
    plt.savefig(results_dir / "coordinate_time_series.png", dpi=300)
    plt.close()


def plot_singlet_triplet_gap_time_series(
    data: EnergyData,
    results_dir: Path,
) -> None:
    """Plot the instantaneous singlet-triplet gap along the trajectory."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(
        data.idx_all,
        _to_ev(data.qS_all - data.qT_all),
        s=2,
        alpha=0.6,
        label="All trajectory steps",
    )
    ax.scatter(
        data.idx,
        _to_ev(data.qS - data.qT),
        s=18,
        color="tab:red",
        label="Subsampled frames",
        zorder=3,
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Trajectory step", fontsize=20)
    ax.set_ylabel(r"$q_S-q_T$ (eV)", fontsize=20)
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(fontsize=16)
    fig.tight_layout()
    fig.savefig(
        results_dir / "singlet_triplet_gap_time_series.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_pbe0_autocorrelation(
    data: EnergyData, results_dir: Path, time_step_fs: float
) -> None:
    """Plot the PBE0 ACF through at least its first zero-crossing."""
    if not np.isfinite(time_step_fs) or time_step_fs <= 0:
        raise ValueError("time_step_fs must be positive and finite.")
    max_index = min(
        len(data.pbe0_acf), max(int(2000 / time_step_fs) + 1, data.stride + 1)
    )
    lag_time = np.arange(max_index) * time_step_fs
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(lag_time, data.pbe0_acf[:max_index], label="PBE0/def2-tzvp", lw=1.5)
    ax.axhline(1 / np.e, color="gray", lw=1.0, ls="--", label=r"$1/e$")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(
        data.stride * time_step_fs,
        color="tab:red",
        ls=":",
        label=f"Stride: {data.stride} steps",
    )
    ax.set(xlabel="Lag time (fs)", ylabel="Normalized autocorrelation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "energy_autocorrelation.png", dpi=300)
    plt.close(fig)


def plot_energy_correlation(
    data: EnergyData,
    results_dir: Path,
) -> None:
    """Plot the correlation between q0 and qS coordinates."""
    plt.figure(figsize=(8, 6))
    plt.scatter(
        _to_ev(data.q0),
        _to_ev(data.qS),
        s=20,
        facecolors="white",
        edgecolors="black",
        alpha=0.8,
    )

    slope, intercept = np.polyfit(data.q0, data.qS, 1)
    x_fit = np.linspace(data.q0.min(), data.q0.max(), 200)
    plt.plot(
        _to_ev(x_fit),
        _to_ev(slope * x_fit + intercept),
        linewidth=2,
        label=rf"$r = {np.corrcoef(data.q0, data.qS)[0, 1]:.4f}$",
    )

    plt.xlabel(r"$q_0$ (eV)", fontsize=30)
    plt.ylabel(r"$q_S$ (eV)", fontsize=30)
    plt.tick_params(axis="both", labelsize=18)
    plt.legend(fontsize=20)
    plt.tight_layout()
    plt.savefig(results_dir / "q0_qS_correlation.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_singlet_triplet_gap_histogram(
    data: EnergyData,
    results_dir: Path,
    beta: float,
) -> None:
    """Plot a q0-reweighted histogram of the singlet-triplet gaps qS - qT."""
    singlet_triplet_gap = _to_ev(data.qS - data.qT)
    log_weights = -beta * data.q0
    log_weights -= log_weights.max()
    weights = np.exp(log_weights)
    weights /= weights.sum()

    plt.figure(figsize=(8, 6))
    bins = np.histogram_bin_edges(singlet_triplet_gap, bins=30)
    negative_mask = singlet_triplet_gap < 0
    negative_gap = singlet_triplet_gap[negative_mask]
    nonnegative_gap = singlet_triplet_gap[~negative_mask]

    negative_counts, _ = np.histogram(
        negative_gap,
        bins=bins,
        weights=weights[negative_mask],
    )
    nonnegative_counts, _ = np.histogram(
        nonnegative_gap,
        bins=bins,
        weights=weights[~negative_mask],
    )

    plt.bar(
        bins[:-1],
        negative_counts,
        width=np.diff(bins),
        align="edge",
        color="green",
        edgecolor="black",
        alpha=0.8,
    )
    plt.bar(
        bins[:-1],
        nonnegative_counts,
        width=np.diff(bins),
        align="edge",
        edgecolor="black",
        alpha=0.8,
    )

    counts = negative_counts + nonnegative_counts
    mean = np.average(singlet_triplet_gap, weights=weights)
    variance = np.average((singlet_triplet_gap - mean) ** 2, weights=weights)
    std = np.sqrt(variance)

    x_fit = np.linspace(bins[0], bins[-1], 300)
    gaussian = counts.max() * np.exp(-0.5 * ((x_fit - mean) / std) ** 2)
    plt.plot(
        x_fit,
        gaussian,
        linewidth=2,
        label=f"$\\mu = {mean:.4f}$ eV\n$\\sigma = {std:.4f}$ eV",
    )

    plt.xlabel(r"$q_S-q_T$ (eV)", fontsize=30)
    plt.ylabel("Reweighted probability", fontsize=30)
    plt.tick_params(axis="both", labelsize=18)
    plt.legend(fontsize=20)
    plt.tight_layout()
    plt.savefig(
        results_dir / "singlet_triplet_gap_histogram.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_fit_free_energy_history(
    history: list[float],
    results_dir: Path,
    model: str,
) -> None:
    """Plot mean sampled Delta G_PBE over L-BFGS-B fit iterations."""
    if not history:
        return

    iterations = np.arange(len(history))
    plt.figure(figsize=(8, 6))
    plt.plot(iterations, _to_ev(np.asarray(history)), linewidth=2)
    plt.scatter(iterations, _to_ev(np.asarray(history)), s=35, zorder=3)
    plt.xlabel("Optimization iteration", fontsize=30)
    plt.ylabel(r"Mean $\Delta G_{\mathrm{PBE}}$ (eV)", fontsize=24)
    plt.title(f"{model.replace('_', ' ').title()} model", fontsize=24)
    plt.tick_params(axis="both", labelsize=18)
    plt.tight_layout()
    plt.savefig(
        results_dir / f"free_energy_history_{model}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_likelihood(
    histories: dict[str, tuple[list[float], float]],
    results_dir: Path,
) -> None:
    """Plot raw likelihood histories for one or more fitted models."""
    plt.figure(figsize=(8, 6))
    plotted = False

    for model, (history, _) in histories.items():
        if not history:
            continue
        iterations = np.arange(len(history))
        plt.plot(
            iterations,
            history,
            linewidth=2,
            marker="o",
            markersize=5,
            label=model.replace("_", " "),
        )
        plotted = True

    if not plotted:
        plt.close()
        return

    plt.xlabel("Optimization iteration", fontsize=30)
    plt.ylabel(r"$\mathcal{L}$", fontsize=24)
    plt.title("Likelihood", fontsize=24)
    plt.tick_params(axis="both", labelsize=18)
    plt.legend(fontsize=13)
    plt.tight_layout()
    plt.savefig(
        results_dir / "likelihood.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_likelihood_convergence(
    histories: dict[str, tuple[list[float], float]],
    results_dir: Path,
) -> None:
    """Plot positive likelihood gaps for one or more fitted models."""
    plt.figure(figsize=(8, 6))
    plotted = False

    for model, (history, final_objective) in histories.items():
        iterations = np.arange(len(history))
        objective_gap = np.asarray(history) - final_objective
        positive_gap = objective_gap > 0.0
        if not np.any(positive_gap):
            continue
        plt.semilogy(
            iterations[positive_gap],
            objective_gap[positive_gap],
            linewidth=2,
            marker="o",
            markersize=5,
            label=model.replace("_", " "),
        )
        plotted = True

    if not plotted:
        plt.close()
        return

    plt.xlabel("Optimization iteration", fontsize=30)
    plt.ylabel(r"$\mathcal{L} - \mathcal{L}_{\mathrm{final}}$", fontsize=24)
    plt.title("Likelihood convergence", fontsize=24)
    plt.tick_params(axis="both", labelsize=18)
    plt.legend(fontsize=13)
    plt.tight_layout()
    plt.savefig(
        results_dir / "likelihood_convergence.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_kde_surface(
    data: EnergyData,
    kde_result: KDEResult,
    results_dir: Path,
    surface_limits: tuple[float, float] | None = None,
) -> None:
    """Plot the weighted empirical 2D free-energy surface."""
    fig = plt.figure(figsize=SURFACE_FIGSIZE)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=SURFACE_VIEW[0], azim=SURFACE_VIEW[1])
    surface = ax.plot_surface(
        _to_ev(kde_result.QS),
        _to_ev(kde_result.QT),
        _to_ev(kde_result.free_energy),
        cmap=SURFACE_CMAP,
        edgecolor=SURFACE_EDGE_COLOR,
        alpha=SURFACE_ALPHA,
        vmin=None if surface_limits is None else _to_ev(surface_limits[0]),
        vmax=None if surface_limits is None else _to_ev(surface_limits[1]),
    )
    ax.scatter(
        _to_ev(data.qS),
        _to_ev(data.qT),
        _to_ev(kde_result.sampled_free_energy + 0.01),
        s=SAMPLE_SIZE,
        facecolor=SAMPLE_FACE_COLOR,
        edgecolor=SAMPLE_EDGE_COLOR,
        alpha=SAMPLE_ALPHA,
    )
    ax.set_xlabel(
        r"$q_S$ (eV)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=AXIS_LABEL_PAD,
    )
    ax.set_ylabel(
        r"$q_T$ (eV)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=AXIS_LABEL_PAD,
    )
    ax.set_zlabel(
        r"$-k_BT\ln P(q_S,q_T)$ (eV)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=AXIS_LABEL_PAD,
    )
    ax.tick_params(axis="both", labelsize=AXIS_TICK_FONTSIZE)
    ax.tick_params(axis="z", labelsize=AXIS_TICK_FONTSIZE)
    if surface_limits is not None:
        ax.set_zlim(*_to_ev(np.asarray(surface_limits)))
    fig.colorbar(
        surface,
        ax=ax,
        shrink=COLORBAR_SHRINK,
        pad=COLORBAR_PAD,
        # label=r"$-k_BT\ln P(q_S,q_T)$ (eV)",
    )
    plt.tight_layout()
    plt.savefig(results_dir / "KDE.png", dpi=300)
    plt.close()


def plot_3d_free_energy_surface(
    QS: np.ndarray,
    QT: np.ndarray,
    surface_data: np.ndarray,
    q: np.ndarray,
    sampled: np.ndarray,
    filename: str,
    zlabel: str,
    results_dir: Path,
    samples_in_fit: int,
    minimum: tuple[float, float, float] | None = None,
    surface_limits: tuple[float, float] | None = None,
) -> None:
    """Plot a 3D free-energy surface and sampled trajectory points."""
    fig = plt.figure(figsize=SURFACE_FIGSIZE)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=SURFACE_VIEW[0], azim=SURFACE_VIEW[1])
    surface = ax.plot_surface(
        _to_ev(QS),
        _to_ev(QT),
        _to_ev(surface_data),
        cmap=SURFACE_CMAP,
        edgecolor=SURFACE_EDGE_COLOR,
        alpha=SURFACE_ALPHA,
        vmin=None if surface_limits is None else _to_ev(surface_limits[0]),
        vmax=None if surface_limits is None else _to_ev(surface_limits[1]),
    )
    ax.scatter(
        _to_ev(q[:, 1]),
        _to_ev(q[:, 2]),
        _to_ev(sampled),
        s=SAMPLE_SIZE,
        facecolor=SAMPLE_FACE_COLOR,
        edgecolor=SAMPLE_EDGE_COLOR,
        alpha=SAMPLE_ALPHA,
    )
    z_limits = (
        surface_limits
        if surface_limits is not None
        else (float(surface_data.min()), float(surface_data.max()))
    )
    if minimum is not None and _minimum_is_in_grid(minimum, QS, QT):
        z_limits = (
            min(z_limits[0], minimum[2]),
            max(z_limits[1], minimum[2]),
        )

    ax.set_xlim(*_to_ev([QS.min(), QS.max()]))
    ax.set_ylim(*_to_ev([QT.min(), QT.max()]))
    ax.set_zlim(*_to_ev(z_limits))

    if minimum is not None:
        qS_minimum, qT_minimum, G_minimum = minimum
        minimum_label = (
            rf"Min: ($q_S$, $q_T$) = "
            rf"({_to_ev(qS_minimum):.4f}, {_to_ev(qT_minimum):.4f}) eV"
        )
        ax.text2D(
            0.02,
            0.98,
            minimum_label,
            transform=ax.transAxes,
            va="top",
            fontsize=MINIMUM_ANNOTATION_FONTSIZE,
        )
        if _minimum_is_in_grid(minimum, QS, QT):
            ax.scatter(
                _to_ev(qS_minimum),
                _to_ev(qT_minimum),
                _to_ev(G_minimum),
                marker="*",
                s=180,
                facecolor="red",
                edgecolor="black",
                linewidth=1.0,
            )
    ax.set_xlabel(
        r"$q_S$ (eV)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=AXIS_LABEL_PAD,
    )
    ax.set_ylabel(
        r"$q_T$ (eV)",
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=AXIS_LABEL_PAD,
    )
    ax.set_zlabel(
        zlabel,
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=AXIS_LABEL_PAD,
    )
    ax.tick_params(axis="both", labelsize=AXIS_TICK_FONTSIZE)
    ax.tick_params(axis="z", labelsize=AXIS_TICK_FONTSIZE)
    cbar = fig.colorbar(
        surface,
        ax=ax,
        shrink=COLORBAR_SHRINK,
        pad=COLORBAR_PAD,
    )
    # cbar.set_label(zlabel)
    cbar.ax.tick_params(labelsize=AXIS_TICK_FONTSIZE)
    plt.tight_layout()
    plt.savefig(results_dir / filename, dpi=300)
    plt.close()
    print(f"Saved {results_dir / filename}")


def plot_delta_g_contours(
    QS: np.ndarray,
    QT: np.ndarray,
    surfaces: tuple[np.ndarray, np.ndarray, np.ndarray],
    q: np.ndarray,
    results_dir: Path,
    minima: tuple[
        tuple[float, float, float] | None,
        tuple[float, float, float] | None,
        tuple[float, float, float] | None,
    ] = (None, None, None),
    surface_limits: tuple[float, float] | None = None,
) -> None:
    """Plot the G0, GS, and GT contours together on a shared color scale."""
    if surface_limits is None:
        surface_limits = (
            min(float(surface.min()) for surface in surfaces),
            max(float(surface.max()) for surface in surfaces),
        )
    surface_limits_ev = _to_ev(surface_limits)
    levels = np.linspace(*surface_limits_ev, 31)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6), sharex=True, sharey=True)
    diag_min = max(QS.min(), QT.min())
    diag_max = min(QS.max(), QT.max())
    contour = None

    diagonal_line = None
    for index, (ax, surface_data, minimum) in enumerate(
        zip(axes, surfaces, minima, strict=True)
    ):
        contour = ax.contourf(
            _to_ev(QS),
            _to_ev(QT),
            _to_ev(surface_data),
            levels=levels,
            cmap=SURFACE_CMAP,
        )
        ax.scatter(
            _to_ev(q[:, 1]),
            _to_ev(q[:, 2]),
            facecolors="white",
            edgecolors="black",
        )
        if minimum is not None and _minimum_is_in_grid(minimum, QS, QT):
            qS_minimum, qT_minimum, _ = minimum
            ax.scatter(
                _to_ev(qS_minimum),
                _to_ev(qT_minimum),
                marker="*",
                s=220,
                facecolors="red",
                edgecolors="black",
                linewidths=1.0,
                zorder=5,
            )
        (line,) = ax.plot(
            _to_ev([diag_min, diag_max]),
            _to_ev([diag_min, diag_max]),
            color="white",
            linestyle="--",
            linewidth=2,
            label=r"$q_T=q_S$" if index == len(axes) - 1 else None,
        )
        if index == len(axes) - 1:
            diagonal_line = line
        ax.set_xlabel(r"$q_S$ (eV)", fontsize=20)
        ax.tick_params(axis="both", labelsize=AXIS_TICK_FONTSIZE)

    axes[0].set_ylabel(r"$q_T$ (eV)", fontsize=20)
    assert contour is not None
    assert diagonal_line is not None
    fig.subplots_adjust(left=0.06, right=0.76, bottom=0.15, top=0.97, wspace=0.12)
    cbar_axes = fig.add_axes((0.79, 0.15, 0.018, 0.82))
    cbar = fig.colorbar(
        contour,
        cax=cbar_axes,
        ticks=np.linspace(*surface_limits_ev, 7),
    )
    cbar.set_label(r"$\Delta G$ (eV)", fontsize=20)
    cbar.ax.tick_params(labelsize=AXIS_TICK_FONTSIZE)
    fig.legend(
        handles=[diagonal_line],
        loc="center left",
        bbox_to_anchor=(0.83, 0.5),
        fontsize=20,
    )
    fig.savefig(
        results_dir / "DeltaG_contours.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Saved {results_dir / 'DeltaG_contours.png'}")

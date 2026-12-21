"""Command-line entry point for BN-PAH free-energy surface fitting."""


def main() -> None:
    from pathlib import Path

    import numpy as np

    from bn_pah_fes.cli import choose_parameters, choose_theory
    from bn_pah_fes.config import THEORY_DATA_DIRS, THEORY_LABELS
    from bn_pah_fes.data import load_data
    from bn_pah_fes.fitting import fit_free_energy
    from bn_pah_fes.kde import calculate_kde_surface
    from bn_pah_fes.plotting import (
        MODEL_TITLE_LABELS,
        plot_3d_free_energy_surface,
        plot_coordinate_time_series,
        plot_delta_g_contour,
        plot_energy_correlation,
        plot_fit_free_energy_history,
        plot_kde_surface,
        plot_likelihood,
        plot_likelihood_convergence,
        plot_pbe0_autocorrelation,
        plot_singlet_triplet_gap_histogram,
        plot_singlet_triplet_gap_profiles,
        plot_singlet_triplet_gap_time_series,
    )
    from bn_pah_fes.surfaces import (
        calculate_G0_harmonic_analytic,
        calculate_surfaces,
        find_surface_minima,
    )

    theory = choose_theory()
    DATA_DIR = THEORY_DATA_DIRS[theory]
    theory_label = THEORY_LABELS[theory]
    print(f"Selected level of theory: {theory_label} ({DATA_DIR})")

    # Parameters
    parameter_sets = choose_parameters()
    reference_params = parameter_sets[0]
    N_SAMPLES = reference_params.n_samples

    # Output directory
    RESULTS_DIR = Path("results") / theory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Read energies
    data = load_data(DATA_DIR, N_SAMPLES)
    print(
        f"PBE0 ACF first zero-crossing: {data.stride} steps "
        f"({data.stride * reference_params.time_step_fs:.2f} fs); using as stride"
    )
    plot_pbe0_autocorrelation(data, RESULTS_DIR, reference_params.time_step_fs)
    q = data.q
    samples_in_fit = data.samples_in_fit
    print(f"Using {samples_in_fit} samples in the fitting")

    # Plot coordinate trajectories
    plot_coordinate_time_series(data, RESULTS_DIR)
    plot_singlet_triplet_gap_time_series(data, RESULTS_DIR)

    # Plot correlation between q0 and qS coordinates
    plot_energy_correlation(data, RESULTS_DIR)

    # Plot a q0-reweighted histogram of the singlet-triplet gaps
    plot_singlet_triplet_gap_histogram(data, RESULTS_DIR, reference_params.beta)

    # Weighted empirical 2D free-energy surface
    kde_result = calculate_kde_surface(data, reference_params)
    print("G range:", kde_result.free_energy.min(), kde_result.free_energy.max())
    print(
        "G_sampled range:",
        kde_result.sampled_free_energy.min(),
        kde_result.sampled_free_energy.max(),
    )

    likelihood_histories = {}

    for params in parameter_sets:
        # Fit selected free-energy model
        model_results_dir = RESULTS_DIR / params.model
        model_results_dir.mkdir(exist_ok=True)

        fit_result = fit_free_energy(data, params)
        plot_fit_free_energy_history(
            fit_result.free_energy_history,
            model_results_dir,
            model=params.model,
        )
        likelihood_histories[params.model] = (
            fit_result.optimization_history,
            fit_result.optimization_result.fun,
        )
        DeltaG_PBE = fit_result.delta_g_pbe

        output_data = np.column_stack([data.idx, q[:, 0], q[:, 1], q[:, 2], DeltaG_PBE])
        np.savetxt(
            model_results_dir
            / f"DeltaG_PBE_n_grid_{fit_result.n_grid}_fit_padding_factor_{params.fit_padding_factor}.txt",
            output_data,
            fmt=["%d", "%.10e", "%.10e", "%.10e", "%.10e"],
            header="index q0 qS qT DeltaG_PBE_Hartree",
        )

        # Reweighted 2D surfaces
        surface_result = calculate_surfaces(fit_result, q, params)
        QS = surface_result.QS
        QT = surface_result.QT
        G0_surface = surface_result.G0_surface
        GS_surface = surface_result.GS_surface
        GT_surface = surface_result.GT_surface

        if params.model == "harmonic":
            G0_full_analytic = calculate_G0_harmonic_analytic(
                QS, QT, fit_result, params
            )
            G0_full_analytic -= surface_result.G0_min
            GS_full_analytic = G0_full_analytic + QS
            GT_full_analytic = G0_full_analytic + QT

        # Use one z-axis/color scale for the KDE and fitted DeltaG0 surfaces.
        surface_limits = (
            min(kde_result.free_energy.min(), G0_surface.min()),
            max(kde_result.free_energy.max(), G0_surface.max()),
        )
        plot_kde_surface(
            data,
            kde_result,
            model_results_dir,
            surface_limits=surface_limits,
        )

        # Surface values evaluated at the subsampled trajectory points.
        # These are used to overlay the sampled configurations on the 2D/3D surfaces.
        G0_sampled = surface_result.G0_sampled
        GS_sampled = surface_result.GS_sampled
        GT_sampled = surface_result.GT_sampled

        gap_profile_title = f"{theory_label}/{MODEL_TITLE_LABELS[params.model]}"

        plot_singlet_triplet_gap_profiles(
            surface_result.qS_grid,
            surface_result.qT_grid,
            GS_surface,
            GT_surface,
            params.beta,
            results_dir=model_results_dir,
            title=gap_profile_title,
        )
        if params.model == "harmonic":
            plot_singlet_triplet_gap_profiles(
                surface_result.qS_grid,
                surface_result.qT_grid,
                GS_full_analytic,
                GT_full_analytic,
                params.beta,
                results_dir=model_results_dir,
                title=f"{gap_profile_title} (analytic q0 projection)",
                filename="singlet_triplet_gap_profiles_analytic.png",
            )

        # Find continuous minima of the fitted surfaces.
        minima = find_surface_minima(fit_result, q, params, surface_result)
        for surface, minimum in minima.items():
            print(
                f"{surface} minimum: "
                f"qS = {minimum.qS:.8f} Ha, "
                f"qT = {minimum.qT:.8f} Ha, "
                f"G = {minimum.value:.8f} Ha"
            )

        # Use one absolute free-energy scale for all contour comparisons.
        contour_limits = (
            min(G0_surface.min(), GS_surface.min(), GT_surface.min()),
            max(G0_surface.max(), GS_surface.max(), GT_surface.max()),
        )

        # Plot surfaces
        plot_delta_g_contour(
            QS,
            QT,
            G0_surface,
            q,
            "DeltaG0_contour.png",
            r"$\Delta G_0$ (eV)",
            model_results_dir,
            minimum=(minima["G0"].qS, minima["G0"].qT, minima["G0"].value),
            surface_limits=contour_limits,
        )
        plot_delta_g_contour(
            QS,
            QT,
            GS_surface,
            q,
            "DeltaGS_contour.png",
            r"$\Delta G_S$ (eV)",
            model_results_dir,
            minimum=(minima["GS"].qS, minima["GS"].qT, minima["GS"].value),
            surface_limits=contour_limits,
        )
        plot_delta_g_contour(
            QS,
            QT,
            GT_surface,
            q,
            "DeltaGT_contour.png",
            r"$\Delta G_T$ (eV)",
            model_results_dir,
            minimum=(minima["GT"].qS, minima["GT"].qT, minima["GT"].value),
            surface_limits=contour_limits,
        )
        plot_3d_free_energy_surface(
            QS,
            QT,
            G0_surface,
            q,
            G0_sampled,
            "DeltaG0_surface.png",
            r"$\Delta G_0(q_S,q_T)$ (eV)",
            model_results_dir,
            samples_in_fit,
            minimum=(minima["G0"].qS, minima["G0"].qT, minima["G0"].value),
            surface_limits=surface_limits,
        )
        plot_3d_free_energy_surface(
            QS,
            QT,
            GS_surface,
            q,
            GS_sampled,
            "DeltaGS_surface.png",
            r"$\Delta G_S(q_S,q_T)$ (eV)",
            model_results_dir,
            samples_in_fit,
            minimum=(minima["GS"].qS, minima["GS"].qT, minima["GS"].value),
        )
        plot_3d_free_energy_surface(
            QS,
            QT,
            GT_surface,
            q,
            GT_sampled,
            "DeltaGT_surface.png",
            r"$\Delta G_T(q_S,q_T)$ (eV)",
            model_results_dir,
            samples_in_fit,
            minimum=(minima["GT"].qS, minima["GT"].qT, minima["GT"].value),
        )

    plot_likelihood(likelihood_histories, RESULTS_DIR)
    plot_likelihood_convergence(likelihood_histories, RESULTS_DIR)


if __name__ == "__main__":
    main()

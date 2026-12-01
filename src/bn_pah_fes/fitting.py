from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .config import Parameters
from .data import EnergyData
from .polynomial import (
    harmonic_basis,
    harmonic_free_energy,
    free_energy,
    polynomial,
    polynomial_basis,
    squared_quadratic_plus_cubic_free_energy,
)


@dataclass(frozen=True)
class FitResult:
    """Result of the cubic free-energy fit."""

    theta: np.ndarray
    q_mean: np.ndarray
    q_std: np.ndarray
    q_scaled: np.ndarray
    design_matrix: np.ndarray
    delta_g_pbe: np.ndarray
    optimization_result: object
    optimization_history: list[float]
    free_energy_history: list[float]
    n_grid: int | None = None


def _select_n_grid(q_scaled: np.ndarray, params: Parameters) -> int:
    """Select an integration grid using the narrowest sampled direction.

    This is a resolution heuristic, not a convergence guarantee. The maximum
    prevents an accidental cubic increase in memory and computational cost.
    """
    if params.n_grid is not None:
        if not isinstance(params.n_grid, (int, np.integer)) or params.n_grid < 2:
            raise ValueError("n_grid must be an integer of at least 2 or None.")
        return int(params.n_grid)
    if params.fit_padding_factor < 0:
        raise ValueError("fit_padding_factor must be nonnegative.")
    if len(q_scaled) < 4:
        raise ValueError("Automatic grid selection requires at least 4 samples.")
    covariance = np.cov(q_scaled, rowvar=False, ddof=0)
    eigenvalues = np.linalg.eigvalsh(covariance)
    if not np.all(np.isfinite(eigenvalues)) or eigenvalues[0] <= 1e-12:
        raise ValueError("Automatic grid selection requires three nondegenerate coordinates.")
    narrow_width = np.sqrt(eigenvalues[0])
    box_width = np.max(np.ptp(q_scaled, axis=0)) * (1 + 2 * params.fit_padding_factor)
    # At least 50 points, with axis spacing no more than 2.5 narrow-direction
    # standard deviations. The factor is empirical and should be checked by
    # repeating a fit on a finer grid for sensitive analyses.
    n_grid = max(50, int(np.ceil(box_width / (2.5 * narrow_width))) + 1)
    if n_grid > 150:
        raise ValueError(
            f"Automatic integration grid would require n_grid={n_grid}, above "
            "the limit of 150. Inspect correlations and outliers; to proceed "
            "with a chosen grid, set Parameters(n_grid=...). Grid memory grows "
            "as n_grid cubed."
        )
    return n_grid


def _integration_grid(q_scaled: np.ndarray, params: Parameters, n_grid: int):
    """Construct the 3D integration grid and its logarithmic weights."""
    q_min = np.min(q_scaled, axis=0)
    q_max = np.max(q_scaled, axis=0)
    padding = params.fit_padding_factor * (q_max - q_min)
    box_min = q_min - padding
    box_max = q_max + padding

    q1_grid = np.linspace(box_min[0], box_max[0], n_grid)
    q2_grid = np.linspace(box_min[1], box_max[1], n_grid)
    q3_grid = np.linspace(box_min[2], box_max[2], n_grid)
    dq1 = q1_grid[1] - q1_grid[0]
    dq2 = q2_grid[1] - q2_grid[0]
    dq3 = q3_grid[1] - q3_grid[0]

    w1 = np.ones(n_grid) * dq1
    w2 = np.ones(n_grid) * dq2
    w3 = np.ones(n_grid) * dq3
    w1[[0, -1]] *= 0.5
    w2[[0, -1]] *= 0.5
    w3[[0, -1]] *= 0.5

    Q1, Q2, Q3 = np.meshgrid(
        q1_grid, q2_grid, q3_grid, indexing="ij"
    )
    q_integration = np.column_stack(
        [Q1.ravel(), Q2.ravel(), Q3.ravel()]
    )
    if params.model in (
        "squared_cubic",
        "squared_quadratic_plus_cubic",
        "cubic",
    ):
        X_integration = polynomial_basis(q_integration)
    elif params.model in ("squared_quadratic", "harmonic"):
        X_integration = harmonic_basis(q_integration)
    else:
        raise ValueError(f"Unknown free-energy model: {params.model}")

    W1, W2, W3 = np.meshgrid(w1, w2, w3, indexing="ij")
    integration_weights = (W1 * W2 * W3).ravel()
    log_integration_weights = np.log(integration_weights)

    return X_integration, log_integration_weights


def _free_energy_parameter_gradient(
    theta: np.ndarray,
    X: np.ndarray,
    model: str,
) -> np.ndarray:
    """Return dG/dtheta for each configuration and parameter."""
    if model in ("squared_cubic", "squared_quadratic"):
        polynomial_values = polynomial(theta, X)
        return 2.0 * polynomial_values[:, None] * X
    if model == "squared_quadratic_plus_cubic":
        quadratic = X[:, :10] @ theta[:10]
        return np.column_stack([
            2.0 * quadratic[:, None] * X[:, :10],
            X[:, 10:],
        ])
    if model in ("cubic", "harmonic"):
        return X
    raise ValueError(f"Unknown free-energy model: {model}")


def _squared_quadratic_initial_theta(
    squared_quadratic_theta: np.ndarray,
) -> np.ndarray:
    """Embed squared-quadratic coefficients in the full 20-term parameter vector."""
    squared_quadratic_theta = np.asarray(squared_quadratic_theta, dtype=float)
    if squared_quadratic_theta.shape != (10,):
        raise ValueError(
            "squared_quadratic_theta must have shape (10,), "
            f"got {squared_quadratic_theta.shape}"
        )

    theta = np.zeros(20)
    theta[:10] = squared_quadratic_theta
    return theta


def fit_free_energy(
    data: EnergyData,
    params: Parameters,
    initial_theta: np.ndarray | None = None,
) -> FitResult:
    """Fit the selected free-energy model."""
    if params.initialization == "squared_quadratic_fit":
        if initial_theta is not None:
            raise ValueError(
                "initial_theta cannot be supplied with "
                "initialization='squared_quadratic_fit'."
            )
        if params.model != "squared_quadratic_plus_cubic":
            raise ValueError(
                "initialization='squared_quadratic_fit' is only supported "
                "for model='squared_quadratic_plus_cubic'."
            )

        baseline_params = replace(
            params,
            model="squared_quadratic",
            initialization="default",
        )
        baseline_fit = fit_free_energy(data, baseline_params)
        initial_theta = _squared_quadratic_initial_theta(baseline_fit.theta)
    elif params.initialization != "default":
        raise ValueError(f"Unknown initialization: {params.initialization}")

    q = data.q
    q_mean = np.mean(q, axis=0)
    q_std = np.std(q, axis=0)
    if not np.all(np.isfinite(q)) or np.any(q_std <= 0):
        raise ValueError("Fitting coordinates must be finite and have nonzero variance.")
    q_scaled = (q - q_mean) / q_std

    if params.model == "squared_cubic":
        X = polynomial_basis(q_scaled)
        evaluate_free_energy = free_energy
        n_parameters = 20
    elif params.model == "squared_quadratic":
        X = harmonic_basis(q_scaled)
        evaluate_free_energy = free_energy
        n_parameters = 10
    elif params.model == "squared_quadratic_plus_cubic":
        X = polynomial_basis(q_scaled)
        evaluate_free_energy = squared_quadratic_plus_cubic_free_energy
        n_parameters = 20
    elif params.model == "cubic":
        X = polynomial_basis(q_scaled)
        evaluate_free_energy = polynomial
        n_parameters = 20
    elif params.model == "harmonic":
        X = harmonic_basis(q_scaled)
        evaluate_free_energy = harmonic_free_energy
        n_parameters = 10
    else:
        raise ValueError(f"Unknown free-energy model: {params.model}")

    n_grid = _select_n_grid(q_scaled, params)
    print(f"Integration grid:  {n_grid} points per axis "
          f"({'automatic' if params.n_grid is None else 'manual'})")
    X_integration, log_integration_weights = _integration_grid(
        q_scaled, params, n_grid
    )

    def negative_log_likelihood(theta):
        """Evaluate the dimensionless negative log-likelihood for ``theta``."""
        # Evaluate the fitted free energy at the sampled configurations and
        # at every point on the integration grid used to normalize the model.
        G_data = evaluate_free_energy(theta, X)
        G_grid = evaluate_free_energy(theta, X_integration)
        if not np.all(np.isfinite(G_data)) or not np.all(np.isfinite(G_grid)):
            return np.inf

        # Compute log(Z), where Z = integral exp(-beta * G(q)) dq.
        # logsumexp keeps this normalization numerically stable when the
        # Boltzmann factors become very small.
        log_Z = logsumexp(
            -params.beta * G_grid + log_integration_weights
        )
        if not np.isfinite(log_Z):
            return np.inf

        # Negative log-likelihood:
        #   beta * sum_i G(q_i) + N * log(Z)
        # The returned value is dimensionless; it is not a free energy in Ha.
        return params.beta * np.sum(G_data) + len(q_scaled) * log_Z

    def negative_log_likelihood_gradient(theta):
        """Evaluate the analytic gradient of the negative log-likelihood."""
        G_data = evaluate_free_energy(theta, X)
        G_grid = evaluate_free_energy(theta, X_integration)
        if not np.all(np.isfinite(G_data)) or not np.all(np.isfinite(G_grid)):
            return np.full(n_parameters, np.nan)

        dG_data = _free_energy_parameter_gradient(theta, X, params.model)
        dG_grid = _free_energy_parameter_gradient(
            theta, X_integration, params.model
        )

        log_weights = -params.beta * G_grid + log_integration_weights
        log_weights -= logsumexp(log_weights)
        weights = np.exp(log_weights)

        return params.beta * (
            np.sum(dG_data, axis=0)
            - len(q_scaled) * np.sum(weights[:, None] * dG_grid, axis=0)
        )

    if initial_theta is None:
        theta0 = np.zeros(n_parameters)
        theta0[0] = np.sqrt(params.kBT)
    else:
        theta0 = np.asarray(initial_theta, dtype=float)
        if theta0.shape != (n_parameters,):
            raise ValueError(
                f"initial_theta must have shape ({n_parameters},), "
                f"got {theta0.shape}"
            )

    optimization_history = [negative_log_likelihood(theta0)]
    free_energy_history = [float(np.mean(evaluate_free_energy(theta0, X)))]

    def callback(theta):
        optimization_history.append(negative_log_likelihood(theta))
        free_energy_history.append(float(np.mean(evaluate_free_energy(theta, X))))

    print("Starting optimization...")
    print(f"Number of samples: {len(q)}")
    print(f"Temperature:       {params.temperature:.2f} K")
    print(f"kBT:               {params.kBT:.8e} Ha")
    print(f"beta:              {params.beta:.8e} Ha^-1")
    print(f"Free-energy model: {params.model}")

    result = minimize(
        negative_log_likelihood,
        theta0,
        jac=negative_log_likelihood_gradient,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-8, "maxls": 50},
        callback=callback,
    )
    print(result)
    if not result.success:
        print("WARNING: optimization did not fully converge.")

    theta = result.x
    delta_g_pbe = evaluate_free_energy(theta, X)

    return FitResult(
        theta=theta,
        q_mean=q_mean,
        q_std=q_std,
        q_scaled=q_scaled,
        design_matrix=X,
        delta_g_pbe=delta_g_pbe,
        optimization_result=result,
        optimization_history=optimization_history,
        free_energy_history=free_energy_history,
        n_grid=n_grid,
    )

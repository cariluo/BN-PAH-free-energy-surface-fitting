from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp

from .config import Parameters
from .fitting import FitResult
from .polynomial import (
    free_energy,
    harmonic_basis,
    harmonic_free_energy,
    harmonic_gradient,
    polynomial,
    polynomial_basis,
    polynomial_gradient,
    squared_polynomial_gradient,
    squared_quadratic_gradient,
    squared_quadratic_plus_cubic_free_energy,
    squared_quadratic_plus_cubic_gradient,
)


@dataclass(frozen=True)
class SurfaceResult:
    """Reweighted two-dimensional free-energy surfaces."""

    qS_grid: np.ndarray
    qT_grid: np.ndarray
    q0_grid: np.ndarray
    QS: np.ndarray
    QT: np.ndarray
    G0_surface: np.ndarray
    GS_surface: np.ndarray
    GT_surface: np.ndarray
    G0_sampled: np.ndarray
    GS_sampled: np.ndarray
    GT_sampled: np.ndarray
    G0_min: float


@dataclass(frozen=True)
class SurfaceMinimum:
    """Minimum of a two-dimensional free-energy surface."""

    qS: float
    qT: float
    value: float
    success: bool


def _model_functions(params: Parameters):
    """Return the basis, free-energy, and gradient functions for the model."""
    if params.model == "squared_cubic":
        return polynomial_basis, free_energy, squared_polynomial_gradient
    if params.model == "squared_quadratic":
        return harmonic_basis, free_energy, squared_quadratic_gradient
    if params.model == "squared_quadratic_plus_cubic":
        return (
            polynomial_basis,
            squared_quadratic_plus_cubic_free_energy,
            squared_quadratic_plus_cubic_gradient,
        )
    if params.model == "cubic":
        return polynomial_basis, polynomial, polynomial_gradient
    if params.model == "harmonic":
        return harmonic_basis, harmonic_free_energy, harmonic_gradient
    raise ValueError(f"Unknown free-energy model: {params.model}")


def _log_trapezoidal_weights(grid: np.ndarray) -> np.ndarray:
    """Return logarithmic trapezoidal-rule weights for a uniform grid."""
    if len(grid) < 2:
        raise ValueError("Integration grid must contain at least two points.")

    spacing = grid[1] - grid[0]
    log_weights = np.full(len(grid), np.log(spacing))
    log_weights[[0, -1]] += np.log(0.5)
    return log_weights


def calculate_G0_harmonic_analytic(
    qS_values: np.ndarray,
    qT_values: np.ndarray,
    fit_result: FitResult,
    params: Parameters,
    q0_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Project the harmonic model over q0 analytically.

    With q0_bounds=None, the q0 integral is over the full real line and
    the resulting G0(qS, qT) is exactly quadratic.  Supplying finite physical
    q0 bounds evaluates the exact truncated-Gaussian expression used by the
    finite numerical quadrature in calculate_G0.
    """
    if params.model != "harmonic":
        raise ValueError(
            "Analytic q0 projection is available only for model='harmonic'."
        )

    qS_values = np.asarray(qS_values)
    qT_values = np.asarray(qT_values)
    if qS_values.shape != qT_values.shape:
        raise ValueError("qS_values and qT_values must have the same shape.")

    theta = fit_result.theta
    q0_mean, qS_mean, qT_mean = fit_result.q_mean
    q0_std, qS_std, qT_std = fit_result.q_std
    q0_curvature = theta[4]
    if q0_std <= 0.0:
        raise ValueError("The q0 standard deviation must be positive.")
    if q0_curvature <= 0.0:
        raise ValueError(
            "The fitted harmonic model has non-positive q0 curvature, so "
            "its full-line q0 integral is not normalizable."
        )

    qS_scaled = (qS_values.ravel() - qS_mean) / qS_std
    qT_scaled = (qT_values.ravel() - qT_mean) / qT_std

    # Write G_PBE(q0, qS, qT) + q0 as a*x**2 + b*x + c in
    # x = (q0 - q0_mean) / q0_std.
    linear_q0 = theta[1] + theta[7] * qS_scaled + theta[8] * qT_scaled + q0_std
    constant = (
        theta[0]
        + theta[2] * qS_scaled
        + theta[3] * qT_scaled
        + theta[5] * qS_scaled**2
        + theta[6] * qT_scaled**2
        + theta[9] * qS_scaled * qT_scaled
        + q0_mean
    )
    completed_square = constant - linear_q0**2 / (4.0 * q0_curvature)
    log_prefactor = np.log(q0_std) + 0.5 * np.log(np.pi / (params.beta * q0_curvature))

    G0 = completed_square - params.kBT * log_prefactor

    if q0_bounds is not None:
        q0_lower, q0_upper = q0_bounds
        if q0_lower >= q0_upper:
            raise ValueError("q0_bounds must satisfy q0_lower < q0_upper.")

        x_lower = (q0_lower - q0_mean) / q0_std
        x_upper = (q0_upper - q0_mean) / q0_std
        scale = np.sqrt(2.0 * params.beta * q0_curvature)
        t_lower = scale * (x_lower + linear_q0 / (2.0 * q0_curvature))
        t_upper = scale * (x_upper + linear_q0 / (2.0 * q0_curvature))

        # log(Phi(t_upper) - Phi(t_lower)), evaluated stably.
        log_cdf_upper = log_ndtr(t_upper)
        log_cdf_lower = log_ndtr(t_lower)
        log_probability = log_cdf_upper + np.log(
            -np.expm1(log_cdf_lower - log_cdf_upper)
        )
        G0 -= params.kBT * log_probability

    return G0.reshape(qS_values.shape)


def calculate_G0(
    qS_values: np.ndarray,
    qT_values: np.ndarray,
    q0_grid: np.ndarray,
    fit_result: FitResult,
    params: Parameters,
) -> np.ndarray:
    """Calculate unshifted G0(qS, qT) by numerical integration over q0."""
    qS_values = np.asarray(qS_values)
    qT_values = np.asarray(qT_values)
    if qS_values.shape != qT_values.shape:
        raise ValueError("qS_values and qT_values must have the same shape.")

    basis, evaluate_free_energy, _ = _model_functions(params)
    log_quadrature_weights = _log_trapezoidal_weights(q0_grid)
    G0_values = np.empty(qS_values.size)

    for index, (qS_value, qT_value) in enumerate(
        zip(qS_values.ravel(), qT_values.ravel())
    ):
        points = np.column_stack(
            [
                q0_grid,
                np.full(len(q0_grid), qS_value),
                np.full(len(q0_grid), qT_value),
            ]
        )
        points_scaled = (points - fit_result.q_mean) / fit_result.q_std
        G_PBE = evaluate_free_energy(
            fit_result.theta,
            basis(points_scaled),
        )
        exponent = -params.beta * (G_PBE + q0_grid)
        log_integral = logsumexp(exponent + log_quadrature_weights)
        G0_values[index] = -params.kBT * log_integral

    return G0_values.reshape(qS_values.shape)


def calculate_q0_integrand(
    qS_value: float,
    qT_value: float,
    q0_grid: np.ndarray,
    fit_result: FitResult,
    params: Parameters,
) -> np.ndarray:
    """Calculate the q0 integrand used in the G0 numerical integration."""
    basis, evaluate_free_energy, _ = _model_functions(params)
    points = np.column_stack(
        [
            q0_grid,
            np.full(len(q0_grid), qS_value),
            np.full(len(q0_grid), qT_value),
        ]
    )
    points_scaled = (points - fit_result.q_mean) / fit_result.q_std

    G_PBE = evaluate_free_energy(
        fit_result.theta,
        basis(points_scaled),
    )

    exponent = -params.beta * (G_PBE + q0_grid)

    # Normalize to the maximum to avoid numerical underflow.
    integrand = np.exp(exponent - np.max(exponent))

    return integrand


def calculate_G0_gradient(
    qS_values: np.ndarray,
    qT_values: np.ndarray,
    q0_grid: np.ndarray,
    fit_result: FitResult,
    params: Parameters,
) -> np.ndarray:
    """Calculate the analytic gradient of G0 after numerical q0 integration."""
    qS_values = np.asarray(qS_values)
    qT_values = np.asarray(qT_values)
    if qS_values.shape != qT_values.shape:
        raise ValueError("qS_values and qT_values must have the same shape.")

    basis, evaluate_free_energy, gradient_function = _model_functions(params)
    log_quadrature_weights = _log_trapezoidal_weights(q0_grid)
    gradients = np.empty((qS_values.size, 2))

    for index, (qS_value, qT_value) in enumerate(
        zip(qS_values.ravel(), qT_values.ravel())
    ):
        points = np.column_stack(
            [
                q0_grid,
                np.full(len(q0_grid), qS_value),
                np.full(len(q0_grid), qT_value),
            ]
        )
        points_scaled = (points - fit_result.q_mean) / fit_result.q_std
        X = basis(points_scaled)
        G_PBE = evaluate_free_energy(fit_result.theta, X)
        G_PBE_grad = gradient_function(fit_result.theta, points_scaled)

        exponent = -params.beta * (G_PBE + q0_grid)
        log_weights = exponent + log_quadrature_weights
        log_weights -= logsumexp(log_weights)
        weights = np.exp(log_weights)

        # Convert derivatives with respect to scaled coordinates to physical coordinates.
        gradients[index] = np.sum(
            weights[:, None] * G_PBE_grad[:, 1:3] / fit_result.q_std[1:3],
            axis=0,
        )

    return gradients.reshape(qS_values.shape + (2,))


def _surface_value_and_gradient(
    point: np.ndarray,
    surface: str,
    q0_grid: np.ndarray,
    fit_result: FitResult,
    params: Parameters,
) -> tuple[float, np.ndarray]:
    """Evaluate one surface and its gradient at a single (qS, qT) point."""
    qS, qT = point
    G0 = float(
        calculate_G0(np.array([qS]), np.array([qT]), q0_grid, fit_result, params)[0]
    )
    gradient = calculate_G0_gradient(
        np.array([qS]), np.array([qT]), q0_grid, fit_result, params
    )[0]

    if surface == "G0":
        return G0, gradient
    if surface == "GS":
        return G0 + qS, gradient + np.array([1.0, 0.0])
    if surface == "GT":
        return G0 + qT, gradient + np.array([0.0, 1.0])
    raise ValueError(f"Unknown surface: {surface}")


def _find_surface_minimum(
    surface: str,
    fit_result: FitResult,
    surface_result: SurfaceResult,
    params: Parameters,
) -> SurfaceMinimum:
    """Find the continuous minimum using a precomputed surface grid."""
    surface_data = {
        "G0": surface_result.G0_surface,
        "GS": surface_result.GS_surface,
        "GT": surface_result.GT_surface,
    }[surface]
    initial_index = np.unravel_index(np.argmin(surface_data), surface_data.shape)
    initial_guess = np.array(
        [
            surface_result.QS[initial_index],
            surface_result.QT[initial_index],
        ]
    )

    def objective(point):
        value, _ = _surface_value_and_gradient(
            point, surface, surface_result.q0_grid, fit_result, params
        )
        return value - surface_result.G0_min

    def gradient(point):
        _, value_gradient = _surface_value_and_gradient(
            point, surface, surface_result.q0_grid, fit_result, params
        )
        return value_gradient

    result = minimize(
        objective,
        initial_guess,
        jac=gradient,
        method="BFGS",
    )

    return SurfaceMinimum(
        qS=float(result.x[0]),
        qT=float(result.x[1]),
        value=float(result.fun),
        success=bool(result.success),
    )


def find_surface_minima(
    fit_result: FitResult,
    q: np.ndarray,
    params: Parameters,
    surface_result: SurfaceResult | None = None,
) -> dict[str, SurfaceMinimum]:
    """Find the continuous minima of G0, GS, and GT."""
    if surface_result is None:
        surface_result = calculate_surfaces(fit_result, q, params)

    return {
        surface: _find_surface_minimum(surface, fit_result, surface_result, params)
        for surface in ("G0", "GS", "GT")
    }


def calculate_surfaces(
    fit_result: FitResult,
    q: np.ndarray,
    params: Parameters,
) -> SurfaceResult:
    """Construct G0, GS, and GT surfaces and sampled values."""
    qS_min, qS_max = q[:, 1].min(), q[:, 1].max()
    qT_min, qT_max = q[:, 2].min(), q[:, 2].max()
    qS_pad = params.projection_padding_factor * (qS_max - qS_min)
    qT_pad = params.projection_padding_factor * (qT_max - qT_min)
    qS_grid = np.linspace(qS_min - qS_pad, qS_max + qS_pad, params.n_grid_surface)
    qT_grid = np.linspace(qT_min - qT_pad, qT_max + qT_pad, params.n_grid_surface)

    q0_min, q0_max = q[:, 0].min(), q[:, 0].max()
    q0_pad = params.q0_padding_factor * (q0_max - q0_min)
    q0_grid = np.linspace(q0_min - q0_pad, q0_max + q0_pad, params.n_q0)

    QS, QT = np.meshgrid(qS_grid, qT_grid, indexing="ij")
    G0_surface = calculate_G0(QS, QT, q0_grid, fit_result, params)

    GS_surface = G0_surface + QS
    GT_surface = G0_surface + QT
    G0_min = float(np.min(G0_surface))
    G0_surface -= G0_min
    GS_surface -= G0_min
    GT_surface -= G0_min

    G0_sampled = calculate_G0(q[:, 1], q[:, 2], q0_grid, fit_result, params)
    GS_sampled = G0_sampled + q[:, 1]
    GT_sampled = G0_sampled + q[:, 2]
    G0_sampled -= G0_min
    GS_sampled -= G0_min
    GT_sampled -= G0_min

    return SurfaceResult(
        qS_grid=qS_grid,
        qT_grid=qT_grid,
        q0_grid=q0_grid,
        QS=QS,
        QT=QT,
        G0_surface=G0_surface,
        GS_surface=GS_surface,
        GT_surface=GT_surface,
        G0_sampled=G0_sampled,
        GS_sampled=GS_sampled,
        GT_sampled=GT_sampled,
        G0_min=G0_min,
    )

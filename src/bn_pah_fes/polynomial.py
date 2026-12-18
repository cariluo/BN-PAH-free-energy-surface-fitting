import numpy as np


def polynomial_basis(q: np.ndarray) -> np.ndarray:
    """Return the 20-term cubic polynomial basis."""
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    return np.column_stack(
        [
            np.ones(len(q)),
            x,
            y,
            z,
            x**2,
            y**2,
            z**2,
            x * y,
            x * z,
            y * z,
            x**3,
            y**3,
            z**3,
            x**2 * y,
            x**2 * z,
            y**2 * x,
            y**2 * z,
            z**2 * x,
            z**2 * y,
            x * y * z,
        ]
    )


def harmonic_basis(q: np.ndarray) -> np.ndarray:
    """Return the 10-term quadratic polynomial basis."""
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    return np.column_stack(
        [
            np.ones(len(q)),
            x,
            y,
            z,
            x**2,
            y**2,
            z**2,
            x * y,
            x * z,
            y * z,
        ]
    )


def polynomial(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Evaluate the polynomial for a design matrix X."""
    return X @ theta


def polynomial_gradient(theta: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Evaluate the gradient of the cubic polynomial with respect to q."""
    x, y, z = q[:, 0], q[:, 1], q[:, 2]

    dx = np.column_stack(
        [
            np.zeros(len(q)),
            np.ones(len(q)),
            np.zeros(len(q)),
            np.zeros(len(q)),
            2 * x,
            np.zeros(len(q)),
            np.zeros(len(q)),
            y,
            z,
            np.zeros(len(q)),
            3 * x**2,
            np.zeros(len(q)),
            np.zeros(len(q)),
            2 * x * y,
            2 * x * z,
            y**2,
            np.zeros(len(q)),
            z**2,
            np.zeros(len(q)),
            y * z,
        ]
    )
    dy = np.column_stack(
        [
            np.zeros(len(q)),
            np.zeros(len(q)),
            np.ones(len(q)),
            np.zeros(len(q)),
            np.zeros(len(q)),
            2 * y,
            np.zeros(len(q)),
            x,
            np.zeros(len(q)),
            z,
            np.zeros(len(q)),
            3 * y**2,
            np.zeros(len(q)),
            x**2,
            np.zeros(len(q)),
            2 * x * y,
            2 * y * z,
            np.zeros(len(q)),
            z**2,
            x * z,
        ]
    )
    dz = np.column_stack(
        [
            np.zeros(len(q)),
            np.zeros(len(q)),
            np.zeros(len(q)),
            np.ones(len(q)),
            np.zeros(len(q)),
            np.zeros(len(q)),
            2 * z,
            np.zeros(len(q)),
            x,
            y,
            np.zeros(len(q)),
            np.zeros(len(q)),
            3 * z**2,
            np.zeros(len(q)),
            x**2,
            np.zeros(len(q)),
            y**2,
            2 * x * z,
            2 * y * z,
            x * y,
        ]
    )
    gradient_basis = np.stack([dx, dy, dz], axis=1)
    return np.einsum("j,ikj->ik", theta, gradient_basis)


def harmonic_gradient(theta: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Evaluate the gradient of the quadratic polynomial with respect to q."""
    x, y, z = q[:, 0], q[:, 1], q[:, 2]

    dx = np.column_stack(
        [
            np.zeros(len(q)),
            np.ones(len(q)),
            np.zeros(len(q)),
            np.zeros(len(q)),
            2 * x,
            np.zeros(len(q)),
            np.zeros(len(q)),
            y,
            z,
            np.zeros(len(q)),
        ]
    )
    dy = np.column_stack(
        [
            np.zeros(len(q)),
            np.zeros(len(q)),
            np.ones(len(q)),
            np.zeros(len(q)),
            np.zeros(len(q)),
            2 * y,
            np.zeros(len(q)),
            x,
            np.zeros(len(q)),
            z,
        ]
    )
    dz = np.column_stack(
        [
            np.zeros(len(q)),
            np.zeros(len(q)),
            np.zeros(len(q)),
            np.ones(len(q)),
            np.zeros(len(q)),
            np.zeros(len(q)),
            2 * z,
            np.zeros(len(q)),
            x,
            y,
        ]
    )
    gradient_basis = np.stack([dx, dy, dz], axis=1)
    return np.einsum("j,ikj->ik", theta, gradient_basis)


def squared_polynomial_gradient(theta: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Evaluate the gradient of P(q)**2 with respect to q."""
    values = polynomial(theta, polynomial_basis(q))
    return 2.0 * values[:, None] * polynomial_gradient(theta, q)


def squared_quadratic_gradient(theta: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Evaluate the gradient of P2(q)**2 with respect to q."""
    values = polynomial(theta, harmonic_basis(q))
    return 2.0 * values[:, None] * harmonic_gradient(theta, q)


def squared_quadratic_plus_cubic_free_energy(
    theta: np.ndarray,
    X: np.ndarray,
) -> np.ndarray:
    """Evaluate P2(q)**2 plus an additive pure-cubic correction."""
    quadratic = X[:, :10] @ theta[:10]
    cubic_correction = X[:, 10:] @ theta[10:]
    return quadratic**2 + cubic_correction


def squared_quadratic_plus_cubic_gradient(
    theta: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """Evaluate the gradient of P2(q)**2 + A3(q) with respect to q."""
    quadratic = polynomial(theta[:10], harmonic_basis(q))
    quadratic_gradient = harmonic_gradient(theta[:10], q)

    cubic_theta = np.zeros(20)
    cubic_theta[10:] = theta[10:]
    cubic_gradient = polynomial_gradient(cubic_theta, q)

    return 2.0 * quadratic[:, None] * quadratic_gradient + cubic_gradient


def free_energy(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Evaluate the squared polynomial free-energy model."""
    return polynomial(theta, X) ** 2


def harmonic_free_energy(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Evaluate the unsquared quadratic free-energy model."""
    return polynomial(theta, X)

"""Compare exact and fixed step sizes on a quadratic bowl."""

import numpy as np


def quadratic_value(matrix, point):
    """Evaluate 0.5 * x.T @ A @ x."""
    return 0.5 * float(point @ (matrix @ point))


def exact_step(matrix, gradient):
    """Find the best step along -gradient for a positive-definite quadratic."""
    if not gradient.any():
        return 0.0

    # The derivative along this line is zero at this step size.
    return float(gradient @ gradient) / float(gradient @ (matrix @ gradient))


def descend(matrix, start, iterations, step_size=None):
    """Return the objective history and step sizes. None uses exact line search."""
    matrix = np.array(matrix, dtype=float)
    point = np.array(start, dtype=float)
    if point.ndim != 1 or not point.size or matrix.shape != (point.size, point.size):
        raise ValueError("matrix must be square and match the starting point")
    if not np.isfinite(matrix).all() or not np.isfinite(point).all():
        raise ValueError("matrix and starting point must be finite")
    if not np.array_equal(matrix, matrix.T) or np.linalg.eigvalsh(matrix)[0] <= 0:
        raise ValueError("matrix must be symmetric and positive definite")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if step_size is not None and (not np.isfinite(step_size) or step_size <= 0):
        raise ValueError("fixed step size must be finite and positive")

    values = [quadratic_value(matrix, point)]
    steps = []
    for _ in range(iterations):
        gradient = matrix @ point
        if not gradient.any():
            break
        step = exact_step(matrix, gradient) if step_size is None else step_size
        point = point - step * gradient
        steps.append(step)
        values.append(quadratic_value(matrix, point))

    return values, steps


def run_example():
    matrix = [[5, 4], [4, 5]]
    start = [3, 1]
    exact_values, steps = descend(matrix, start, 8)
    fixed_values, _ = descend(matrix, start, 8, step_size=0.1)

    print("Iteration   Fixed (0.1)   Exact search")
    for iteration, (fixed, exact) in enumerate(zip(fixed_values, exact_values)):
        print(f"{iteration:9}   {fixed:11.3e}   {exact:12.3e}")
    print("First four exact steps:", ", ".join(f"{step:.3f}" for step in steps[:4]))


if __name__ == "__main__":
    run_example()

"""Compare independent sampling with antithetic pairs on [0, 1]."""

import math
import random
from dataclasses import dataclass
from statistics import covariance, fmean, variance

from monte_carlo.monte_carlo_integral import estimate_integral


@dataclass(frozen=True)
class Comparison:
    plain_mean: float
    paired_mean: float
    plain_variance: float
    paired_variance: float
    pair_covariance: float


def paired_estimate(function, pairs, rng):
    """Estimate the integral and the covariance between paired heights."""
    if type(pairs) is not int or pairs < 2:
        raise ValueError("at least two pairs are needed for covariance")

    uniforms = [rng.random() for _ in range(pairs)]
    heights = [function(u) for u in uniforms]
    reflected_heights = [function(1 - u) for u in uniforms]

    # The reflected points are still uniform, but each pair shares a draw.
    estimate = (fmean(heights) + fmean(reflected_heights)) / 2
    return estimate, covariance(heights, reflected_heights)


def compare_estimators(function, evaluations, trials, rng=None):
    """Repeat both estimates with the same evaluation budget per trial."""
    if type(evaluations) is not int or evaluations < 4 or evaluations % 2:
        raise ValueError("evaluations must be an even integer of at least four")
    if type(trials) is not int or trials < 2:
        raise ValueError("at least two trials are needed for variance")
    if rng is None:
        rng = random.Random()

    plain_estimates = []
    paired_estimates = []
    covariances = []
    for _ in range(trials):
        plain, _ = estimate_integral(function, 0, 1, evaluations, rng)
        paired, pair_covariance = paired_estimate(function, evaluations // 2, rng)
        plain_estimates.append(plain)
        paired_estimates.append(paired)
        covariances.append(pair_covariance)

    return Comparison(
        plain_mean=fmean(plain_estimates),
        paired_mean=fmean(paired_estimates),
        plain_variance=variance(plain_estimates),
        paired_variance=variance(paired_estimates),
        pair_covariance=fmean(covariances),
    )


def run_example():
    rng = random.Random(42)
    evaluations, trials = 200, 2_000
    print(f"{trials:,} trials with {evaluations} evaluations per method in each trial")
    for label, function, exact in (
        ("x squared", lambda x: x**2, 1 / 3),
        ("exp(x)", math.exp, math.expm1(1)),
    ):
        result = compare_estimators(function, evaluations, trials, rng)
        print(f"\n{label} on [0, 1]   exact integral {exact:.6f}")
        print("Method          Mean estimate    Variance across trials")
        print(f"Independent     {result.plain_mean:13.6f}    {result.plain_variance:.3e}")
        print(f"Antithetic      {result.paired_mean:13.6f}    {result.paired_variance:.3e}")
        print(f"Mean within-pair covariance: {result.pair_covariance:.3e}")


if __name__ == "__main__":
    run_example()

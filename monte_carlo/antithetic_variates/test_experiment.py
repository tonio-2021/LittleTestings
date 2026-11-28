import random
import unittest
from unittest.mock import Mock

from monte_carlo.antithetic_variates.experiment import compare_estimators, paired_estimate


class AntitheticVariatesTests(unittest.TestCase):
    def test_reflected_pairs_for_linear_function(self):
        rng = Mock()
        rng.random.side_effect = [0.25, 0.75]

        estimate, pair_covariance = paired_estimate(lambda x: x, 2, rng)

        self.assertEqual(estimate, 0.5)
        self.assertEqual(pair_covariance, -0.125)

    def test_both_methods_get_the_same_evaluation_budget(self):
        function = Mock(return_value=2.0)
        rng = Mock(wraps=random.Random(7))
        result = compare_estimators(function, evaluations=8, trials=3, rng=rng)

        self.assertEqual(rng.uniform.call_count, 8 * 3)
        self.assertEqual(rng.random.call_count, 4 * 3)
        self.assertEqual(function.call_count, 2 * 8 * 3)
        self.assertEqual(result.plain_mean, 2.0)
        self.assertEqual(result.paired_mean, 2.0)
        self.assertEqual(result.plain_variance, 0.0)
        self.assertEqual(result.paired_variance, 0.0)

    def test_square_has_negative_covariance_and_less_variance(self):
        result = compare_estimators(lambda x: x**2, 100, 500, random.Random(5))

        self.assertAlmostEqual(result.plain_mean, 1 / 3, delta=0.01)
        self.assertAlmostEqual(result.paired_mean, 1 / 3, delta=0.01)
        self.assertLess(result.pair_covariance, 0.0)
        self.assertLess(result.paired_variance, result.plain_variance / 4)

    def test_needs_enough_evaluations_and_trials(self):
        for evaluations, trials in ((2, 10), (5, 10), (8, 1)):
            with self.subTest(evaluations=evaluations, trials=trials):
                with self.assertRaises(ValueError):
                    compare_estimators(abs, evaluations, trials)

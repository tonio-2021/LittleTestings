import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from optimization.exact_line_search.quadratic import descend, exact_step, quadratic_value


class ExactLineSearchTests(unittest.TestCase):
    def setUp(self):
        self.matrix = np.array([[5.0, 4.0], [4.0, 5.0]])
        self.start = np.array([3.0, 1.0])

    def test_exact_step_matches_scalar_minimization(self):
        gradient = self.matrix @ self.start

        def value_along_step(step):
            return quadratic_value(self.matrix, self.start - step * gradient)

        reference = minimize_scalar(value_along_step, bounds=(0, 1), method="bounded")
        self.assertTrue(reference.success)
        self.assertAlmostEqual(exact_step(self.matrix, gradient), reference.x, places=6)

    def test_example_exact_values_go_down(self):
        exact_values, steps = descend(self.matrix, self.start, 8)
        fixed_values, _ = descend(self.matrix, self.start, 8, step_size=0.1)

        self.assertEqual(len(steps), 8)
        self.assertTrue(all(a > b for a, b in zip(exact_values, exact_values[1:])))
        self.assertLess(exact_values[-1], fixed_values[-1])

    def test_at_the_minimum_no_step_is_needed(self):
        self.assertEqual(descend(self.matrix, [0, 0], 4), ([0.0], []))
        self.assertEqual(exact_step(self.matrix, np.zeros(2)), 0.0)

    def test_step_along_an_eigenvector_reaches_the_minimum(self):
        values, steps = descend(np.diag([2, 4]), [0, 3], 3)

        self.assertEqual(steps, [0.25])
        self.assertEqual(values, [18.0, 0.0])

    def test_rejects_a_quadratic_without_a_unique_minimum(self):
        with self.assertRaises(ValueError):
            descend(np.diag([1, 0]), [1, 1], 3)

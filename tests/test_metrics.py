import unittest

import numpy as np

from imgsearch.metrics import (cosine_distances, cosine_similarity,
                               euclidean, euclidean_distances)


class TestEuclidean(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(euclidean([0, 0], [3, 4]), 5.0)   # 3-4-5 triangle
        self.assertAlmostEqual(euclidean([1, 2, 3], [1, 2, 3]), 0.0)

    def test_symmetric(self):
        self.assertAlmostEqual(euclidean([1, 5], [4, 1]), euclidean([4, 1], [1, 5]))

    def test_vectorized_matches_single(self):
        rng = np.random.default_rng(0)
        X, q = rng.random((50, 8)), rng.random(8)
        expected = [euclidean(x, q) for x in X]
        self.assertTrue(np.allclose(euclidean_distances(X, q), expected))

    def test_vectorized_shape(self):
        X = np.zeros((7, 3))
        self.assertEqual(euclidean_distances(X, [1, 1, 1]).shape, (7,))


class TestCosine(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)   # perpendicular
        self.assertAlmostEqual(cosine_similarity([1, 1], [2, 2]), 1.0)   # same direction
        self.assertAlmostEqual(cosine_similarity([1, 0], [-1, 0]), -1.0) # opposite

    def test_zero_vector(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 1]), 0.0)
        d = cosine_distances([[0, 0], [1, 0]], [1, 0])
        self.assertTrue(np.allclose(d, [1.0, 0.0]))
        self.assertFalse(np.any(np.isnan(d)))

    def test_vectorized_matches_single(self):
        rng = np.random.default_rng(1)
        X, q = rng.standard_normal((50, 8)), rng.standard_normal(8)
        expected = [1 - cosine_similarity(x, q) for x in X]
        self.assertTrue(np.allclose(cosine_distances(X, q), expected))

    def test_distance_range(self):
        rng = np.random.default_rng(2)
        d = cosine_distances(rng.standard_normal((100, 5)), rng.standard_normal(5))
        self.assertTrue(np.all((d >= -1e-12) & (d <= 2 + 1e-12)))


if __name__ == "__main__":
    unittest.main()

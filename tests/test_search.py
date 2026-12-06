import unittest

import numpy as np

from imgsearch.data import synthetic_dataset
from imgsearch.search import ImageSearchEngine


class TestSearchEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.labels = synthetic_dataset(n=2000, dim=64, seed=1)

    def ground_truth(self, engine, query, k):
        """The k nearest ids found the slow, obviously-correct way."""
        return list(np.argsort(engine.distances(query))[:k])

    def test_all_methods_match_full_sort(self):
        rng = np.random.default_rng(5)
        for metric in ("euclidean", "cosine"):
            engine = ImageSearchEngine(self.X, metric=metric)
            for k in (1, 5, 20, 100):
                q = rng.standard_normal(64)
                truth = self.ground_truth(engine, q, k)
                for method in ("heap", "heapq", "sort"):
                    got = [i for i, _ in engine.search(q, k, method=method)]
                    self.assertEqual(got, truth, f"{metric}/{method}/k={k}")

    def test_results_sorted_best_first(self):
        engine = ImageSearchEngine(self.X)
        dists = [d for _, d in engine.search(self.X[0], k=10)]
        self.assertEqual(len(dists), 10)
        self.assertEqual(dists, sorted(dists))

    def test_image_finds_itself(self):
        engine = ImageSearchEngine(self.X)
        self.assertEqual(engine.search(self.X[42], k=1)[0][0], 42)

    def test_search_by_id_excludes_itself(self):
        engine = ImageSearchEngine(self.X, self.labels)
        ids = [i for i, _ in engine.search_by_id(42, k=10)]
        self.assertNotIn(42, ids)
        # tight clusters: every neighbour should have the same label
        for i in ids:
            self.assertEqual(engine.label(i), self.labels[42])

    def test_k_bigger_than_dataset(self):
        engine = ImageSearchEngine(self.X[:3])
        self.assertEqual(len(engine.search(self.X[0], k=50)), 3)
        self.assertEqual(len(engine.search_by_id(0, k=50)), 2)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            ImageSearchEngine(self.X, metric="manhattan")
        with self.assertRaises(ValueError):
            ImageSearchEngine(self.X, labels=self.labels[:10])
        with self.assertRaises(ValueError):
            ImageSearchEngine(self.X).search(self.X[0], method="bogus")

    def test_metadata_hash_table(self):
        engine = ImageSearchEngine(self.X, self.labels)
        self.assertEqual(len(engine.metadata), len(self.X))
        self.assertEqual(engine.label(7), self.labels[7])

    def test_buckets(self):
        engine = ImageSearchEngine(self.X, self.labels, metric="cosine")
        buckets = engine.build_buckets(n_bits=6)
        # every image is in exactly one bucket
        all_ids = sorted(i for ids in buckets.values() for i in ids)
        self.assertEqual(all_ids, list(range(len(self.X))))
        res = engine.search_bucket(self.X[10], k=5, exclude=10)
        self.assertEqual(len(res), 5)
        self.assertNotIn(10, [i for i, _ in res])


if __name__ == "__main__":
    unittest.main()

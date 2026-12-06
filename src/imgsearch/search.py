"""The search engine. Ties together features (data.py), distances (metrics.py) and top-k selection (heap.py)"""
import heapq
from collections import defaultdict

import numpy as np

from .heap import TopKHeap
from .metrics import METRICS


def topk_heap(dists, k, ids=None):
    """Our TopKHeap: O(N log k) time, O(k) memory"""
    if ids is None:
        ids = range(len(dists))
    top = TopKHeap(k)
    for i, d in zip(ids, dists):
        top.offer(float(d), int(i))
    return [(i, d) for d, i in top.results()]


def topk_heapq(dists, k, ids=None):
    """Python's heapq.nsmallest: the same O(N log k) idea, written in C"""
    if ids is None:
        ids = range(len(dists))
    best = heapq.nsmallest(k, zip(dists.tolist(), ids))
    return [(int(i), d) for d, i in best]


def topk_sort(dists, k, ids=None):
    """Baseline: sort all N distances, take the first k. O(N log N)"""
    if ids is None:
        ids = range(len(dists))
    best = sorted(zip(dists.tolist(), ids))[:k]
    return [(int(i), d) for d, i in best]


SELECTORS = {"heap": topk_heap, "heapq": topk_heapq, "sort": topk_sort}

class ImageSearchEngine:
    """Content-based image search over N feature vectors"""

    def __init__(self, features, labels=None, metric="euclidean"):
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}, use one of {list(METRICS)}")
        self.features = np.asarray(features, dtype=np.float32)
        self.metric = metric

        if labels is not None and len(labels) != len(self.features):
            raise ValueError("need exactly one label per feature vector")
        self.metadata = {}
        for i in range(len(self.features)):
            self.metadata[i] = {"label": None if labels is None else labels[i]}

        self.buckets = None   

    def __len__(self):
        return len(self.features)

    def label(self, image_id):
        return self.metadata[image_id]["label"]

    def distances(self, query):
        """Distance from the query vector to every image. Returns N numbers"""
        return METRICS[self.metric](self.features, query)

    def search(self, query, k=5, method="heap", exclude=None):
        """Top-k most similar images to a query vector"""
        if method not in SELECTORS:
            raise ValueError(f"unknown method {method!r}, use one of {list(SELECTORS)}")
        dists = self.distances(query)
        if exclude is not None:
            dists[exclude] = np.inf
            k = min(k, len(self) - 1)
        k = min(k, len(self))
        if k <= 0:
            return []
        return SELECTORS[method](dists, k)

    def search_by_id(self, image_id, k=5, method="heap"):
        """'Find images like image #image_id' (the image itself is excluded)"""
        return self.search(self.features[image_id], k, method, exclude=image_id)

    def build_buckets(self, n_bits=8, seed=0):
        """Group images into buckets of a hash table so a query only scans one bucket"""
        rng = np.random.default_rng(seed)
        self._planes = rng.standard_normal((n_bits, self.features.shape[1]))
        self._center = self.features.mean(axis=0)
        self.buckets = defaultdict(list)
        for i, sig in enumerate(self._signatures(self.features)):
            self.buckets[sig].append(i)
        return self.buckets

    def _signatures(self, X):
        bits = (np.atleast_2d(X) - self._center) @ self._planes.T > 0 
        powers = 1 << np.arange(bits.shape[1])
        return (bits * powers).sum(axis=1).tolist()

    def search_bucket(self, query, k=5, exclude=None):
        """Approximate search: only compare against images in the query's bucket"""
        if self.buckets is None:
            self.build_buckets()
        sig = self._signatures(query)[0]
        candidates = [i for i in self.buckets.get(sig, []) if i != exclude]
        if len(candidates) < k:
            return self.search(query, k, exclude=exclude)
        dists = METRICS[self.metric](self.features[candidates], query)
        return topk_heap(dists, k, ids=candidates)

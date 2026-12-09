"""How good are the results? Mean precision@k over random queries.

precision@k = fraction of the k results that have the same CIFAR-10 class as the query.
Random guessing scores about 0.10 (10 classes).

Also compares exact search with the approximate hash-bucket search:
how much faster it is, and how many of the true top-k it still finds (recall).

Run:  uv run python scripts/evaluate.py
"""
import time

import numpy as np

from imgsearch.data import load_prepared
from imgsearch.search import ImageSearchEngine

N_QUERIES = 300
KS = [1, 5, 10, 50]


def main():
    features, labels, _ = load_prepared("data")
    rng = np.random.default_rng(0)
    queries = rng.integers(len(features), size=N_QUERIES)

    print(f"precision@k over {N_QUERIES} random queries, {len(features):,} images "
          f"(random guessing ≈ 0.10)\n")
    print(f"{'metric':<10}" + "".join(f"{'@' + str(k):>8}" for k in KS))
    for metric in ("euclidean", "cosine"):
        engine = ImageSearchEngine(features, labels, metric=metric)
        row = []
        for k in KS:
            precisions = []
            for q in queries:
                ids = [i for i, _ in engine.search_by_id(q, k)]
                precisions.append(np.mean(labels[ids] == labels[q]))
            row.append(np.mean(precisions))
        print(f"{metric:<10}" + "".join(f"{p:>8.3f}" for p in row))

    # ---- exact vs approximate (hash buckets) ----
    k = 10
    engine = ImageSearchEngine(features, labels, metric="cosine")
    buckets = engine.build_buckets(n_bits=8)
    sizes = [len(v) for v in buckets.values()]
    print(f"\nHash buckets: {len(buckets)} buckets, average {np.mean(sizes):.0f} images, "
          f"largest {max(sizes)}")

    t_exact = t_bucket = 0.0
    recall = []
    for q in queries:
        s = time.perf_counter()
        exact = {i for i, _ in engine.search_by_id(q, k)}
        t_exact += time.perf_counter() - s
        s = time.perf_counter()
        approx = {i for i, _ in engine.search_bucket(features[q], k, exclude=q)}
        t_bucket += time.perf_counter() - s
        recall.append(len(exact & approx) / k)
    print(f"exact search:  {t_exact / N_QUERIES * 1000:6.2f} ms per query")
    print(f"bucket search: {t_bucket / N_QUERIES * 1000:6.2f} ms per query, "
          f"finds {np.mean(recall):.0%} of the true top-{k}")


if __name__ == "__main__":
    main()

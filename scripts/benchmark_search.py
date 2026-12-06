"""Phase 4: top-k selection inside the search engine, on real CIFAR-10 features"""
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imgsearch.data import load_prepared
from imgsearch.search import ImageSearchEngine, SELECTORS

NS = [1000, 5000, 10000, 20000, 30000, 40000, 50000]
KS = [5, 10, 25, 50, 100]
FIXED_K = 10
FIXED_N = 50000
REPEATS = 5
N_QUERIES = 3 


def best_ms(fn):
    best = float("inf")
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best * 1000


def main():
    features, labels, _ = load_prepared("data")
    print(f"loaded CIFAR-10 features {features.shape}")
    rng = np.random.default_rng(0)
    query_ids = rng.integers(len(features), size=N_QUERIES)
    rows = []

    vary_n = {m: [] for m in SELECTORS}
    dist_ms = []
    for n in NS:
        engine = ImageSearchEngine(features[:n], metric="cosine")
        times = {m: 0.0 for m in SELECTORS}
        d_time = 0.0
        for q in query_ids:
            query = features[q]
            d_time += best_ms(lambda: engine.distances(query))
            dists = engine.distances(query)
            for m, select in SELECTORS.items():
                times[m] += best_ms(lambda: select(dists, FIXED_K))
        dist_ms.append(d_time / N_QUERIES)
        for m in SELECTORS:
            vary_n[m].append(times[m] / N_QUERIES)
            rows.append({"experiment": "vary_N", "N": n, "k": FIXED_K,
                         "method": m, "ms": vary_n[m][-1]})
        print(f"N={n:>6} k={FIXED_K}: " + "  ".join(f"{m}={vary_n[m][-1]:7.2f}ms" for m in SELECTORS)
              + f"   (distances: {dist_ms[-1]:.2f}ms)")

    # ---- 2. vary k ----
    engine = ImageSearchEngine(features[:FIXED_N], metric="cosine")
    dists = engine.distances(features[query_ids[0]])
    vary_k = {m: [] for m in SELECTORS}
    for k in KS:
        for m, select in SELECTORS.items():
            vary_k[m].append(best_ms(lambda: select(dists, k)))
            rows.append({"experiment": "vary_k", "N": FIXED_N, "k": k,
                         "method": m, "ms": vary_k[m][-1]})
        print(f"N={FIXED_N} k={k:>3}: " + "  ".join(f"{m}={vary_k[m][-1]:7.2f}ms" for m in SELECTORS))

    worst = np.sort(dists)[::-1].copy()      # largest first: every item gets in
    order = {}
    for label, arr in (("random order", dists), ("largest first", worst)):
        order[label] = {m: best_ms(lambda: select(arr, FIXED_K)) for m, select in SELECTORS.items()}
        for m in SELECTORS:
            rows.append({"experiment": label, "N": FIXED_N, "k": FIXED_K,
                         "method": m, "ms": order[label][m]})
        print(f"{label:>14}: " + "  ".join(f"{m}={order[label][m]:7.2f}ms" for m in SELECTORS))

    os.makedirs("results", exist_ok=True)
    with open("results/search_benchmark.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # ---- plots ----
    names = {"heap": "TopKHeap (ours)", "heapq": "heapq.nsmallest", "sort": "full sort"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    for m in SELECTORS:
        ax.plot(NS, vary_n[m], marker="o", label=names[m])
    ax.plot(NS, dist_ms, "k--", label="numpy distances (all methods)")
    ax.set(title=f"Selection time vs N  (k = {FIXED_K})", xlabel="N", ylabel="time (ms)")

    ax = axes[0, 1]
    for m in SELECTORS:
        ax.plot(KS, vary_k[m], marker="o", label=names[m])
    ax.set(title=f"Selection time vs k  (N = {FIXED_N:,})", xlabel="k", ylabel="time (ms)")

    ax = axes[1, 0]
    heap_ratio = [t / (n * np.log2(FIXED_K)) * 1e6 for t, n in zip(vary_n["heap"], NS)]
    sort_ratio = [t / (n * np.log2(n)) * 1e6 for t, n in zip(vary_n["sort"], NS)]
    ax.plot(NS, heap_ratio, marker="o", label="TopKHeap: time / (N log k)")
    ax.plot(NS, sort_ratio, marker="o", label="full sort: time / (N log N)")
    ax.set(title="Time ÷ predicted cost (flat = matches Big-O)", xlabel="N", ylabel="ns per unit")
    ax.set_ylim(bottom=0)

    ax = axes[1, 1]
    x = np.arange(len(SELECTORS))
    w = 0.38
    for j, label in enumerate(order):
        ax.bar(x + (j - 0.5) * w, [order[label][m] for m in SELECTORS], w, label=label)
    ax.set_xticks(x, [names[m] for m in SELECTORS])
    ax.set(title=f"Input order matters for the heap  (N = {FIXED_N:,}, k = {FIXED_K})", ylabel="time (ms)")

    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Top-k selection on CIFAR-10 colour-histogram features (cosine distance)")
    fig.tight_layout()
    fig.savefig("results/search_benchmark.png", dpi=130)
    print("wrote results/search_benchmark.csv and results/search_benchmark.png")


if __name__ == "__main__":
    main()

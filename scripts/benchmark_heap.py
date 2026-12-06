"""Bootstrap subproject (HW09 extension): our BinaryHeap vs heapq vs sorted()"""
import csv
import heapq
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from imgsearch.heap import BinaryHeap, TopKHeap

NS = [1000, 5000, 10000, 20000, 30000, 40000, 50000]
K = 10
REPEATS = 5


def best_time(setup, fn):
    """Fastest of REPEATS runs, in milliseconds. setup() builds fresh input each run and is not timed (pop needs a full heap every time)"""
    best = float("inf")
    for _ in range(REPEATS):
        arg = setup()
        start = time.perf_counter()
        fn(arg)
        best = min(best, time.perf_counter() - start)
    return best * 1000


def custom_push_all(xs):
    h = BinaryHeap()
    for x in xs:
        h.push(x)

def heapq_push_all(xs):
    h = []
    for x in xs:
        heapq.heappush(h, x)

def custom_pop_all(h):
    while h:
        h.pop()

def heapq_pop_all(h):
    while h:
        heapq.heappop(h)

def custom_topk(xs):
    t = TopKHeap(K)
    for x in xs:
        t.offer(x)
    return t.results()

def main():
    rng = random.Random(0)
    rows = []
    for n in NS:
        xs = [rng.random() for _ in range(n)]

        def built_custom():
            h = BinaryHeap()
            for x in xs:
                h.push(x)
            return h

        def built_heapq():
            h = list(xs)
            heapq.heapify(h)
            return h

        row = {
            "N": n,
            "push: BinaryHeap": best_time(lambda: xs, custom_push_all),
            "push: heapq": best_time(lambda: xs, heapq_push_all),
            "pop: BinaryHeap": best_time(built_custom, custom_pop_all),
            "pop: heapq": best_time(built_heapq, heapq_pop_all),
            "top-k: TopKHeap": best_time(lambda: xs, custom_topk),
            "top-k: heapq.nsmallest": best_time(lambda: xs, lambda a: heapq.nsmallest(K, a)),
            "top-k: sorted()[:k]": best_time(lambda: xs, lambda a: sorted(a)[:K]),
        }
        rows.append(row)
        print(f"N={n:>6}  " + "  ".join(f"{name}={ms:7.2f}ms"
                                         for name, ms in row.items() if name != "N"))

    os.makedirs("results", exist_ok=True)
    with open("results/heap_benchmark.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    panels = [
        ("Insert N items", ["push: BinaryHeap", "push: heapq"]),
        ("Delete N items", ["pop: BinaryHeap", "pop: heapq"]),
        (f"Find the {K} smallest", ["top-k: TopKHeap", "top-k: heapq.nsmallest", "top-k: sorted()[:k]"]),
    ]
    for ax, (title, names) in zip(axes, panels):
        for name in names:
            ax.plot(NS, [r[name] for r in rows], marker="o", label=name)
        ax.set(title=title, xlabel="N (number of items)", ylabel="time (ms)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Bootstrap: from-scratch BinaryHeap vs Python's heapq (best of 5 runs)")
    fig.tight_layout()
    fig.savefig("results/heap_benchmark.png", dpi=130)
    print("wrote results/heap_benchmark.csv and results/heap_benchmark.png")

if __name__ == "__main__":
    main()

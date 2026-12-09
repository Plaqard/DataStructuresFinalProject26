"""Demo: pick a query image, find its k most similar images, show them side by side.

Examples:
    uv run python scripts/demo.py                       # random query, saves a PNG
    uv run python scripts/demo.py --query 123 --k 8     # a specific image
    uv run python scripts/demo.py --metric euclidean --method sort
    uv run python scripts/demo.py --method bucket       # approximate hash-bucket search
    uv run python scripts/demo.py --show                # open a window instead
"""
import argparse
import os
import time

import matplotlib
import numpy as np

from imgsearch.data import CIFAR_CLASSES, load_prepared
from imgsearch.search import ImageSearchEngine


def parse_args():
    p = argparse.ArgumentParser(description="Image similarity search demo")
    p.add_argument("--query", type=int, help="image id to search with (default: random)")
    p.add_argument("--k", type=int, default=8, help="number of results")
    p.add_argument("--metric", default="cosine", choices=["cosine", "euclidean"])
    p.add_argument("--method", default="heap", choices=["heap", "heapq", "sort", "bucket"])
    p.add_argument("--show", action="store_true", help="open a window instead of saving a PNG")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    features, labels, images = load_prepared("data")
    names = [CIFAR_CLASSES[l] for l in labels]
    engine = ImageSearchEngine(features, names, metric=args.metric)

    qid = args.query if args.query is not None else int(np.random.default_rng().integers(len(features)))
    if not 0 <= qid < len(features):
        raise SystemExit(f"--query must be between 0 and {len(features) - 1}")

    start = time.perf_counter()
    if args.method == "bucket":
        results = engine.search_bucket(features[qid], args.k, exclude=qid)
    else:
        results = engine.search_by_id(qid, args.k, method=args.method)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # ---- text output ----
    print(f"Query #{qid} ({engine.label(qid)}), searched {len(engine):,} images "
          f"with {args.metric} distance + {args.method} in {elapsed_ms:.1f} ms")
    for rank, (i, d) in enumerate(results, 1):
        mark = "✓" if engine.label(i) == engine.label(qid) else " "
        print(f"  {rank:>2}. #{i:<6} {engine.label(i):<11} distance={d:.4f} {mark}")
    hits = sum(engine.label(i) == engine.label(qid) for i, _ in results)
    print(f"Same class as the query: {hits}/{len(results)}")

    # ---- picture: query on the left, results to the right ----
    fig, axes = plt.subplots(1, len(results) + 1, figsize=(1.7 * (len(results) + 1), 2.6))
    axes[0].imshow(images[qid])
    axes[0].set_title(f"QUERY\n{engine.label(qid)}", color="red", fontweight="bold")
    for rank, (ax, (i, d)) in enumerate(zip(axes[1:], results), 1):
        ax.imshow(images[i])
        same = engine.label(i) == engine.label(qid)
        ax.set_title(f"#{rank} {engine.label(i)}\n{d:.3f}", fontsize=8,
                     color="green" if same else "black")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Top-{args.k} by {args.metric} distance ({args.method}), "
                 f"{hits}/{len(results)} same class", fontsize=10)
    fig.tight_layout()

    if args.show:
        plt.show()
    else:
        os.makedirs("results", exist_ok=True)
        out = f"results/demo_query_{qid}_{args.method}.png"
        fig.savefig(out, dpi=150)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()

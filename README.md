# Image Similarity Search & Top-k Retrieval Engine

A content-based image search engine. Give it a query image, and it returns the **k most
visually similar images** out of 60,000 CIFAR-10 images. Selecting the top k uses a
**binary heap written from scratch**, which takes O(N log k) time instead of the
O(N log N) needed to sort everything.

The project connects an idea from CS231N with data structures from this course. The
CS231N idea is to represent each image as a feature vector and find its nearest
neighbours. The data structures are heaps and priority queues (zyBook Ch. 10), hash
tables (Ch. 7), and complexity analysis with searching and sorting (Ch. 4–5).

![demo](results/demo_query_7_heap.png)

## How it works

```
image (32×32×3) ──► feature vector (512) ──► distance to all N images ──► top-k heap ──► results
                    colour histogram          numpy, O(N·d)                O(N log k)
```

1. **Features** ([`data.py`](src/imgsearch/data.py)). Each image becomes a joint RGB colour
   histogram. Each channel is split into 8 bins, and 8 × 8 × 8 gives 512 bins. The histogram
   is normalised so it sums to 1. Each pixel's bin number is `(r·8 + g)·8 + b`, which works
   like a 3-digit number in base 8.
2. **Distances** ([`metrics.py`](src/imgsearch/metrics.py)). Euclidean distance and cosine
   distance (1 − cosine similarity) are computed for all N images in a single vectorized
   numpy call. Zero vectors are handled with a boolean mask, so the results never contain `nan`.
3. **Top-k selection** ([`heap.py`](src/imgsearch/heap.py)). `TopKHeap` is a **max-heap
   capped at k items**:
   - Its root is the worst of the k best results found so far.
   - Each new distance is compared with the root in O(1). If it's worse, it is discarded.
     If it's better, it replaces the root and sifts down in O(log k).
   - Over N items, that's **O(N log k) time and O(k) memory**.
4. **The search engine** ([`search.py`](src/imgsearch/search.py)):
   - The top k can be picked with three interchangeable methods: `TopKHeap`,
     `heapq.nsmallest`, or `sorted()[:k]`. They return the same results, so the speed
     comparison is fair.
   - **Hash table (metadata):** a dict maps each image id to its metadata, giving O(1) lookup.
   - **Hash table (buckets), optional:** each image gets an 8-bit random-hyperplane
     signature, and images are grouped by signature in a dict. `search_bucket()` then scans
     only the query's bucket. This is approximate nearest-neighbour search.

`BinaryHeap` supports `push`, `pop`, `peek` and `replace_root`, and can act as a min-heap or
a max-heap. It stores the tree in a Python list, where the children of index `i` are at
`2i+1` and `2i+2`.

## Project layout

```
src/imgsearch/
  heap.py       BinaryHeap, TopKHeap
  metrics.py    euclidean / cosine (single pair and vectorized)
  data.py       CIFAR-10 download + loading, colour histograms, synthetic test data
  search.py     ImageSearchEngine, three top-k selectors, hash buckets
tests/          unittest suite (32 tests)
scripts/
  benchmark_heap.py     bootstrap: BinaryHeap vs heapq vs sorted()
  benchmark_search.py   top-k selection: varying N, varying k, worst-case input order
  demo.py               query image + top-k results side by side
  evaluate.py           precision@k, exact vs bucket search
results/        plots and CSVs produced by the scripts
```

## Running it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                                    # install dependencies
uv run python -m unittest discover tests                   # 32 tests
uv run python -c "from imgsearch.data import prepare; prepare()"   # download CIFAR-10 (~163 MB) + build features, once
uv run python scripts/demo.py --query 7 --k 8              # add --show to open a window
uv run python scripts/benchmark_heap.py
uv run python scripts/benchmark_search.py
uv run python scripts/evaluate.py
```

`demo.py` options: `--metric cosine|euclidean`, `--method heap|heapq|sort|bucket`, `--k N`.

## Testing

There are 32 `unittest` tests, and all of them pass:

- **Heap invariant:** the order of pops matches `sorted()`, for both min-heaps and max-heaps.
  One test runs 3,000 random pushes and pops against `heapq` and checks the root after
  every step.
- **Edge cases:** an empty heap raises `IndexError`; a heap can hold a single item; duplicate
  priorities work; `replace_root` behaves correctly.
- **Fixed capacity k:** the heap never holds more than k items; fewer than k inputs work;
  k = 1 works; k ≤ 0 is rejected; `worst()` equals the k-th smallest value.
- **Distance metrics:** known values (the 3-4-5 triangle, orthogonal vectors, parallel
  vectors and opposite vectors); vectorized results match a loop; zero vectors are handled.
- **Search:** all three top-k methods return exactly the same ids as `np.argsort`, for both
  metrics and k ∈ {1, 5, 20, 100}. Search also leaves out the query image, works when k is
  larger than N, and puts every image in exactly one hash bucket.

## Results

All timings are best of 5 runs on an Apple Silicon MacBook Pro with Python 3.12.

### Bootstrap: from-scratch heap vs `heapq` (random floats)

![heap benchmark](results/heap_benchmark.png)

| N = 50,000 | BinaryHeap (ours) | heapq | sorted() |
|---|---:|---:|---:|
| push all N | 12.1 ms | 1.4 ms | n/a |
| pop all N | 90.2 ms | 8.0 ms | n/a |
| top-10 | 5.0 ms | 0.27 ms | 4.0 ms |

### Top-k selection in the search engine (CIFAR-10, cosine distance)

![search benchmark](results/search_benchmark.png)

| N (k = 10) | TopKHeap | heapq.nsmallest | full sort |
|---:|---:|---:|---:|
| 1,000 | 0.16 ms | 0.04 ms | 0.10 ms |
| 10,000 | 1.51 ms | 0.36 ms | 1.77 ms |
| 50,000 | **7.62 ms** | 1.76 ms | **10.71 ms** |

| N = 50,000, k = 10 | TopKHeap | heapq | full sort |
|---|---:|---:|---:|
| random input order | 7.8 ms | 1.7 ms | 11.1 ms |
| largest distance first (heap's worst case) | 26.8 ms | 6.4 ms | 3.0 ms |

**Observations**

- **The O(N log k) prediction holds.** In the bottom-left panel, the heap's time divided by
  N log k stays flat at about 46 ns.
- **k barely matters.** Going from k = 5 to k = 100 changes the heap's time only from 7.3 ms
  to 8.4 ms, because log k grows slowly.
- **The heap beats the full sort when N is large** (7.6 vs 10.7 ms at N = 50k). For small N
  (≤ ~5k) the two are about even.
- **`heapq` is about 4× faster than our heap** even though it uses the same algorithm.
  `heapq` is written in C, and our heap makes Python function calls for every comparison.
  The gap comes from constant factors, not asymptotic complexity.
- **The order of the input matters.**
  - In random order, almost every item is rejected after one comparison with the root.
  - When the largest distances come first, every item replaces the root, and the heap is
    about 3.4× slower.
  - Python's sort (Timsort) does the opposite: it gets faster on already-ordered input,
    because it detects sorted runs.
- **On raw floats, `sorted()` slightly beats `TopKHeap`** (4.0 vs 5.0 ms). Sorting floats in
  C is extremely fast. The heap wins in the search engine because there the sort must order
  (distance, id) tuples instead.
- **Computing the distances (about 18 ms at N = 50k) costs more than selecting the top k.**
  Both steps are O(N), so the whole query is O(N·d + N log k).

### Retrieval quality

`scripts/evaluate.py` runs 300 random queries against all 60,000 images. A result counts as
relevant if it has the query's CIFAR-10 class. Random guessing scores 0.10.

| metric | P@1 | P@5 | P@10 | P@50 |
|---|---:|---:|---:|---:|
| euclidean | 0.350 | 0.271 | 0.249 | 0.221 |
| cosine | 0.360 | 0.282 | 0.254 | 0.218 |

| top-10 search | time / query | share of the true top-10 found |
|---|---:|---:|
| exact (heap) | 30.9 ms | 100% |
| hash buckets (8 bits, 256 buckets) | 0.54 ms | 27% |

- Colour histograms score 2.5–3.5× better than random guessing. They match **colour and
  background** rather than the object itself. In the demo, a brown horse on grass retrieves
  dogs, deer and birds on grass.
- Bucket search is about 57× faster, but it finds only about a quarter of the true neighbours.
  The buckets are also uneven: the largest holds 1,807 images, while the average is 234.

## Limitations and future work

- **Better features:** colour histograms ignore shape and where things are in the image.
  Embeddings from a pretrained CNN, such as ResNet, would greatly improve precision. The
  engine accepts any `(N, d)` feature matrix, so nothing else would need to change.
- **Faster heap:** the heap could be sped up with `heapq`, by vectorizing with
  `np.argpartition`, which is O(N) in C, or by filtering with numpy before using the heap.
- **Better approximate search:** using several hash tables, or probing neighbouring buckets,
  would raise the hit rate of bucket search.

## Reflection

<!-- Write this part yourself. Some prompts:
  - What was hardest to get right in the heap? (e.g. _sift_down picking the better child,
    pop with one item left)
  - The bug in color_histogram that caused no error but produced wrong features: what did it
    teach you about testing?
  - Did the results match what you expected from Big-O? What surprised you
    (heapq being 4x faster, sort winning on sorted input)?
  - What did connecting CS231N (feature vectors) with data structures show you?
  - What would you do differently or next?
-->

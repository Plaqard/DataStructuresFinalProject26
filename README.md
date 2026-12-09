# Image Similarity Search & Top-k Retrieval

This project finds the k images in CIFAR-10 that look most similar to a query image. It uses
a binary heap written from scratch (instead of using `heapq`) to keep the top k results, which takes O(N log k) time
instead of the O(N log N) needed to sort all the distances.

## How it works

1. Each image is turned into a 512-number colour histogram (`data.py`).
2. The query is compared with every image using Euclidean or cosine distance (`metrics.py`).
3. A max-heap of size k keeps the k smallest distances (`heap.py`). If a new distance is
   smaller than the root, it replaces the root. Otherwise it is skipped.
4. `search.py` puts it all together. It also uses a dictionary (hash table) to look up each
   image's label.

## How to run

```bash
uv sync
uv run python -c "from imgsearch.data import prepare; prepare()"   # download CIFAR-10 (only once)
uv run python -m unittest discover tests
uv run python scripts/demo.py --query 7
uv run python scripts/benchmark_heap.py
uv run python scripts/benchmark_search.py
uv run python scripts/evaluate.py
```

## Key points

### Theoretical analysis

N = number of images, k = number of results, d = feature length (512).

| Operation | Time | Extra space |
|---|---|---|
| `BinaryHeap` push / pop / replace_root | O(log n) | O(1) |
| `BinaryHeap` peek | O(1) | O(1) |
| Computing all N distances (numpy) | O(N·d) | O(N) |
| Top-k with my `TopKHeap` | O(N log k) | O(k) |
| Top-k with `heapq.nsmallest` | O(N log k) | O(k) |
| Top-k with `sorted()[:k]` | O(N log N) | O(N) |
| Label lookup in the dict (hash table) | O(1) on average | O(N) to store all labels |

The heap only ever holds k items, so each insert costs log k instead of log N. A full sort
has to order all N distances even though only k of them are needed, and it builds a new
list of size N. A whole query costs O(N·d + N log k), so for large N the distance step
dominates.

### Empirical benchmarking

Time to pick the top 10 out of N distances (CIFAR-10 features, best of 5 runs):

| N | my heap | heapq | full sort |
|---:|---:|---:|---:|
| 1,000 | 0.16 ms | 0.04 ms | 0.10 ms |
| 10,000 | 1.5 ms | 0.4 ms | 1.8 ms |
| 50,000 | 7.6 ms | 1.8 ms | 10.7 ms |

![search benchmark](results/search_benchmark.png)

Bootstrap benchmark: my `BinaryHeap` vs `heapq` vs `sorted()` on 50,000 random numbers:

| Operation | my heap | heapq | sorted() |
|---|---:|---:|---:|
| push all N | 12.1 ms | 1.4 ms | n/a |
| pop all N | 90.2 ms | 8.0 ms | n/a |
| top 10 | 5.0 ms | 0.27 ms | 4.0 ms |

![heap benchmark](results/heap_benchmark.png)

- My heap is faster than sorting when N is large, as O(N log k) vs O(N log N) predicts.
  In the bottom-left panel of the search plot, time divided by N log k stays flat.
- For small N (1,000) sorting is still faster, because `sorted()` runs in C.
- Changing k from 5 to 100 barely changes the heap's time.
- `heapq` is about 4× faster than my heap. It uses the same algorithm but is written in C.

When I checked whether the results are the same class as the query, about 25% of the
top 10 were. Random guessing would get 10%. Colour histograms match colours, not objects,
so a brown horse on grass also matches brown dogs and deer on grass.

## Reflection
The original project idea was big, I had to shorten it to just using colour histogram distances. The goal of the project
is to turn images to feature vectors and then compare distances between images to find nearest neighbors.

Max heap with smallest-k is unintuitive: the heap keeps the k smallest distances, but its root is the largest of
them, the worst one I'm keeping. That being said, we need the root to be the worst of the k to be able to minimize the number of comparisons.
I also need to always compare with the "better" child in _sift_down which is a bit counterintuitive as well.
Popping with one item was an edge case I had to deal with as well.

The results seem to match the Big(O) predictions/calculations I had earlier. k didn't really matter in this case
because log k is tiny (about 2.3 for k = 5 and 6.6 for k = 100), and most items are rejected after one comparison
with the root. A few surprises:
heapq was a lot faster than I thought, though after that experiment in tutorial maybe I shouldn't be as surprised.
Computing distances also took a lot longer than I thought.

Precision seems to be limited, with 25% of the top 10 in the right class. Really it teaches us that colour histogram
comparisons are not enough to find images of the same object, which motivates using CNN features instead.

AI use in this project is a bit different because it seems to be allowed for the most part as long as we understand
the code, so I have used it extensively for this project. Once I had the idea outlined, I talked with Claude about
implementation details as well as ask it to give me routes to go down. I then spent tons of time conversing with it 
about the bootstrap project to understand how to build it and we did that slowly together. Once that was done, I had
it explain how we should proceed step by step, read through the code (particularly the distance code), and 
then ensured its solutions were right/correct. Finally I allowed it to run some unit tests as well as benchmarks
for me to test how well my system works.

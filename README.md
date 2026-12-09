# Image Similarity Search & Top-k Retrieval

This project finds the k images in CIFAR-10 that look most similar to a query image. It uses
a binary heap I wrote from scratch to keep the top k results, which takes O(N log k) time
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

## Results

Time to pick the top 10 out of N distances:

| N | my heap | heapq | full sort |
|---:|---:|---:|---:|
| 10,000 | 1.5 ms | 0.4 ms | 1.8 ms |
| 50,000 | 7.6 ms | 1.8 ms | 10.7 ms |

- My heap is faster than sorting when N is large, as O(N log k) vs O(N log N) predicts.
- Changing k from 5 to 100 barely changes the heap's time.
- `heapq` is about 4× faster than my heap. It uses the same algorithm but is written in C.

When I checked whether the results are the same class as the query, about 25% of the
top 10 were. Random guessing would get 10%. Colour histograms match colours, not objects,
so a brown horse on grass also matches brown dogs and deer on grass.

## Reflection
I wrote a longer README but neovim destroyed it, I will try to shorten it anyways to save everyone time

The original project idea was big, I had to shorten it to just using pixel distances. The goal of the project
is to turn images to feature vectors and then compare distances betwene images to find nearest neighbors.

Max heap with smallest-k is unintuitive, we want the top of the heap to be the smallest k despite being a max
heap. That being said, we need the root to be the worst of the k to be able to minimize the number of comparisons.
I also need to always compare with the "better" child in _sift_down which is a bit counterintuitive as well.
Popping with one item was an edge case I had to deal with as well.

The results seem to match the Big(O) predictions/calculations I had earlier. k didn't really matter in this case
as the size of n is large enough such that the size of k has little impact on the compute time. A few surprises:
heapq was a lot faster than I thought, though after that experiment in tutorial maybe I shouldn't be as surprised.
Computing distances also took a lot longer than I thought.

Precision seems to be limited, with 25% of the top 10 in the right class. Really it teaches us that pixel based
comparisons are not enough to accurately classify objects and encourages us to really delve deeper into neural
nets and regression in general.

I used Gemini and Claude as guiding hands; when I got stuck or when I couldn't figure out what I was doing wrong
it was particularly useful to talk to it about what I should do next or what I should try next. I think this project
helped me build my own skills in using agents not just as coding machines but more so as personal "consultants" that 
could advise me whenever I had a problem, making me much more efficient when working without sacrificing on learning.
Overall I was very happy with what I had made and have seen a case where data structures (particularly heaps and hash
maps) can be deployed in the field.

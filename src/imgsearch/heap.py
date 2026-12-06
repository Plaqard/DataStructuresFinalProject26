"""Step 1: a binary heap written from scratch, plus a fixed-capacity top-k tracker.
    uv run python -m unittest discover tests
"""


class BinaryHeap:
    """Priority queue of (priority, value) pairs.

    min_heap=True  -> pop() returns the SMALLEST priority first.
    min_heap=False -> pop() returns the LARGEST priority first.
    """

    def __init__(self, min_heap=True):
        self._data = []          # each entry is a (priority, value) tuple
        self._min = min_heap

    def _higher(self, a, b):
        """True if entry a belongs closer to the root than entry b.

        Compare priorities only (a[0] and b[0]): values may not be comparable.
        """
        return a[0]<b[0] if self._min else a[0]>b[0]

    def __len__(self):
        return len(self._data)

    def is_empty(self):
        return len(self._data) == 0

    def peek(self):
        """Return the root (priority, value) without removing it. O(1)."""
        if self.is_empty():
            raise IndexError("empty heap")
        return self._data[0]
    def push(self, priority, value=None):
        """Add an item. O(log n)."""
        self._data.append((priority, value))
        self._sift_up(len(self._data)-1)

    def pop(self):
        """Remove and return the root (priority, value). O(log n)."""
        if self.is_empty():
            raise IndexError("empty heap")
        root = self._data[0]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            self._sift_down(0)
        return root

    def replace_root(self, priority, value=None):
        """Pop the root and push a new item with a single sift-down. O(log n).

        TopKHeap uses this so it doesn't need a separate pop and push.
        """
        if self.is_empty():
            raise IndexError("empty heap")
        root = self._data[0]
        self._data[0] = (priority, value)
        self._sift_down(0)
        return root

    def _sift_up(self, i):
        d = self._data
        while i>0:
            parent = (i-1)//2
            if self._higher(d[i], d[parent]):
                d[i], d[parent]= d[parent], d[i]
                i = parent
            else:
                break

    def _sift_down(self, i):
        d = self._data
        n = len(d)
        while True:
            left = 2*i + 1
            right = 2*i + 2
            if left >= n:
                break
            best = left
            if right < n and self._higher(d[right], d[left]):
                best = right
            if self._higher(d[best], d[i]):
                d[i], d[best] = d[best], d[i]
                i = best
            else:
                break

    def is_valid(self):
        """Check that every item obeys the heap property. Used by the tests."""
        for i in range(1, len(self._data)):
            if self._higher(self._data[i], self._data[(i - 1) // 2]):
                return False
        return True


class TopKHeap:
    """Keeps the k items with the SMALLEST priority (distance) seen so far.

    Trick: use a MAX-heap of at most k items. Its root is the WORST item kept,
    so a new item only gets in if it beats the root.
    Each offer is O(log k), so scanning N items costs O(N log k).
    """

    def __init__(self, k):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self._heap = BinaryHeap(min_heap=False)

    def __len__(self):
        return len(self._heap)

    def offer(self, priority, value=None):
        """Consider an item. Return True if it was kept."""
        if len(self._heap) < self.k:
            self._heap.push(priority, value)
            return True
        if priority < self._heap.peek()[0]:
            self._heap.replace_root(priority, value)
            return True
        return False 

    def worst(self):
        """The worst (largest) item currently kept. O(1)."""
        return self._heap.peek()

    def results(self):
        """The kept (priority, value) pairs, best (smallest) first. O(k log k)."""
        return sorted(self._heap._data, key=lambda item: item[0])

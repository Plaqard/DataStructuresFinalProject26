import heapq
import random
import unittest

from imgsearch.heap import BinaryHeap, TopKHeap


class TestBinaryHeap(unittest.TestCase):
    def test_min_heap_pops_in_sorted_order(self):
        xs = [random.random() for _ in range(500)]
        h = BinaryHeap()
        for x in xs:
            h.push(x)
        self.assertTrue(h.is_valid())
        self.assertEqual([h.pop()[0] for _ in xs], sorted(xs))

    # TODO: write tests for
    #   - max-heap order (min_heap=False)
    #   - pop() and peek() on an empty heap raise IndexError
    #   - random mix of push/pop compared against heapq after every step
    #   - replace_root returns the old root and keeps is_valid() True


class TestTopKHeap(unittest.TestCase):
    def test_matches_sorted(self):
        xs = [random.random() for _ in range(1000)]
        t = TopKHeap(10)
        for i, x in enumerate(xs):
            t.offer(x, i)
        self.assertEqual([p for p, _ in t.results()], sorted(xs)[:10])

    # TODO: write tests for
    #   - never holds more than k items
    #   - fewer than k items offered
    #   - k = 1
    #   - TopKHeap(0) raises ValueError


if __name__ == "__main__":
    unittest.main()

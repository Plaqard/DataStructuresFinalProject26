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

    def test_max_heap_pops_in_reverse_order(self):
        xs = [5, 1, 9, 3, 9, 0, -2]
        h = BinaryHeap(min_heap=False)
        for x in xs:
            h.push(x)
        self.assertTrue(h.is_valid())
        self.assertEqual([h.pop()[0] for _ in xs], sorted(xs, reverse=True))

    def test_empty_heap_raises(self):
        h = BinaryHeap()
        self.assertTrue(h.is_empty())
        with self.assertRaises(IndexError):
            h.pop()
        with self.assertRaises(IndexError):
            h.peek()
        with self.assertRaises(IndexError):
            h.replace_root(1)

    def test_single_item(self):
        h = BinaryHeap()
        h.push(7, "only")
        self.assertEqual(h.peek(), (7, "only"))
        self.assertEqual(h.pop(), (7, "only"))
        self.assertTrue(h.is_empty())

    def test_values_travel_with_priorities(self):
        h = BinaryHeap()
        for p, v in [(3, "c"), (1, "a"), (2, "b")]:
            h.push(p, v)
        self.assertEqual([h.pop()[1] for _ in range(3)], ["a", "b", "c"])

    def test_random_push_pop_matches_heapq(self):
        rng = random.Random(2)
        h, ref = BinaryHeap(), []
        for _ in range(3000):
            if ref and rng.random() < 0.4:
                self.assertEqual(h.pop()[0], heapq.heappop(ref))
            else:
                x = rng.random()
                h.push(x)
                heapq.heappush(ref, x)
            self.assertEqual(len(h), len(ref))
            if ref:
                self.assertEqual(h.peek()[0], ref[0])   # same root after every step
        self.assertTrue(h.is_valid())

    def test_duplicates(self):
        h = BinaryHeap()
        for x in [2, 2, 1, 1, 3, 3]:
            h.push(x)
        self.assertEqual([h.pop()[0] for _ in range(6)], [1, 1, 2, 2, 3, 3])

    def test_replace_root(self):
        h = BinaryHeap()
        for x in [3, 1, 2]:
            h.push(x)
        self.assertEqual(h.replace_root(5)[0], 1)   # returns the old root
        self.assertTrue(h.is_valid())
        self.assertEqual([h.pop()[0] for _ in range(3)], [2, 3, 5])


class TestTopKHeap(unittest.TestCase):
    def test_matches_sorted(self):
        xs = [random.random() for _ in range(1000)]
        t = TopKHeap(10)
        for i, x in enumerate(xs):
            t.offer(x, i)
        self.assertEqual([p for p, _ in t.results()], sorted(xs)[:10])

    def test_never_holds_more_than_k(self):
        t = TopKHeap(5)
        for i in range(100):
            t.offer(random.random(), i)
            self.assertLessEqual(len(t), 5)
        self.assertEqual(len(t), 5)

    def test_fewer_than_k_items(self):
        t = TopKHeap(10)
        for i, p in enumerate([3.0, 1.0, 2.0]):
            t.offer(p, i)
        self.assertEqual(t.results(), [(1.0, 1), (2.0, 2), (3.0, 0)])

    def test_k_equals_one(self):
        t = TopKHeap(1)
        for p in [5, 3, 8, 1, 9]:
            t.offer(p)
        self.assertEqual(t.results()[0][0], 1)

    def test_invalid_k(self):
        for bad in (0, -3):
            with self.assertRaises(ValueError):
                TopKHeap(bad)

    def test_offer_return_value(self):
        t = TopKHeap(2)
        self.assertTrue(t.offer(1))    # room left
        self.assertTrue(t.offer(2))    # room left
        self.assertFalse(t.offer(3))   # full and worse than everything kept
        self.assertTrue(t.offer(0))    # beats the worst (2), replaces it
        self.assertEqual([p for p, _ in t.results()], [0, 1])

    def test_worst_is_kth_smallest(self):
        rng = random.Random(4)
        for k in (1, 5, 37, 100):
            xs = [rng.random() for _ in range(1000)]
            t = TopKHeap(k)
            for x in xs:
                t.offer(x)
            self.assertEqual(t.worst()[0], sorted(xs)[k - 1])

    def test_results_does_not_empty_heap(self):
        t = TopKHeap(3)
        for p in [4, 2, 6]:
            t.offer(p)
        t.results()
        self.assertEqual(len(t), 3)


if __name__ == "__main__":
    unittest.main()

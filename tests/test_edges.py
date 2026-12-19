"""The awkward ends: very large numbers, many examples, and inputs of the wrong shape."""
import unittest

from firstgrad.nn import MLP
from firstgrad.train import cross_entropy, fit_until_it_stops_helping, log_loss, squared_error
from firstgrad.value import Value


class Edges(unittest.TestCase):

    def test_sigmoid_copes_with_very_large_numbers_either_way(self):
        for x, want in ((-1000, 0.0), (1000, 1.0), (0, 0.5)):
            v = Value(x)
            out = v.sigmoid()
            out.backward()
            self.assertAlmostEqual(out.data, want)
        self.assertAlmostEqual(Value(-3).sigmoid().data + Value(3).sigmoid().data, 1.0)

    def test_backward_copes_with_a_very_long_sum(self):
        x = Value(2.0)
        total = Value(0.0)
        for _ in range(20_000):
            total = total + x
        total.backward()
        self.assertEqual(x.grad, 20_000)

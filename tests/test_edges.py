"""The awkward ends: very large numbers, many examples, and inputs of the wrong shape."""
import unittest

from firstgrad.nn import MLP
from firstgrad.train import cross_entropy, fit_until_it_stops_helping, log_loss, squared_error
from firstgrad.value import Value


class Edges(unittest.TestCase):
    maxDiff = None

    def test_sigmoid_copes_with_very_large_numbers_either_way(self):
        for x, want in ((-1000, 0.0), (1000, 1.0), (0, 0.5)):
            v = Value(x)
            out = v.sigmoid()
            out.backward()
            self.assertAlmostEqual(out.data, want)
        self.assertAlmostEqual(Value(-3).sigmoid().data + Value(3).sigmoid().data, 1.0)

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

    def test_cross_entropy_copes_when_the_right_answer_had_no_chance(self):
        scores = [Value(0.0), Value(2000.0)]
        loss = cross_entropy([scores], [0])
        loss.backward()
        self.assertAlmostEqual(loss.data, 2000.0)
        self.assertAlmostEqual(scores[0].grad, -1.0)
        self.assertAlmostEqual(scores[1].grad, 1.0)

    def test_cross_entropy_is_unchanged_for_ordinary_scores(self):
        import math
        loss = cross_entropy([[Value(1.0), Value(2.0), Value(0.5)]], [1])
        total = sum(math.exp(s) for s in (1.0, 2.0, 0.5))
        self.assertAlmostEqual(loss.data, -math.log(math.exp(2.0) / total))

    def test_a_network_refuses_an_input_of_the_wrong_length(self):
        model = MLP([2, 4, 1])
        for x in ([1.0], [1.0, 2.0, 3.0]):
            with self.assertRaisesRegex(ValueError, "takes 2 numbers"):
                model(x)

    def test_a_loss_refuses_lists_of_different_lengths(self):
        two = [Value(0.5), Value(0.1)]
        for loss, outputs in ((squared_error, two), (log_loss, two), (cross_entropy, [two, two])):
            with self.assertRaisesRegex(ValueError, "answers: 2, targets: 1"):
                loss(outputs, [0])

    def test_early_stopping_takes_a_seed(self):
        model = MLP([1, 2, 1])
        history, _, _ = fit_until_it_stops_helping(model, [[0.1], [0.2]], [0, 0], [[0.3]], [0], squared_error,
                                                   epochs=4, check_every=2, batch_size=1, seed=7)
        self.assertEqual(len(history), 4)

    def test_early_stopping_keeps_the_starting_network_if_nothing_is_better(self):
        for epochs, held_target in ((0, 0.0), (10, float("nan"))):
            model = MLP([1, 2, 1])
            before = [p.data for p in model.parameters()]
            _, _, best = fit_until_it_stops_helping(model, [[0.1]], [0], [[0.3]], [held_target], squared_error,
                                                    epochs=epochs)
            self.assertEqual(best, 0)
            self.assertEqual([p.data for p in model.parameters()], before)

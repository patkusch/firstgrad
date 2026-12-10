"""Can the two guards stop the name-writer memorising?

names_context.py showed that looking more letters back made the network worse
on names it never saw, because it memorised the training names. train.py has
two guards against that: weight decay (a steady pull of every number towards
zero) and stopping early (watching names the network does not train on and
stopping when it stops getting better at them). This tries each, and both.

The 69 unseen names are never touched until scoring. Early stopping needs
something to watch, so 17 of the 68 training names are held back for that,
and every variant trains on the same remaining 51 so the rows compare fairly.

Pass the letters-back values to run, e.g. `python3 -m examples.names_guarded 3`,
or none for 1, 2 and 3. Each network takes a few minutes.
"""
import random
import sys

from firstgrad.data import NAMES
from firstgrad.nn import MLP
from firstgrad.optim import Adam
from firstgrad.text import (LETTERS, count_table_k, one_hot_window, surprise_k,
                            windows, write_name_k)
from firstgrad.train import cross_entropy, fit, fit_until_it_stops_helping, softmax

train_all, unseen = NAMES[::2], NAMES[1::2]
watch = train_all[3::4]
train = [n for i, n in enumerate(train_all) if i % 4 != 3]

DECAY = 0.005
VARIANTS = [("plain", False, False), ("decay", True, False),
            ("stop", False, True), ("both", True, True)]


def prepare(names, k):
    ws = windows(names, k)
    return [one_hot_window(c) for c, _ in ws], [b for _, b in ws]


def run(k, decay, stop):
    xs, ys = prepare(train, k)
    model = MLP([len(LETTERS) * k, 30, len(LETTERS)], seed=4)
    opt = Adam(model.parameters(), lr=0.03)
    wd = DECAY if decay else 0.0
    if stop:
        wx, wy = prepare(watch, k)
        _, _, best = fit_until_it_stops_helping(model, xs, ys, wx, wy, cross_entropy, patience=40,
                                                check_every=5, epochs=400, batch_size=64,
                                                optimizer=opt, weight_decay=wd)
    else:
        fit(model, xs, ys, cross_entropy, epochs=150, batch_size=64, optimizer=opt, weight_decay=wd)
        best = 150
    return model, best


print(f"counting (unseen), for scale: " + ", ".join(
    f"{k} back {surprise_k(count_table_k(train, k), unseen, k):.2f}" for k in (1, 2, 3)))
print()
print("letters back   guard   network (seen)   network (unseen)   nudges")
samples = {}
KS = [int(a) for a in sys.argv[1:]] or [1, 2, 3]
for k in KS:
    for name, decay, stop in VARIANTS:
        model, best = run(k, decay, stop)
        ask = lambda ctx, m=model: [p.data for p in softmax(m(one_hot_window(ctx)))]
        seen, new = surprise_k(ask, train, k), surprise_k(ask, unseen, k)
        print(f"{k:^12d}   {name:<5s}   {seen:^14.2f}   {new:^16.2f}   {best:>6d}", flush=True)
        rng = random.Random(7)
        samples[(k, name)] = ", ".join(write_name_k(ask, rng, k) or "-" for _ in range(8))
    print()

for (k, name), names in samples.items():
    print(f"{k} back, {name}: {names}")

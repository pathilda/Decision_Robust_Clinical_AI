"""Agreement and interval helpers of build_labelled_deck.py (synthetic numbers only)."""

import math
import random
import statistics

import numpy as np
import pytest

from build_labelled_deck import Bootstrap, icc_from_sums, qwk_from_tables
from patient_assignment.proxy_inputs import agreement


def sums(x, y):
    return [len(x), sum(x), sum(y), sum(a * a for a in x), sum(b * b for b in y),
            sum(a * b for a, b in zip(x, y))]


def icc(x, y):
    return icc_from_sums(np, np.array([sums(x, y)], float))[0]


def table(a, b):
    t = np.zeros(25)
    for i, j in zip(a, b):
        t[(i - 1) * 5 + j - 1] += 1
    return t


def qwk(a, b):
    return qwk_from_tables(np, table(a, b)[None], 5)[0]


def test_icc_ignores_a_constant_shift_and_qwk_does_not():
    classes = [1, 2, 2, 3, 3, 3, 4, 4, 2, 1]
    x = [1 + 0.2 * (k - 1) for k in classes]
    assert icc(x, x) == pytest.approx(1)
    assert icc(x, [v + 0.2 for v in x]) == pytest.approx(1)
    assert qwk(classes, classes) == pytest.approx(1)
    assert qwk([k + 1 for k in classes], classes) < 0.9


def test_icc_formula_and_undefined_case():
    rng = random.Random(1)
    x, y = [rng.random() for _ in range(50)], [rng.random() for _ in range(50)]
    expected = 2 * statistics.covariance(x, y) / (statistics.variance(x) + statistics.variance(y))
    assert icc(x, y) == pytest.approx(expected)
    assert math.isnan(icc([1.2] * 5, [1.4] * 5))


def test_qwk_matches_existing_agreement():
    rng = random.Random(2)
    a, b = [rng.randint(1, 5) for _ in range(80)], [rng.randint(1, 5) for _ in range(80)]
    assert qwk(a, b) == pytest.approx(agreement(a, b, [1, 2, 3, 4, 5])[1])


def test_bootstrap_resamples_whole_chunks():
    boot = Bootstrap([f"R{i}" for i in range(20)], draws=500)
    assert (boot.weights.sum(axis=1) == 20).all()
    assert boot.mean([]) is None
    assert boot.mean([("R0", 2.0)]) == [2.0, 2.0]  # draws without a successful scenario are skipped
    rows = [(f"R{i}", float(i)) for i in range(20)]
    low, high = boot.mean(rows)
    assert low < 9.5 < high
    assert boot.mean(rows * 3) == pytest.approx([low, high])  # more scenarios per chunk add nothing

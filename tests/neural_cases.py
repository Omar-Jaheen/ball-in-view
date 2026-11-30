"""Neural set model tests; run in their own process by tests/test_reid_compare_models.py (OpenMP isolation)."""

import unittest

import numpy as np

from app.reid import compare_models as cm
from tests.test_reid_compare_models import toy


class NeuralTests(unittest.TestCase):
    def test_neural_order_and_padding_invariance(self) -> None:
        X, y, qid = toy()
        model = cm.fit_neural(X, y, qid, {"d": 16, "layers": 1}, seed=1, epochs=(2,))
        s = model.predict(X, qid, 2)
        # reverse the candidates inside every entry: same score per row
        perm = np.concatenate([np.flatnonzero(qid == e)[::-1] for e in np.unique(qid)])
        np.testing.assert_allclose(model.predict(X[perm], qid[perm], 2), s[perm], rtol=1e-5, atol=1e-5)
        # one entry alone (less padding) gives the same scores
        one = qid == 5
        np.testing.assert_allclose(model.predict(X[one], np.zeros(one.sum(), int), 2), s[one], rtol=1e-5, atol=1e-5)

    def test_neural_deterministic_and_learns(self) -> None:
        X, y, qid = toy(200)
        a = cm.fit_neural(X, y, qid, {"d": 16, "layers": 1}, seed=3, epochs=(40,)).predict(X, qid, 40)
        b = cm.fit_neural(X, y, qid, {"d": 16, "layers": 1}, seed=3, epochs=(40,)).predict(X, qid, 40)
        np.testing.assert_array_equal(a, b)
        top = [np.argmax(a[qid == e]) == np.argmax(y[qid == e]) for e in np.unique(qid)]
        self.assertGreater(np.mean(top), 0.6)



if __name__ == "__main__":
    unittest.main()

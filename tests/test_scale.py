import unittest, contextlib, io
import numpy as np, pandas as pd
from csai import PrecomputedCSAIMEvaluator
from sklearn.cluster import KMeans

def km(x):
    m = KMeans(3, n_init=10, random_state=0).fit(x)
    return m.labels_, m

def blobs(seed=0):
    rng = np.random.default_rng(seed)
    c = np.array([[0, 0], [6, 0], [0, 6]])
    return np.vstack([rng.normal(ci, 1, (60, 2)) for ci in c])

def run(scale, x, **kw):
    e = PrecomputedCSAIMEvaluator(random_state=1, scale=scale)
    with contextlib.redirect_stdout(io.StringIO()):
        v = e.run_csai_evaluation(pd.DataFrame({'x': x.tolist()}), 'x', km, n_repeats=2, **kw)
    return v, e

class ScaleTests(unittest.TestCase):
    def test_explicit_iqr_formula(self):
        x = blobs()
        v, e = run("iqr", x)
        self.assertEqual(PrecomputedCSAIMEvaluator().scale, "mad")
        self.assertEqual(e.last_results["scale"], "iqr")
        s = e.last_results["samples"][0]
        t = x[s["training_indices"]]
        q1, q3 = np.quantile(t, [.25, .75], axis=0)
        np.testing.assert_allclose(s["feature_scales"], q3 - q1)
        np.testing.assert_allclose(s["feature_ranges"], np.ptp(t, axis=0))

    def test_mad_default_formula(self):
        x = blobs()
        e = PrecomputedCSAIMEvaluator()
        expected = np.median(np.abs(x - np.median(x, axis=0)), axis=0)
        np.testing.assert_allclose(e.feature_scale(x), expected)
        _, fitted = run("mad", x)
        self.assertEqual(fitted.last_results["scale"], "mad")

    def test_iqr_larger_than_range_scores_and_same_star_direction(self):
        x = blobs()
        r, er = run("range", x)
        i, ei = run("iqr", x)
        self.assertGreater(i, r)
        self.assertGreater(ei.last_results["overall_csai_m_star"], 0.5)
        self.assertGreater(er.last_results["overall_csai_m_star"], 0.5)

    def test_zero_iqr_falls_back_to_sd(self):
        x = np.zeros((40, 1)); x[:4, 0] = [1, 2, 3, 4]
        e = PrecomputedCSAIMEvaluator(scale="iqr")
        np.testing.assert_allclose(e.feature_scale(x), np.std(x, axis=0, ddof=1))
        e = PrecomputedCSAIMEvaluator(scale="mad")
        np.testing.assert_allclose(e.feature_scale(x), np.std(x, axis=0, ddof=1))
        self.assertEqual(PrecomputedCSAIMEvaluator().feature_scale(np.ones((10, 1)))[0], 0)

    def test_shift_and_rescale_invariance(self):
        x = blobs()
        for scale in ("iqr", "mad", "sd", "range"):
            a, _ = run(scale, x)
            b, _ = run(scale, x * 3.0 + np.array([10, -4]))
            self.assertAlmostEqual(a, b, places=10)

    def test_invalid_scale(self):
        with self.assertRaises(ValueError):
            PrecomputedCSAIMEvaluator(scale="median")

if __name__ == "__main__":
    unittest.main()

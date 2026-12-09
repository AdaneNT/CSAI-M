"""Check installed optional dependencies without downloading datasets or models.

Run with: python -I scripts/smoke_optional.py
Requires the installed wheel's [text,plot] extras.
"""
import contextlib
import io
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from csai import CSAIEvaluator


def fit_clusters(training):
    model = KMeans(n_clusters=2, n_init=10, random_state=42)
    return model.fit_predict(training), model


def main():
    features, _ = make_blobs(
        n_samples=90, n_features=5, centers=2, cluster_std=0.3, random_state=42
    )
    evaluator = CSAIEvaluator(n_components=2, random_state=42)
    with contextlib.redirect_stdout(io.StringIO()):
        score = evaluator.run_csai_evaluation(
            pd.DataFrame({"features": features.tolist()}), "features", fit_clusters,
            n_splits=3, n_repeats=1, n_permutations=2,
        )
    assert np.isfinite(score), "UMAP evaluation returned no supported score"
    assert evaluator.last_results["supported_comparisons"] == 3
    assert np.isfinite(evaluator.last_results["overall_csai_m_star"])

    evaluator.visualize_clusters(features[:, :2], np.arange(len(features)) % 2)
    output = io.BytesIO()
    plt.gcf().savefig(output, format="png")
    assert output.getvalue().startswith(b"\x89PNG"), "Plot did not render"
    plt.close("all")
    assert callable(SentenceTransformer)
    print("PASS: UMAP fit/transform, CSAI scoring, plot rendering, text imports")
    print("Pretrained model download and embedding inference were not exercised.")


if __name__ == "__main__":
    main()

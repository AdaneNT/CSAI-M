"""MiniLM + fold-fitted UMAP + K-means: repeated five-fold CSAI-M."""
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

from csai import CSAIEvaluator
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import pandas as pd
import re

# Frozen encoder: no parameter fitting on these observations.
newsgroups = fetch_20newsgroups(subset="all")
df = pd.DataFrame({"text": newsgroups.data}).sample(n=5000, random_state=42).reset_index(drop=True)
texts = df["text"].fillna("").map(
    lambda x: re.sub(r"\d+|[^\w\s]|\s+", " ", x.lower()).strip()).tolist()
encoder = SentenceTransformer("all-MiniLM-L6-v2")
df["embedding"] = encoder.encode(texts, convert_to_tensor=False).tolist()

def kmeans_label_func(features):
    model = KMeans(n_clusters=6, init="k-means++", n_init=10, random_state=42)
    return model.fit_predict(features), model

# Clustering and quantile scoring use those same transformed coordinates.
# Choose training-feature normalization: "mad" (default), "iqr", "sd", or "range".
# Report this choice: different scales can change scores and rankings.
csai_m = CSAIEvaluator(n_components=10, random_state=42, scale="mad")
score = csai_m.run_csai_evaluation(
    df, key_col="embedding", label_func=kmeans_label_func, n_splits=5, n_repeats=5)
print("CSAI-M score:", score)
print("Normalization:", csai_m.scale)
print("Supported comparisons:", csai_m.last_results["supported_comparisons"])
print("Split SD:", csai_m.last_results["split_sd"], "| cross-repeat ARI:", csai_m.last_results["cross_repeat_ari"])

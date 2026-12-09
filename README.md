# CSAI-M: Clustering Stability Assessment with Model Selection

**CSAI-M** is a Python package for assessing the stability of clustering solutions through agreement between training and validation feature profiles. It extends the original CSAI framework using feature-wise quantiles and repeated rotating-fold validation. 
**CSAI-M\*(Relative CSAI-M )** compares the observed discrepancy with a permutation-based reference and serves as a relative validity criterion for selecting the number of clusters.

## Features

- Compares corresponding clusters using feature-wise quantiles.
- Uses rotating five-fold validation, repeated five times by default.
- Supports training-feature normalization with MAD (default), IQR, standard deviation or range.
- Supports clustering algorithms with native prediction or an explicitly supplied validation-assignment rule.
- Provides raw and relative scores, support counts and assignment-stability diagnostics.
- Supports empirical cluster-count selection using identical folds across candidate counts.

## Try CSAI-M online

[Open the CSAI-M Web Evaluator](https://huggingface.co/spaces/Adane004/CSAI-M)

Upload a CSV, Excel or TSV file, or try an example dataset, to assess the stability
of your clustering (CSAI-M) and its validity relative to chance (CSAI-M\*), and to
select the best number of clusters and algorithm. No installation required.

## Requirements

Python 3.10–3.12. This release retains NumPy 1.x compatibility; Python 3.13 and later are not supported by this dependency set. From the downloaded repository folder, install the dependencies for the text example:

```bash
python -m pip install -r requirements.txt
```

## Installation

Use a fresh virtual environment. The distribution is named `csai-m`, but Python imports use `csai`. The original CSAI package also uses `csai`; do not install both distributions in the same environment.

Install from local source (available before the PyPI release):

```bash
python -m pip install .
```

For MiniLM and UMAP support:

```bash
python -m pip install '.[text]'
```

After version 0.5.0 is published on PyPI, install it with:

```bash
python -m pip install "csai-m==0.5.0"
# Optional MiniLM and UMAP dependencies:
python -m pip install "csai-m[text]==0.5.0"
```

Other extras are `umap` (dimensionality reduction), `plot` (Matplotlib), and `notebook` (JupyterLab). Base installation is sufficient for `PrecomputedCSAIMEvaluator`; `CSAIEvaluator` additionally needs `umap` or `text`.

Source and detailed documentation: [AdaneNT/CSAI-M](https://github.com/AdaneNT/CSAI-M). Repository links require access while the repository is private.

## Quick Start: Numerical Data

This example uses only the base dependencies and does not download data or models:

```python
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from csai import PrecomputedCSAIMEvaluator

features, _ = make_blobs(n_samples=150, centers=3, random_state=42)
data = pd.DataFrame({"features": features.tolist()})

def fit_clusters(training):
    model = KMeans(n_clusters=3, n_init=10, random_state=42)
    return model.fit_predict(training), model

evaluator = PrecomputedCSAIMEvaluator(random_state=42, scale="mad")
score = evaluator.run_csai_evaluation(
    data, key_col="features", label_func=fit_clusters,
    n_splits=5, n_repeats=1, n_permutations=5,
)
print("CSAI-M:", score)
print("Relative CSAI-M:", evaluator.last_results["overall_csai_m_star"])
print("Supported comparisons:", evaluator.last_results["supported_comparisons"])
```

This quick example reduces repetitions and permutations for speed. The evaluation defaults remain five repetitions and twenty permutations.

## Example Usage

```python
# Use the PyTorch backend for the frozen text encoder.
import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

from csai import CSAIEvaluator
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import pandas as pd
import re

# Step 1: Load and clean data.
newsgroups = fetch_20newsgroups(subset="all")
df = pd.DataFrame({"text": newsgroups.data})
df = df.sample(n=5000, random_state=42).reset_index(drop=True)
texts = df["text"].fillna("").map(
    lambda x: re.sub(r"\d+|[^\w\s]|\s+", " ", x.lower()).strip()
).tolist()

# Step 2: Compute frozen MiniLM embeddings.
encoder = SentenceTransformer("all-MiniLM-L6-v2")
df["embedding"] = encoder.encode(texts, convert_to_tensor=False).tolist()

# Step 3: Define the clustering function.
def kmeans_label_func(features):
    model = KMeans(n_clusters=6, init="k-means++", n_init=10, random_state=42)
    return model.fit_predict(features), model

# Step 4: Choose normalization and evaluate.
# Options: "mad" (default), "iqr", "sd", or "range".
# UMAP is fitted on each training complement; validation uses transform.
csai_m = CSAIEvaluator(n_components=10, random_state=42, scale="mad")
score = csai_m.run_csai_evaluation(
    df, key_col="embedding", label_func=kmeans_label_func,
    n_splits=5, n_repeats=5, n_permutations=20
)

print("CSAI-M score:", score)
print("Relative CSAI-M:", csai_m.last_results["overall_csai_m_star"])
print("Normalization:", csai_m.scale)
print("Supported comparisons:", csai_m.last_results["supported_comparisons"])
```

The first run may download 20 Newsgroups and MiniLM. Five folds and five repetitions give 25 training–validation comparisons. The runnable examples are [example_usage.py](https://github.com/AdaneNT/CSAI-M/blob/main/example_usage.py) and [Example_CSAI_M.ipynb](https://github.com/AdaneNT/CSAI-M/blob/main/Example_CSAI_M.ipynb); both are also included in the source archive.

```bash
python example_usage.py
```

If an existing environment reports a Transformers/Keras compatibility error, run the text example with:

```bash
USE_TF=0 USE_TORCH=1 python example_usage.py
```

For fixed numerical representations, use `PrecomputedCSAIMEvaluator(scale="mad")`; it skips UMAP. Evaluation on representations already fitted using the evaluation observations is conditional on those representations, rather than fully held-out evaluation of representation learning.

## Example Output

A successful run prints per-cluster and per-fold scores, followed by an overall summary. An abbreviated **illustrative output** is shown below; these numbers demonstrate the format and are not measured 20 Newsgroups results.

```text
Repeat 1 fold 1 | CSAI-M per cluster: [0.18, 0.22, 0.19, 0.21, 0.17, 0.23] |  CSAI-M across all clusters: 0.2
Repeat 1 fold 2 | CSAI-M per cluster: [0.16, 0.2, 0.17, 0.19, 0.15, 0.21] |  CSAI-M across all clusters: 0.18
Repeat 1 fold 3 | CSAI-M per cluster: [0.2, 0.24, 0.21, 0.23, 0.19, 0.25] |  CSAI-M across all clusters: 0.22
Repeat 1 fold 4 | CSAI-M per cluster: [0.17, 0.21, 0.18, 0.2, 0.16, 0.22] |  CSAI-M across all clusters: 0.19
Repeat 1 fold 5 | CSAI-M per cluster: [0.19, 0.23, 0.2, 0.22, 0.18, 0.24] |  CSAI-M across all clusters: 0.21
... remaining repetitions omitted ...

Overall CSAI-M across all splits: 0.2000, SD 0.0144 (25/25 splits supported)
CSAI-M score: 0.2
Relative CSAI-M: 0.8
Normalization: mad
Supported comparisons: 25
```

`25/25` means all five folds in all five repetitions have supported scores. Actual values depend on the data, settings and software environment. The relative-score line is printed by the README example using `last_results["overall_csai_m_star"]`.

- **CSAI-M:** Lower values indicate closer agreement between training and validation cluster profiles, that is, greater clustering stability.
- **Relative CSAI-M (CSAI-M\*)** higher values indicate a greater reduction in discrepancy relative to permuted validation labels. CSAI-M* is the criterion for assessing validity and for selecting the number of clusters.

For each split:

```text
CSAI-M* = 1 − CSAI-M / CSAI-M_random
```

The permutation reference preserves validation group sizes. A score of zero indicates equal discrepancy to the reference, while negative values indicate greater discrepancy. When the reference discrepancy is zero, the implementation returns zero by convention. The reported mean relative score averages the split-level relative scores.

## Assignment

`label_func(training_features)` must return one hard label per training observation and a fitted model. Validation uses `model.predict(validation_features)`, or an explicit `assignment_func(model, validation_features)`. There is no independent validation reclustering fallback. The assignment must preserve training label meanings.

For HDBSCAN, fit with `prediction_data=True` and pass the following callback to `run_csai_evaluation`:

```python
import hdbscan

assignment_func = lambda model, validation: hdbscan.approximate_predict(model, validation)[0]
```

Install `hdbscan` separately with `python -m pip install hdbscan`. Other models without prediction likewise require a documented assignment extension. No particular extension is silently selected.

## Evaluation Notes

- **Normalization:** scales are computed from training observations only. Zero MAD or IQR falls back to training standard deviation. Report the chosen scale because it can affect scores and rankings.
- **Unsupported comparisons:** missing validation groups or changed quantiles in a zero-scale feature make a split undefined. The overall score averages supported splits and is NaN if none are supported; report support counts alongside partial results.
- **Noise:** training label `-1` is treated as a group. Validation-only noise has no corresponding training group and is excluded from scoring. Inspect the recorded coverage.

## Complementary Analysis
`last_results` includes split scores, relative scores, support information and cross-repeat ARI. This ARI measures assignment agreement across repetitions, not agreement with reference labels. For cluster-count selection, compare candidates on identical folds, state the support rule, and select the candidate with the highest mean CSAI-M*; exact ties go to the smaller number of clusters. Do not select the number of clusters by minimum CSAI-M: its level depends on group size and hence on the number of clusters. When several clustering algorithms are compared, evaluate algorithm–count pairs on the same folds and select both by the highest mean CSAI-M*. See [Cluster-Count Selection Example](#cluster-count-selection-example).


## Cluster-Count Selection Example

The following example evaluates candidate counts K = 2, …, 8 on identical folds and selects the count with the highest mean CSAI-M*. Folds are identical across candidates because `random_state`, `n_splits`, `n_repeats` and the row order are unchanged.

```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from csai import PrecomputedCSAIMEvaluator

# Four well-separated groups in two dimensions.
X, _ = make_blobs(n_samples=600, centers=4, cluster_std=0.8, random_state=0)
data = pd.DataFrame({"features": X.tolist()})

def kmeans_k(k):
    def fit(training):
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        return model.fit_predict(training), model
    return fit

scores = {}
for k in range(2, 9):
    # The same random_state, n_splits, n_repeats and row order give identical folds for every K.
    evaluator = PrecomputedCSAIMEvaluator(random_state=42, scale="mad")
    evaluator.run_csai_evaluation(data, key_col="features", label_func=kmeans_k(k),
                                  n_splits=5, n_repeats=5, n_permutations=20)
    scores[k] = evaluator.last_results["overall_csai_m_star"]

best = max(scores.values())
k_hat = min(k for k, s in scores.items() if s == best)  # exact ties go to the smaller K
print({k: round(s, 4) for k, s in scores.items()})
print("Selected K:", k_hat)
```

On these data, the example selects the generating count, K = 4. To select the algorithm and the number of clusters jointly, add the algorithm to the loop (e.g. K-means++, Agglomerative clustering with an explicit `assignment_func`, and GMM), keep the same folds, and select the algorithm–count pair with the highest mean CSAI-M*.

Run the package checks with:

```bash
python -m unittest discover -s tests -v
```

## Citation & Origin

CSAI-M extends the original [CSAI project](https://github.com/AdaneNT/cluster-validity-csai). The original method was introduced in:

> Tarekegn, A. N., Tessem, B., Rabbi, F. (2025). **A New Cluster Validation Index Based on Stability Analysis.** Proceedings of the 14th International Conference on Pattern Recognition Applications and Methods (ICPRAM), pp. 377–384. DOI: [10.5220/0013309100003905](https://doi.org/10.5220/0013309100003905).

This citation describes the original method; the CSAI-M extension is documented in this repository.

## License

This software is for **academic, non-commercial use only**. See [LICENSE](https://github.com/AdaneNT/CSAI-M/blob/main/LICENSE) for the full terms; the license is also included in both distribution archives. The package metadata identifies these custom terms as `LicenseRef-Academic-NonCommercial`.

## Acknowledgements

This research work is funded by **SFI MediaFutures Partners** and the **Research Council of Norway** (Grant number: 309339).

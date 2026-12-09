# CSAI-M: Clustering Stability Assessment with Model Selection

CSAI-M compares feature-wise quantiles of corresponding training and validation clusters. Lower scores indicate closer agreement of marginal feature profiles; they do not guarantee accurate assignments or recovery of a generating cluster count.

## Installation

Use Python 3.10–3.12 in a clean environment. The distribution name is `csai-m` and the import name is `csai`; do not install it alongside the original CSAI distribution, which uses the same import name. From this folder:

```bash
python -m pip install -r requirements.txt
python example_usage.py
```

The example downloads 20 Newsgroups and MiniLM on first use. `Example_CSAI_M.ipynb` contains the same example. CACP training is external to this package.

## Repeated K-fold validation

Pass one DataFrame. For each of `n_repeats` repetitions (R, default 5) the data are shuffled and split into `n_splits` folds (K, default 5); each fold serves once as validation while the other K − 1 folds are used for training. This gives B = R·K training–validation splits, and every observation is validated once per repetition. One model is fitted per split on the full training complement (no inner partitions). Seeded splits (`sklearn.model_selection.RepeatedKFold`) are identical across candidate algorithms and parameters when row order, seed, `n_splits` and `n_repeats` are unchanged, so candidates can be compared pairwise.

`CSAIEvaluator` fits a fresh UMAP on each training complement and transforms validation with that fitted reducer. Clustering, quantile profiles and training-feature scales all use these shared transformed coordinates. Do not fit UMAP on the complete input before calling this evaluator.

For an already fixed representation, use `PrecomputedCSAIMEvaluator`, which performs no dimensionality reduction. Frozen pretrained features can be computed before splitting. If input representations were learned on these observations, this is evaluation conditional on a fixed representation, not fully held-out evaluation of representation learning. Learned preprocessing or CACP must be fitted within each training complement for the latter; customize `preprocess_pair(training, validation)` accordingly.

## Example usage

```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from csai import PrecomputedCSAIMEvaluator

rng = np.random.default_rng(42)
features = np.vstack([rng.normal(-3, .3, (100, 2)),
                      rng.normal(3, .3, (100, 2))])
data = pd.DataFrame({"features": features.tolist()})

def fit_cluster(training):
    model = KMeans(n_clusters=2, n_init=10, random_state=42)
    return model.fit_predict(training), model

# Training-feature normalization: "mad", "iqr", "sd", or "range".
evaluator = PrecomputedCSAIMEvaluator(random_state=42, scale="mad")
score = evaluator.run_csai_evaluation(
    data, key_col="features", label_func=fit_cluster, n_splits=5, n_repeats=5)
print(score)
print(evaluator.last_results)
```

`example_usage.py` and `Example_CSAI_M.ipynb` demonstrate frozen MiniLM followed by fold-fitted UMAP and K-means. Both explicitly use `scale="mad"`.

Choose normalization with `scale="mad"`, `"iqr"`, `"sd"`, or `"range"` in either evaluator. All scales are calculated from training observations only. Omitting `scale` uses MAD. Report the selected normalization because it can affect scores and rankings.

### Assignment

`label_func(training_features)` must return one hard label per training observation and a fitted model. Validation uses `model.predict(validation_features)`, or an explicit `assignment_func(model, validation_features)`. There is no independent validation reclustering fallback. The assignment must preserve training label meanings.

For HDBSCAN, fit with `prediction_data=True` and pass:

```python
assignment_func=lambda model, validation: hdbscan.approximate_predict(model, validation)[0]
```

Import and install `hdbscan` separately. Other models without prediction likewise require a documented assignment extension. No particular extension is silently selected.

## Score computation

For each training cluster and its corresponding validation group:

1. Calculate feature-wise 25th, 50th and 75th percentiles (linear interpolation).
2. Calculate the feature scale S_k over the entire training complement, shared across clusters. Default (`scale="mad"`): `median(abs(training[:, k] - median(training[:, k])))`, using raw MAD without the 1.4826 multiplier. Zero MAD falls back to training SD (ddof=1); zero SD retains the constant-feature rule. Alternatives: `"iqr"` (the previous default), `"sd"`, and `"range"`. Explicit `scale="iqr"` calls remain IQR-normalized. The folder name is retained; saved historical results are unchanged.
3. Compute `sqrt(mean(((training_quantiles - validation_quantiles) / feature_scales)**2))` with each feature scale repeated for its three quantiles.
4. Average equally across the scored groups of a split (Eq. 3), then average the supported split scores (Eq. 4).

No grand-total normalization is applied. With fixed training coordinates, scales do not depend on candidate K. `last_results` records the `scale` used; each sample stores `feature_scales` (used) and `feature_ranges` (max - min, for reference). Scores are nonnegative, not bounded above by one.

An unchanged quantile in a zero-range feature contributes zero, remaining in the component average. A changed quantile in a zero-range feature makes the fold undefined. A missing validation group also makes the fold undefined. No zero profile substitutes for a missing group, and there is no support threshold beyond nonempty groups. Small-group quantile estimates can be noisy.

Noise label `-1` in a training solution remains a scored group, preserving the previous noise policy. Validation observations assigned `-1` when the training solution has no noise group have no training counterpart; they are excluded from scoring and counted per split (`excluded_validation_noise`). This is not a conditional non-noise score; all-noise solutions are not automatically rejected. Non-noise cluster counts and coverage are reported so these cases can be identified. A numeric all-noise result is not evidence of useful clusters.

## Results and support

The return value is the mean over supported splits; it is NaN if none are supported. `last_results` reports `complete`, `partial` or `undefined`, support counts, seed, repeat/fold indices, training ranges, non-noise coverage, number of scored groups and per-split scores/reasons, plus:

- `split_scores`, `split_sd`: the B split scores and their standard deviation (descriptive).
- `corrected_se`: Nadeau–Bengio corrected standard error of the mean, `sqrt((1/B + n_val/n_train) · var)`.
- `cross_repeat_ari`: adjusted Rand index between pairs of models from different repetitions, computed on the validation observations both models labelled and averaged with weights equal to the number of shared observations (`cross_repeat_ari_pairs` pairs). Cluster names need not correspond between models. It measures agreement between independently fitted models on the same observations; it requires `n_repeats >= 2`.

To compare two candidates evaluated on identical splits, use `corrected_resampled_ttest(scores_a, scores_b, training_size, validation_size)` with their `split_scores`. `complete_mean` is available only when every fold is supported. `overall_csai_m` is the main result; `overall_csai_q` remains a compatibility alias.

Partial means must not be presented as complete five-fold estimates. For cluster-count selection, use identical folds across K and specify eligibility rules before comparing candidates; requiring all folds for every candidate is one conservative option. Quantile estimation noise, marginal-profile limitations and overlapping training complements limit interpretation. Split SD is descriptive, not an independent-repetition confidence interval; use the corrected standard error or test for inference.

## Chance-corrected score CSAI-M* and the reference-data null

`run_csai_evaluation(..., n_permutations=20)` (default 20; 0 disables) also computes, for every split,

    CSAI-M* = 1 − CSAI-M / CSAI-M_random

where CSAI-M_random is the mean discrepancy after randomly permuting the validation labels with group
sizes kept. CSAI-M* is higher-is-better: ≈ 1 far better than chance, 0 chance level (a single
cluster always scores 0), < 0 worse than chance. `last_results` adds `overall_csai_m_star`,
`split_star_scores`, `star_sd`, and per split `random_baseline` and `score_star`. Unlike raw CSAI-M,
CSAI-M* is on a comparable scale across datasets and also rewards separation between clusters.

CSAI-M* alone does not detect the absence of cluster structure: arbitrary but reproducible
partitions of structureless data (e.g. K-means cells on uniform data) also beat random assignment.
`reference_null_test(evaluator, X, key_col, candidates, n_reference=5, reference="pca", z_threshold=3)`
therefore compares CSAI-M* with its distribution on structureless reference data of the same size
and extent (uniform over the principal-component box, as in the gap statistic). Structure is declared
when the largest z = (CSAI-M*_data − mean_ref) / SD_ref exceeds the threshold; the selected candidate
is then the one with the highest CSAI-M* on the data, otherwise `None`.

```python
from csai import PrecomputedCSAIMEvaluator, reference_null_test
cands = {k: kmeans_label_func(k) for k in range(2, 8)}
res = reference_null_test(PrecomputedCSAIMEvaluator(scale="mad"), df, "features", cands,
                          n_reference=5, n_splits=5, n_repeats=5)
res["structure_detected"], res["selected"], res["candidates"][4]["z"]
```

Generate reference data in the space that is clustered. With fold-fitted UMAP on high-dimensional
inputs, run the test on fixed reduced features with `PrecomputedCSAIMEvaluator`; the cost is
(1 + n_reference) evaluations per candidate.

## API migration

The previous interface accepted `(X_train, X_test, ...)` and used fixed validation. The current interface accepts `(X, key_col, label_func, n_splits=5, n_repeats=5, assignment_func=None)`. Version 0.3.0 adds repetitions; `n_repeats=1` reproduces a single rotation. It does not automatically concatenate old training/test sets. Pass the observation pool intended for cross-validation and retain any final untouched test set separately.

This release also corrects preprocessing and assignment: UMAP is fitted on training only, and independent validation reclustering is prohibited. Historical scores using those older behaviors are not directly interchangeable with new results. Quantile discrepancy and normalization formulas are unchanged.

## Files

- `csai/evaluator.py`: repeated K-fold evaluator, quantile scoring and corrected resampled t-test.
- `csai/precomputed.py`: fixed-representation adapter.
- `example_usage.py`, `Example_CSAI_M.ipynb`: text example.
- `tests/test_rotating.py`: deterministic protocol and score checks.
- `pyproject.toml`, `requirements.txt`: installation.

Run checks with `python -m unittest discover -s tests -v`.

## Original CSAI

This package extends the original CSAI framework. Original project: https://github.com/AdaneNT/cluster-validity-csai . The scalar implementation and historical experiments remain separate from this release.

## License

Academic, non-commercial use only. See LICENSE for the full terms.

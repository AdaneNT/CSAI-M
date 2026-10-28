"""CSAI-M: repeated K-fold validation with training-only feature-scale normalization.

Feature scale (constructor argument `scale`): "mad" by default: raw median absolute
 deviation from the training-feature median (no Gaussian consistency multiplier).
Zero MAD falls back to training SD (ddof=1). Alternatives: "iqr", "sd", "range".
A zero fallback SD invokes the existing constant-feature discrepancy rule.

Each of the B = R*K training-validation splits is scored with the normalized
quantile discrepancy; split scores are averaged into the global CSAI-M score.
Noise label -1 in a training solution is a scored group. Validation observations
labelled -1 when the training solution has no noise group are excluded and counted.
Missing validation groups invalidate a split.
"""
import contextlib
import io
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import RepeatedKFold

NOISE_LABEL = "-1"


def corrected_resampled_ttest(scores_a, scores_b, training_size, validation_size):
    """Nadeau-Bengio (2003) corrected resampled t-test for paired split scores.

    scores_a and scores_b must come from identical splits (same seed, folds and
    repeats). Returns (mean difference a - b, corrected standard error, t, two-sided p).
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("Paired score vectors of equal length >= 2 are required")
    keep = np.isfinite(a) & np.isfinite(b)
    d = a[keep] - b[keep]
    if d.size < 2:
        raise ValueError("At least two jointly supported splits are required")
    var = np.var(d, ddof=1)
    se = float(np.sqrt((1.0 / d.size + validation_size / training_size) * var))
    mean = float(np.mean(d))
    if se == 0:
        return mean, se, float("nan"), float("nan")
    t = mean / se
    p = float(2 * stats.t.sf(abs(t), df=d.size - 1))
    return mean, se, float(t), p

class CSAIEvaluator:
    SCALES = ("iqr", "mad", "sd", "range")

    def __init__(self, n_components=10, random_state=42, quantiles=(0.25, 0.5, 0.75),
                 scale="mad"):
        if scale not in self.SCALES:
            raise ValueError(f"scale must be one of {self.SCALES}")
        self.scale = scale
        self.quantiles = tuple(quantiles)
        self.n_components = n_components
        self.random_state = random_state
        self.umap_model = None

    def _init_umap_model(self):
        import umap
        self.umap_model = umap.UMAP(
            n_components=self.n_components,
            random_state=self.random_state,
            transform_seed=self.random_state,
            force_approximation_algorithm=False,
            init="spectral",
            metric="euclidean"
        )

    def feature_scale(self, training_features):
        """Per-feature normalising scale S_ik from the training partition only.

        iqr: q0.75 - q0.25; mad: median |x - median|; both fall back to the SD (ddof=1)
        when zero. sd: standard deviation. range: max - min. Zero only for constant features.
        """
        x = np.asarray(training_features, dtype=float)
        if self.scale == "range":
            return np.ptp(x, axis=0)
        sd = np.std(x, axis=0, ddof=1) if len(x) > 1 else np.zeros(x.shape[1])
        if self.scale == "sd":
            return sd
        if self.scale == "iqr":
            q1, q3 = np.quantile(x, (0.25, 0.75), axis=0, method="linear")
            robust = q3 - q1
        else:
            robust = np.median(np.abs(x - np.median(x, axis=0)), axis=0)
        return np.where(robust > 0, robust, sd)

    def compute_quantile_distribution(self, df, cluster_col, key_col):
        # Each row is a feature-by-quantile vector for one cluster.
        profiles = {}
        for cluster, group in df.groupby(cluster_col):
            features = np.asarray(group[key_col].tolist(), dtype=float)
            profiles[cluster] = np.quantile(
                features, self.quantiles, axis=0, method="linear"
            ).T.reshape(-1)
        grouped = pd.DataFrame.from_dict(profiles, orient="index").sort_index()
        return grouped

    def _normalized_quantile_rmse(self, training_profile, validation_profile, feature_ranges):
        delta = np.asarray(training_profile) - np.asarray(validation_profile)
        ranges = np.repeat(np.asarray(feature_ranges, dtype=float), len(self.quantiles))
        if delta.shape != ranges.shape:
            raise ValueError("Quantile profile dimensions do not match feature ranges")
        zero_range = ranges == 0
        if np.any(delta[zero_range] != 0):
            return float("nan")
        normalized = np.zeros_like(delta, dtype=float)
        np.divide(delta, ranges, out=normalized, where=~zero_range)
        return float(np.sqrt(np.mean(normalized ** 2)))

    def preprocess_pair(self, training, validation):
        """Fit UMAP on the training complement; transform its validation fold."""
        self._init_umap_model()
        return (self.umap_model.fit_transform(training),
                self.umap_model.transform(validation))

    def _random_baseline(self, train_features, training_labels, validation_features,
                         validation_labels, feature_ranges, n_permutations, seed):
        """Mean Eq. (3) discrepancy when validation labels are randomly permuted.

        Permutation keeps the validation group sizes; validation-only noise stays excluded.
        Returns nan when the observed comparison itself is undefined.
        """
        q = self.quantiles
        groups = sorted(set(training_labels))
        train_prof = {c: np.quantile(train_features[training_labels == c], q, axis=0).T.reshape(-1)
                      for c in groups}
        rng = np.random.default_rng(seed)
        values = []
        for _ in range(n_permutations):
            perm = rng.permutation(validation_labels)
            per_group = []
            for c in groups:
                members = validation_features[perm == c]
                if len(members) == 0:
                    per_group = None
                    break
                prof = np.quantile(members, q, axis=0).T.reshape(-1)
                per_group.append(self._normalized_quantile_rmse(train_prof[c], prof, feature_ranges))
            if per_group is not None:
                values.append(np.mean(per_group))
        values = [v for v in values if np.isfinite(v)]
        return float(np.mean(values)) if values else float("nan")

    def run_csai_evaluation(self, X, key_col, label_func, n_splits=5,
                            n_repeats=5, assignment_func=None, n_permutations=20):
        """Repeated K-fold CSAI-M: each observation is validated once per repetition.

        With n_permutations > 0, the chance-corrected score CSAI-M* = 1 - CSAI-M / CSAI-M_random
        is also computed per split, where CSAI-M_random is the mean discrepancy after randomly
        permuting the validation labels (group sizes kept); 1 = far better than chance,
        0 = chance level. CSAI-M* is higher-is-better and is averaged over supported splits.

        The B = n_repeats * n_splits split scores are averaged (Eq. 4); their SD,
        the Nadeau-Bengio corrected standard error and the mean pairwise ARI of
        validation labels between repetitions are reported in last_results.

        label_func(training_features) returns labels and the fitted model.
        assignment_func(model, validation_features), when supplied, must assign
        labels in that model's training-label namespace. Otherwise model.predict
        is required. Validation is never independently reclustered.
        """
        if not callable(label_func):
            raise TypeError("label_func must be callable")
        if assignment_func is not None and not callable(assignment_func):
            raise TypeError("assignment_func must be callable")
        if int(n_repeats) < 1 or int(n_splits) < 2:
            raise ValueError("n_repeats must be >= 1 and n_splits >= 2")
        if key_col not in X:
            raise KeyError(key_col)
        values = np.asarray(X[key_col].tolist(), dtype=float)
        if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all():
            raise ValueError("Features must be a finite, nonempty 2D matrix")
        self.last_results = None
        overall_CSAI_all_samples = []
        sample_results = []
        cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats,
                           random_state=self.random_state)
        # Validation labels of every split, for agreement between models of different
        # repetitions on the observations both validated (label namespaces differ).
        split_labels = []
        split_star = []

        for counter, (train_idx, validation_idx) in enumerate(cv.split(values)):
            repeat, fold = divmod(counter, n_splits)
            training_features, validation_features = self.preprocess_pair(
                values[train_idx], values[validation_idx])
            training_features = np.asarray(training_features, dtype=float)
            validation_features = np.asarray(validation_features, dtype=float)
            if (training_features.ndim != 2 or validation_features.ndim != 2
                    or training_features.shape[0] != len(train_idx)
                    or validation_features.shape[0] != len(validation_idx)
                    or training_features.shape[1] == 0
                    or training_features.shape[1] != validation_features.shape[1]
                    or not np.isfinite(training_features).all()
                    or not np.isfinite(validation_features).all()):
                raise ValueError("Preprocessing must return aligned finite feature matrices")
            labels_train, cluster_model = label_func(training_features)
            if assignment_func is not None:
                labels_test = assignment_func(cluster_model, validation_features)
            elif callable(getattr(cluster_model, "predict", None)):
                labels_test = cluster_model.predict(validation_features)
            else:
                raise ValueError("Model has no predict method. Supply assignment_func; "
                                 "independent validation reclustering is not permitted.")
            labels_train = np.asarray(labels_train)
            labels_test = np.asarray(labels_test)
            if labels_train.shape != (len(train_idx),) or labels_test.shape != (len(validation_idx),):
                raise ValueError("One hard cluster label per observation is required")
            if pd.isna(labels_train).any() or pd.isna(labels_test).any():
                raise ValueError("Cluster labels must not contain missing values")
            training_labels = labels_train.astype(str)
            validation_labels = labels_test.astype(str)
            if set(validation_labels) - set(training_labels) - {NOISE_LABEL}:
                raise ValueError("Validation labels must correspond to training clusters")
            split_labels.append((repeat, pd.Series(validation_labels, index=validation_idx)))
            # Validation noise with no training noise group has no counterpart.
            excluded_validation_noise = (
                int(np.sum(validation_labels == NOISE_LABEL))
                if NOISE_LABEL not in set(training_labels) else 0)
            X_train_prt = pd.DataFrame({key_col: training_features.tolist(), "Cluster": training_labels})
            X_test_copy = pd.DataFrame({key_col: validation_features.tolist(), "Cluster": validation_labels})

            # Raw cluster quantiles; feature scales come only from training observations.
            train_dist = self.compute_quantile_distribution(X_train_prt, "Cluster", key_col)
            test_dist = self.compute_quantile_distribution(X_test_copy, "Cluster", key_col)

            training_features = np.asarray(X_train_prt[key_col].tolist(), dtype=float)
            feature_ranges = self.feature_scale(training_features)  # S_ik used for normalisation

            cluster_rmse = []
            undefined_reasons = []
            for cluster in sorted(train_dist.index):
                training_profile = train_dist.loc[cluster].to_numpy()
                training_count = int((X_train_prt["Cluster"] == cluster).sum())
                validation_count = int((X_test_copy["Cluster"] == cluster).sum())
                if cluster not in test_dist.index:
                    cluster_rmse.append(float("nan"))
                    reason = (f"Cluster {cluster}: missing validation group for training label "
                              f"(training: {training_count}; validation: {validation_count}). "
                              "Quantile agreement cannot be calculated.")
                    if not hasattr(cluster_model, "predict"):
                        reason += (" Validation was independently reclustered; "
                                   "cluster correspondence is not established.")
                    undefined_reasons.append(reason)
                    continue
                validation_profile = test_dist.loc[cluster].to_numpy()
                rmse = self._normalized_quantile_rmse(
                    training_profile, validation_profile, feature_ranges
                )
                cluster_rmse.append(rmse)
                if not np.isfinite(rmse):
                    repeated_ranges = np.repeat(feature_ranges, len(self.quantiles))
                    changed_zero_range = np.any(
                        (repeated_ranges == 0) & (training_profile != validation_profile)
                    )
                    reason = "changed quantile in a zero-training-range feature" if changed_zero_range else "nonfinite quantile discrepancy"
                    undefined_reasons.append(
                        f"Cluster {cluster}: {reason} "
                        f"(training: {training_count}; validation: {validation_count})."
                    )

            overall_rmse = np.mean(cluster_rmse)
            random_rmse, star = float("nan"), float("nan")
            if n_permutations and np.isfinite(overall_rmse):
                random_rmse = self._random_baseline(
                    training_features, training_labels,
                    np.asarray(X_test_copy[key_col].tolist(), dtype=float), validation_labels,
                    feature_ranges, n_permutations, seed=self.random_state + counter)
                if np.isfinite(random_rmse):
                    star = 0.0 if random_rmse == 0 else 1.0 - overall_rmse / random_rmse
            split_star.append(star)
            overall_CSAI_all_samples.append(overall_rmse)
            sample_results.append({
                "sample": counter + 1,
                "repeat": repeat + 1,
                "fold": fold + 1,
                "training_indices": train_idx.tolist(),
                "validation_indices": validation_idx.tolist(),
                "training_size": len(train_idx),
                "validation_size": len(validation_idx),
                "feature_ranges": np.ptp(training_features, axis=0).tolist(),
                "feature_scales": feature_ranges.tolist(),
                "training_clusters_excluding_noise": len(set(training_labels) - {NOISE_LABEL}),
                "validation_clusters_excluding_noise": len(set(validation_labels) - {NOISE_LABEL}),
                "training_nonnoise_coverage": float(np.mean(training_labels != NOISE_LABEL)),
                "validation_nonnoise_coverage": float(np.mean(validation_labels != NOISE_LABEL)),
                "n_scored_groups": len(cluster_rmse),
                "excluded_validation_noise": excluded_validation_noise,
                "score": float(overall_rmse) if np.isfinite(overall_rmse) else None,
                "random_baseline": random_rmse if np.isfinite(random_rmse) else None,
                "score_star": star if np.isfinite(star) else None,
                "status": "supported" if np.isfinite(overall_rmse) else "undefined",
                "reasons": list(undefined_reasons),
            })

            if not np.isfinite(overall_rmse):
                print(f"Repeat {repeat + 1} fold {fold + 1} | CSAI-M across all clusters: undefined")
                for reason in undefined_reasons:
                    print("  " + reason)
                continue
            print(f"Repeat {repeat + 1} fold {fold + 1} | CSAI-M per cluster: {[round(float(r), 4) for r in cluster_rmse]} |  CSAI-M across all clusters: {round(float(overall_rmse), 4)}")

        valid_scores = [float(score) for score in overall_CSAI_all_samples if np.isfinite(score)]
        supported, total = len(valid_scores), len(overall_CSAI_all_samples)
        overall_CSAI = float(np.mean(valid_scores)) if supported else float("nan")
        complete = supported == total
        split_sd = float(np.std(valid_scores, ddof=1)) if supported > 1 else None
        train_size = float(np.mean([s["training_size"] for s in sample_results]))
        val_size = float(np.mean([s["validation_size"] for s in sample_results]))
        corrected_se = (float(np.sqrt((1.0 / supported + val_size / train_size)
                                      * np.var(valid_scores, ddof=1)))
                        if supported > 1 else None)
        pair_ari, pair_w = [], []
        for (ra, la), (rb, lb) in combinations(split_labels, 2):
            if ra == rb:
                continue
            shared = la.index.intersection(lb.index)
            if len(shared) < 2:
                continue
            pair_ari.append(adjusted_rand_score(la[shared], lb[shared]))
            pair_w.append(len(shared))
        self.last_results = {
            "protocol": "repeated_kfold",
            "scale": self.scale,
            "n_splits": n_splits,
            "n_repeats": n_repeats,
            "split_scores": [float(s) if np.isfinite(s) else None for s in overall_CSAI_all_samples],
            "split_sd": split_sd,
            "n_permutations": n_permutations,
            "overall_csai_m_star": (float(np.mean([v for v in split_star if np.isfinite(v)]))
                                    if any(np.isfinite(v) for v in split_star) else None),
            "split_star_scores": [float(v) if np.isfinite(v) else None for v in split_star],
            "star_sd": (float(np.std([v for v in split_star if np.isfinite(v)], ddof=1))
                        if sum(np.isfinite(v) for v in split_star) > 1 else None),
            "corrected_se": corrected_se,
            "mean_training_size": train_size,
            "mean_validation_size": val_size,
            "cross_repeat_ari": float(np.average(pair_ari, weights=pair_w)) if pair_ari else None,
            "cross_repeat_ari_pairs": len(pair_ari),
            "random_state": self.random_state,
            "overall_csai_m": overall_CSAI if supported else None,
            "overall_csai_q": overall_CSAI if supported else None,
            "complete_mean": overall_CSAI if complete else None,
            "status": "complete" if complete else "partial" if supported else "undefined",
            "scope": "all_comparisons" if complete else "supported_comparisons_only" if supported else "unsupported",
            "supported_comparisons": supported,
            "total_comparisons": total,
            "supported_fraction": supported / total,
            "samples": sample_results,
        }
        if complete:
            sd_text = f", SD {split_sd:.4f}" if split_sd is not None else ""
            print(f"\nOverall CSAI-M across all splits: {overall_CSAI:.4f}{sd_text} "
                  f"({supported}/{total} splits supported)")
        elif supported:
            description = ("CSAI-M for the sole supported comparison" if supported == 1
                           else "Mean CSAI-M over supported comparisons")
            print(f"\n{description}: {overall_CSAI:.4f} "
                  f"({supported}/{total} comparisons supported; partial result)")
        else:
            print(f"\nCSAI-M: undefined (0/{total} comparisons supported)")
        if not complete:
            for sample in sample_results:
                if sample["status"] == "undefined":
                    print(f"  Excluded Sample {sample['sample']}: " + "; ".join(sample["reasons"]))
            if supported:
                print("This is not a complete all-comparison score.")
        return overall_CSAI

    def visualize_clusters(self, embeddings, labels, title="Cluster Visualization"):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 6))
        labels = np.array(labels)
        codes, _ = pd.factorize(labels.astype(str))
        scatter = plt.scatter(
            embeddings[:, 0], embeddings[:, 1],
            c=codes, cmap='tab10', alpha=0.7
        )
        plt.title(title)
        plt.xlabel("UMAP-1")
        plt.ylabel("UMAP-2")
        plt.colorbar(scatter, label="Cluster")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

CSAIQEvaluator = CSAIEvaluator

CSAIMEvaluator = CSAIEvaluator


def _reference_sample(values, rng, kind="pca"):
    """Structureless reference data with the same extent as `values` (gap-statistic style).

    kind="pca": uniform over the box aligned with the principal components (default; robust to
    elongated or correlated data). kind="box": uniform over the per-feature bounding box.
    """
    if kind == "box":
        return rng.uniform(values.min(0), values.max(0), values.shape)
    if kind != "pca":
        raise ValueError("kind must be 'pca' or 'box'")
    mu = values.mean(0)
    _, _, vt = np.linalg.svd(values - mu, full_matrices=False)
    z = (values - mu) @ vt.T
    return rng.uniform(z.min(0), z.max(0), z.shape) @ vt + mu


def reference_null_test(evaluator, X, key_col, candidates, n_reference=5, reference="pca",
                        z_threshold=3.0, random_state=0, **run_kwargs):
    """Test for cluster structure and select a candidate with CSAI-M*.

    candidates: dict name -> label_func, or name -> (label_func, assignment_func).
    For each candidate, CSAI-M* is computed on the data and on n_reference structureless
    reference datasets of the same size and extent (generated in the `key_col` feature space).
    z = (CSAI-M*_data - mean CSAI-M*_ref) / SD_ref. Structure is declared when max z exceeds
    z_threshold; the selected candidate is then the one with the highest CSAI-M* on the data,
    otherwise None ("no cluster structure detected").

    Run on the representation that is clustered; for high-dimensional inputs reduced by a
    fold-fitted UMAP, apply it to fixed reduced features with PrecomputedCSAIMEvaluator,
    because UMAP itself can create apparent structure in uniform reference data.
    """
    run_kwargs.setdefault("n_permutations", 20)
    if not run_kwargs["n_permutations"]:
        raise ValueError("n_permutations must be > 0 for CSAI-M*")
    values = np.asarray(X[key_col].tolist(), dtype=float)
    rng = np.random.default_rng(random_state)
    refs = [pd.DataFrame({key_col: _reference_sample(values, rng, reference).tolist()})
            for _ in range(n_reference)]
    rows = {}
    for name, spec in candidates.items():
        label_func, assignment_func = spec if isinstance(spec, tuple) else (spec, None)
        def star(df):
            with contextlib.redirect_stdout(io.StringIO()):
                evaluator.run_csai_evaluation(df, key_col, label_func,
                                              assignment_func=assignment_func, **run_kwargs)
            return evaluator.last_results["overall_csai_m_star"], evaluator.last_results["overall_csai_m"]
        data_star, data_raw = star(X)
        ref_star = [star(r)[0] for r in refs]
        ref_star = np.array([v for v in ref_star if v is not None], dtype=float)
        mean = float(ref_star.mean()) if ref_star.size else float("nan")
        sd = float(ref_star.std(ddof=1)) if ref_star.size > 1 else float("nan")
        z = ((data_star - mean) / max(sd, 1e-3)) if data_star is not None and np.isfinite(mean) else float("nan")
        rows[name] = {"csai_m": data_raw, "csai_m_star": data_star, "reference_mean": mean,
                      "reference_sd": sd, "gap": (data_star - mean) if data_star is not None else None,
                      "z": float(z)}
    z_max = max((r["z"] for r in rows.values() if np.isfinite(r["z"])), default=float("nan"))
    detected = bool(np.isfinite(z_max) and z_max > z_threshold)
    selected = (max((n for n in rows if rows[n]["csai_m_star"] is not None),
                    key=lambda n: rows[n]["csai_m_star"]) if detected else None)
    return {"structure_detected": detected, "max_z": z_max, "z_threshold": z_threshold,
            "selected": selected, "reference": reference, "n_reference": n_reference,
            "candidates": rows}

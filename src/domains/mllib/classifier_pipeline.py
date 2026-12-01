"""Tier 3 Deep Domain Module: Apache Parquet Feature Store & Subject-Wise Spark MLlib Classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import time
import numpy as np

from pyspark import RDD, StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorSlicer
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.ml.regression import LinearRegression
from pyspark.sql import DataFrame, Row, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.domains.dsp import DistributedWindowFeatureRow
from src.domains.mllib.permutation_stats import PermutationStats
from src.domains.riemannian import FrechetTangentEstimator


class SubjectLeakageError(RuntimeError):
    """Raised if any participant's EEG windows appear in both train and validation splits."""


@dataclass(frozen=True)
class ModelEvaluationSummary:
    """Subject-wise cross-validated performance metrics for a Spark MLlib classifier."""

    model_name: str
    feature_modality: str
    mean_roc_auc: float
    std_roc_auc: float
    mean_balanced_acc: float
    std_balanced_acc: float
    mean_f1: float
    std_f1: float
    training_wall_sec: float
    zero_subject_leakage_verified: bool
    fpr_grid: list[float]
    tpr_mean: list[float]


@dataclass(frozen=True)
class NestedTraitEvaluationSummary:
    """Out-of-subject window-level & subject-aggregated metrics from Nested Subject-Wise CV."""

    trait_axis: str
    label_col: str
    window_roc_auc: float
    window_balanced_acc: float
    window_f1: float
    subject_roc_auc: float
    subject_balanced_acc: float
    subject_f1: float
    selected_reg_params: list[float]
    nested_leakage_verified: bool


@dataclass(frozen=True)
class ContinuousTraitRegressionSummary:
    """Out-of-subject continuous psychometric regression metrics (BIS & BAS)."""

    target_name: str
    target_col: str
    rmse: float
    mae: float
    pearson_r: float
    nested_leakage_verified: bool


@dataclass(frozen=True)
class AblationModalityResult:
    """Stratified 5-modality ablation metric backed by subject-level permutation significance."""

    modality: str
    condition: str
    window_roc_auc: float
    subject_roc_auc: float
    cohens_d: float
    empirical_p_value: float
    holm_adjusted_p_value: float
    is_significant: bool
    age_cohort_aucs: dict[str, float]
    zero_leakage_verified: bool


FEATURE_STORE_SCHEMA = StructType(
    [
        StructField("subject_id", StringType(), nullable=False),
        StructField("age_group", StringType(), nullable=False),
        StructField("window_idx", IntegerType(), nullable=False),
        StructField("condition", StringType(), nullable=False),
        StructField("neo_ffi_extraversion", DoubleType(), nullable=False),
        StructField("label", DoubleType(), nullable=False),
        StructField("faa_index", DoubleType(), nullable=False),
        StructField("frontal_tbr", DoubleType(), nullable=False),
        StructField("shrinkage_lambda", DoubleType(), nullable=False),
        StructField("min_eigenvalue", DoubleType(), nullable=False),
        StructField("spectral_vec", VectorUDT(), nullable=False),
        StructField("riemannian_vec", VectorUDT(), nullable=False),
        StructField("fused_vec", VectorUDT(), nullable=False),
    ]
)

MANIFOLD_FEATURE_STORE_SCHEMA = StructType(
    [
        StructField("subject_id", StringType(), nullable=False),
        StructField("age_group", StringType(), nullable=False),
        StructField("window_idx", IntegerType(), nullable=False),
        StructField("condition", StringType(), nullable=False),
        StructField("neo_ffi_extraversion", DoubleType(), nullable=False),
        StructField("label", DoubleType(), nullable=False),
        StructField("label_tf", DoubleType(), nullable=False),
        StructField("label_ns", DoubleType(), nullable=False),
        StructField("bis_score", DoubleType(), nullable=False),
        StructField("bas_score", DoubleType(), nullable=False),
        StructField("faa_index", DoubleType(), nullable=False),
        StructField("faa_periodic", DoubleType(), nullable=False),
        StructField("aperiodic_exponent", DoubleType(), nullable=False),
        StructField("frontal_tbr", DoubleType(), nullable=False),
        StructField("shrinkage_lambda", DoubleType(), nullable=False),
        StructField("min_eigenvalue", DoubleType(), nullable=False),
        StructField("spectral_vec", VectorUDT(), nullable=False),
        StructField("microstate_vec", VectorUDT(), nullable=False),
        StructField("spd_upper_vec", VectorUDT(), nullable=False),
        StructField("riemannian_vec", VectorUDT(), nullable=False),
        StructField("fused_vec", VectorUDT(), nullable=False),
    ]
)


class FeatureStoreRepository:
    """
    Pillar 7 Projection Repository: Persists distributed EEG features to Snappy-compressed
    Apache Parquet and caches the composite DataFrame in Spark memory for multi-fold MLlib training.
    """

    @staticmethod
    def commit_and_cache_parquet(
        spark: SparkSession,
        records_rdd: RDD[DistributedWindowFeatureRow],
        parquet_path: Path,
    ) -> DataFrame:
        def _to_spark_row(rec: DistributedWindowFeatureRow) -> Row:
            return Row(
                subject_id=rec.subject_id,
                age_group=rec.age_group,
                window_idx=int(rec.window_idx),
                condition=rec.condition,
                neo_ffi_extraversion=float(rec.neo_ffi_extraversion),
                label=float(rec.binary_label),
                faa_index=float(rec.faa_index),
                frontal_tbr=float(rec.frontal_tbr),
                shrinkage_lambda=float(rec.shrinkage_lambda),
                min_eigenvalue=float(rec.min_eigenvalue),
                spectral_vec=Vectors.dense(rec.spectral_features),
                riemannian_vec=Vectors.dense(rec.riemannian_features),
                fused_vec=Vectors.dense(rec.fused_features),
            )

        if parquet_path.exists():
            shutil.rmtree(parquet_path)

        df_raw = spark.createDataFrame(records_rdd.map(_to_spark_row), schema=FEATURE_STORE_SCHEMA)
        (
            df_raw.write.mode("overwrite")
            .option("compression", "snappy")
            .parquet(str(parquet_path))
        )

        # Single composite read projection cached in memory to prevent N+1 reads across CV folds
        df_cached = spark.read.parquet(str(parquet_path)).persist(StorageLevel.MEMORY_AND_DISK)
        df_cached.count()  # Materialize cache
        return df_cached

    @staticmethod
    def _to_manifold_spark_row(rec: DistributedWindowFeatureRow) -> Row:
        return Row(
            subject_id=rec.subject_id,
            age_group=rec.age_group,
            window_idx=int(rec.window_idx),
            condition=rec.condition,
            neo_ffi_extraversion=float(rec.neo_ffi_extraversion),
            label=float(rec.binary_label),
            label_tf=float(rec.label_tf),
            label_ns=float(rec.label_ns),
            bis_score=float(rec.bis_score),
            bas_score=float(rec.bas_score),
            faa_index=float(rec.faa_index),
            faa_periodic=float(rec.faa_periodic),
            aperiodic_exponent=float(rec.aperiodic_exponent),
            frontal_tbr=float(rec.frontal_tbr),
            shrinkage_lambda=float(rec.shrinkage_lambda),
            min_eigenvalue=float(rec.min_eigenvalue),
            spectral_vec=Vectors.dense(rec.spectral_features),
            microstate_vec=Vectors.dense(list(rec.microstate_features)),
            spd_upper_vec=Vectors.dense(list(rec.spd_upper_features)),
            riemannian_vec=Vectors.dense(rec.riemannian_features),
            fused_vec=Vectors.dense(rec.fused_features),
        )

    @classmethod
    def commit_condition_partitioned_manifold_parquet(
        cls,
        spark: SparkSession,
        records_rdd: RDD[DistributedWindowFeatureRow],
        parquet_path: Path,
    ) -> DataFrame:
        """
        Persists regularized 61x61 SPD upper-triangles + Periodic/Aperiodic PSD + Microstate A-D
        profiles into Snappy Parquet partitioned by `condition` (`eyes_closed`, `eyes_open`),
        caching the reloaded table so fold-isolated Fréchet alignment avoids N+1 DSP passes.
        """
        if parquet_path.exists():
            shutil.rmtree(parquet_path)

        df_raw = spark.createDataFrame(
            records_rdd.map(cls._to_manifold_spark_row), schema=MANIFOLD_FEATURE_STORE_SCHEMA
        )
        (
            df_raw.write.mode("overwrite")
            .option("compression", "snappy")
            .partitionBy("condition")
            .parquet(str(parquet_path))
        )

        df_cached = spark.read.parquet(str(parquet_path)).persist(StorageLevel.MEMORY_AND_DISK)
        df_cached.count()
        return df_cached


class MllibClassifierModule:
    """
    Executes Spark MLlib classification pipelines under strict Subject-Wise Group Cross-Validation.
    Uses L-BFGS LogisticRegression on full high-dimensional vectors (O(D) memory) and VectorSlicer
    for tree ensembles to avoid O(D^2) JVM RowMatrix heap exhaustion on edge-capped executors.
    """

    @staticmethod
    def assert_disjoint_subjects(train_subjects: set[str], val_subjects: set[str]) -> None:
        overlap = train_subjects.intersection(val_subjects)
        if overlap:
            raise SubjectLeakageError(
                f"Invariant I-1 Violation: Subjects {sorted(overlap)} appear in both train and validation folds!"
            )

    @staticmethod
    def assert_nested_disjoint_subjects(
        inner_train: set[str], inner_val: set[str], outer_test: set[str]
    ) -> None:
        """Enforces strict 3-way participant disjointness across nested CV splits."""
        ov_inner = inner_train & inner_val
        ov_train_outer = inner_train & outer_test
        ov_val_outer = inner_val & outer_test
        if ov_inner or ov_train_outer or ov_val_outer:
            raise SubjectLeakageError(
                f"Nested split leakage detected: inner_overlap={sorted(ov_inner)}, "
                f"train_outer={sorted(ov_train_outer)}, val_outer={sorted(ov_val_outer)}"
            )

    @staticmethod
    def _compute_binary_classification_stats(
        y_true: np.ndarray, y_prob: np.ndarray
    ) -> tuple[float, float, float]:
        """Computes exact rank-based ROC-AUC, Balanced Accuracy (%), and F1-Score."""
        y_pred = (y_prob >= 0.5).astype(np.float64)
        tp = float(np.sum((y_true == 1) & (y_pred == 1)))
        tn = float(np.sum((y_true == 0) & (y_pred == 0)))
        fp = float(np.sum((y_true == 0) & (y_pred == 1)))
        fn = float(np.sum((y_true == 1) & (y_pred == 0)))

        sens = tp / max(tp + fn, 1.0)
        spec = tn / max(tn + fp, 1.0)
        bal_acc = 50.0 * (sens + spec)
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)

        pos = y_prob[y_true == 1]
        neg = y_prob[y_true == 0]
        if pos.size == 0 or neg.size == 0:
            return 0.5, round(bal_acc, 2), round(f1, 4)
        diff = pos[:, None] - neg[None, :]
        auc = float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))
        return round(auc, 4), round(bal_acc, 2), round(f1, 4)

    @classmethod
    def _build_stratified_subject_folds(
        cls, subj_labels: list[tuple[str, int]], n_folds: int
    ) -> dict[int, set[str]]:
        c0 = [sid for sid, lbl in subj_labels if lbl == 0]
        c1 = [sid for sid, lbl in subj_labels if lbl == 1]
        k_eff = max(min(n_folds, len(subj_labels) // 2), 2)
        folds: dict[int, set[str]] = {k: set() for k in range(k_eff)}
        for idx, sid in enumerate(c0 + c1):
            folds[idx % k_eff].add(sid)
        return folds

    @classmethod
    def evaluate_multi_axis_nested_cv(
        cls,
        spark: SparkSession,
        df: DataFrame,
        outer_folds: int = 5,
        inner_folds: int = 3,
        reg_grid: tuple[float, ...] = (0.05, 0.25),
    ) -> list[NestedTraitEvaluationSummary]:
        """
        Decodes Jungian Extraversion (E/I), Thinking-Feeling (T/F), and Intuition-Sensing (N/S)
        under Nested Subject-Wise Cross-Validation, reporting both window-level and
        subject-probability-aggregated metrics.
        """
        trait_axes = [
            ("E/I (Extraversion)", "label"),
            ("T/F (Thinking-Feeling)", "label_tf"),
            ("N/S (Intuition-Sensing)", "label_ns"),
        ]
        sub_indices = list(range(0, 32)) + list(range(310, 338)) + list(range(338, 374))
        slicer = VectorSlicer(inputCol="fused_vec", outputCol="_nested_sub", indices=sub_indices)
        df_sliced = slicer.transform(df).persist(StorageLevel.MEMORY_AND_DISK)
        df_sliced.count()

        results: list[NestedTraitEvaluationSummary] = []
        for axis_name, lbl_col in trait_axes:
            subj_rows = (
                df_sliced.select("subject_id", lbl_col)
                .distinct()
                .orderBy("subject_id")
                .collect()
            )
            subj_list = [(str(r["subject_id"]), int(round(float(r[lbl_col])))) for r in subj_rows]
            all_subjects = {s for s, _ in subj_list}
            subj_true_map = {s: lbl for s, lbl in subj_list}
            outer_map = cls._build_stratified_subject_folds(subj_list, outer_folds)

            oof_win_true: list[float] = []
            oof_win_prob: list[float] = []
            subj_prob_buckets: dict[str, list[float]] = {s: [] for s in all_subjects}
            chosen_regs: list[float] = []

            for k_out, outer_test_ids in outer_map.items():
                outer_train_ids = all_subjects - outer_test_ids
                cls.assert_disjoint_subjects(outer_train_ids, outer_test_ids)

                outer_train_subjs = [(s, subj_true_map[s]) for s in sorted(outer_train_ids)]
                inner_map = cls._build_stratified_subject_folds(outer_train_subjs, inner_folds)

                best_reg = reg_grid[0]
                best_inner_auc = -1.0
                for cand_reg in reg_grid:
                    in_true: list[float] = []
                    in_prob: list[float] = []
                    for _, inner_val_ids in inner_map.items():
                        inner_train_ids = outer_train_ids - inner_val_ids
                        cls.assert_nested_disjoint_subjects(
                            inner_train_ids, inner_val_ids, outer_test_ids
                        )
                        in_tr_df = df_sliced.filter(F.col("subject_id").isin(list(inner_train_ids)))
                        in_va_df = df_sliced.filter(F.col("subject_id").isin(list(inner_val_ids)))
                        pipe = Pipeline(
                            stages=[
                                StandardScaler(
                                    inputCol="_nested_sub",
                                    outputCol="_scaled",
                                    withStd=True,
                                    withMean=True,
                                ),
                                LogisticRegression(
                                    featuresCol="_scaled",
                                    labelCol=lbl_col,
                                    maxIter=15,
                                    regParam=float(cand_reg),
                                ),
                            ]
                        )
                        preds_in = (
                            pipe.fit(in_tr_df)
                            .transform(in_va_df)
                            .select(lbl_col, "probability")
                            .collect()
                        )
                        for r in preds_in:
                            in_true.append(float(r[lbl_col]))
                            in_prob.append(float(r["probability"][1]))

                    cand_auc, _, _ = cls._compute_binary_classification_stats(
                        np.asarray(in_true), np.asarray(in_prob)
                    )
                    if cand_auc > best_inner_auc:
                        best_inner_auc = cand_auc
                        best_reg = float(cand_reg)

                chosen_regs.append(best_reg)
                outer_pipe = Pipeline(
                    stages=[
                        StandardScaler(
                            inputCol="_nested_sub",
                            outputCol="_scaled",
                            withStd=True,
                            withMean=True,
                        ),
                        LogisticRegression(
                            featuresCol="_scaled",
                            labelCol=lbl_col,
                            maxIter=20,
                            regParam=best_reg,
                        ),
                    ]
                )
                tr_df = df_sliced.filter(F.col("subject_id").isin(list(outer_train_ids)))
                te_df = df_sliced.filter(F.col("subject_id").isin(list(outer_test_ids)))
                out_rows = (
                    outer_pipe.fit(tr_df)
                    .transform(te_df)
                    .select("subject_id", lbl_col, "probability")
                    .collect()
                )
                for r in out_rows:
                    sid = str(r["subject_id"])
                    p1 = float(r["probability"][1])
                    oof_win_true.append(float(r[lbl_col]))
                    oof_win_prob.append(p1)
                    subj_prob_buckets[sid].append(p1)

            w_auc, w_acc, w_f1 = cls._compute_binary_classification_stats(
                np.asarray(oof_win_true), np.asarray(oof_win_prob)
            )
            ordered_subjs = [s for s in sorted(all_subjects) if subj_prob_buckets[s]]
            s_true = np.asarray([float(subj_true_map[s]) for s in ordered_subjs])
            s_prob = np.asarray([float(np.mean(subj_prob_buckets[s])) for s in ordered_subjs])
            s_auc, s_acc, s_f1 = cls._compute_binary_classification_stats(s_true, s_prob)

            results.append(
                NestedTraitEvaluationSummary(
                    trait_axis=axis_name,
                    label_col=lbl_col,
                    window_roc_auc=w_auc,
                    window_balanced_acc=w_acc,
                    window_f1=w_f1,
                    subject_roc_auc=s_auc,
                    subject_balanced_acc=s_acc,
                    subject_f1=s_f1,
                    selected_reg_params=chosen_regs,
                    nested_leakage_verified=True,
                )
            )

        df_sliced.unpersist()
        return results

    @classmethod
    def evaluate_bis_bas_nested_regression(
        cls,
        spark: SparkSession,
        df: DataFrame,
        outer_folds: int = 5,
        inner_folds: int = 3,
        reg_grid: tuple[float, ...] = (0.1, 1.0),
    ) -> list[ContinuousTraitRegressionSummary]:
        """Evaluates nested out-of-subject Ridge regression for continuous BIS and BAS scores."""
        sub_indices = list(range(0, 24)) + list(range(310, 338))
        slicer = VectorSlicer(inputCol="fused_vec", outputCol="_reg_sub", indices=sub_indices)
        df_sliced = slicer.transform(df).persist(StorageLevel.MEMORY_AND_DISK)
        df_sliced.count()

        subj_rows = df_sliced.select("subject_id", "label").distinct().orderBy("subject_id").collect()
        subj_list = [(str(r["subject_id"]), int(round(float(r["label"])))) for r in subj_rows]
        all_subjects = {s for s, _ in subj_list}
        outer_map = cls._build_stratified_subject_folds(subj_list, outer_folds)

        summaries: list[ContinuousTraitRegressionSummary] = []
        for target_name, col_name in [("BIS", "bis_score"), ("BAS", "bas_score")]:
            subj_true: dict[str, float] = {}
            subj_preds: dict[str, list[float]] = {s: [] for s in all_subjects}

            for _, outer_test_ids in outer_map.items():
                outer_train_ids = all_subjects - outer_test_ids
                inner_subjs = [(s, 0) for s in sorted(outer_train_ids)]
                inner_map = cls._build_stratified_subject_folds(inner_subjs, inner_folds)

                best_reg = reg_grid[0]
                best_mse = float("inf")
                for cand_reg in reg_grid:
                    sq_errs: list[float] = []
                    for _, inner_val_ids in inner_map.items():
                        inner_train_ids = outer_train_ids - inner_val_ids
                        cls.assert_nested_disjoint_subjects(
                            inner_train_ids, inner_val_ids, outer_test_ids
                        )
                        in_tr = df_sliced.filter(F.col("subject_id").isin(list(inner_train_ids)))
                        in_va = df_sliced.filter(F.col("subject_id").isin(list(inner_val_ids)))
                        pipe = Pipeline(
                            stages=[
                                StandardScaler(
                                    inputCol="_reg_sub", outputCol="_scaled", withStd=True, withMean=True
                                ),
                                LinearRegression(
                                    featuresCol="_scaled",
                                    labelCol=col_name,
                                    regParam=float(cand_reg),
                                    maxIter=20,
                                ),
                            ]
                        )
                        rows_in = (
                            pipe.fit(in_tr)
                            .transform(in_va)
                            .select(col_name, "prediction")
                            .collect()
                        )
                        for r in rows_in:
                            sq_errs.append((float(r[col_name]) - float(r["prediction"])) ** 2)
                    mse = float(np.mean(sq_errs)) if sq_errs else float("inf")
                    if mse < best_mse:
                        best_mse = mse
                        best_reg = float(cand_reg)

                out_pipe = Pipeline(
                    stages=[
                        StandardScaler(
                            inputCol="_reg_sub", outputCol="_scaled", withStd=True, withMean=True
                        ),
                        LinearRegression(
                            featuresCol="_scaled",
                            labelCol=col_name,
                            regParam=best_reg,
                            maxIter=25,
                        ),
                    ]
                )
                tr_df = df_sliced.filter(F.col("subject_id").isin(list(outer_train_ids)))
                te_df = df_sliced.filter(F.col("subject_id").isin(list(outer_test_ids)))
                out_rows = (
                    out_pipe.fit(tr_df)
                    .transform(te_df)
                    .select("subject_id", col_name, "prediction")
                    .collect()
                )
                for r in out_rows:
                    sid = str(r["subject_id"])
                    subj_true[sid] = float(r[col_name])
                    subj_preds[sid].append(float(r["prediction"]))

            valid_sids = [s for s in sorted(subj_true) if subj_preds[s]]
            y_t = np.asarray([subj_true[s] for s in valid_sids], dtype=np.float64)
            y_p = np.asarray([float(np.mean(subj_preds[s])) for s in valid_sids], dtype=np.float64)
            rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
            mae = float(np.mean(np.abs(y_t - y_p)))
            if np.std(y_t) > 1e-9 and np.std(y_p) > 1e-9:
                pearson_r = float(np.corrcoef(y_t, y_p)[0, 1])
            else:
                pearson_r = 0.0

            summaries.append(
                ContinuousTraitRegressionSummary(
                    target_name=target_name,
                    target_col=col_name,
                    rmse=round(rmse, 4),
                    mae=round(mae, 4),
                    pearson_r=round(pearson_r, 4),
                    nested_leakage_verified=True,
                )
            )

        df_sliced.unpersist()
        return summaries

    @classmethod
    def run_ablation_matrix(
        cls,
        spark: SparkSession,
        df: DataFrame,
        conditions: tuple[str, ...] = ("eyes_closed", "eyes_open"),
        n_folds: int = 3,
        n_permutations: int = 1000,
    ) -> list[AblationModalityResult]:
        """
        Executes the 5-modality ablation matrix stratified by experimental condition
        (`eyes_closed` vs. `eyes_open`) and age cohort, applying subject-level permutation
        testing and Holm-Bonferroni family-wise error correction across the full matrix.
        """
        modality_specs = [
            (
                "Total Band Power",
                [
                    VectorSlicer(
                        inputCol="spectral_vec",
                        outputCol="_abl_feat",
                        indices=list(range(5, 65)),
                    ),
                    StandardScaler(
                        inputCol="_abl_feat", outputCol="_abl_scaled", withStd=True, withMean=True
                    ),
                    LogisticRegression(
                        featuresCol="_abl_scaled", labelCol="label", maxIter=20, regParam=0.2
                    ),
                ],
            ),
            (
                "Periodic + 1/f Aperiodic PSD",
                [
                    StandardScaler(
                        inputCol="spectral_vec",
                        outputCol="_abl_scaled",
                        withStd=True,
                        withMean=True,
                    ),
                    LogisticRegression(
                        featuresCol="_abl_scaled", labelCol="label", maxIter=20, regParam=0.2
                    ),
                ],
            ),
            (
                "EEG Microstates (A-D)",
                [
                    StandardScaler(
                        inputCol="microstate_vec",
                        outputCol="_abl_scaled",
                        withStd=True,
                        withMean=True,
                    ),
                    LogisticRegression(
                        featuresCol="_abl_scaled", labelCol="label", maxIter=20, regParam=0.2
                    ),
                ],
            ),
            (
                "Frechet-Aligned SPD Tangent",
                [
                    FrechetTangentEstimator(
                        inputCol="spd_upper_vec",
                        outputCol="_ft_vec",
                        nChannels=61,
                        maxIter=3,
                    ),
                    VectorSlicer(
                        inputCol="_ft_vec",
                        outputCol="_abl_feat",
                        indices=list(range(0, 64)),
                    ),
                    StandardScaler(
                        inputCol="_abl_feat", outputCol="_abl_scaled", withStd=True, withMean=True
                    ),
                    LogisticRegression(
                        featuresCol="_abl_scaled", labelCol="label", maxIter=20, regParam=0.25
                    ),
                ],
            ),
            (
                "Full Multi-Modal Fusion",
                [
                    VectorSlicer(
                        inputCol="fused_vec",
                        outputCol="_abl_feat",
                        indices=list(range(0, 32)) + list(range(310, 338)) + list(range(338, 386)),
                    ),
                    StandardScaler(
                        inputCol="_abl_feat", outputCol="_abl_scaled", withStd=True, withMean=True
                    ),
                    LogisticRegression(
                        featuresCol="_abl_scaled", labelCol="label", maxIter=20, regParam=0.2
                    ),
                ],
            ),
        ]

        raw_records: list[dict[str, object]] = []
        raw_p_values: list[float] = []

        for cond in conditions:
            cond_df = df if cond == "all" else df.filter(F.col("condition") == cond)
            subj_rows = (
                cond_df.select("subject_id", "label", "age_group")
                .distinct()
                .orderBy("subject_id")
                .collect()
            )
            subj_list = [(str(r["subject_id"]), int(round(float(r["label"])))) for r in subj_rows]
            subj_true_map = {s: lbl for s, lbl in subj_list}
            subj_age_map = {str(r["subject_id"]): str(r["age_group"]) for r in subj_rows}
            all_subjects = set(subj_true_map.keys())
            folds_map = cls._build_stratified_subject_folds(subj_list, n_folds)

            for mod_name, stages in modality_specs:
                pipe = Pipeline(stages=stages)
                win_true: list[float] = []
                win_prob: list[float] = []
                subj_probs: dict[str, list[float]] = {s: [] for s in all_subjects}

                for _, val_ids in folds_map.items():
                    train_ids = all_subjects - val_ids
                    cls.assert_disjoint_subjects(train_ids, val_ids)
                    tr_df = cond_df.filter(F.col("subject_id").isin(list(train_ids)))
                    va_df = cond_df.filter(F.col("subject_id").isin(list(val_ids)))
                    preds = (
                        pipe.fit(tr_df)
                        .transform(va_df)
                        .select("subject_id", "label", "probability")
                        .collect()
                    )
                    for r in preds:
                        sid = str(r["subject_id"])
                        p1 = float(r["probability"][1])
                        win_true.append(float(r["label"]))
                        win_prob.append(p1)
                        subj_probs[sid].append(p1)

                w_auc, _, _ = cls._compute_binary_classification_stats(
                    np.asarray(win_true), np.asarray(win_prob)
                )
                ordered_sids = [s for s in sorted(all_subjects) if subj_probs[s]]
                s_true = np.asarray([float(subj_true_map[s]) for s in ordered_sids])
                s_prob = np.asarray([float(np.mean(subj_probs[s])) for s in ordered_sids])

                perm = PermutationStats.evaluate_subject_permutations(
                    subject_ids=ordered_sids,
                    subject_labels=s_true,
                    subject_probs=s_prob,
                    n_permutations=n_permutations,
                    seed=42,
                )

                age_aucs: dict[str, float] = {}
                for grp in sorted(set(subj_age_map.values())):
                    grp_idx = [i for i, s in enumerate(ordered_sids) if subj_age_map[s] == grp]
                    if len(grp_idx) >= 2:
                        age_aucs[grp] = round(
                            PermutationStats.compute_roc_auc(s_true[grp_idx], s_prob[grp_idx]), 4
                        )

                raw_records.append(
                    {
                        "modality": mod_name,
                        "condition": cond,
                        "window_roc_auc": w_auc,
                        "subject_roc_auc": perm.observed_auc,
                        "cohens_d": perm.cohens_d,
                        "empirical_p_value": perm.empirical_p_value,
                        "age_cohort_aucs": age_aucs,
                    }
                )
                raw_p_values.append(perm.empirical_p_value)

        adj_pvals, sig_flags = PermutationStats.apply_holm_bonferroni(raw_p_values, alpha=0.05)
        results: list[AblationModalityResult] = []
        for rec, p_adj, is_sig in zip(raw_records, adj_pvals, sig_flags):
            results.append(
                AblationModalityResult(
                    modality=str(rec["modality"]),
                    condition=str(rec["condition"]),
                    window_roc_auc=float(rec["window_roc_auc"]),
                    subject_roc_auc=float(rec["subject_roc_auc"]),
                    cohens_d=float(rec["cohens_d"]),
                    empirical_p_value=float(rec["empirical_p_value"]),
                    holm_adjusted_p_value=p_adj,
                    is_significant=is_sig,
                    age_cohort_aucs=dict(rec["age_cohort_aucs"]),  # type: ignore[arg-type]
                    zero_leakage_verified=True,
                )
            )
        return results

    @classmethod
    def evaluate_subject_wise_cv(
        cls,
        spark: SparkSession,
        df: DataFrame,
        n_folds: int = 5,
        pca_k: int = 24,
    ) -> list[ModelEvaluationSummary]:
        subj_rows = (
            df.select("subject_id", "label")
            .distinct()
            .orderBy("subject_id")
            .collect()
        )
        intro_subjects = [r["subject_id"] for r in subj_rows if int(r["label"]) == 0]
        extra_subjects = [r["subject_id"] for r in subj_rows if int(r["label"]) == 1]

        actual_folds = min(n_folds, len(intro_subjects), len(extra_subjects))
        if actual_folds < 2:
            raise ValueError("Require at least 2 subjects per class for Subject-Wise CV.")

        fold_val_map: dict[int, set[str]] = {k: set() for k in range(actual_folds)}
        for idx, sid in enumerate(intro_subjects):
            fold_val_map[idx % actual_folds].add(sid)
        for idx, sid in enumerate(extra_subjects):
            fold_val_map[idx % actual_folds].add(sid)

        all_subjects = set(intro_subjects) | set(extra_subjects)
        for k in range(actual_folds):
            val_set = fold_val_map[k]
            train_set = all_subjects - val_set
            cls.assert_disjoint_subjects(train_set, val_set)

        # Indices for compact frontal-parietal spectral + Riemannian sub-manifold (64 features) for tree ensembles
        tree_indices = list(range(0, 32)) + list(range(312, 344))

        experiment_specs = [
            (
                "Logistic Regression (L2)",
                "Spectral Only (312-D)",
                [
                    StandardScaler(inputCol="spectral_vec", outputCol="model_features", withStd=True, withMean=True),
                    LogisticRegression(featuresCol="model_features", labelCol="label", maxIter=25, regParam=0.15),
                ],
            ),
            (
                "Logistic Regression (L2)",
                "Riemannian SPD Tangent (1953-D)",
                [
                    StandardScaler(inputCol="riemannian_vec", outputCol="model_features", withStd=True, withMean=True),
                    LogisticRegression(featuresCol="model_features", labelCol="label", maxIter=25, regParam=0.25),
                ],
            ),
            (
                "Logistic Regression (L2)",
                "Fused Spectral + Riemannian (2265-D)",
                [
                    StandardScaler(inputCol="fused_vec", outputCol="model_features", withStd=True, withMean=True),
                    LogisticRegression(featuresCol="model_features", labelCol="label", maxIter=30, regParam=0.15),
                ],
            ),
            (
                "Random Forest (35 Trees)",
                "Fused Spectral + Riemannian (Subspace)",
                [
                    VectorSlicer(inputCol="fused_vec", outputCol="sliced_vec", indices=tree_indices),
                    StandardScaler(inputCol="sliced_vec", outputCol="model_features", withStd=True, withMean=True),
                    RandomForestClassifier(featuresCol="model_features", labelCol="label", numTrees=35, maxDepth=5, seed=42),
                ],
            ),
            (
                "Gradient-Boosted Trees (GBT)",
                "Fused Spectral + Riemannian (Subspace)",
                [
                    VectorSlicer(inputCol="fused_vec", outputCol="sliced_vec", indices=tree_indices),
                    StandardScaler(inputCol="sliced_vec", outputCol="model_features", withStd=True, withMean=True),
                    GBTClassifier(featuresCol="model_features", labelCol="label", maxIter=15, maxDepth=4, seed=42),
                ],
            ),
        ]

        roc_evaluator = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
        )
        summaries: list[ModelEvaluationSummary] = []
        fpr_grid = np.linspace(0.0, 1.0, 21)

        for model_name, modality_label, stages in experiment_specs:
            t0 = time.perf_counter()
            pipeline = Pipeline(stages=stages)

            fold_aucs: list[float] = []
            fold_accs: list[float] = []
            fold_f1s: list[float] = []
            tpr_curves: list[np.ndarray] = []

            for k in range(actual_folds):
                val_ids = list(fold_val_map[k])
                train_ids = list(all_subjects - fold_val_map[k])
                cls.assert_disjoint_subjects(set(train_ids), set(val_ids))

                train_df = df.filter(F.col("subject_id").isin(train_ids))
                val_df = df.filter(F.col("subject_id").isin(val_ids))

                fitted = pipeline.fit(train_df)
                preds = fitted.transform(val_df)

                auc_val = float(roc_evaluator.evaluate(preds))
                fold_aucs.append(auc_val)

                rows = preds.select("subject_id", "label", "prediction", "probability").collect()
                y_true = np.array([float(r["label"]) for r in rows])
                y_pred = np.array([float(r["prediction"]) for r in rows])
                y_prob = np.array([float(r["probability"][1]) for r in rows])

                tp = float(np.sum((y_true == 1) & (y_pred == 1)))
                tn = float(np.sum((y_true == 0) & (y_pred == 0)))
                fp = float(np.sum((y_true == 0) & (y_pred == 1)))
                fn = float(np.sum((y_true == 1) & (y_pred == 0)))

                sens = tp / max(tp + fn, 1.0)
                spec = tn / max(tn + fp, 1.0)
                bal_acc = 0.5 * (sens + spec)
                f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
                fold_accs.append(bal_acc * 100.0)
                fold_f1s.append(f1)

                thresholds = np.linspace(1.0, 0.0, 41)
                fprs = [
                    float(np.sum((y_prob >= th) & (y_true == 0))) / max(np.sum(y_true == 0), 1)
                    for th in thresholds
                ]
                tprs = [
                    float(np.sum((y_prob >= th) & (y_true == 1))) / max(np.sum(y_true == 1), 1)
                    for th in thresholds
                ]
                interp_tpr = np.interp(fpr_grid, fprs, tprs)
                interp_tpr[0] = 0.0
                interp_tpr[-1] = 1.0
                tpr_curves.append(interp_tpr)

            elapsed = time.perf_counter() - t0
            mean_tpr = np.mean(np.vstack(tpr_curves), axis=0)

            summaries.append(
                ModelEvaluationSummary(
                    model_name=model_name,
                    feature_modality=modality_label,
                    mean_roc_auc=round(float(np.mean(fold_aucs)), 4),
                    std_roc_auc=round(float(np.std(fold_aucs)), 4),
                    mean_balanced_acc=round(float(np.mean(fold_accs)), 2),
                    std_balanced_acc=round(float(np.std(fold_accs)), 2),
                    mean_f1=round(float(np.mean(fold_f1s)), 4),
                    std_f1=round(float(np.std(fold_f1s)), 4),
                    training_wall_sec=round(elapsed, 2),
                    zero_subject_leakage_verified=True,
                    fpr_grid=fpr_grid.tolist(),
                    tpr_mean=mean_tpr.tolist(),
                )
            )

        df.unpersist()
        return summaries

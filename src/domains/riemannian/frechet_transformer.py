"""Tier 3 Deep Domain Submodule: Distributed treeAggregate Fréchet Mean & Spark ML Transformer."""

from __future__ import annotations

import numpy as np
from pyspark import RDD
from pyspark.ml import Estimator, Model
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import DataFrame, Row
from pyspark.sql.types import StructField, StructType

from src.domains.riemannian.covariance_manifold import RiemannianModule

# Exact associative fixed-point scale (2^36) so treeAggregate sums are 100% partition-order invariant!
_FIXED_POINT_SCALE = float(1 << 36)


class FrechetMeanEstimator:
    """
    Computes the affine-invariant Riemannian Fréchet (Karcher) geometric mean across distributed
    Spark RDD partitions via `RDD.treeAggregate` with exact associative fixed-point summation.
    """

    @staticmethod
    def compute_distributed_frechet_mean(
        upper_rdd: RDD[np.ndarray],
        n_channels: int = 61,
        max_iter: int = 6,
        tol: float = 1e-4,
    ) -> np.ndarray:
        sc = upper_rdd.context

        # 1. Associative Log-Euclidean warm start via RDD.treeAggregate
        zero_init = (np.zeros((n_channels, n_channels), dtype=np.int64), 0)

        def _seq_log(
            acc: tuple[np.ndarray, int], upper_vec: np.ndarray
        ) -> tuple[np.ndarray, int]:
            cov = RiemannianModule.unpack_spd_upper_triangle(upper_vec, n_channels)
            log_m = RiemannianModule.matrix_log_sym(cov)
            fixed = np.rint(log_m * _FIXED_POINT_SCALE).astype(np.int64)
            return acc[0] + fixed, acc[1] + 1

        def _comb(
            a: tuple[np.ndarray, int], b: tuple[np.ndarray, int]
        ) -> tuple[np.ndarray, int]:
            return a[0] + b[0], a[1] + b[1]

        sum_log_fixed, total_count = upper_rdd.treeAggregate(zero_init, _seq_log, _comb, depth=2)
        if total_count == 0:
            return np.eye(n_channels, dtype=np.float64)

        mean_log = (sum_log_fixed.astype(np.float64) / _FIXED_POINT_SCALE) / total_count
        p_bar = RiemannianModule.matrix_exp_sym(mean_log)

        # 2. Iterative Karcher geodesic tangent refinement via RDD.treeAggregate
        for _ in range(max_iter):
            p_sqrt = RiemannianModule.matrix_pow_sym(p_bar, 0.5)
            p_inv_sqrt = RiemannianModule.matrix_pow_sym(p_bar, -0.5)
            inv_bcast = sc.broadcast(p_inv_sqrt)

            def _seq_tangent(
                acc: tuple[np.ndarray, int], upper_vec: np.ndarray
            ) -> tuple[np.ndarray, int]:
                inv_s = inv_bcast.value
                cov = RiemannianModule.unpack_spd_upper_triangle(upper_vec, n_channels)
                whitened = inv_s @ cov @ inv_s.T
                j_mat = RiemannianModule.matrix_log_sym(whitened)
                fixed = np.rint(j_mat * _FIXED_POINT_SCALE).astype(np.int64)
                return acc[0] + fixed, acc[1] + 1

            sum_j_fixed, n_cnt = upper_rdd.treeAggregate(zero_init, _seq_tangent, _comb, depth=2)
            inv_bcast.unpersist()

            j_bar = (sum_j_fixed.astype(np.float64) / _FIXED_POINT_SCALE) / max(n_cnt, 1)
            step_norm = float(np.linalg.norm(j_bar, ord="fro"))
            p_bar = p_sqrt @ RiemannianModule.matrix_exp_sym(j_bar) @ p_sqrt.T
            p_bar = 0.5 * (p_bar + p_bar.T)
            if step_norm < tol:
                break

        return p_bar


class FrechetTangentModel(Model):
    """Fitted Spark ML Model holding fold-isolated `P_bar_train` and whitening any DataFrame."""

    def __init__(
        self,
        frechet_mean_matrix: np.ndarray,
        input_col: str = "spd_upper_vec",
        output_col: str = "frechet_tangent_vec",
        n_channels: int = 61,
    ) -> None:
        super().__init__()
        self.frechet_mean_matrix = frechet_mean_matrix
        self.ref_inv_sqrt = RiemannianModule.matrix_pow_sym(frechet_mean_matrix, -0.5)
        self.input_col = input_col
        self.output_col = output_col
        self.n_channels = n_channels

    def _transform(self, dataset: DataFrame) -> DataFrame:
        spark = dataset.sparkSession
        sc = spark.sparkContext
        inv_bcast = sc.broadcast(self.ref_inv_sqrt)
        in_col = self.input_col
        out_col = self.output_col
        n_ch = self.n_channels

        out_schema = StructType(
            [*dataset.schema.fields, StructField(out_col, VectorUDT(), nullable=False)]
        )

        def _whiten_partition(rows):
            ref_inv = inv_bcast.value
            for row in rows:
                r_dict = row.asDict()
                upper_arr = np.asarray(r_dict[in_col].toArray(), dtype=np.float64)
                cov = RiemannianModule.unpack_spd_upper_triangle(upper_arr, n_ch)
                tangent = RiemannianModule.whiten_and_project_tangent(cov, ref_inv)
                r_dict[out_col] = Vectors.dense(tangent.tolist())
                yield Row(**r_dict)

        transformed_rdd = dataset.rdd.mapPartitions(_whiten_partition)
        return spark.createDataFrame(transformed_rdd, schema=out_schema)


class FrechetTangentEstimator(Estimator):
    """
    Custom Spark ML Estimator that fits `P_bar_train` exclusively on the training DataFrame
    inside each cross-validation fold, guaranteeing zero validation-fold manifold leakage.
    """

    def __init__(
        self,
        inputCol: str = "spd_upper_vec",
        outputCol: str = "frechet_tangent_vec",
        nChannels: int = 61,
        maxIter: int = 6,
        tol: float = 1e-4,
    ) -> None:
        super().__init__()
        self.input_col = inputCol
        self.output_col = outputCol
        self.n_channels = nChannels
        self.max_iter = maxIter
        self.tol = tol

    def _fit(self, dataset: DataFrame) -> FrechetTangentModel:
        in_col = self.input_col
        upper_rdd = dataset.select(in_col).rdd.map(
            lambda r: np.asarray(r[in_col].toArray(), dtype=np.float64)
        )
        p_bar = FrechetMeanEstimator.compute_distributed_frechet_mean(
            upper_rdd=upper_rdd,
            n_channels=self.n_channels,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        return FrechetTangentModel(
            frechet_mean_matrix=p_bar,
            input_col=self.input_col,
            output_col=self.output_col,
            n_channels=self.n_channels,
        )

"""`bazairr`-backed `tcr_io` operations:

- `ConstructBazairrIndex`: builds one v4 `.bazairr` CDR3 similarity index per V gene (plus `_splice.bazairr`).
- `BazairrHlaInference`: infers 312 HLA alleles across all 6 loci (`A, B, C, DRB1, DQ, DP`) at both
  patient and repertoire level using `bazairr` (`VIndex` HD<=1 scoring) + Polars, with zero hyperparameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy.spatial.distance import pdist

from .._resources import resource_path
from ..structure import Artifact, Format, Store
from .base import BaseOperation

if TYPE_CHECKING:
    from ..dataset import Dataset

MISSING = "Bazairr operations require the bazairr package (a private companion of tcrio), which is not installed"


def import_bazairr():
    """the `bazairr` module; ImportError naming it if it cannot be imported"""
    try:
        import bazairr
    except ImportError as e:
        raise ImportError(MISSING) from e
    return bazairr


@dataclass
class ConstructBazairrIndex(BaseOperation):
    name = "construct_bazairr_index"
    version = "4.0"  # bazairr v4
    description = "One .bazairr CDR3 similarity index per V gene of the passing clonotypes (TRB only)."
    supported_loci = frozenset({"TRB"})

    index = Artifact("index", Format.BAZAIRR_DIR)

    def __post_init__(self) -> None:
        import_bazairr()

    def _run(self, ds: Dataset, out: Store) -> None:
        import_bazairr().build_index(ds, out(self.index).clear())


@dataclass
class BazairrHlaInference(BaseOperation):
    name = "bazairr_hla_inference"
    version = "1.1"
    description = (
        "Infers 312 HLA alleles across all 6 loci (A, B, C, DRB1, DQ, DP) from v4 .bazairr indexes "
        "at both patient and repertoire level, plus pairwise repertoire HLA distances (TRB only)."
    )
    supported_loci = frozenset({"TRB"})

    inferred_hla_patient = Artifact("inferred_hla_patient.parquet", Format.PARQUET)
    inferred_hla_patient_long = Artifact("inferred_hla_patient_long.parquet", Format.PARQUET)
    inferred_hla_repertoire = Artifact("inferred_hla_repertoire.parquet", Format.PARQUET)
    inferred_hla_repertoire_long = Artifact("inferred_hla_repertoire_long.parquet", Format.PARQUET)
    inferred_hla_distance = Artifact("inferred_hla_distance.parquet", Format.PARQUET)

    MIN_ROWS = 3000
    MODEL_RESOURCE = "bazairr_hla_v1"

    def __post_init__(self) -> None:
        import_bazairr()
        model_dir = resource_path(self.MODEL_RESOURCE)
        if not (model_dir / "models.json").exists():
            raise FileNotFoundError(f"Bundled bazairr HLA model not found at {model_dir}")

    def _run(self, ds: Dataset, out: Store) -> None:
        baz = import_bazairr()
        clf = baz.enrich.HlaClassifier.load(resource_path(self.MODEL_RESOURCE))
        alleles = sorted(clf.models.keys())

        # Patient-level long & wide (fixed sorted allele column order)
        pat_long = clf.predict_long(ds, by="patient", min_rows=self.MIN_ROWS, progress_bar=True).drop("dataset")
        pat_wide = (
            pat_long.sort("patient_id", "allele")
            .pivot(values="model_prob", index="patient_id", on="allele")
            .select(["patient_id", *alleles])
        )

        # Repertoire-level long & wide (fixed sorted allele column order)
        rep_long = clf.predict_long(ds, by="repertoire", min_rows=self.MIN_ROWS, progress_bar=True).drop("dataset")
        rep_wide = (
            rep_long.sort("repertoire_id", "allele")
            .pivot(values="model_prob", index="repertoire_id", on="allele")
            .select(["repertoire_id", *alleles])
        )

        # Pairwise repertoire distances (excluding repertoires with NaN probabilities)
        hla_mat = rep_wide.drop("repertoire_id").to_numpy()
        ok = ~np.isnan(hla_mat).any(axis=1)
        hla_mat_ok = hla_mat[ok]
        ids_ok = rep_wide["repertoire_id"].to_numpy()[ok].tolist()
        if len(ids_ok) > 1:
            rep_dist = pdist(hla_mat_ok, metric="euclidean")
            rep_dist_bin = pdist(hla_mat_ok > 0.5, metric="hamming") * hla_mat_ok.shape[1]
            rep_id, rep_id_right = zip(*combinations(ids_ok, 2))
            dist_df = pl.DataFrame(
                {
                    "repertoire_id": list(rep_id) + list(rep_id_right),
                    "repertoire_id_right": list(rep_id_right) + list(rep_id),
                    "hla_dist": np.concatenate([rep_dist, rep_dist]),
                    "hla_dist_binarized": np.concatenate([rep_dist_bin, rep_dist_bin]),
                }
            )
        else:
            dist_df = pl.DataFrame(
                schema={
                    "repertoire_id": pl.String,
                    "repertoire_id_right": pl.String,
                    "hla_dist": pl.Float64,
                    "hla_dist_binarized": pl.Float64,
                }
            )

        out(self.inferred_hla_patient).write(pat_wide)
        out(self.inferred_hla_patient_long).write(pat_long)
        out(self.inferred_hla_repertoire).write(rep_wide)
        out(self.inferred_hla_repertoire_long).write(rep_long)
        out(self.inferred_hla_distance).write(dist_df)


@dataclass
class UnconventionalModuleHits(BaseOperation):
    """Per (repertoire, module) HD<=1 hits of unconventional TCR seed modules via `bazairr`."""

    name = "unconventional_module_hits"
    version = "0.5"
    description = "Per repertoire and module: HD<=1 hits of unconventional TCR seed modules (bazairr)."
    supported_loci = frozenset({"TRB"})

    module_hits = Artifact("unconventional_module_hits.parquet", Format.PARQUET)
    module_hits_wide = Artifact("unconventional_module_hits_wide.parquet", Format.PARQUET)

    # Machine-local module catalog (not bundled in wheel).
    MODULE_CLONOTYPES = Path(
        "/data/current/projects/bazairr/testing_notebooks/non_hla_modules/module_clonotypes.parquet"
    )
    MAX_DISTANCE = 1

    def __post_init__(self) -> None:
        import_bazairr()
        if not self.MODULE_CLONOTYPES.is_file():
            raise FileNotFoundError(
                f"{type(self).__name__} requires machine-local module file {self.MODULE_CLONOTYPES}"
            )
        self.seeds = (
            pl.read_parquet(self.MODULE_CLONOTYPES, columns=["v_gene", "junction_aa", "module_id"])
            .drop_nulls()
            .unique(maintain_order=True)
            .with_row_index("query")
        )
        ids = self.seeds["module_id"].unique(maintain_order=True)
        num = ids.str.extract(r"^M(\d+)_").cast(pl.Int64, strict=False)
        self.module_order = (
            ids.to_list()
            if num.null_count() or num.n_unique() != len(ids)
            else ids.gather(num.arg_sort()).to_list()
        )

    def _run(self, ds: Dataset, out: Store) -> None:
        k = self.MAX_DISTANCE
        queries = self.seeds.select("v_gene", "junction_aa")
        seed_module = self.seeds.select(pl.col("query").cast(pl.UInt32), "module_id")

        junc = ds.query.hamming(queries, k, by="repertoire_id", weight_by="distinct_nt").select(
            "query", pl.col("repertoire_id").cast(pl.String), pl.col(f"junctions_hd_le_{k}").alias("junctions")
        )
        reads = ds.query.hamming(queries, k, by="repertoire_id", weight_by="duplicate_count").select(
            "query", pl.col("repertoire_id").cast(pl.String), pl.col(f"reads_hd_le_{k}").alias("reads")
        )
        per_module = (
            junc.join(reads, on=["query", "repertoire_id"], how="full", coalesce=True)
            .join(seed_module, on="query")
            .group_by("repertoire_id", "module_id")
            .agg(
                n_seeds_hit=(pl.col("junctions").fill_null(0) > 0).sum().cast(pl.UInt32),
                n_junctions_hit=pl.col("junctions").fill_null(0).cast(pl.UInt64).sum(),
                total_duplicates_hit=pl.col("reads").fill_null(0).cast(pl.UInt64).sum(),
            )
        )

        modules = self.seeds.group_by("module_id").agg(n_seeds=pl.len().cast(pl.UInt32))
        long = (
            ds.repertoire_counts.select(pl.col("repertoire_id").cast(pl.String))
            .join(modules, how="cross")
            .join(per_module, on=["repertoire_id", "module_id"], how="left")
            .with_columns(pl.col("n_seeds_hit", "n_junctions_hit", "total_duplicates_hit").fill_null(0))
            .sort("repertoire_id", pl.col("module_id").cast(pl.Enum(self.module_order)))
        )
        wide = (
            long.pivot(on="module_id", index="repertoire_id", values="n_junctions_hit")
            .select(["repertoire_id", *self.module_order])
        )
        out(self.module_hits).write(long)
        out(self.module_hits_wide).write(wide)

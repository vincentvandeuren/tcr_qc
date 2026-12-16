from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional
import glob
import math
import tempfile
import warnings
import numpy as np
import polars as pl
from scipy.optimize import minimize
from .base import BaseOperation
from ..expressions import KNOWN_LOCI, extract_genes
from ..structure import Artifact, Format, Store, safe_repertoire_name
from tqdm import tqdm

@dataclass
class OverlapAnalyzer(BaseOperation):
    name = "overlap_analyzer"
    version = "0.3"
    description = (
        "Analyzes the overlap between repertoires: shared top-N clonotypes with the correlation of their "
        "frequencies, and (all_clones) the number of shared clonotypes over ALL passing clonotypes "
        "against the independence baseline k*N1*N2, scored as a z-score to flag contamination."
    )
    supported_loci = KNOWN_LOCI

    heads            = Artifact("heads", Format.PARQUET_DIR)
    overlap_table    = Artifact("overlap_table.parquet", Format.PARQUET)
    overlap_overview = Artifact("overlap_overview.parquet", Format.PARQUET)

    top_n: int = 250
    junction_col: Literal["junction", "junction_aa"] = "junction"
    threshold_sus_overlap: int = 40           # different patient, above this the overlap is suspicious
    threshold_sus_overlap_absence: int = 20   # same patient, below this the absence of overlap is suspicious

    # All-clones sharing vs N1*N2. A clonotype is the unique (v_call, junction_col, j_call) of a
    # repertoire's passing rows. Hashed once, partitioned into `n_buckets` by hash, and each
    # bucket is counted independently, so memory is bounded by a bucket, not by the dataset.
    all_clones: bool = True
    n_buckets: int = 128                      # more buckets = smaller per-bucket memory, more passes
    chunk_files: int = 50                     # repertoires hashed per write; bounds the writer's memory
    z_threshold: float = 5.0                  # different patient, z above this flags contamination
    z_clip: float = 3.5                       # robust baseline fit drops pairs above this z and refits
    tmp_dir: Optional[str] = None             # where the hashed buckets live (~10 bytes per clonotype)

    def _run(self, ds, out: Store) -> None:

        head_dir = out(self.heads).clear()

        reps = []   # (repertoire_id, passing-rows LazyFrame), reused by the all-clones stage
        for repertoire_id, df in ds.iter_repertoires(progress_bar=True, progress_desc="Collecting heads"):
            reps.append((repertoire_id, df))
            repertoire_id_safe = safe_repertoire_name(repertoire_id)
            df.head(self.top_n).with_columns(
                *extract_genes()
            ).sink_parquet(head_dir / f"{repertoire_id_safe}.parquet")

        _heads_tab_tmp = tempfile.TemporaryDirectory()   # ephemeral scratch, not a recorded output
        heads_tab_dir = Path(_heads_tab_tmp.name)

        jcol = self._effective_junction_col(reps)

        pl.scan_parquet(head_dir).select(["v_gene", "j_gene", jcol, "repertoire_id"]).sink_parquet(
            pl.PartitionBy(heads_tab_dir, key=["v_gene", "j_gene"])
        )
    
        total_dirs = sum(1 for _ in heads_tab_dir.glob("*/*"))
        progress_bar = tqdm(total=total_dirs, desc="Finding shared clones")
        shared_clns_list = []
        for v in heads_tab_dir.iterdir():
            for j in v.iterdir():
                shared_clns = pl.scan_parquet(j).group_by(["v_gene", "j_gene", jcol]).agg(
                    pl.len().alias("count")
                ).filter(pl.col("count") > 1).collect(engine="streaming")
                shared_clns_list.append(shared_clns)
                progress_bar.update(1)
        _heads_tab_tmp.cleanup()

        shared_clns_list = pl.concat(shared_clns_list).sort("count", descending=True).with_row_index("clone_id")
        overlap = pl.scan_parquet(
            head_dir
        ).join(
            shared_clns_list.lazy(),
            on= ["v_gene", "j_gene", jcol],
            how="inner"
        )
        overlap = overlap.join(
            overlap, on="clone_id", how="inner"
        ).filter(
            pl.col("repertoire_id") < pl.col("repertoire_id_right")
        ).group_by(["repertoire_id", "repertoire_id_right"]).agg(
            pl.len().alias("n_overlap"),
            pl.corr(pl.col("duplicate_count"), pl.col("duplicate_count_right"), method="pearson").fill_nan(0).alias("pearson_corr"),
            pl.corr(pl.col("duplicate_count"), pl.col("duplicate_count_right"), method="spearman").fill_nan(0).alias("spearman_corr"),
        ).collect(engine="streaming")

        # Counts are the locus's own (which repertoires are even here); patient_id is not.
        o = (ds.repertoire_counts.select(["repertoire_id", "n_filtered_clonotypes"])
               .join(ds.repertoire_meta.select(["repertoire_id", "patient_id"]), on="repertoire_id")
               .with_columns(join=pl.lit(True)))

        overlap_table = o.join(o, on="join", how="full").filter(pl.col("repertoire_id") < pl.col("repertoire_id_right")).drop(["join", "join_right"]).join(
            overlap, on=["repertoire_id", "repertoire_id_right"], how="left"
        ).with_columns(
            pl.col("n_overlap").fill_null(0),
            pl.col("pearson_corr").fill_null(0),
            pl.col("spearman_corr").fill_null(0),
            pl.col("patient_id").eq(pl.col("patient_id_right")).alias("same_patient")
        ).sort(
            "n_overlap", descending=True
        )

        baseline = None
        if self.all_clones:
            overlap_table, baseline = self._add_all_clone_sharing(overlap_table, reps, jcol)

        overlap_table = overlap_table.with_columns(
            flag_sus_overlap = (~pl.col("same_patient")).and_(pl.col("n_overlap")>self.threshold_sus_overlap),
            flag_sus_overlap_absence = pl.col("same_patient").and_(pl.col("n_overlap")<self.threshold_sus_overlap_absence)
        )

        out(self.overlap_table).write(overlap_table)
        overview = overlap_table.select(
            pl.len().alias("total_pairs"),
            pl.col("flag_sus_overlap").sum().alias("sus_overlap"),
            pl.col("flag_sus_overlap_absence").sum().alias("sus_overlap_absence")
        ).with_columns(
            n_repertoires=o.height
        )
        if baseline is not None:
            overview = overview.with_columns(
                sus_contamination=pl.lit(int(overlap_table["flag_contamination"].sum())),
                **{f"baseline_{k}": pl.lit(v) for k, v in baseline.items()},
            )
        out(self.overlap_overview).write(overview)

    def _effective_junction_col(self, reps: list, n_probe: int = 20) -> str:
        """`junction_col`, unless the dataset has no nucleotide junctions at all (AA-only datasets).

        Probes up to `n_probe` evenly spaced repertoires; a dataset without NT data has the column
        null throughout, so a sample is enough. Falls back to `junction_aa` with a warning, because
        keying on an all-null column silently yields zero clonotypes and a NaN baseline.
        """
        if self.junction_col != "junction" or not reps:
            return self.junction_col
        step = max(1, len(reps) // n_probe)
        probe = reps[::step][:n_probe]
        has_nt = pl.concat([df.select(pl.col("junction").is_not_null().any()) for _, df in probe]).collect()["junction"].any()
        if has_nt:
            return "junction"
        warnings.warn("overlap: 'junction' is null in every probed repertoire (no nucleotide data); "
                      "using 'junction_aa' for this run")
        return "junction_aa"

    # ------------------------------------------------------------------ all-clones sharing

    def _add_all_clone_sharing(self, table: pl.DataFrame, reps: list, jcol: str) -> tuple[pl.DataFrame, dict]:
        """Join all-clones sharing and its N1*N2 z-score onto the pair table."""
        ids, shared, n_unique = self._count_shared(reps, jcol)
        n = len(ids)
        ia, ib = np.triu_indices(n, 1)     # ids are sorted, so (a, b) matches repertoire_id < repertoire_id_right
        pairs = pl.DataFrame({
            "repertoire_id": ids[ia], "repertoire_id_right": ids[ib],
            "n_shared": shared[ia, ib],
            "n_unique_clonotypes": n_unique[ia], "n_unique_clonotypes_right": n_unique[ib],
        })
        table = table.join(pairs, on=["repertoire_id", "repertoire_id_right"], how="left")

        same = table["patient_id"].eq(table["patient_id_right"]).fill_null(False).to_numpy()
        sh = table["n_shared"].fill_null(0).to_numpy().astype(float)
        nn = (table["n_unique_clonotypes"].fill_null(0).cast(pl.Float64)
              * table["n_unique_clonotypes_right"].fill_null(0).cast(pl.Float64)).to_numpy()
        expected, z, baseline = _baseline_z(sh, nn, unrelated=~same, z_clip=self.z_clip)
        table = table.with_columns(
            n_shared_expected=pl.Series(expected, nan_to_null=True),
            shared_ratio=pl.Series(sh / np.where(expected > 0, expected, np.nan), nan_to_null=True),
            z_shared=pl.Series(z, nan_to_null=True),    # NaN would compare greater than any threshold
        ).with_columns(
            flag_contamination=(~pl.col("patient_id").eq(pl.col("patient_id_right")))
                               & (pl.col("z_shared") > self.z_threshold),
        ).with_columns(pl.col("flag_contamination").fill_null(False))
        return table, baseline

    def _count_shared(self, reps: list, jcol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Shared-clonotype matrix over all passing clonotypes.

        Hash (v_call, junction, j_call) -> (h, repertoire) once, partition by h % n_buckets on
        disk, then per bucket: drop hashes seen in one repertoire, self-join the rest on h and
        count pairs. Returns (sorted ids, upper-triangular int32 matrix, unique clonotypes/rep).
        """
        reps = sorted(reps, key=lambda x: x[0])
        ids = np.array([r for r, _ in reps], dtype=object)
        n = len(reps)
        rdtype = pl.UInt16 if n < 2**16 else pl.UInt32
        cols = ["v_call", jcol, "j_call"]
        shared = np.zeros((n, n), dtype=np.int32)   # n**2 * 4 bytes: 33 MB at 2.9k repertoires
        n_unique = np.zeros(n, dtype=np.int64)

        with tempfile.TemporaryDirectory(dir=self.tmp_dir) as tmp:
            n_chunks = math.ceil(n / self.chunk_files)
            for k in tqdm(range(n_chunks), desc="Hashing clonotypes"):
                lo = k * self.chunk_files
                pl.concat([
                    df.drop_nulls(cols)
                      .select(pl.struct(cols).hash(seed=1).alias("h"), pl.lit(i, dtype=rdtype).alias("r"))
                      .unique()
                    for i, (_, df) in enumerate(reps[lo:lo + self.chunk_files], start=lo)
                ]).with_columns(
                    (pl.col("h") % self.n_buckets).cast(pl.UInt16).alias("b")
                ).sink_parquet(pl.PartitionBy(f"{tmp}/c{k}", key="b", include_key=False))

            for b in tqdm(range(self.n_buckets), desc="Counting shared clonotypes"):
                files = glob.glob(f"{glob.escape(tmp)}/c*/b={b}/*.parquet")
                if not files:
                    continue
                lf = pl.scan_parquet(files)
                per_rep = lf.group_by("r").len().collect(engine="streaming")
                n_unique[per_rep["r"].to_numpy()] += per_rep["len"].to_numpy()
                multi = lf.group_by("h").agg(pl.len().alias("m")).filter(pl.col("m") > 1).select("h")
                lf = lf.join(multi, on="h", how="semi")
                res = lf.join(lf, on="h").filter(pl.col("r") < pl.col("r_right")).group_by(
                    "r", "r_right").agg(pl.len().alias("shared")).collect(engine="streaming")
                # (r, r_right) is unique within a bucket, so plain fancy-index += is exact
                shared[res["r"].to_numpy(), res["r_right"].to_numpy()] += res["shared"].to_numpy().astype(np.int32)
        return ids, shared, n_unique


_MIN_FIT_PAIRS = 30


def _baseline_z(shared: np.ndarray, nn: np.ndarray, unrelated: np.ndarray, z_clip: float):
    """Expected sharing k*N1*N2 and a z-score per pair; baseline fitted on `unrelated` pairs only.

    k is the ratio of sums over unrelated pairs. The scatter of log10(observed/expected) around
    its median is modelled as variance a/E + b^2 (Poisson noise that shrinks with E, plus a
    per-pair floor), fitted by Gaussian likelihood and refit after clipping pairs above `z_clip`
    so that contaminated pairs do not widen the band they are judged against.
    """
    nan = np.full(len(shared), np.nan)
    if unrelated.sum() < _MIN_FIT_PAIRS or nn[unrelated].sum() == 0:
        warnings.warn("overlap baseline: too few unrelated pairs to fit; z_shared is NaN")
        return nan, nan, {"k": np.nan, "mu": np.nan, "a": np.nan, "b": np.nan}
    k = shared[unrelated].sum() / nn[unrelated].sum()
    expected = k * nn
    fit = unrelated & (expected > 0.5)
    if fit.sum() < _MIN_FIT_PAIRS:
        warnings.warn("overlap baseline: too few unrelated pairs with expected sharing > 0.5; z_shared is NaN")
        return expected, nan, {"k": float(k), "mu": np.nan, "a": np.nan, "b": np.nan}
    lr_all = np.log10((shared + 0.5) / np.where(expected > 0, expected, np.nan))
    lr, e = lr_all[fit], expected[fit]
    keep = np.ones(len(lr), dtype=bool)
    mu = float(np.median(lr))
    # Start from the data's own robust scatter, not a fixed guess: a start far from the optimum on a
    # summed likelihood gives a gradient in the 10^4-10^5 range, and the first step overflows exp().
    sigma = max(1.4826 * float(np.median(np.abs(lr - mu))), 1e-3)
    x = np.log([sigma ** 2 * float(np.median(e)), sigma])
    a, b = np.exp(x)
    for _ in range(5):
        def nll(p, keep=keep):
            a_, b_ = np.exp(p)
            s2 = a_ / e[keep] + b_ ** 2
            return 0.5 * np.mean(np.log(s2) + (lr[keep] - np.median(lr[keep])) ** 2 / s2)
        # bounded (exp cannot overflow) and on the mean (gradient does not scale with the pair count)
        res = minimize(nll, x, method="L-BFGS-B", bounds=[(-20, 12), (-12, 3)])
        if not (res.success and np.all(np.isfinite(res.x))):
            warnings.warn(f"overlap baseline: noise-model fit did not converge ({res.message}); z_shared is NaN")
            return expected, nan, {"k": float(k), "mu": mu, "a": np.nan, "b": np.nan}
        x = res.x
        a, b = np.exp(x)
        mu = float(np.median(lr[keep]))
        keep = (lr - mu) / np.sqrt(a / e + b ** 2) < z_clip
        if keep.sum() < _MIN_FIT_PAIRS:
            break
    z = (lr_all - mu) / np.sqrt(a / np.where(expected > 0, expected, np.nan) + b ** 2)
    return expected, z, {"k": float(k), "mu": mu, "a": float(a), "b": float(b)}

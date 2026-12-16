"""Reference points from `_determine_reference_points` and the V(D)J features built on them."""
import polars as pl
import pytest

from tcr_io.expressions import _determine_reference_points

# IMGT junction parts from tcrio's reference (lowercase)
TRBV20_1 = "tgcagtgctagaga"
TRBV7_9 = "tgtgccagcagcttagc"
TRBJ1_1 = "tgaacactgaagctttcttt"
TRBJ2_1 = "ctcctacaatgagcagttcttc"


def refpoints(junction: str, v_call: str, j_call: str) -> dict | None:
    """Reference points of one junction as a dict, or None when no points were found."""
    out = (
        pl.DataFrame({"junction": [junction], "v_call": [v_call], "j_call": [j_call]})
        .select(_determine_reference_points(pl.col("junction"), pl.col("v_call"), pl.col("j_call")).alias("rp"))
        .to_series()
        .to_list()[0]
    )
    return None if out is None or out["v_end_trimmed"] is None else out


def test_exact_v_and_j_ends():
    rp = refpoints(TRBV20_1 + "ccc" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert (rp["v_end_trimmed"], rp["v_end"]) == (14, 14)
    assert (rp["j_begin_trimmed"], rp["j_begin"], rp["cdr3_end"]) == (17, 17, 37)


def test_v_end_crosses_a_mismatch_followed_by_matches():
    # TRBV7-9 with t->g at position 14: the three matching bases after it keep the alignment going
    rp = refpoints("tgtgccagcagctgagc" + "tat" + TRBJ2_1, "TRBV7-9*01", "TRBJ2-1*01")
    assert rp["v_end_trimmed"] == 17
    assert rp["j_begin_trimmed"] == 20


def test_p_nucleotides_extend_v_and_j():
    # "tc" continues V as the reverse complement of its end; "ca" precedes J the same way.
    # Trimmed points include P (MiXCR's VEndTrimmed/JBeginTrimmed); germline points do not.
    rp = refpoints(TRBV20_1 + "tc" + "gg" + "ca" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert (rp["v_end_trimmed"], rp["v_end"]) == (16, 14)
    assert (rp["j_begin_trimmed"], rp["j_begin"]) == (18, 20)


def test_unknown_gene_gives_no_points():
    assert refpoints(TRBV20_1 + "ccc" + TRBJ1_1, "TRBV99*01", "TRBJ1-1*01") is None


def test_v_and_j_with_no_insertion_between_them():
    # J's first base is missing and nothing lies between V and J: no room for P-nucleotides
    rp = refpoints(TRBV7_9 + TRBJ1_1[1:], "TRBV7-9*01", "TRBJ1-1*01")
    assert rp["v_end_trimmed"] == rp["j_begin_trimmed"] == 17


@pytest.mark.parametrize(
    ("n_region", "d_call", "d_trimmed", "d_germline"),
    [
        # TRBD2 covering the G/A at position 13: G is *01, A is *02
        ("c" + "actagcgggggg" + "tc", "TRBD2*01", (15, 27), (12, 28)),
        ("c" + "actagcgggagg" + "tc", "TRBD2*02", (15, 27), (12, 28)),
        # TRBD2 trimmed before the SNP fits both alleles
        ("c" + "actagcggg" + "tc", "TRBD2*01,TRBD2*02", (15, 24), (12, 28)),
        # "gggac" starts both D genes; positions come from the TRBD1 placement (fewest deletions)
        ("ct" + "gggac" + "cc", "TRBD1*01,TRBD2*01,TRBD2*02", (16, 21), (16, 28)),
        # full TRBD1 with two P-nucleotides at each end: the germline D lies inside the match
        ("a" + "cc" + "gggacagggggc" + "gc" + "tt", "TRBD1*01", (15, 31), (17, 29)),
    ],
)
def test_d_assignment(n_region, d_call, d_trimmed, d_germline):
    rp = refpoints(TRBV20_1 + n_region + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert rp["v_end_trimmed"] == 14
    assert rp["d_call"] == d_call
    assert (rp["d_begin_trimmed"], rp["d_end_trimmed"]) == d_trimmed
    assert (rp["d_begin"], rp["d_end"]) == d_germline


@pytest.mark.parametrize(
    "n_region",
    [
        "ttgggatt",  # longest D match is 4 nt ("ggga"), below the 5-nt minimum
        "agctagtc",  # matches only the reverse complement of TRBD2: an inverted D is not indexed
    ],
)
def test_no_d(n_region):
    rp = refpoints(TRBV7_9 + n_region + TRBJ1_1, "TRBV7-9*01", "TRBJ1-1*01")
    assert (rp["v_end_trimmed"], rp["j_begin_trimmed"]) == (17, 25)
    assert [rp[k] for k in ("d_begin_trimmed", "d_end_trimmed", "d_begin", "d_end", "d_call")] == [None] * 5



def test_d_may_not_have_more_p_nucleotides_than_germline_bases():
    # "tcccg" is 4 P-nucleotides before a single TRBD base: not a D
    rp = refpoints(TRBV20_1 + "a" + "tcccg" + "tt" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert rp["d_call"] is None and rp["d_begin_trimmed"] is None


def test_p_nucleotides_do_not_count_toward_the_d_minimum():
    # "cccggg": 3 palindromic bases before the first 3 bases of a TRB D gene. D is placed on
    # germline bases only, and 3 is below the 5-nt minimum: not a D
    rp = refpoints(TRBV20_1 + "a" + "cccggg" + "tt" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert rp["d_call"] is None and rp["d_begin_trimmed"] is None
    assert (rp["v_end_trimmed"], rp["j_begin_trimmed"]) == (14, 23)


def test_p_stops_at_the_first_mismatch():
    # palindrome of TRBV20-1's end reads "tctcta"; "tct" matches, "g" does not, and the "ta" after
    # it must not be counted even though it matches again
    rp = refpoints(TRBV20_1 + "tctgta" + "gg" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert (rp["v_end"], rp["v_end_trimmed"]) == (14, 17)


def test_p_mirrors_the_clonotype_bases_not_the_germline():
    # V carries a->c at position 11 (the alignment crosses it, so V is untrimmed). The clonotype
    # ends in "gcga", whose palindrome is "tcgc"; the germline end "gaga" would give "tctc"
    v_snp = TRBV20_1[:11] + "c" + TRBV20_1[12:]
    rp = refpoints(v_snp + "tcgc" + "gtt" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert (rp["v_end"], rp["v_end_trimmed"]) == (14, 18)


def test_no_p_on_a_trimmed_end():
    # V lost its last base; "ctc" mirrors the trimmed end but a trimmed end has no P-nucleotides
    rp = refpoints(TRBV20_1[:-1] + "ctc" + "gg" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert (rp["v_end"], rp["v_end_trimmed"]) == (14, 13)


def test_p_claims_from_both_sides_split_evenly_odd_base_left():
    # 4-nt insertion "ttca": V claims 1 ("t"), J claims all 4 (reverse complement of "tgaa").
    # Together 5 > 4: the 1 contested base goes to the left end -> V keeps 1, J keeps 3
    rp = refpoints(TRBV20_1 + "ttca" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert (rp["v_end"], rp["v_end_trimmed"]) == (14, 15)
    assert (rp["j_begin"], rp["j_begin_trimmed"]) == (18, 15)


def test_p_claims_from_both_sides_split_evenly():
    # 5-nt insertion "tctca": V claims 4 ("tctc"), J claims 3 ("tca"). 2 bases contested, one each
    rp = refpoints(TRBV20_1 + "tctca" + TRBJ1_1, "TRBV20-1*01", "TRBJ1-1*01")
    assert (rp["v_end_trimmed"], rp["j_begin_trimmed"]) == (17, 17)


def _revcomp(s: str) -> str:
    return s[::-1].translate(str.maketrans("acgt", "tgca"))


def test_random_junctions_keep_points_ordered_and_p_exact():
    # Germline ends plus random insertions/deletions: points stay ordered, and every P stretch is
    # the exact reverse complement of the bases it mirrors
    import random

    rng = random.Random(0)
    rows = []
    for _ in range(3000):
        v = TRBV20_1[: len(TRBV20_1) - rng.randint(0, 3)]
        j = TRBJ1_1[rng.randint(0, 3):]
        ins = "".join(rng.choice("acgt") for _ in range(rng.randint(0, 14)))
        if rng.random() < 0.5:  # plant a palindrome on V and a D core to exercise both
            ins = _revcomp(v[-3:]) + ins[:4] + "gggacaggg" + ins[4:]
        rows.append(v + ins + j)
    out = (
        pl.DataFrame({"junction": rows, "v_call": "TRBV20-1*01", "j_call": "TRBJ1-1*01"})
        .with_columns(rp=_determine_reference_points(pl.col("junction"), pl.col("v_call"), pl.col("j_call")))
        .unnest("rp")
    )
    n_with_d = 0
    for r in out.iter_rows(named=True):
        jn = r["junction"]
        ve, vt, jb, jt = r["v_end"], r["v_end_trimmed"], r["j_begin"], r["j_begin_trimmed"]
        if r["d_call"] is not None:
            n_with_d += 1
            db, dt, de, et = r["d_begin"], r["d_begin_trimmed"], r["d_end"], r["d_end_trimmed"]
            assert vt <= dt <= et <= jt, r
            if db > dt:  # D 5' P
                assert jn[dt:db] == _revcomp(jn[db:db + (db - dt)]), r
            if et > de:  # D 3' P
                assert jn[de:et] == _revcomp(jn[de - (et - de):de]), r
        else:
            assert vt <= jt, r
        if vt > ve:
            assert jn[ve:vt] == _revcomp(jn[ve - (vt - ve):ve]), r
        if jb > jt:
            assert jn[jt:jb] == _revcomp(jn[jb:jb + (jb - jt)]), r
    assert n_with_d > 500

def test_equally_good_d_matches_pool_their_alleles():
    # a *01-specific and a *02-specific 10-nt TRBD2 match with the same deletions: the call keeps
    # both alleles and the position of the first
    rp = refpoints(TRBV7_9 + "t" + "actagcgggg" + "t" + "actagcggga" + "t" + TRBJ1_1, "TRBV7-9*01", "TRBJ1-1*01")
    assert rp["d_call"] == "TRBD2*01,TRBD2*02"
    assert (rp["d_begin_trimmed"], rp["d_end_trimmed"]) == (18, 28)


def test_no_d_search_outside_trb():
    # TRAV1-2/TRAJ33 junction whose N region holds a TRBD2 core
    rp = refpoints("tgtgctgtgagaga" + "ggggactagcgg" + "tggatagcaactatcagttaatctgg", "TRAV1-2*01", "TRAJ33*01")
    assert (rp["v_end_trimmed"], rp["j_begin_trimmed"]) == (14, 26)
    assert rp["d_call"] is None and rp["d_begin_trimmed"] is None


def test_overlapping_v_and_j_leave_no_room_for_d():
    rp = refpoints(TRBV7_9 + TRBJ1_1[1:], "TRBV7-9*01", "TRBJ1-1*01")
    assert rp["v_end_trimmed"] == rp["j_begin_trimmed"] == 17
    assert rp["d_call"] is None and rp["d_begin"] is None


def test_germline_points_can_lie_outside_the_junction():
    # 12-nt junction: the germline J start falls 8 nt before the junction, the V end after it
    rp = refpoints("tgtgccagcttt", "TRBV7-9*01", "TRBJ1-1*01")
    assert (rp["v_end_trimmed"], rp["j_begin_trimmed"]) == (8, 8)
    assert (rp["v_end"], rp["j_begin"], rp["cdr3_end"]) == (17, -8, 12)


def test_output_types():
    schema = (
        pl.DataFrame({"junction": [TRBV20_1 + "ccc" + TRBJ1_1], "v_call": ["TRBV20-1*01"], "j_call": ["TRBJ1-1*01"]})
        .select(_determine_reference_points(pl.col("junction"), pl.col("v_call"), pl.col("j_call")).alias("rp"))
        .unnest("rp")
        .schema
    )
    assert dict(schema) == {
        "v_end_trimmed": pl.UInt32, "d_begin_trimmed": pl.UInt32, "d_end_trimmed": pl.UInt32,
        "j_begin_trimmed": pl.UInt32, "v_end": pl.Int32, "d_begin": pl.Int32, "d_end": pl.Int32,
        "j_begin": pl.Int32, "cdr3_end": pl.UInt32, "d_call": pl.String,
    }


from tcr_io.operations.vdj_statistics import determine_trim_features  # noqa: E402


def test_trim_features_split_deletions_p_and_insertions():
    df = pl.DataFrame({
        "junction": [
            TRBV20_1 + "tc" + "gg" + "ca" + TRBJ1_1,                         # 2 P after V, 2 P before J, no D
            TRBV20_1 + "a" + "cc" + "gggacagggggc" + "gc" + "tt" + TRBJ1_1,  # full TRBD1, 2 P at each end
            TRBV20_1 + "c" + "actagcgggggg" + "tc" + TRBJ1_1,               # TRBD2*01, 3 + 1 D bases deleted
            TRBV20_1 + "ccc" + TRBJ1_1,                                      # unknown V below: no points
        ],
        "v_call": ["TRBV20-1*01"] * 3 + ["TRBV99*01"],
        "j_call": ["TRBJ1-1*01"] * 4,
    })
    out = determine_trim_features(df.lazy()).collect().row(0, named=True)
    features = [
        "n_v_trim", "n_v_p", "n_d5_trim", "n_d5_p", "n_d3_trim", "n_d3_p", "n_j_trim", "n_j_p",
        "n_vd_ins", "n_dj_ins", "n_vj_ins", "n_trims", "n_p", "n_ins",
    ]
    assert {k: out[f"{k}_sum"] for k in features} == {
        "n_v_trim": 0, "n_v_p": 2, "n_d5_trim": 3, "n_d5_p": 2, "n_d3_trim": 1, "n_d3_p": 2,
        "n_j_trim": 0, "n_j_p": 2, "n_vd_ins": 2, "n_dj_ins": 4, "n_vj_ins": 2,
        "n_trims": 4, "n_p": 8, "n_ins": 8,
    }
    # the unknown-V row is left out, not counted as zero insertions
    assert out["n_ins_mean"] == pytest.approx(8 / 3)
    # D features describe only the two clones with a D
    assert out["n_d5_trim_mean"] == pytest.approx(1.5)

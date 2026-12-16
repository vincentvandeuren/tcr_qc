use crate::d_segment::find_best_d_segment;
use crate::genes_imgt::{Organism, TcrChain, IMGT_REF};

// MiXCR's V/J alignment scores (KAligner2 defaults)
const MATCH: i32 = 10;
const MISMATCH: i32 = -19;

fn complement(b: u8) -> u8 {
    match b {
        b'a' => b't',
        b't' => b'a',
        b'c' => b'g',
        b'g' => b'c',
        other => other,
    }
}

/// Length of the best-scoring ungapped prefix of `query` against `reference` (the first maximum),
/// so an isolated mismatch (a SNP or sequencing error) is crossed when enough matches follow it.
/// None if nothing scores.
fn best_prefix_len(query: impl Iterator<Item = u8>, reference: impl Iterator<Item = u8>) -> Option<usize> {
    let (mut score, mut best, mut best_len) = (0, 0, 0);
    for (i, (q, r)) in query.zip(reference).enumerate() {
        score += if q == r { MATCH } else { MISMATCH };
        if score > best {
            best = score;
            best_len = i + 1;
        }
    }
    (best_len > 0).then_some(best_len)
}

/// Exact P-stretch at a segment end: the number of bases, read outwards from the end, that are the
/// reverse complement of the segment's own bases (as they appear in the junction) read inwards
/// from the same end. Stops at the first mismatch, at `limit`, or when the segment runs out.
fn p_len<'a>(outward: impl Iterator<Item = &'a u8>, inward: impl Iterator<Item = &'a u8>, limit: usize) -> usize {
    outward
        .zip(inward)
        .take(limit)
        .take_while(|(o, i)| **o == complement(**i))
        .count()
}

/// Shares one insertion of `len` bases between the P claims of its left (`a`) and right (`b`)
/// end. Each claim is at most `len`; when together they exceed it, the contested bases are split
/// evenly, an odd one going to the left end.
fn split_claims(a: usize, b: usize, len: usize) -> (usize, usize) {
    if a + b <= len {
        return (a, b);
    }
    let contested = a + b - len;
    (a - contested + contested.div_ceil(2), b - contested + contested / 2)
}

/// Positions in the junction, following MiXCR's reference points: trimmed points include
/// P-nucleotides, so they can lie past the germline points (`VPSegment = {VEnd:VEndTrimmed}`);
/// germline points (`v_end`, `d_begin`, `d_end`, `j_begin`) can lie outside the junction.
/// D fields are `None` without a D.
pub struct ReferencePoints {
    pub v_end_trimmed: usize,
    pub d_begin_trimmed: Option<usize>,
    pub d_end_trimmed: Option<usize>,
    pub j_begin_trimmed: usize,
    pub v_end: isize,
    pub d_begin: Option<isize>,
    pub d_end: Option<isize>,
    pub j_begin: isize,
    pub cdr3_end: usize,
    /// AIRR d_call: the D alleles the match fits, sorted, comma-separated
    pub d_call: Option<&'static str>,
}

/// 1. V and J are placed on germline bases (scored, so SNPs are crossed); overlapping V and J meet
///    at the midpoint. 2. For TRB, D is placed in between on exact germline substrings.
/// 3. P-nucleotides are annotated on untrimmed ends only: the exact reverse complement of the
///    clonotype's own end bases, up to the first mismatch and within the insertion; claims from
///    both ends of one insertion are split evenly. 4. Trimmed points move outwards by their P.
pub fn determine_reference_points(organism: Organism, junction: &str, v_call: &str, j_call: &str) -> Option<ReferencePoints> {
    let v = IMGT_REF.get(&organism)?.get(v_call)?;
    let j = IMGT_REF.get(&organism)?.get(j_call)?;
    let seq = junction.as_bytes();
    let v_ref = v.cdr3_sequence_nt.as_bytes();
    let j_ref = j.cdr3_sequence_nt.as_bytes();

    let v_end_g = best_prefix_len(seq.iter().copied(), v_ref.iter().copied())?;
    let j_begin_g = seq.len() - best_prefix_len(seq.iter().rev().copied(), j_ref.iter().rev().copied())?;

    // edge case: if V and J overlap, decide on a middle point
    let (v_end_g, j_begin_g) = if v_end_g > j_begin_g {
        let middle = (v_end_g + j_begin_g) / 2;
        (middle, middle)
    } else {
        (v_end_g, j_begin_g)
    };

    let cdr3_end = seq.len();
    let v_end = v_ref.len() as isize;
    let j_begin = cdr3_end as isize - j_ref.len() as isize;
    let v_untrimmed = v_end_g == v_ref.len();
    let j_untrimmed = cdr3_end - j_begin_g == j_ref.len();

    // P claims, each limited by its insertion
    let v_p = |limit: usize| if v_untrimmed { p_len(seq[v_end_g..].iter(), seq[..v_end_g].iter().rev(), limit) } else { 0 };
    let j_p = |limit: usize| if j_untrimmed { p_len(seq[..j_begin_g].iter().rev(), seq[j_begin_g..].iter(), limit) } else { 0 };

    let d = match v.chain {
        TcrChain::TRB => find_best_d_segment(organism, &junction[v_end_g..j_begin_g]),
        _ => None,
    };

    match d {
        Some(d) => {
            let d_begin_g = v_end_g + d.start;
            let d_end_g = d_begin_g + d.entry.length as usize;
            let (vd_len, dj_len) = (d_begin_g - v_end_g, j_begin_g - d_end_g);
            let d5_p = if d.entry.n_d0 == 0 { p_len(seq[..d_begin_g].iter().rev(), seq[d_begin_g..d_end_g].iter(), vd_len) } else { 0 };
            let d3_p = if d.entry.n_d1 == 0 { p_len(seq[d_end_g..].iter(), seq[d_begin_g..d_end_g].iter().rev(), dj_len) } else { 0 };
            let (v_p, d5_p) = split_claims(v_p(vd_len), d5_p, vd_len);
            let (d3_p, j_p) = split_claims(d3_p, j_p(dj_len), dj_len);
            Some(ReferencePoints {
                v_end_trimmed: v_end_g + v_p,
                d_begin_trimmed: Some(d_begin_g - d5_p),
                d_end_trimmed: Some(d_end_g + d3_p),
                j_begin_trimmed: j_begin_g - j_p,
                v_end,
                d_begin: Some(d_begin_g as isize - d.entry.n_d0 as isize),
                d_end: Some(d_end_g as isize + d.entry.n_d1 as isize),
                j_begin,
                cdr3_end,
                d_call: Some(d.d_call),
            })
        }
        None => {
            let vj_len = j_begin_g - v_end_g;
            let (v_p, j_p) = split_claims(v_p(vj_len), j_p(vj_len), vj_len);
            Some(ReferencePoints {
                v_end_trimmed: v_end_g + v_p,
                d_begin_trimmed: None,
                d_end_trimmed: None,
                j_begin_trimmed: j_begin_g - j_p,
                v_end,
                d_begin: None,
                d_end: None,
                j_begin,
                cdr3_end,
                d_call: None,
            })
        }
    }
}

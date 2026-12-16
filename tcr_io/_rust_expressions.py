from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import polars as pl
from polars.plugins import register_plugin_function

from tcr_io._internal import __version__ as __version__

if TYPE_CHECKING:
    from tcr_io.typing import IntoExprColumn

LIB = Path(__file__).parent

# https://marcogorelli.github.io/polars-plugins-tutorial/


def _determine_reference_points(junction: pl.Expr, v_call: pl.Expr, j_call: pl.Expr, organism:str="human") -> pl.Expr:
    """
    Determines the reference points in a junction (lowercase nucleotides). Struct fields:
    - v_end_trimmed: UInt32, end of V in the junction, P-nucleotides included
    - d_begin_trimmed: UInt32, start of D in the junction, P included; null without D
    - d_end_trimmed: UInt32, end of D in the junction, P included; null without D
    - j_begin_trimmed: UInt32, start of J in the junction, P included
    - v_end: Int32, where the untrimmed germline V would end
    - d_begin: Int32, where the untrimmed germline D would start; null without D
    - d_end: Int32, where the untrimmed germline D would end; null without D
    - j_begin: Int32, where the untrimmed germline J would start (negative before the junction)
    - cdr3_end: UInt32, junction length
    - d_call: String, AIRR-style D call (alleles sorted, comma-separated); null without D
    Points follow MiXCR's reference points (VEnd/VEndTrimmed, ...). V and J are placed on germline
    bases (scored, so a SNP is crossed); D (TRB only) on exact germline substrings of >= 5 nt.
    P-nucleotides are then annotated on untrimmed ends only: the exact reverse complement of the
    clonotype's own end bases, up to the first mismatch and within the insertion, split evenly
    (odd base to the left end) when both ends of one insertion claim the same bases. Trimmed
    points move outwards by their P, so per end germline minus trimmed is the number of deletions
    when positive and of P-nucleotides when negative. Points are always ordered:
    v_end_trimmed <= d_begin_trimmed <= d_end_trimmed <= j_begin_trimmed.
    All fields are null when a gene is unknown or an input is null.
    organism: human or mouse
    """
    return register_plugin_function(
        args=[junction, v_call, j_call],
        plugin_path=LIB,
        function_name="determine_reference_points_polars",
        is_elementwise=True,
        kwargs={"organism": organism},
    )

def _trim_nucleotide_to_cdr3(junction:pl.Expr, junction_aa:pl.Expr) -> pl.Expr:
    """
    Trims the nucleotide sequence to the CDR3 region based on the junction amino acid sequence.
    In the case where the junction_nt length is already equal to the junction_aa length * 3, it assumes it is already trimmed.
    Will return null if the junction_aa is not found in the translated junction sequence
    The output is in lowercase.
    """
    return register_plugin_function(
        args=[junction, junction_aa],
        plugin_path=LIB,
        function_name="trim_junction_to_cdr3_polars",
        is_elementwise=True,
    )

def _translate(seq:pl.Expr) -> pl.Expr:
    """
    Translates a nucleotide sequence to amino acids, reading in frame 0.
    Input is case-insensitive; the output is uppercase and keeps the input column's name.
    A trailing 1-2 nucleotide remainder is dropped, so the output is len(seq) // 3 residues.
    Any codon containing a character other than ACGT (e.g. N) becomes "X"; stop codons become "*".
    Null in, null out.
    """
    return register_plugin_function(
        args=[seq],
        plugin_path=LIB,
        function_name="translate_polars",
        is_elementwise=True,
    )

def _map_gene_alias(gene:pl.Expr, split_on_character: str) -> pl.Expr:
    """
    Maps a gene name to its canonical name based on the GENE_ALIASES mapping.
    If the gene name is not found in the mapping, it returns the original gene name.
    """
    return register_plugin_function(
        args=[gene],
        plugin_path=LIB,
        function_name="gene_to_imgt_canonical",
        is_elementwise=True,
        kwargs={"split_on_character": split_on_character},
    )

def _is_functional_tcr(v_call:pl.Expr, j_call:pl.Expr, organism:str="human") -> pl.Expr:
    """
    """
    return register_plugin_function(
        args=[v_call, j_call],
        plugin_path=LIB,
        function_name="is_functional_tcr",
        is_elementwise=True,
        kwargs={"organism": organism},
    )
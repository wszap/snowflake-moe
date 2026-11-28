"""Coarse-grained, resource-coupled gene expression reactions.

One model unit represents a conserved polymer building block rather than a
specific macromolecule.  This keeps the first executable model auditable while
making the missing sequence-level resolution explicit.
"""
from __future__ import annotations

from .reaction import FirstOrderAmountLaw, MultiSubstrateSaturationLaw, Reaction
from .state import pool


def transcription(vmax_fmol_s: float = 2e-8) -> Reaction:
    return Reaction(
        "transcription",
        {pool("cytosol", "nucleotide"): -1.0,
         pool("cytosol", "mRNA_unit"): 1.0},
        MultiSubstrateSaturationLaw({
            pool("cytosol", "DNA_unit"): "km_dna_mM",
            pool("cytosol", "nucleotide"): "km_nt_mM",
        }),
        {"vmax_fmol_s": vmax_fmol_s,
         "km_dna_mM": 0.001, "km_nt_mM": 0.1},
        notes="DNA-catalysed coarse transcription",
    )


def mrna_decay(k_per_s: float = 2e-3) -> Reaction:
    source = pool("cytosol", "mRNA_unit")
    return Reaction(
        "mrna_decay",
        {source: -1.0, pool("cytosol", "nucleotide"): 1.0},
        FirstOrderAmountLaw(source), {"k_per_s": k_per_s},
        notes="recycles coarse nucleotide units",
    )


def translation(vmax_fmol_s: float = 1e-7) -> Reaction:
    return Reaction(
        "translation",
        {
            pool("cytosol", "amino_acid"): -1.0,
            pool("cytosol", "ATP"): -1.0,
            pool("cytosol", "protein_unit"): 1.0,
            pool("cytosol", "ADP"): 1.0,
            pool("cytosol", "Pi"): 1.0,
        },
        MultiSubstrateSaturationLaw({
            pool("cytosol", "mRNA_unit"): "km_mrna_mM",
            pool("cytosol", "amino_acid"): "km_aa_mM",
            pool("cytosol", "ATP"): "km_atp_mM",
        }),
        {"vmax_fmol_s": vmax_fmol_s, "km_mrna_mM": 0.001,
         "km_aa_mM": 0.1, "km_atp_mM": 0.2},
        notes="mRNA-catalysed coarse translation with explicit ATP cost",
    )


def protein_decay(k_per_s: float = 1e-5) -> Reaction:
    source = pool("cytosol", "protein_unit")
    return Reaction(
        "protein_decay",
        {source: -1.0, pool("cytosol", "amino_acid"): 1.0},
        FirstOrderAmountLaw(source), {"k_per_s": k_per_s},
        notes="coarse proteolysis and amino-acid recycling",
    )


def dna_replication(vmax_fmol_s: float = 5e-9) -> Reaction:
    return Reaction(
        "dna_replication",
        {pool("cytosol", "dNTP"): -1.0,
         pool("cytosol", "DNA_unit"): 1.0},
        MultiSubstrateSaturationLaw({
            pool("cytosol", "DNA_unit"): "km_dna_mM",
            pool("cytosol", "dNTP"): "km_dntp_mM",
        }),
        {"vmax_fmol_s": vmax_fmol_s,
         "km_dna_mM": 0.001, "km_dntp_mM": 0.05},
        notes="template-dependent coarse DNA replication",
    )

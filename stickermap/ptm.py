"""PTM and modified-nucleotide codes.

CCD codes, parent residues and heavy-atom counts were checked against the
RCSB Chemical Component Dictionary (data.rcsb.org) when this file was written.
AF3 tokenises a modified residue per atom, so ``tokens`` is the heavy-atom
count minus the one atom lost on polymerisation (OXT for amino acids, OP3 for
nucleotides). It is only used to estimate job size for bucketing.
"""
from __future__ import annotations

# CCD code -> (parent one-letter residue, tokens when inside a chain)
PROTEIN_CCD = {
    "SEP": ("S", 10),  # phosphoserine
    "TPO": ("T", 11),  # phosphothreonine
    "PTR": ("Y", 16),  # phosphotyrosine
    "DA2": ("R", 13),  # asymmetric dimethylarginine (ADMA)
    "2MR": ("R", 13),  # symmetric dimethylarginine (SDMA)
    "NMM": ("R", 12),  # monomethylarginine (MMA)
    "CIR": ("R", 11),  # citrulline
    "ALY": ("K", 12),  # N6-acetyllysine
    "MLZ": ("K", 10),  # N6-methyllysine
    "MLY": ("K", 11),  # N6,N6-dimethyllysine
    "M3L": ("K", 12),  # N6,N6,N6-trimethyllysine
}
NA_CCD = {  # RNA only so far; add DNA codes (with DNA parents) as needed
    "6MZ": ("A", 23),  # N6-methyladenosine (m6A)
    "PSU": ("U", 20),  # pseudouridine
    "5MC": ("C", 21),  # 5-methylcytidine (m5C)
}
ALIASES = {
    "PS": "SEP", "PT": "TPO", "PY": "PTR", "ADMA": "DA2", "SDMA": "2MR", "MMA": "NMM",
    "CIT": "CIR", "KAC": "ALY", "KME1": "MLZ", "KME2": "MLY", "KME3": "M3L",
    "M6A": "6MZ", "PSI": "PSU", "M5C": "5MC",
}
# UniProt "Modified residue" description (text before the first ';') -> CCD code
UNIPROT_DESCRIPTIONS = {
    "phosphoserine": "SEP",
    "phosphothreonine": "TPO",
    "phosphotyrosine": "PTR",
    "asymmetric dimethylarginine": "DA2",
    "symmetric dimethylarginine": "2MR",
    "omega-n-methylarginine": "NMM",
    "citrulline": "CIR",
    "n6-acetyllysine": "ALY",
    "n6-methyllysine": "MLZ",
    "n6,n6-dimethyllysine": "MLY",
    "n6,n6,n6-trimethyllysine": "M3L",
}


def to_ccd(name: str) -> str:
    code = ALIASES.get(name.upper(), name.upper())
    if code not in PROTEIN_CCD and code not in NA_CCD:
        raise ValueError(f"Unknown modification '{name}'. Add it to stickermap/ptm.py.")
    return code


def from_uniprot(description: str) -> str | None:
    return UNIPROT_DESCRIPTIONS.get(description.split(";")[0].strip().lower())


def check_parent(code: str, residue: str, where: str) -> None:
    parent = (PROTEIN_CCD.get(code) or NA_CCD[code])[0]
    if residue != parent:
        raise ValueError(f"{where}: {code} modifies {parent}, but the sequence has {residue}.")


def extra_tokens(code: str) -> int:
    return (PROTEIN_CCD.get(code) or NA_CCD[code])[1] - 1


# Modifications that are isomers of each other: same chemical formula, so AF3
# tokenises them to the same count. A reader-vs-X / reader-vs-isomer comparison
# is therefore token-matched, the clean control for a PTM-discrimination claim.
# SDMA and ADMA are both C8H18N4O2 dimethylarginines (13 tokens); MMA is not.
_ISOMERS = {"2MR": "DA2", "DA2": "2MR"}


def isomeric(code: str) -> str | None:
    """The token-matched isomeric CCD (SDMA<->ADMA), or None if there is none."""
    return _ISOMERS.get(code)

"""Stage-0 priors and a benchmark from PTM_Pipeline ``site_interactions`` tables.

A ``<mark>_site_interactions_<version>.tsv`` (PTM_Pipeline, scripts/64) carries, per
modified site, the interaction evidence at that residue. Columns used here:

    site_id             <accession>:<residue><position> (the modified protein)
    partner_kind        protein | rna | dna | self | other
    partner_accession   the partner protein (reviewed UniProtKB accession)
    evidence_type       pdb_protein, predicted_interface, predicted_contact, ...
    source              PDBe-KB, ProtVar, AFDB, IntAct, CAPRI, ...
    score               pDockQ (ProtVar) or ipTM (AFDB) of a predicted complex
    counts_as_evidence  true on records that count as site-level evidence

Only ``partner_kind == protein`` rows become protein-protein priors. Observed
PDB interfaces (PDBe-KB) are the strongest; predicted interfaces (ProtVar/AFDB)
carry their own pDockQ/ipTM as the weight. Note that **predicted interfaces are
computed for methylarginine only** (scripts/64 docstring); for other marks the
table holds observed PDB interfaces and cell-based evidence but no pDockQ/ipTM.

Priors come out in the ``a, b, source, weight`` schema that
``combos.load_priors`` reads (weights combine by noisy-OR), so the file drops
straight into ``priors:`` in the config.
"""
from __future__ import annotations

import random

from .common import read_tsv

# fixed weights for evidence that carries no model score
_W_OBSERVED = 0.9   # a solved PDB interface (PDBe-KB): structure, not a model
_W_INTACT = 0.4     # IntAct binding region / mutation: interaction, not structural
_W_OTHER = 0.5      # any other protein-partner record that counts as evidence
_PREDICTED_SOURCES = {"ProtVar", "AFDB"}


def base_acc(acc: str) -> str:
    """UniProt accession without an isoform suffix (``Q13227-2`` -> ``Q13227``)."""
    return acc.split("-")[0] if acc else acc


def _as_list(paths) -> list[str]:
    return [paths] if isinstance(paths, str) else list(paths or [])


def _acc_index(entities: dict) -> dict[str, str]:
    """base accession -> entity name (first by name, so it is deterministic)."""
    idx: dict[str, str] = {}
    for name in sorted(entities):
        e = entities[name]
        if e.get("kind") == "protein" and e.get("uniprot"):
            idx.setdefault(base_acc(e["uniprot"]), name)
    return idx


def edge_weight(row: dict) -> float:
    """A 0-1 prior weight for one protein-partner record."""
    src, score = row.get("source", ""), row.get("score", "")
    if src in _PREDICTED_SOURCES and score not in ("", None):
        try:
            return max(0.0, min(1.0, float(score)))
        except ValueError:
            return _W_OTHER
    if row.get("evidence_type") == "pdb_protein":
        return _W_OBSERVED
    if src == "IntAct":
        return _W_INTACT
    return _W_OTHER


def _protein_edges(entities: dict, paths):
    """Yield (name_a, name_b, row) for protein-partner records whose site protein
    and partner are both entities in the screen (and are different entities)."""
    acc2name = _acc_index(entities)
    for path in _as_list(paths):
        for row in read_tsv(path):
            if row.get("partner_kind") != "protein":
                continue
            a = acc2name.get(base_acc(row.get("site_id", "").split(":", 1)[0]))
            b = acc2name.get(base_acc(row.get("partner_accession", "")))
            if a and b and a != b:
                yield a, b, row


def build_priors(entities: dict, paths) -> list[dict]:
    """Prior rows (a, b, source, weight, detail). One row per (pair, source): the
    strongest record of that source, so redundant PDB entries do not inflate the
    noisy-OR; different sources still combine."""
    best: dict[tuple, tuple] = {}
    for a, b, row in _protein_edges(entities, paths):
        if row.get("counts_as_evidence", "").strip().lower() != "true":
            continue
        key = (*sorted((a, b)), row.get("source", ""))
        w = edge_weight(row)
        if key not in best or w > best[key][0]:
            best[key] = (w, row.get("evidence_type", ""))
    return [{"a": a, "b": b, "source": f"site_interactions:{src}",
             "weight": f"{w:.3f}", "detail": et}
            for (a, b, src), (w, et) in sorted(best.items())]


def build_benchmark(entities: dict, paths, seed: int = 0, max_pairs: int = 200) -> list[dict]:
    """A positive/decoy benchmark for stage-1 threshold calibration.

    Positive: a pair with an observed PDB interface (structure-backed truth).
    Decoy: the same bait protein with a random other protein that has *no*
    interaction evidence to it anywhere in the table (a controlled negative).
    Both partners are screen entities, so ``bench-prepare`` can build them.
    """
    from .entities import screen_unit
    observed, any_edge = set(), set()
    for a, b, row in _protein_edges(entities, paths):
        pair = tuple(sorted((a, b)))
        any_edge.add(pair)
        if row.get("evidence_type") == "pdb_protein" \
                and row.get("counts_as_evidence", "").strip().lower() == "true":
            observed.add(pair)
    proteins = [n for n, e in entities.items() if e["kind"] == "protein"]
    rng = random.Random(seed)
    rows: list[dict] = []
    for i, (a, b) in enumerate(sorted(observed)[:max_pairs], 1):
        g = f"si{i}"
        ua, ub = str(screen_unit(a, entities[a])), str(screen_unit(b, entities[b]))
        rows.append({"label": "positive", "stage": "1", "group": g, "units": f"{ua};{ub}",
                     "note": "observed PDB interface (site_interactions)"})
        cands = [r for r in proteins if r not in (a, b) and tuple(sorted((a, r))) not in any_edge]
        if cands:
            r = rng.choice(sorted(cands))
            ur = str(screen_unit(r, entities[r]))
            rows.append({"label": "decoy", "stage": "1", "group": g, "units": f"{ua};{ur}",
                         "note": "same bait, no interaction evidence (assumed negative)"})
    return rows


BENCH_INPUT_COLS = ["label", "stage", "group", "units", "note"]

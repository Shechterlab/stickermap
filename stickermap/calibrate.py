"""A calibration set: pairs whose answer is already known, to read the screen by.

A co-folding confidence means nothing on its own. An ipTM of 0.6 on a pair nobody
has solved is only interpretable against the ipTM this same pipeline gives to pairs
that certainly do interact and pairs that almost certainly do not. So before any
unknown edge is screened, this builds that reference set out of the network itself:

* **positives** -- edges whose ``basis`` is ``observed``, i.e. a solved interface
  exists. Ground truth, from structure.
* **decoys** -- for each positive's bait, another protein with *no* edge to it
  anywhere in the network, of any basis. Not proof of non-interaction, but the
  best controlled negative the data supports.

Decoys are **length-matched** to the positive they replace. Co-folding confidence
varies with chain length, and the positives (solved complexes) skew toward
well-behaved, often shorter and more ordered proteins, so an unmatched decoy set
would measure length as much as interaction. Each decoy records the positive it
stands in for, so the pairing can be checked or undone.

Output is Boltz-2 YAML, one file per job, plus a manifest. Boltz-2 rather than AF3
because its code and weights are both MIT -- no access agreement -- and it emits
ipTM, pTM, per-chain-pair ipTM and full PAE, which is what the scorer already reads.
"""
from __future__ import annotations

import random
from pathlib import Path

MANIFEST_COLS = ["job", "label", "a", "b", "len_a", "len_b", "total_residues",
                 "matched_to", "basis", "source", "evidence_type", "sites", "note"]

# A decoy's partner must be within this fraction of the length of the partner it
# replaces, so the comparison is not secretly about chain length.
LENGTH_TOLERANCE = 0.25


def _pair(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def _job_name(label: str, a: str, b: str) -> str:
    return f"{label[:3]}_{a}_{b}".replace(":", "-").replace(" ", "-")


def known_pairs(edges: list[dict]) -> tuple[dict[tuple, dict], set[tuple]]:
    """(observed protein-protein pairs, every pair with an edge of any basis).

    The second set is what makes a decoy a decoy: a pair in it has *some* claim of
    interaction, however weak, so it cannot serve as a negative."""
    observed: dict[tuple, dict] = {}
    any_edge: set[tuple] = set()
    for e in edges:
        if e.get("edge_kind") != "protein-protein":
            continue
        key = _pair(e["a"], e["b"])
        any_edge.add(key)
        if e.get("basis") == "observed":
            prev = observed.get(key)
            if prev is None or float(e.get("weight") or 0) > float(prev.get("weight") or 0):
                observed[key] = e
    return observed, any_edge


def select_pairs(edges: list[dict], lengths: dict[str, int], n: int = 250,
                 seed: int = 0, max_residues: int = 1600,
                 tolerance: float = LENGTH_TOLERANCE) -> tuple[list[dict], list[str]]:
    """(rows, notes). Up to ``n`` positives, each with one length-matched decoy.

    A pair is skipped when either protein has no sequence, or when the two together
    exceed ``max_residues``: Boltz-2 runtime grows roughly with the square of total
    length, so a handful of very long pairs would cost more than the rest combined.
    """
    observed, any_edge = known_pairs(edges)
    proteins = sorted({p for p in lengths if lengths.get(p)})
    rng = random.Random(seed)
    rows, notes = [], []
    no_seq = skipped_long = 0

    usable = []
    for key, e in sorted(observed.items()):
        a, b = key
        if not (lengths.get(a) and lengths.get(b)):
            no_seq += 1
            continue
        if lengths[a] + lengths[b] > max_residues:
            skipped_long += 1
            continue
        usable.append((key, e))
    rng.shuffle(usable)

    used_decoys: set[tuple] = set()
    for key, e in usable[:n]:
        a, b = key
        rows.append({"job": _job_name("positive", a, b), "label": "positive",
                     "a": a, "b": b, "len_a": lengths[a], "len_b": lengths[b],
                     "total_residues": lengths[a] + lengths[b], "matched_to": "",
                     "basis": "observed", "source": e.get("source", ""),
                     "evidence_type": e.get("evidence_type", ""),
                     "sites": e.get("sites", ""),
                     "note": "solved interface in the release"})
        lo = lengths[b] * (1 - tolerance)
        hi = lengths[b] * (1 + tolerance)
        cands = [p for p in proteins
                 if p not in (a, b) and lo <= lengths[p] <= hi
                 and _pair(a, p) not in any_edge and _pair(a, p) not in used_decoys
                 and lengths[a] + lengths[p] <= max_residues]
        if not cands:
            notes.append(f"{a}-{b}: no length-matched decoy partner, positive kept unpaired")
            continue
        d = rng.choice(cands)
        used_decoys.add(_pair(a, d))
        rows.append({"job": _job_name("decoy", a, d), "label": "decoy",
                     "a": a, "b": d, "len_a": lengths[a], "len_b": lengths[d],
                     "total_residues": lengths[a] + lengths[d],
                     "matched_to": _job_name("positive", a, b), "basis": "",
                     "source": "", "evidence_type": "", "sites": "",
                     "note": f"no edge of any basis; length-matched to {b}"})
    if no_seq:
        notes.append(f"{no_seq} observed pair(s) skipped: no sequence for one or both proteins")
    if skipped_long:
        notes.append(f"{skipped_long} observed pair(s) skipped: over {max_residues} residues "
                     "(runtime grows with the square of length)")
    return rows, notes


# ---- Boltz-2 inputs -------------------------------------------------------------

def boltz_yaml(row: dict, sequences: dict[str, str],
               msa_paths: dict[str, str] | None = None) -> str:
    """One Boltz-2 input. An explicit ``msa:`` per chain where we have one, so the
    run is reproducible and nothing is sent to a public MSA server; chains without
    one are left for ``--use_msa_server`` to fill and are flagged in the manifest."""
    msa_paths = msa_paths or {}
    out = ["version: 1", "sequences:"]
    for chain, name in zip("AB", (row["a"], row["b"])):
        out += ["  - protein:", f"      id: {chain}",
                f"      sequence: {sequences[name]}"]
        if msa_paths.get(name):
            out.append(f"      msa: {msa_paths[name]}")
    return "\n".join(out) + "\n"


def write_inputs(rows: list[dict], sequences: dict[str, str], out_dir: Path,
                 msa_paths: dict[str, str] | None = None) -> int:
    """Write one YAML per pair. Returns how many chains have no precomputed MSA."""
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = 0
    for r in rows:
        (out_dir / f"{r['job']}.yaml").write_text(boltz_yaml(r, sequences, msa_paths))
        missing += sum(1 for n in (r["a"], r["b"]) if not (msa_paths or {}).get(n))
    return missing


def summary(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["label"] == "positive"]
    dec = [r for r in rows if r["label"] == "decoy"]
    total = sum(r["total_residues"] for r in rows)

    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else 0

    return {"positives": len(pos), "decoys": len(dec), "jobs": len(rows),
            "median_residues_positive": med([r["total_residues"] for r in pos]),
            "median_residues_decoy": med([r["total_residues"] for r in dec]),
            "total_residues": total,
            "unpaired_positives": len(pos) - len(dec)}


def gpu_hours(rows: list[dict], seconds_at_858: float = 24.9) -> float:
    """A rough A100 estimate from the NVIDIA Boltz-2 NIM benchmark, which reports
    858 residues at 24.9 s and runtime scaling roughly with the square of length.
    Structure prediction only: MSA time is not in here, and is per protein rather
    than per pair, so it amortises over a screen."""
    return sum(seconds_at_858 * (r["total_residues"] / 858) ** 2 for r in rows) / 3600

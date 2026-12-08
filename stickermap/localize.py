"""Place methylarginines relative to nucleic-acid-binding surfaces.

One row per arginine in the screened proteins -- methylated or not -- with where
it sits structurally and how close it comes to nucleic acid in a deposited
structure. No AlphaFold run is involved: every value comes from a PTM_Pipeline
release (site tables, PDB nucleic-acid contact tables, nucleic-acid-binding
regions, RNA Bind-n-Seq) plus the UniProt domain/IDR layout already resolved in
``entities.py``.

Why the unmethylated arginines are in the table
-----------------------------------------------
Arginine methylation happens on RGG/RG motifs, and RGG/RG is itself an
RNA-binding motif, so "methylarginines are near nucleic acid" is true by
construction and carries no information on its own. The question that does carry
information is comparative: *within the same RGG patch*, do the arginines that
are methylated lie closer to nucleic acid than the ones that are not? So the
table holds every arginine, flagged, and ``enrichment`` compares the two groups
both across each protein and restricted to shared RGG patches (the matched null).

What this can and cannot say
----------------------------
A site inside a structured fold (RRM, KH, dsRBD, zinc finger, Tudor) is placed
to the resolution of the structure it came from. A site in an RGG/RG disordered
region is not placed at all -- those regions bind nucleic acid as a fuzzy,
electrostatically driven ensemble with no single pose, so ``context`` says so and
``na_distance_a`` is only ever reported when a deposited structure actually
resolved that residue. An empty distance means "not observed", never "far away".
"""
from __future__ import annotations

import math
from collections import Counter

from .common import NA_KINDS
from .sitecontext import na_kind

SITE_COLS = ["entity", "uniprot", "pos", "residue", "methylated", "state", "n_studies",
             "context", "context_kind", "rgg_patch", "na_contact", "na_distance_a",
             "na_type", "na_molecule", "na_pdb_entries", "in_na_region", "na_region",
             "rbns_consensus", "evidence"]

ENRICH_COLS = ["protein_set", "background", "na_kind", "cutoff_a", "distance_mode",
               "n_methylated", "n_methylated_near_na",
               "n_unmethylated", "n_unmethylated_near_na", "frac_methylated_near_na",
               "frac_unmethylated_near_na", "odds_ratio", "p_fisher", "median_distance_methylated",
               "median_distance_unmethylated", "note"]

# An RG motif every <=7 residues marks a compact RG/RGG region. Spacing rule from
# Khanna et al. 2026 (doi:10.64898/2026.04.13.717676), who use it proteome-wide.
RGG_MAX_GAP = 7
RGG_MIN_MOTIFS = 2

_STATE_LABEL = {"me1": "MMA", "mma": "MMA", "rme1": "MMA",
                "me2s": "SDMA", "sdma": "SDMA", "rme2s": "SDMA",
                "me2a": "ADMA", "adma": "ADMA", "rme2a": "ADMA"}


def rgg_patches(seq: str) -> list[tuple[int, int]]:
    """1-based [start, end] of compact RG/RGG regions: >=2 RG motifs, each within
    RGG_MAX_GAP residues of the next. Ends are clamped to the outermost motifs."""
    starts = [i + 1 for i in range(len(seq) - 1) if seq[i] == "R" and seq[i + 1] == "G"]
    if not starts:
        return []
    runs, run = [], [starts[0]]
    for s in starts[1:]:
        if s - run[-1] - 2 <= RGG_MAX_GAP:   # residues lying between the two RG motifs
            run.append(s)
        else:
            runs.append(run)
            run = [s]
    runs.append(run)
    return [(r[0], r[-1] + 1) for r in runs if len(r) >= RGG_MIN_MOTIFS]


def _patch_of(pos: int, patches: list[tuple[int, int]]) -> int:
    """1-based index of the RGG patch holding pos, or 0."""
    for i, (lo, hi) in enumerate(patches, 1):
        if lo <= pos <= hi:
            return i
    return 0


def residue_context(pos: int, ent: dict) -> tuple[str, str]:
    """(label, kind) for where a residue sits: a named domain, an IDR, or neither.

    kind is 'fold' (structured: a pose is meaningful), 'idr' (disordered: it is
    not) or 'other' (no annotation either way)."""
    for d in ent.get("domains", []):
        if d["start"] <= pos <= d["end"]:
            return d["name"], "fold"
    for lo, hi in ent.get("idrs", []):
        if lo <= pos <= hi:
            return f"IDR {lo}-{hi}", "idr"
    return "", "other"


def _state(site: dict) -> str:
    raw = (site.get("state") or "").strip().lower()
    return _STATE_LABEL.get(raw, raw.upper() if raw else "unknown")


def _na_region(pos: int, ent: dict) -> dict | None:
    for r in ent.get("na_regions", []):
        if r["start"] <= pos <= r["end"]:
            return r
    return None


def _best_contact(pos: int, ent: dict) -> dict | None:
    """Closest observed nucleic-acid contact at this residue, direct before near.

    The residue keys arrive as ints from the loader but as strings when the entity
    came back through ``entities.json``, which JSON turns every key into, so both
    are tried."""
    contacts = ent.get("na_contacts") or {}
    hits = contacts.get(pos) or contacts.get(str(pos)) or []
    if not hits:
        return None
    return min(hits, key=lambda h: (h["near"], h["distance"] if h["distance"] is not None else 1e9))


def site_rows(ents: dict, marks: tuple[str, ...] = ("methylarginine",)) -> list[dict]:
    """One row per arginine in every protein that carries context, methylated or not."""
    rows = []
    for name, ent in sorted(ents.items()):
        if ent.get("kind") != "protein":
            continue
        seq = ent.get("sequence") or ""
        patches = rgg_patches(seq)
        marked = {s["pos"]: s for s in ent.get("context_sites", [])
                  if s.get("mark") in marks}
        rbns = (ent.get("rbns") or {}).get("consensus", "")
        for i, aa in enumerate(seq, 1):
            if aa != "R" and i not in marked:
                continue
            site = marked.get(i)
            label, kind = residue_context(i, ent)
            contact = _best_contact(i, ent)
            region = _na_region(i, ent)
            na = (site or {}).get("na") or {}
            kinds = na_kind(site) if site else ""
            if not kinds and contact:
                kinds = "+".join(sorted((k for k in NA_KINDS if contact["na"].startswith(k)),
                                        reverse=True))
            rows.append({
                "entity": name, "uniprot": ent.get("uniprot", ""), "pos": i, "residue": aa,
                "methylated": "yes" if site else "no",
                "state": _state(site) if site else "",
                "n_studies": (site or {}).get("studies", ""),
                "context": label, "context_kind": kind,
                "rgg_patch": _patch_of(i, patches) or "",
                "na_contact": (contact["na"] + ("_near" if contact["near"] else "")) if contact
                              else na.get("contact", ""),
                "na_distance_a": ("" if not contact or contact["distance"] is None
                                  else round(contact["distance"], 2)),
                "na_type": ", ".join(na.get("types", [])) or (contact or {}).get("type", ""),
                "na_molecule": (contact or {}).get("molecule", "") or na.get("molecule", ""),
                "na_pdb_entries": (contact or {}).get("pdb", "") or na.get("entries", ""),
                "in_na_region": "yes" if region else "no",
                "na_region": f"{region['start']}-{region['end']} {region['na']}" if region else "",
                "rbns_consensus": rbns,
                "evidence": (site or {}).get("evidence", ""),
                "_kinds": kinds,
            })
    return rows


# ---- the matched null ----------------------------------------------------------

def _fisher_right(a: int, b: int, c: int, d: int) -> float:
    """One-sided (right-tail) Fisher exact p for [[a, b], [c, d]]: the chance of a
    or more methylated-and-near-nucleic-acid residues under the null."""
    row1, row2, col1 = a + b, c + d, a + c
    n = row1 + row2
    if not row1 or not row2 or not col1 or col1 == n:
        return 1.0
    total = math.comb(n, col1)
    return min(1.0, sum(math.comb(row1, k) * math.comb(row2, col1 - k)
                        for k in range(a, min(row1, col1) + 1)) / total)


def _median(values: list[float]) -> str:
    if not values:
        return ""
    v = sorted(values)
    m = len(v) // 2
    return str(round(v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2, 2))


def _near(row: dict, cutoff: float, kind: str) -> bool:
    if kind != "any" and kind not in (row.get("_kinds") or "").split("+"):
        return False
    d = row["na_distance_a"]
    if d != "":
        return float(d) <= cutoff
    return bool(row["na_contact"]) and not row["na_contact"].endswith("_near")


def distance_mode(rows: list[dict]) -> str:
    """Whether the release gave real distances or only contact flags.

    ``distances`` means at least one residue carries an angstrom value, so the
    cutoff means something. ``contact_flags_only`` means the contact tables
    recorded that a residue touches nucleic acid but not how closely, so every
    cutoff gives the same answer and the test is the weaker binary one."""
    return "distances" if any(r["na_distance_a"] != "" for r in rows) else "contact_flags_only"


def enrichment(rows: list[dict], cutoffs: tuple[float, ...] = (4.0, 5.0, 8.0),
               kinds: tuple[str, ...] = ("any", "rna", "dna")) -> list[dict]:
    """Are methylated arginines nearer nucleic acid than unmethylated ones?

    Two backgrounds per nucleic-acid kind and cutoff. ``all_arginines`` takes every
    arginine in the protein; ``rgg_matched`` keeps only arginines inside an RGG patch
    that holds at least one methylated and one unmethylated arginine, so sequence
    composition is held fixed and only methylation status varies. The second is
    the one to believe; the first is reported because the gap between them is
    itself informative.

    Every cutoff is reported rather than one being chosen: 4 A is a heavy-atom
    contact, 5 A the usual interface shell, 8 A proximity. If the call flips
    between them the result is a cutoff artefact, which is worth seeing."""
    mode = distance_mode(rows)
    shared = {(r["entity"], r["rgg_patch"]) for r in rows if r["rgg_patch"]
              and r["methylated"] == "yes"}
    shared &= {(r["entity"], r["rgg_patch"]) for r in rows if r["rgg_patch"]
               and r["methylated"] == "no"}
    backgrounds = (
        ("all_arginines", rows, "every arginine in the set; RGG composition not controlled"),
        ("rgg_matched", [r for r in rows if (r["entity"], r["rgg_patch"]) in shared],
         f"arginines in {len(shared)} RGG patch(es) holding both states"),
    )
    # with flags and no distances every cutoff gives the same table, so report one
    out = []
    for kind in kinds:
        for cutoff in (cutoffs if mode == "distances" else cutoffs[:1]):
            for bg, subset, note in backgrounds:
                out.append(_cell(subset, bg, kind, cutoff, mode, note))
    return out


def _cell(subset: list[dict], bg: str, kind: str, cutoff: float, mode: str, note: str) -> dict:
    meth = [r for r in subset if r["methylated"] == "yes"]
    unmeth = [r for r in subset if r["methylated"] == "no"]
    a = sum(_near(r, cutoff, kind) for r in meth)
    c = sum(_near(r, cutoff, kind) for r in unmeth)
    b, d = len(meth) - a, len(unmeth) - c
    orr = ((a * d) / (b * c)) if b and c else ""
    return {
        "protein_set": ",".join(sorted({r["entity"] for r in subset})) or "-",
        "background": bg, "na_kind": kind, "cutoff_a": cutoff, "distance_mode": mode,
        "n_methylated": len(meth), "n_methylated_near_na": a,
        "n_unmethylated": len(unmeth), "n_unmethylated_near_na": c,
        "frac_methylated_near_na": round(a / len(meth), 3) if meth else "",
        "frac_unmethylated_near_na": round(c / len(unmeth), 3) if unmeth else "",
        "odds_ratio": round(orr, 3) if orr != "" else "",
        "p_fisher": round(_fisher_right(a, b, c, d), 5),
        "median_distance_methylated": _median(
            [float(r["na_distance_a"]) for r in meth if r["na_distance_a"] != ""]),
        "median_distance_unmethylated": _median(
            [float(r["na_distance_a"]) for r in unmeth if r["na_distance_a"] != ""]),
        "note": note,
    }


def summary(rows: list[dict]) -> dict:
    """Counts for the command's stdout: how many sites are placeable at all."""
    meth = [r for r in rows if r["methylated"] == "yes"]
    by_kind = Counter(r["context_kind"] for r in meth)
    return {"arginines": len(rows), "methylated": len(meth),
            "in_fold": by_kind["fold"], "in_idr": by_kind["idr"],
            "unannotated": by_kind["other"],
            "with_na_contact": sum(1 for r in meth if r["na_contact"]),
            "in_na_region": sum(1 for r in meth if r["in_na_region"] == "yes"),
            "in_rgg": sum(1 for r in meth if r["rgg_patch"]),
            "states": dict(Counter(r["state"] for r in meth))}

"""PTM site context: where marks sit, which partners read them, and condensate data.

A context site is a known modification at a residue. Context sites are not
modelled by default; they are carried as location and presence, and each
predicted interface is annotated with the sites inside or next to it as
putative modulators. Sites of the marks in ``site_context.model_marks`` can
also be modelled explicitly, but only in tiles whose partner reads that mark
(``stage2.model_ptms``).

Readers of the PTM_Pipeline release format (Shechterlab/PTM_Pipeline):
  * methylarginine site table: uniprot_accession, position, methyl_state,
    methyl_states_reported, dimethyl_type_neutral_loss, reference_sequence_md5
  * context-mark tables (phosphorylation, methyllysine, acetylation, ...):
    canonical_UniProtAC, position, residue, mark, state
Columns are detected from the header, so any table with either layout works.

Nucleic-acid context (same release, ``supporting/``) is carried the same way:
  * <mark>_nucleic_acid_contacts / _near_sites: site_id, nucleic_acid,
    nucleic_acid_type, molecule_name, pdb_id, window_marked (PDB RNA/DNA
    contacts of a site, or of residues within a few positions of it)
  * nucleic_acid_regions: uniprot_accession, start, end, nucleic_acid,
    segment_types, bound_segments (stretches that touch RNA/DNA in the PDB)
  * rna_bind_n_seq: uniprot_accession, top_5mers, top_5mer_R (ENCODE, in vitro)
  * eclip_rna_compartments: compartments where a protein's eCLIP targets gather
A PDB window records a contact in one structure, not a sequence preference.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
from pathlib import Path

from .common import low_complexity

csv.field_size_limit(1 << 30)

# methylarginine state -> CCD code (Rme2 of unknown type uses site_context.rme2_default;
# unknown or mixed degree, "Rme" / "Rme1_Rme2", is never modelled)
RME_CCD = {"Rme2s": "2MR", "Rme2a": "DA2", "Rme1": "NMM"}
PHOSPHO_CCD = {"S": "SEP", "T": "TPO", "Y": "PTR"}
KME_CCD = {"me1": "MLZ", "me2": "MLY", "me3": "M3L"}


def _open(path: str):
    return gzip.open(path, "rt", newline="") if str(path).endswith(".gz") else open(path, newline="")


def _rows(path: str):
    """TSV rows as dicts; lines starting with '#' are comments."""
    with _open(path) as fh:
        yield from csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t")


def _header(path: str) -> list[str]:
    with _open(path) as fh:
        for ln in fh:
            if not ln.startswith("#"):
                return ln.rstrip("\r\n").split("\t")
    return []


def _need_cols(path: str, what: str, *layouts: tuple[str, ...]) -> tuple[str, ...]:
    """The first column layout the file has; a clear error instead of loading nothing."""
    cols = set(_header(path))
    for layout in layouts:
        if set(layout) <= cols:
            return layout
    want = " | ".join(", ".join(lay) for lay in layouts)
    raise SystemExit(f"{path}: not a {what} table. Needs columns: {want}. "
                     f"Has: {', '.join(sorted(cols))[:300]}")


def _methylarginine_state(row: dict) -> str:
    reported = row.get("methyl_states_reported", "")
    nl = {x.strip() for x in row.get("dimethyl_type_neutral_loss", "").split(";") if x.strip()}
    sym = "SDMA" in nl or "Rme2s" in reported
    asym = "ADMA" in nl or "Rme2a" in reported
    if sym and not asym:
        return "Rme2s"
    if asym and not sym:
        return "Rme2a"
    return row.get("methyl_state") or "Rme"


NA_EVIDENCE = ("rna_crosslink", "dna_crosslink", "rbdmap_fragment", "rbrid_residue", "pdb_rna",
               "pdb_dna", "pclap", "eclip")


def _split(value: str) -> list[str]:
    return [x.strip() for x in (value or "").split(";") if x.strip()]


def _site_na(row: dict) -> dict:
    """Nucleic-acid evidence carried on a methylarginine site row."""
    ev = [x for x in _split(row.get("interaction_evidence", "")) if x.startswith(NA_EVIDENCE)]
    contact = row.get("bound_nucleic_acid", "")
    if not (ev or contact):
        return {}
    return {"contact": contact, "types": _split(row.get("bound_nucleic_acid_types", "")),
            "window": row.get("bound_sequence", ""), "molecule": row.get("bound_sequence_molecule", ""),
            "entries": row.get("bound_sequence_entries", ""), "evidence": ev}


def na_kind(site: dict) -> str:
    """'rna', 'dna', 'rna+dna' or '' from a site's nucleic-acid evidence."""
    na = site.get("na") or {}
    kinds = {k for k in ("rna", "dna") if na.get("contact", "").startswith(k)}
    kinds |= {k for e in na.get("evidence", []) for k in ("rna", "dna") if k in e or
              (k == "rna" and e.startswith(("rbdmap", "rbrid", "pclap", "eclip")))}
    return "+".join(sorted(kinds, reverse=True))


def load_sites(paths: list[str], accessions: set[str]) -> dict[str, list[dict]]:
    """Context sites per accession, from any number of site tables."""
    out: dict[str, list[dict]] = {}
    for path in paths:
        for row in _rows(path):
            if "methyl_state" in row and "uniprot_accession" in row:
                acc = row["uniprot_accession"]
                if acc not in accessions:
                    continue
                state = _methylarginine_state(row)
                site = {"pos": int(row["position"]), "residue": row.get("residue") or "R",
                        "mark": "methylarginine", "state": state,
                        "md5": row.get("reference_sequence_md5", ""),
                        "studies": row.get("n_studies", ""),
                        "evidence": "; ".join(x for x in (
                            row.get("interaction_classes", ""),
                            "reads: " + row["partners_binding_methylated"]
                            if row.get("partners_binding_methylated") else "",
                            "PRMT perturbation: " + row["perturbation_calls"]
                            if row.get("perturbation_calls") else "") if x),
                        "na": _site_na(row)}
            elif "canonical_UniProtAC" in row and "mark" in row:
                acc = row["canonical_UniProtAC"]
                if acc not in accessions:
                    continue
                mark, state = row["mark"], row.get("state") or row.get("acyl_type") or ""
                if mark == "lysine_acylation" and state.lower() in ("acetyl", "acetylation"):
                    mark = "acetylation"   # PTM_Pipeline files acetyl sites under lysine_acylation
                site = {"pos": int(row["position"]), "residue": row["residue"],
                        "mark": mark, "state": state,
                        "md5": "", "studies": row.get("sources", ""), "evidence": row.get("evidence_class", ""),
                        "na": {}}
            else:
                raise SystemExit(f"{path}: not a recognised site table (see stickermap/sitecontext.py)")
            site["source"] = Path(path).name
            same = next((s for s in out.get(acc, []) if (s["pos"], s["mark"], s["state"]) ==
                         (site["pos"], site["mark"], site["state"])), None)
            if same:   # e.g. acetylation and lysine_acylation tables list the same acetyl site
                if site["source"] not in same["source"].split(";"):
                    same["source"] += ";" + site["source"]
                continue
            out.setdefault(acc, []).append(site)
    return out


def load_na_contacts(paths: list[str], accessions: set[str]) -> dict[str, dict[int, list]]:
    """PDB nucleic-acid contacts per accession and residue, from contact/near-site tables."""
    out: dict[str, dict[int, list]] = {}
    for path in paths:
        _need_cols(path, "nucleic-acid contact", ("site_id", "nucleic_acid"))
        near = "near" in Path(path).name or "proximal" in Path(path).name
        for row in _rows(path):
            acc, _, res = row.get("site_id", "").partition(":")
            if acc not in accessions or not res[1:].isdigit():
                continue
            out.setdefault(acc, {}).setdefault(int(res[1:]), []).append({
                "na": row["nucleic_acid"], "type": row.get("nucleic_acid_type", ""),
                "molecule": row.get("molecule_name", ""), "pdb": row.get("pdb_id", ""),
                "window": row.get("window_marked") or row.get("window", ""), "near": near,
                "distance": (float(row.get("closest_distance_a") or row["distance_a"])
                             if row.get("closest_distance_a") or row.get("distance_a") else None)})
    return out


def merge_na_contacts(sites: list[dict], contacts: dict[int, list]) -> None:
    """Give sites without nucleic-acid evidence the best PDB contact at their residue."""
    for s in sites:
        hits = contacts.get(s["pos"])
        if not hits or (s.get("na") or {}).get("contact"):
            continue
        best = min(hits, key=lambda h: (h["near"], h["distance"] if h["distance"] is not None else 99))
        s["na"] = {**(s.get("na") or {}), "contact": best["na"] + ("_near" if best["near"] else ""),
                   "types": sorted({h["type"] for h in hits if h["type"]}),
                   "window": best["window"], "molecule": best["molecule"],
                   "entries": str(len({h["pdb"] for h in hits})),
                   "distance": best["distance"],
                   "evidence": (s.get("na") or {}).get("evidence", [])}


def load_na_regions(path: str | None, accessions: set[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    if not path:
        return out
    _need_cols(path, "nucleic_acid_regions", ("uniprot_accession", "start", "end", "nucleic_acid"))
    for row in _rows(path):
        acc = row.get("uniprot_accession")
        if acc in accessions:
            out.setdefault(acc, []).append({
                "start": int(row["start"]), "end": int(row["end"]), "na": row["nucleic_acid"],
                "types": _split(row.get("segment_types", "")),
                "entries": int(row.get("n_entries") or 0),
                "segments": _split(row.get("bound_segments", ""))})
    return {k: sorted(v, key=lambda r: r["start"]) for k, v in out.items()}


def load_rbns(path: str | None, accessions: set[str]) -> dict[str, dict]:
    """RNA Bind-n-Seq top 5-mers (with enrichment R) per accession."""
    out: dict[str, dict] = {}
    if not path:
        return out
    _need_cols(path, "rna_bind_n_seq", ("uniprot_accession", "top_5mers"))
    for row in _rows(path):
        acc = row.get("uniprot_accession")
        if acc in accessions and row.get("top_5mers"):
            out[acc] = {"kmers": _split(row["top_5mers"]),
                        "R": [float(x) for x in _split(row.get("top_5mer_R", ""))],
                        "consensus": row.get("logo_consensus", ""),
                        "experiment": row.get("encode_experiment", ""),
                        "concentration": row.get("concentration", "")}
    return out


def load_rna_compartments(path: str | None, accessions: set[str], max_q: float) -> dict[str, list]:
    """Subcellular compartments where a protein's eCLIP RNA targets gather."""
    out: dict[str, list] = {}
    if not path:
        return out
    _need_cols(path, "eclip_rna_compartments",
               ("uniprot_accession", "compartment", "gathers", "q", "odds_ratio"))
    for row in _rows(path):
        acc = row.get("uniprot_accession")
        if acc in accessions and row.get("gathers") == "true" and float(row.get("q") or 1) <= max_q:
            out.setdefault(acc, []).append({"compartment": row["compartment"], "map": row.get("map", ""),
                                            "odds_ratio": float(row["odds_ratio"])})
    return out


def check_sites(sites: list[dict], sequence: str, name: str, warn) -> list[dict]:
    """Drop sites whose numbering does not fit the sequence stickermap uses."""
    md5 = hashlib.md5(sequence.encode()).hexdigest().upper()
    kept, bad = [], 0
    for s in sites:
        if s["md5"] and s["md5"].upper() != md5:
            bad += 1
            continue
        if not 1 <= s["pos"] <= len(sequence) or sequence[s["pos"] - 1] != s["residue"]:
            bad += 1
            continue
        kept.append(s)
    if bad:
        warn(f"  [{name}] dropped {bad} context site(s) whose sequence or residue does not match")
    return kept


def site_ccd(site: dict, rme2_default: str) -> str | None:
    """CCD code to model a site with, or None for marks that cannot be modelled as a residue."""
    mark, state = site["mark"], site["state"]
    if mark == "methylarginine":
        # Rme2 of unknown type -> rme2_default (null = do not model). Sites whose degree is
        # unknown or mixed (Rme, Rme1_Rme2) are carried as annotation, never modelled.
        return RME_CCD.get(state) or (rme2_default if state == "Rme2" else None)
    if mark == "phosphorylation":
        return PHOSPHO_CCD.get(site["residue"])
    if mark == "methyllysine":
        return KME_CCD.get(state)
    if mark == "acetylation" or state.lower() in ("acetyl", "acetylation"):
        return "ALY" if site["residue"] == "K" else None
    return None  # ubiquitination, SUMOylation, other acylations: annotation only


def label(site: dict) -> str:
    """Short name: R118me2s, pS5, K9me3, K9ac, K9ubi."""
    res, pos, mark, state = site["residue"], site["pos"], site["mark"], site["state"]
    if mark == "methylarginine":
        return f"{res}{pos}{state.replace('Rme', 'me').replace('_me', '/')}"
    if mark == "phosphorylation":
        return f"p{res}{pos}"
    if mark == "methyllysine":
        return f"{res}{pos}{state}"
    if mark == "acetylation":
        return f"{res}{pos}ac"
    return f"{res}{pos}{mark[:3]}"


def load_dense_regions(path: str | None, accessions: set[str], max_q: float) -> dict[str, list]:
    out: dict[str, list] = {}
    if not path:
        return out
    layout = _need_cols(path, "methyl-dense regions",
                        ("canonical_UniProtAC", "best_window_start", "best_window_end", "q_value"),
                        ("uniprot_accession", "start", "end", "q"))   # analyses/clustering | supporting/density_windows
    acc_c, s_c, e_c, q_c = layout
    for row in _rows(path):
        acc = row.get(acc_c)
        if acc in accessions and float(row.get(q_c) or 1) <= max_q:
            span = [int(row[s_c]), int(row[e_c])]
            if span not in out.setdefault(acc, []):
                out[acc].append(span)
    return {k: sorted(v) for k, v in out.items()}


def load_readers(path: str | None) -> list[dict]:
    """Reader catalogue: class, role, mark, reads, genes, interpro, pmid (';'-separated lists)."""
    if not path:
        return []
    out = []
    for row in _rows(path):
        out.append({**row,
                    "genes": {g.strip().upper() for g in row.get("genes", "").split(";") if g.strip()},
                    "interpro": {i.strip() for i in row.get("interpro", "").split(";") if i.strip()}})
    return out


def reader_classes(gene: str | None, interpro: list[str], readers: list[dict]) -> list[dict]:
    hits = []
    for r in readers:
        if (gene and gene.upper() in r["genes"]) or (r["interpro"] & set(interpro)):
            hits.append({"class": r["class"], "role": r["role"], "mark": r["mark"],
                         "reads": r.get("reads", ""), "basis": "gene" if gene and gene.upper() in r["genes"]
                         else "domain"})
    return hits


def load_condensates(path: str | None, accessions: set[str]) -> dict[str, list[dict]]:
    """CD-CODE membership: condensate id, role and confidence (0-5) per accession.

    Accepts the CD-CODE member export (condensate_uid, uniprot_accession,
    confidence_score, roles) or PTM_Pipeline's human_methylarginine_proteins
    table (uniprot_accession, condensates; no score; methylated proteins only).
    The release's supporting/condensates table lists condensates, not members.
    """
    out: dict[str, list[dict]] = {}
    if not path:
        return out
    cols = set(_header(path))
    if "condensates" in cols and "uniprot_accession" in cols:
        for row in _rows(path):
            if row["uniprot_accession"] in accessions:
                for cid in _split(row["condensates"]):
                    out.setdefault(row["uniprot_accession"], []).append(
                        {"condensate": cid, "name": "", "role": "", "score": None})
        return out
    if not ({"uniprot_accession", "uniprotkb_ac"} & cols):
        raise SystemExit(f"{path}: no per-protein membership (no uniprot_accession column). Use the "
                         "CD-CODE member export (condensate_uid, uniprot_accession, confidence_score,"
                         " roles) or human_methylarginine_proteins_<version>.tsv.")
    for row in _rows(path):
        acc = row.get("uniprot_accession") or row.get("uniprotkb_ac")
        if acc in accessions:
            out.setdefault(acc, []).append({
                "condensate": row.get("condensate_uid") or row.get("condensate_id"),
                "name": row.get("condensate_name", ""), "role": row.get("roles", ""),
                "score": float(row["confidence_score"]) if row.get("confidence_score") else None})
    return out


def load_partners(path: str | None, accessions: set[str]) -> list[tuple[str, str, float]]:
    if not path:
        return []
    return [(r["uniprot_accession"], r["partner_accession"], float(r["string_score"]))
            for r in _rows(path)
            if r["uniprot_accession"] in accessions and r["partner_accession"] in accessions
            and r.get("string_score")]


# ---- annotation ---------------------------------------------------------------

def sites_near(ent: dict, residues: set[int], window: int, start: int = 0, end: int = 0) -> list[dict]:
    """Context sites within ``window`` residues of any residue in ``residues``.

    With no residues, the sites inside start..end are returned instead.
    """
    out = []
    for s in ent.get("context_sites", []):
        if residues:
            if any(abs(s["pos"] - r) <= window for r in residues):
                out.append(s)
        elif start and start <= s["pos"] <= end:
            out.append(s)
    return out


def _compartment_sets(entities: dict) -> dict[str, set]:
    return {n: {c["compartment"] for c in e.get("rna_compartments", [])}
            for n, e in entities.items() if e.get("rna_compartments")}


def compartment_factor(a: str, b: str, csets: dict, penalty: float) -> float:
    """1.0 unless both ``a`` and ``b`` have eCLIP compartment data and share none,
    in which case ``penalty`` (their RNA targets gather in disjoint compartments)."""
    if a in csets and b in csets and not (csets[a] & csets[b]):
        return penalty
    return 1.0


# Weight basis (on CD-CODE's 0-5 scale) for co-membership when a table has no confidence
# score: counted, but as weak evidence (weight 0.4), and not dropped by --min-score.
UNSCORED_CONDENSATE = 2.0


def context_priors(entities: dict, condensates: dict, partners: list, min_score: float,
                   compartment_penalty: float = 0.5) -> list[dict]:
    """Prior rows (a, b, source, weight) from shared condensates, protein partners and
    nucleic-acid evidence (a protein with RNA/DNA contacts x each RNA/DNA entity)."""
    by_acc = {e.get("uniprot"): n for n, e in entities.items() if e.get("uniprot")}
    csets = _compartment_sets(entities)
    rows = []
    names = sorted(by_acc.items())
    for i, (acc_a, a) in enumerate(names):
        for acc_b, b in names[i + 1:]:
            shared = []
            for ma in condensates.get(acc_a, []):
                for mb in condensates.get(acc_b, []):
                    if ma["condensate"] == mb["condensate"]:
                        if ma["score"] is None or mb["score"] is None:
                            score = UNSCORED_CONDENSATE   # membership without a confidence score
                        else:
                            score = min(ma["score"], mb["score"])
                        if score >= min_score or score == UNSCORED_CONDENSATE:
                            shared.append((score, ma["condensate"]))
            if shared:
                best = max(shared)
                f = compartment_factor(a, b, csets, compartment_penalty)
                detail = f"{len(shared)} shared condensate(s), best {best[1]}"
                rows.append({"a": a, "b": b, "source": "cdcode",
                             "weight": round(best[0] / 5 * f, 3),
                             "detail": detail + (" [disjoint eCLIP compartments]" if f < 1 else "")})
    for acc_a, acc_b, score in partners:
        if acc_a in by_acc and acc_b in by_acc and acc_a < acc_b:
            na, nb = by_acc[acc_a], by_acc[acc_b]
            f = compartment_factor(na, nb, csets, compartment_penalty)
            rows.append({"a": na, "b": nb, "source": "string", "weight": round(score * f, 3),
                         "detail": "protein partner table"
                                   + (" [disjoint eCLIP compartments]" if f < 1 else "")})
    rows += nucleic_acid_priors(entities, compartment_penalty)
    return rows


def na_evidence(ent: dict) -> dict[str, int]:
    """Count of nucleic-acid evidence items per kind ('rna', 'dna') for a protein."""
    n = {"rna": 0, "dna": 0}
    for s in ent.get("context_sites", []):
        for k in na_kind(s).split("+"):
            if k:
                n[k] += 1
    for r in ent.get("na_regions", []):
        n[r["na"]] = n.get(r["na"], 0) + 1
    if ent.get("rbns"):
        n["rna"] += 1
    return n


def nucleic_acid_priors(entities: dict, compartment_penalty: float = 0.5) -> list[dict]:
    """Protein x RNA/DNA priors. An entity made from a protein's own data
    (``origin``) gets weight 0.9 with that protein; otherwise the weight grows
    with the number of evidence items of the matching kind (0.1 for one, 0.3 for 5+):
    a weak "binds this kind of nucleic acid" prior that ranks RBPs above other
    proteins without favouring one RNA over another."""
    rows = []
    csets = _compartment_sets(entities)
    nas = {n: e for n, e in entities.items() if e["kind"] in ("rna", "dna")}
    for pname, pe in entities.items():
        if pe["kind"] != "protein":
            continue
        ev = na_evidence(pe)
        for nname, ne in nas.items():
            if ne.get("origin") == pname:
                rows.append({"a": pname, "b": nname, "source": "na_origin", "weight": 0.9,
                             "detail": ne.get("origin_detail", "")})
            elif ev.get(ne["kind"], 0):
                k = ev[ne["kind"]]
                origin = ne.get("origin")
                f = compartment_factor(pname, origin, csets, compartment_penalty) if origin else 1.0
                rows.append({"a": pname, "b": nname, "source": f"{ne['kind']}_contacts",
                             "weight": round(min(0.3, 0.1 + 0.05 * (k - 1)) * f, 3),
                             "detail": f"{k} {ne['kind'].upper()} evidence item(s)"
                                       + (" [disjoint eCLIP compartments]" if f < 1 else "")})
    return rows


# ---- nucleic-acid entities from context ----------------------------------------

def _clean_window(window: str) -> str:
    """'CCGCTCT[C][A]ATGG----' -> 'CCGCTCTCAATGG' (contact marks and chain-end gaps removed)."""
    return "".join(c for c in window if c.isalpha()).upper()


def _safe(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text or "")


def _shuffle_control(seq: str, avoid: list[str], seed: int) -> str | None:
    """Same-composition shuffle that contains none of the ``avoid`` k-mers."""
    import random
    rng = random.Random(seed)
    chars = list(seq)
    for _ in range(2000):
        rng.shuffle(chars)
        cand = "".join(chars)
        if not any(k in cand for k in avoid):
            return cand
    return None


def _scramble(seq: str, seed: int) -> str:
    """Composition-preserving shuffle that is not the original sequence."""
    import random
    rng = random.Random(seed)
    chars = list(seq)
    for _ in range(200):
        rng.shuffle(chars)
        if "".join(chars) != seq:
            return "".join(chars)
    return "".join(chars)


def control_entities(entities: dict, tile_len: int, tile_step: int,
                     top2_frac: float) -> tuple[dict, list[dict]]:
    """Composition-matched scramble entities for low-complexity IDR tiles.

    GR/PR/RGG and poly-charged tiles are a hard case for AF3, so a hit there
    needs a negative of the same amino-acid composition. For each low-complexity
    tile this builds a fully disordered protein entity with the tile's residues
    shuffled: screen it against the same partners and compare scores. (A fixed
    decoy repeat such as GA20 in examples/nucleolus.json is a second control.)
    """
    from .combos import tiles as _tiles
    frag: dict[str, dict] = {"proteins": {}}
    rows: list[dict] = []
    for name, e in entities.items():
        if e["kind"] != "protein":
            continue
        tag = _safe(e.get("gene") or name)
        seen: set[str] = set()
        for a, b in e.get("idrs", []):
            for ts, te in _tiles(a, b, tile_len, tile_step):
                sub = e["sequence"][ts - 1:te]
                lc, comp = low_complexity(sub, top2_frac)
                if not lc or sub in seen:
                    continue
                seen.add(sub)
                scr = _scramble(sub, seed=sum(map(ord, sub)))
                if scr == sub:  # a homopolymer has no distinct shuffle: no useful control
                    continue
                cname = f"{tag}_scr_{ts}_{te}"
                frag["proteins"][cname] = {"sequence": scr, "idrs": "all", "msa": False,
                                           "context": False}
                rows.append({"entity": cname, "source": name, "region": f"{ts}-{te}",
                             "composition": comp, "sequence": scr})
    return ({"proteins": frag["proteins"]} if frag["proteins"] else {}), rows


def isomeric_control_entities(entities: dict) -> tuple[dict, list[dict]]:
    """Token-matched isomeric-PTM twins: for each protein carrying an SDMA/ADMA
    site, a copy with those sites switched to the other isomer.

    SDMA (2MR) and ADMA (DA2) have the same formula and tokenise identically, so
    reader-vs-SDMA against reader-vs-ADMA is a token-matched comparison: a score
    difference is chemistry, not AF3's per-atom token confound. The twin is
    reconstructed with the same construct (UniProt, or sequence + explicit
    domains/IDRs) so it is tiled exactly like the original and the modified tiles
    line up one to one. Screen it against the same partners (stage2.model_ptms
    must model methylarginine).
    """
    from . import ptm
    frag: dict[str, dict] = {"proteins": {}}
    rows: list[dict] = []
    for name, e in entities.items():
        if e["kind"] != "protein":
            continue
        # keep every PTM; swap only the isomeric ones, so the twin differs from the
        # original in exactly one variable (SDMA<->ADMA) and stays a clean control
        ptms_out, swaps = [], []
        for s in e.get("ptms", []):
            iso = ptm.isomeric(s.get("ccd", ""))
            ptms_out.append({"pos": s["pos"], "type": iso or s["ccd"]})
            if iso:
                swaps.append(f"{s['pos']}:{s['ccd']}->{iso}")
        if not swaps:
            continue
        tag = _safe(e.get("gene") or name)
        cname = f"{tag}_iso"
        spec: dict = {"ptms": ptms_out}
        if e.get("uniprot"):
            spec["uniprot"] = e["uniprot"]          # re-resolves to the same construct
        else:
            spec["sequence"] = e["sequence"]
            if e.get("idrs"):
                spec["idrs"] = [list(x) for x in e["idrs"]]
            if e.get("domains"):
                spec["domains"] = {d["name"]: {"range": [d["start"], d["end"]],
                                               "copies": d.get("copies", 1)} for d in e["domains"]}
        frag["proteins"][cname] = spec
        rows.append({"entity": cname, "source": name, "n_sites": len(swaps),
                     "swaps": ", ".join(swaps)})
    return ({"proteins": frag["proteins"]} if frag["proteins"] else {}), rows


def nucleic_acid_entities(entities: dict, kinds: set[str], max_windows: int, min_len: int,
                          rbns_repeats: int, duplex_dna: bool = True) -> tuple[dict, list[dict]]:
    """RNA/DNA entities built from each protein's own nucleic-acid data.

    pdb    distinct PDB windows that a context site contacts (17 nt, ranked by
           number of PDB entries); a contact in a structure, not a preference.
           DNA windows are marked ``duplex`` (a second complementary strand is
           added at assembly) unless ``duplex_dna`` is false, since most
           DNA-binding modules engage double-stranded DNA
    rbns   the top RNA Bind-n-Seq 5-mer repeated ``rbns_repeats`` times (4 gives a
           20-mer, the length of the ENCODE RBNS random region), plus a
           same-composition shuffle with none of the reported top 5-mers as control
    Returns an entities fragment ({'rnas': ..., 'dnas': ...}) and provenance rows.
    """
    frag: dict[str, dict] = {"rnas": {}, "dnas": {}}
    rows: list[dict] = []
    for pname, pe in entities.items():
        if pe["kind"] != "protein":
            continue
        tag = _safe(pe.get("gene") or pname)
        windows: dict[tuple, dict] = {}
        for s in pe.get("context_sites", []):
            na = s.get("na") or {}
            kind = na.get("contact", "")[:3]
            seq = _clean_window(na.get("window", ""))
            if kind not in kinds or len(seq) < min_len:
                continue
            w = windows.setdefault((kind, seq), {"kind": kind, "seq": seq, "sites": [],
                                                 "entries": 0, "type": "", "molecule": ""})
            w["sites"].append(label(s))
            w["entries"] = max(w["entries"], int(na.get("entries") or 0))
            w["type"] = w["type"] or (na.get("types") or [""])[0]
            w["molecule"] = w["molecule"] or na.get("molecule", "")
        ranked: list[dict] = []
        for w in sorted(windows.values(), key=lambda w: (-w["entries"], w["sites"][0])):
            k = 12  # windows sharing a 12-mer are the same stretch, shifted
            if any(w["seq"][j:j + k] in r["seq"] for r in ranked if r["kind"] == w["kind"]
                   for j in range(len(w["seq"]) - k + 1)):
                continue
            ranked.append(w)
        count: dict[str, int] = {}
        for w in ranked:
            i = count[w["kind"]] = count.get(w["kind"], 0) + 1
            if i > max_windows:
                continue
            name = f"{tag}_pdb{w['kind']}{i}"
            detail = (f"PDB {w['kind'].upper()} window contacted near {','.join(w['sites'])} "
                      f"({w['type']}, {w['molecule']}, {w['entries']} entries)")
            entry = {"sequence": w["seq"], "origin": pname, "origin_detail": detail}
            if w["kind"] == "dna" and duplex_dna:
                entry["duplex"] = True
            frag[w["kind"] + "s"][name] = entry
            rows.append({"entity": name, "kind": w["kind"], "protein": pname, "source": "pdb",
                         "sequence": w["seq"], "detail": detail})
        rb = pe.get("rbns")
        if "rna" in kinds and rb and rb["kmers"]:
            top = rb["kmers"][0]
            seq = top * rbns_repeats
            detail = (f"RBNS top 5-mer {top} (R={rb['R'][0] if rb['R'] else '?'}) x{rbns_repeats}, "
                      f"{rb['experiment']} {rb['concentration']}")
            frag["rnas"][f"{tag}_rbns"] = {"sequence": seq, "origin": pname, "origin_detail": detail}
            rows.append({"entity": f"{tag}_rbns", "kind": "rna", "protein": pname, "source": "rbns",
                         "sequence": seq, "detail": detail})
            ctrl = _shuffle_control(seq, rb["kmers"], seed=len(seq) + sum(map(ord, top)))
            if not ctrl:
                rows.append({"entity": "", "kind": "rna", "protein": pname, "source": "rbns_control",
                             "sequence": "", "detail": f"no shuffle of {seq} avoids the top 5-mers "
                             "(e.g. a homopolymer); pick a control by hand"})
            else:
                # deliberately no origin: the control must not inherit the prior
                frag["rnas"][f"{tag}_rbnsctrl"] = {"sequence": ctrl}
                rows.append({"entity": f"{tag}_rbnsctrl", "kind": "rna", "protein": pname,
                             "source": "rbns_control", "sequence": ctrl,
                             "detail": f"shuffle of {tag}_rbns without its top 5-mers"})
    return {k: v for k, v in frag.items() if v}, rows

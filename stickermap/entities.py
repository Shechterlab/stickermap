"""Stage 0a: resolve the entities file into sequences, domains, IDRs and PTM sites.

The entities file may be YAML or JSON (JSON is valid YAML). Top-level keys:
``proteins``, ``rnas``, ``dnas``. See README.md for the schema.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

import yaml

from . import ptm, sitecontext
from .common import NA_KINDS, NAME_RE, Unit, read_json, reverse_complement, workdir

UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/{acc}.json"


def fetch_uniprot(acc: str, cache: Path) -> dict:
    """Download one UniProtKB record (cached on disk for reproducibility)."""
    path = cache / f"{acc}.json"
    if not path.exists():
        req = urllib.request.Request(UNIPROT_URL.format(acc=acc),
                                     headers={"User-Agent": "stickermap"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            path.write_bytes(resp.read())
    return read_json(path)


def _span(feature: dict) -> tuple[int, int]:
    loc = feature["location"]
    return loc["start"]["value"], loc["end"]["value"]


def _merge_spans(spans) -> list[list[int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _construct(value) -> dict:
    """Accept ``[start, end]`` or ``{"range": [start, end], "copies": n}``."""
    if isinstance(value, dict):
        return {"start": value["range"][0], "end": value["range"][1],
                "copies": int(value.get("copies", 1))}
    return {"start": value[0], "end": value[1], "copies": 1}


def parse_msa(val, default: bool) -> bool:
    """Normalise the ``msa`` toggle. ``true``/``false`` as given; ``auto`` (the
    name AF3's own docs use for "let the data pipeline build the MSA") is an
    alias of ``true`` -- in this staged pipeline that MSA is built by the data
    pipeline step and embedded, which is equivalent to AF3 building it inline.
    Any other string is an error, so a typo is caught rather than read as true."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str) and val.strip().lower() == "auto":
        return True
    raise SystemExit(f"msa: must be true, false or 'auto' (got {val!r})")


def _sequence(spec: dict, record: dict) -> str:
    if "repeat" in spec:  # e.g. {"unit": "GR", "n": 20}
        return spec["repeat"]["unit"].upper() * int(spec["repeat"]["n"])
    return (spec.get("sequence") or record["sequence"]["value"]).upper()


def resolve_protein(name: str, spec: dict, cfg: dict, cache: Path) -> dict:
    record = fetch_uniprot(spec["uniprot"], cache) if spec.get("uniprot") else {}
    seq = _sequence(spec, record)
    feats = record.get("features", [])
    n = len(seq)
    pad = cfg["constructs"]["domain_pad"]

    if "domains" in spec:  # explicit: {name: [start, end] | {range, copies}}
        domains = [{"name": k, **_construct(v)} for k, v in spec["domains"].items()]
    else:  # UniProt "Domain" and "Zinc finger" features, padded
        domains = []
        for f in feats:
            if f["type"] in ("Domain", "Zinc finger"):
                s, e = _span(f)
                domains.append({"name": f.get("description") or f["type"], "copies": 1,
                                "start": max(1, s - pad), "end": min(n, e + pad)})

    if spec.get("idrs") == "all":
        idrs = [[1, n]]
    elif "idrs" in spec:
        idrs = [list(x) for x in spec["idrs"]]
    else:  # UniProt "Region: Disordered" features, plus stretches between annotated domains
        spans = [_span(f) for f in feats
                 if f["type"] == "Region" and f.get("description") == "Disordered"]
        if cfg["constructs"]["tile_unannotated"] and domains:
            # merge first: nested or overlapping domains (e.g. a zinc finger inside a
            # domain) must not leave a gap edge that falls inside a domain
            merged = _merge_spans([(d["start"], d["end"]) for d in domains])
            edges = [0] + [x for s, e_ in merged for x in (s, e_)] + [n + 1]
            spans += [(a + 1, b - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a > 1]
        idrs = [x for x in _merge_spans(spans)
                if x[1] - x[0] + 1 >= cfg["constructs"]["min_idr_len"]]

    sites: dict[int, dict] = {}
    for item in spec.get("ptms", []):  # explicit sites win
        sites[item["pos"]] = {"pos": item["pos"], "ccd": ptm.to_ccd(item["type"]),
                              "source": "config"}
    patterns = [re.compile(p, re.I) for p in spec.get("ptms_from_uniprot", [])]
    for f in feats:
        if f["type"] != "Modified residue" or not patterns:
            continue
        desc, pos = f.get("description", ""), _span(f)[0]
        if not any(p.search(desc) for p in patterns) or pos in sites:
            continue
        code = ptm.from_uniprot(desc)
        if code is None:
            print(f"  [{name}] skipping unmapped UniProt PTM at {pos}: {desc}", file=sys.stderr)
            continue
        sites[pos] = {"pos": pos, "ccd": code, "source": f"uniprot: {desc}"}
    for pos, site in sites.items():
        ptm.check_parent(site["ccd"], seq[pos - 1], f"{name} residue {pos}")

    # MSA: on by default for UniProt entries, off for custom/repeat sequences.
    msa = parse_msa(spec.get("msa"), bool(spec.get("uniprot")))
    genes = record.get("genes") or [{}]
    explicit = bool(spec.get("ptms") or spec.get("ptms_from_uniprot"))
    return {"kind": "protein", "uniprot": spec.get("uniprot"), "sequence": seq, "msa": msa,
            "uniprot_version": record.get("entryAudit", {}).get("entryVersion"),
            "gene": spec.get("gene") or genes[0].get("geneName", {}).get("value"),
            "interpro": sorted({x["id"] for x in record.get("uniProtKBCrossReferences", [])
                                if x.get("database") == "InterPro"}),
            "screen": _construct(spec.get("screen") or [1, n]), "domains": domains,
            "idrs": idrs, "ptms": [sites[k] for k in sorted(sites)],
            # context sites: carried as annotation; modelled only when model_context is on
            "use_context": bool(spec.get("context", True)),
            "reads": list(spec.get("reads", [])),  # marks this protein is declared to read
            "model_context": bool(spec.get("model_context", not explicit))}


def attach_context(cfg: dict, ents: dict) -> None:
    """Add PTM context sites, dense regions, reader classes and condensates to proteins."""
    sc = cfg["site_context"]
    proteins = {n: e for n, e in ents.items() if e["kind"] == "protein"}
    accs = {e["uniprot"] for e in proteins.values() if e.get("uniprot") and e["use_context"]}
    sites = sitecontext.load_sites(sc["tables"], accs) if sc["tables"] else {}
    dense = sitecontext.load_dense_regions(sc["dense_regions"], accs, sc["dense_max_q"])
    readers = sitecontext.load_readers(sc["readers"])
    conds = sitecontext.load_condensates(sc["condensates"], accs)
    contacts = sitecontext.load_na_contacts(sc["na_contacts"], accs)
    na_regions = sitecontext.load_na_regions(sc["na_regions"], accs)
    rbns = sitecontext.load_rbns(sc["rbns"], accs)
    comps = sitecontext.load_rna_compartments(sc["rna_compartments"], accs, sc["rna_compartments_max_q"])
    warn = lambda msg: print(msg, file=sys.stderr)  # noqa: E731
    for name, ent in proteins.items():
        acc = ent.get("uniprot") if ent["use_context"] else None
        found = sitecontext.check_sites(sites.get(acc, []), ent["sequence"], name, warn) if acc else []
        if acc:
            sitecontext.merge_na_contacts(found, contacts.get(acc, {}))
        ent["context_sites"] = sorted(found, key=lambda x: (x["pos"], x["mark"]))
        # kept per residue (not only on site rows) so the unmethylated arginines can
        # serve as the matched null in `localize`
        ent["na_contacts"] = contacts.get(acc, {}) if acc else {}
        ent["dense_regions"] = dense.get(acc, []) if acc else []
        # regions carry no MD5; keep only those that fit the sequence we use (same
        # release snapshot as the sites), as a coordinate sanity check
        ent["na_regions"] = [r for r in na_regions.get(acc, [])
                             if 1 <= r["start"] <= r["end"] <= len(ent["sequence"])] if acc else []
        ent["rbns"] = rbns.get(acc) if acc else None
        ent["rna_compartments"] = comps.get(acc, []) if acc else []
        ent["condensates"] = conds.get(acc, []) if acc else []
        ent["reader_of"] = (sitecontext.reader_classes(ent.get("gene"), ent.get("interpro", []),
                                                       readers) if ent["use_context"] else [])
        ent["reader_of"] += [{"class": "declared", "role": "reader", "mark": m, "reads": "",
                              "basis": "config"} for m in ent.get("reads", [])]
        if not ent["model_context"]:
            continue
        have = {p["pos"] for p in ent["ptms"]}
        for site in ent["context_sites"]:
            if site["mark"] not in sc["model_marks"] or site["pos"] in have:
                continue
            code = sitecontext.site_ccd(site, sc["rme2_default"])
            if code is None:
                continue
            ent["ptms"].append({"pos": site["pos"], "ccd": code,
                                "source": f"context: {sitecontext.label(site)}"})
            have.add(site["pos"])
        ent["ptms"].sort(key=lambda x: x["pos"])


def resolve_na(name: str, spec: dict, kind: str) -> dict:
    seq = spec["sequence"].upper()
    seq = seq.replace("T", "U") if kind == "rna" else seq.replace("U", "T")
    mods = []
    for item in spec.get("modifications", []):
        code = ptm.to_ccd(item["type"])
        ptm.check_parent(code, seq[item["pos"] - 1], f"{name} base {item['pos']}")
        mods.append({"pos": item["pos"], "ccd": code})
    duplex = bool(spec.get("duplex", False)) and kind == "dna"
    complement = reverse_complement(seq) if duplex else ""
    if duplex and int(spec.get("copies", 1)) != 1:
        raise ValueError(f"{name}: a duplex DNA entity must have copies: 1.")
    # AF3 gives RNA only an unpaired MSA; paired MSAs and templates are protein-only.
    forbidden = {"pairedMsa", "pairedMsaPath", "templates"} & set(spec)
    if forbidden:
        raise SystemExit(f"{name}: {', '.join(sorted(forbidden))} not valid for "
                         f"{kind.upper()} (AF3: RNA/DNA take no paired MSA or templates).")
    msa = parse_msa(spec.get("msa"), False)
    a3m = spec.get("msa_a3m")  # an A3M file to embed as this RNA's unpaired MSA
    if a3m and (kind == "dna" or not msa):
        raise SystemExit(f"{name}: msa_a3m needs an RNA with msa: true (DNA takes no MSA; "
                         f"msa: false means MSA-free).")
    return {"kind": kind, "sequence": seq, "modifications": mods,
            "copies": int(spec.get("copies", 1)), "msa": msa, "msa_a3m": a3m,
            "complement": complement,  # second strand for duplex DNA (empty = single-stranded)
            # protein whose data this RNA/DNA came from (context-nucleic-acids), if any
            "origin": spec.get("origin", ""), "origin_detail": spec.get("origin_detail", "")}


def _load_spec(path: Path, seen: set | None = None) -> dict:
    """Entities file plus any files it lists under ``include`` (relative to it)."""
    seen = seen if seen is not None else set()
    seen.add(path.resolve())  # so an included file that includes the root back is skipped
    spec = yaml.safe_load(path.read_text()) or {}
    for inc in spec.pop("include", []) or []:
        sub = (path.parent / inc).resolve()
        if sub in seen:
            continue
        seen.add(sub)
        for key, block in _load_spec(sub, seen).items():
            for name, item in (block or {}).items():
                if not spec.get(key):
                    spec[key] = {}
                if name in spec[key]:
                    raise ValueError(f"Duplicate entity name '{name}' (from {sub.name}).")
                spec[key][name] = item
    return spec


def _assign_msa_sources(out: dict) -> None:
    """Point identical sequences at one shared MSA. Only an entity that actually
    gets an MSA (msa: true, not DNA) may be a source, so a scramble twin with
    msa: false never claims a sequence and leaves its real partner MSA-less."""
    first: dict[tuple, str] = {}
    for name, ent in out.items():
        # a provided-A3M RNA carries its own alignment: it neither builds a
        # pipeline MSA to share nor borrows another entity's.
        if ent.get("msa") and ent["kind"] != "dna" and not ent.get("msa_a3m"):
            ent["msa_source"] = first.setdefault((ent["kind"], ent["sequence"]), name)


def resolve(cfg: dict) -> dict:
    spec = _load_spec(Path(cfg["entities"]))
    cache = workdir(cfg, "uniprot")
    out: dict[str, dict] = {}
    for name, p in (spec.get("proteins") or {}).items():
        out[name] = resolve_protein(name, p, cfg, cache)
    base = Path(cfg["entities"]).parent
    for kind in NA_KINDS:
        for name, r in (spec.get(kind + "s") or {}).items():
            if name in out:
                raise ValueError(f"Duplicate entity name '{name}'.")
            out[name] = resolve_na(name, r, kind)
            if out[name].get("msa_a3m"):  # resolve relative to the entities file
                p = (base / out[name]["msa_a3m"]).resolve()
                if not p.exists():
                    raise SystemExit(f"{name}: msa_a3m file not found: {p}")
                out[name]["msa_a3m"] = str(p)
    attach_context(cfg, out)
    _assign_msa_sources(out)
    for name in out:
        if not NAME_RE.match(name):
            raise ValueError(f"Entity name '{name}' must contain only letters, digits and '_'.")
    path = Path(cfg["workdir"]) / "entities.json"
    path.write_text(json.dumps(out, indent=1))
    return out


def load(cfg: dict) -> dict:
    path = Path(cfg["workdir"]) / "entities.json"
    if not path.exists():
        raise SystemExit("Run 'fetch' first: entities.json is missing from the work directory.")
    return read_json(path)


# ---- unit helpers -----------------------------------------------------------

def has_ptm(ent: dict, start: int, end: int) -> bool:
    return any(start <= s["pos"] <= end for s in ent.get("ptms", []))


def screen_unit(name: str, ent: dict, state: str = "unmod") -> Unit:
    if ent["kind"] in NA_KINDS:
        return Unit(name, kind=ent["kind"], copies=ent["copies"])
    c = ent["screen"]
    return Unit(name, c["start"], c["end"], state, copies=c["copies"])


def fully_disordered(ent: dict) -> bool:
    return (ent["kind"] == "protein" and not ent["domains"]
            and ent["idrs"] == [[1, len(ent["sequence"])]])


def target_units(name: str, ent: dict) -> list[Unit]:
    """Structured targets for tiling: annotated domains, else the screen construct.

    Fully disordered entities (e.g. a GR repeat) are never targets.
    """
    if ent["kind"] in NA_KINDS:
        return [screen_unit(name, ent)]
    if fully_disordered(ent):
        return []
    if ent["domains"]:
        return [Unit(name, d["start"], d["end"], copies=d["copies"]) for d in ent["domains"]]
    return [screen_unit(name, ent)]


def unit_sequence(unit: Unit, ent: dict) -> str:
    if unit.kind in NA_KINDS:
        return ent["sequence"]
    return ent["sequence"][unit.start - 1:unit.end]

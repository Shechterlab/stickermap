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

from . import ptm
from .common import NA_KINDS, NAME_RE, Unit, read_json, workdir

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
            edges = [0] + [x for d in sorted(domains, key=lambda d: d["start"])
                           for x in (d["start"], d["end"])] + [n + 1]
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
    msa = bool(spec.get("msa", bool(spec.get("uniprot"))))
    return {"kind": "protein", "uniprot": spec.get("uniprot"), "sequence": seq, "msa": msa,
            "uniprot_version": record.get("entryAudit", {}).get("entryVersion"),
            "screen": _construct(spec.get("screen") or [1, n]), "domains": domains,
            "idrs": idrs, "ptms": [sites[k] for k in sorted(sites)]}


def resolve_na(name: str, spec: dict, kind: str) -> dict:
    seq = spec["sequence"].upper()
    seq = seq.replace("T", "U") if kind == "rna" else seq.replace("U", "T")
    mods = []
    for item in spec.get("modifications", []):
        code = ptm.to_ccd(item["type"])
        ptm.check_parent(code, seq[item["pos"] - 1], f"{name} base {item['pos']}")
        mods.append({"pos": item["pos"], "ccd": code})
    return {"kind": kind, "sequence": seq, "modifications": mods,
            "copies": int(spec.get("copies", 1)), "msa": bool(spec.get("msa", False))}


def resolve(cfg: dict) -> dict:
    spec = yaml.safe_load(Path(cfg["entities"]).read_text())
    cache = workdir(cfg, "uniprot")
    out: dict[str, dict] = {}
    for name, p in (spec.get("proteins") or {}).items():
        out[name] = resolve_protein(name, p, cfg, cache)
    for kind in NA_KINDS:
        for name, r in (spec.get(kind + "s") or {}).items():
            if name in out:
                raise ValueError(f"Duplicate entity name '{name}'.")
            out[name] = resolve_na(name, r, kind)
    first: dict[tuple, str] = {}
    for name, ent in out.items():  # identical sequences (PTM variants) share one MSA
        ent["msa_source"] = first.setdefault((ent["kind"], ent["sequence"]), name)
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

"""The interaction network among modified proteins, with nucleic acids in it.

A network view, not a screen. Two things make it different from the priors that
``interactions.build_priors`` produces from the same tables:

* **Proteome-scoped, not screen-scoped.** ``build_priors`` keeps an edge only when
  both ends are entities in the config, because a prior exists to rank AF3 jobs
  you are about to run. A network is for looking at, so every partner the release
  names is a node, whether or not it is in any screen.
* **Nucleic acids are not dropped.** ``build_priors`` discards every row whose
  ``partner_kind`` is not ``protein``. But ``site_interactions`` carries ``rna``
  and ``dna`` partner records at the same per-site resolution, with the same
  evidence and score columns, so RNA and DNA do not need a separate layer bolted
  on: they are rows the screen path filters out. Here they become nodes.

No AlphaFold run is involved, and no entity file is needed. Everything comes from
a PTM_Pipeline release.

Edges carry a ``basis``, which is the point of the whole table: ``observed`` is a
solved PDB interface, ``predicted`` is somebody's pDockQ or ipTM (the score is
kept), ``reported`` is interaction evidence with no structure behind it (IntAct,
cell-based). A resource is judged on provenance, so no edge is written without it.
"""
from __future__ import annotations

from collections import defaultdict

from .common import read_tsv
from .interactions import _W_OBSERVED, base_acc, edge_weight

NODE_COLS = ["node", "kind", "accession", "gene", "modified", "n_sites", "marks", "states",
             "na_types", "n_partners_protein", "n_partners_na", "degree", "detail"]
EDGE_COLS = ["a", "b", "a_kind", "b_kind", "edge_kind", "basis", "weight", "score",
             "evidence_type", "source", "n_records", "sites", "detail"]

_NA_KINDS = ("rna", "dna")
# evidence_type / source -> how much the edge is worth believing
_OBSERVED = {"pdb_protein", "pdb_rna", "pdb_dna", "pdb_nucleic_acid"}
_PREDICTED_SOURCES = {"ProtVar", "AFDB"}


def _weight(row: dict) -> float:
    """``interactions.edge_weight`` only counts ``pdb_protein`` as a solved
    interface, because the priors path never sees a nucleic-acid row. A deposited
    protein-RNA or protein-DNA contact is structure too, so it weighs the same."""
    if row.get("evidence_type", "") in _OBSERVED:
        return _W_OBSERVED
    return edge_weight(row)


def _basis(row: dict) -> str:
    if row.get("evidence_type", "") in _OBSERVED:
        return "observed"
    if row.get("source", "") in _PREDICTED_SOURCES and row.get("score", "") not in ("", None):
        return "predicted"
    return "reported"


def _site_of(row: dict) -> tuple[str, str]:
    """(accession, residue label) from a site_id like 'Q13227:R123'."""
    acc, _, res = row.get("site_id", "").partition(":")
    return base_acc(acc), res


def _na_node(row: dict) -> tuple[str, str]:
    """(node name, detail) for a nucleic-acid partner record.

    The release names the molecule where it knows it (``partner_accession`` holds a
    molecule or entry label on nucleic-acid rows); where it does not, the node is
    the kind itself, so one generic RNA node collects the unnamed evidence rather
    than inventing a transcript per row."""
    kind = row.get("partner_kind", "")
    named = (row.get("partner_accession") or row.get("partner_name") or "").strip()
    if named:
        return f"{kind}:{named}", named
    return f"{kind}:unnamed", "no molecule named in the release"


def build(paths, marks_by_path: dict[str, str] | None = None,
          include: str = "all") -> tuple[list[dict], list[dict]]:
    """(nodes, edges) from any number of ``<mark>_site_interactions`` tables.

    ``include`` is ``all``, ``protein`` (protein-protein only) or ``na``
    (edges touching a nucleic acid only)."""
    marks_by_path = marks_by_path or {}
    tagged = []
    for path in ([paths] if isinstance(paths, str) else list(paths or [])):
        mark = marks_by_path.get(path, "")
        tagged += [(row, mark) for row in read_tsv(path)]
    return _build(tagged, include)


def build_from_rows(rows: list[dict], include: str = "all",
                    mark: str = "") -> tuple[list[dict], list[dict]]:
    """``build`` on records already in memory, for tests and for a caller that has
    read the table itself."""
    return _build([(r, mark) for r in rows], include)


def _build(tagged: list[tuple[dict, str]], include: str) -> tuple[list[dict], list[dict]]:
    agg: dict[tuple, dict] = {}
    sites_of: dict[str, set] = defaultdict(set)
    partners: dict[str, dict[str, set]] = defaultdict(lambda: {"protein": set(), "na": set()})
    na_types: dict[str, set] = defaultdict(set)
    marks: dict[str, set] = defaultdict(set)

    for row, mark in tagged:
            if row.get("counts_as_evidence", "").strip().lower() != "true":
                continue
            kind = row.get("partner_kind", "")
            acc, res = _site_of(row)
            if not acc:
                continue
            if kind == "protein":
                b, b_kind, detail = base_acc(row.get("partner_accession", "")), "protein", ""
                if not b or b == acc:
                    continue
            elif kind in _NA_KINDS:
                b, detail = _na_node(row)
                b_kind = kind
            else:
                continue            # self / other: not an edge between two things
            if include == "protein" and b_kind != "protein":
                continue
            if include == "na" and b_kind == "protein":
                continue
            if mark:
                marks[acc].add(mark)
            if res:
                sites_of[acc].add(res)
            if b_kind != "protein":
                na_types[acc].add(b_kind)
            partners[acc]["protein" if b_kind == "protein" else "na"].add(b)
            # the other end gets the edge too, or a nucleic-acid node ends up degree 0
            partners[b]["protein"].add(acc)
            # protein-protein is undirected, so order the ends; a protein-nucleic-acid
            # edge always runs protein -> nucleic acid
            lo, hi = sorted((acc, b)) if b_kind == "protein" else (acc, b)
            key = (lo, hi, row.get("source", ""), row.get("evidence_type", ""))
            w, basis = _weight(row), _basis(row)
            cur = agg.get(key)
            if cur is None:
                agg[key] = {"a": lo, "b": hi,
                            "a_kind": "protein", "b_kind": b_kind,
                            "edge_kind": "protein-protein" if b_kind == "protein"
                                         else f"protein-{b_kind}",
                            "basis": basis, "weight": w, "score": row.get("score", ""),
                            "evidence_type": row.get("evidence_type", ""),
                            "source": row.get("source", ""), "n_records": 1,
                            "_sites": {f"{acc}:{res}"} if res else set(), "detail": detail}
            else:
                cur["n_records"] += 1
                if res:
                    cur["_sites"].add(f"{acc}:{res}")
                if w > cur["weight"]:
                    cur["weight"], cur["score"] = w, row.get("score", "")

    edges = []
    for e in sorted(agg.values(), key=lambda x: (x["a"], x["b"], x["source"])):
        e["sites"] = ",".join(sorted(e.pop("_sites")))
        e["weight"] = f"{e['weight']:.3f}"
        edges.append(e)

    seen: dict[str, str] = {}
    for e in edges:
        seen.setdefault(e["a"], e["a_kind"])
        seen.setdefault(e["b"], e["b_kind"])
    nodes = []
    for name, kind in sorted(seen.items()):
        modified = kind == "protein" and bool(sites_of.get(name))
        nodes.append({
            "node": name, "kind": kind,
            "accession": name if kind == "protein" else "",
            "gene": "", "modified": "yes" if modified else "no",
            "n_sites": len(sites_of.get(name, ())) or "",
            "marks": ",".join(sorted(marks.get(name, ()))),
            "states": "", "na_types": ",".join(sorted(na_types.get(name, ()))),
            "n_partners_protein": len(partners[name]["protein"]),
            "n_partners_na": len(partners[name]["na"]),
            "degree": len(partners[name]["protein"]) + len(partners[name]["na"]),
            "detail": "" if kind == "protein" else
                      next((e["detail"] for e in edges if e["b"] == name and e["detail"]), ""),
        })
    return nodes, edges


def annotate(nodes: list[dict], ents_by_acc: dict[str, dict]) -> None:
    """Fill gene, state and nucleic-acid annotation on protein nodes from loaded
    site data, where the caller has it. Nodes outside that set keep what the
    interaction table alone could say, which is the usual case for a partner that
    is in no screen."""
    for n in nodes:
        e = ents_by_acc.get(n["accession"])
        if not e:
            continue
        n["gene"] = e.get("gene") or ""
        states = {s.get("state") for s in e.get("context_sites", []) if s.get("state")}
        n["states"] = ",".join(sorted(states))
        if not n["na_types"]:
            kinds = {k for r in e.get("na_regions", []) for k in _NA_KINDS if r["na"].startswith(k)}
            n["na_types"] = ",".join(sorted(kinds))


def summary(nodes: list[dict], edges: list[dict]) -> dict:
    by_basis: dict[str, int] = defaultdict(int)
    by_kind: dict[str, int] = defaultdict(int)
    for e in edges:
        by_basis[e["basis"]] += 1
        by_kind[e["edge_kind"]] += 1
    return {"nodes": len(nodes),
            "proteins": sum(1 for n in nodes if n["kind"] == "protein"),
            "modified_proteins": sum(1 for n in nodes if n["modified"] == "yes"),
            "nucleic_acids": sum(1 for n in nodes if n["kind"] in _NA_KINDS),
            "edges": len(edges), "by_kind": dict(by_kind), "by_basis": dict(by_basis),
            "isolated_na": sum(1 for n in nodes if n["kind"] in _NA_KINDS and n["degree"] == 0)}

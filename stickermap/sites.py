"""Stage 3: binding sites, valency, and higher-order (three-unit) jobs.

Every accepted interface gives one footprint on each partner. Footprints on
the same entity that overlap are merged into a site. Two partners at one site
are predicted competitors; partners at different sites are predicted to bind
together. Three-unit jobs then test those predictions.
"""
from __future__ import annotations

import itertools
from pathlib import Path

from .common import Unit, job_name, molecular_identity, parse_ranges, ranges_str, run_dir
from .score import Prediction, passes


def _rep_names(identity: dict[str, str]) -> dict[str, str]:
    """A display name for each identity key: the shortest entity name it covers
    (so {SNRPD3, SNRPD3_ADMA} shows as SNRPD3)."""
    rep: dict[str, str] = {}
    for name, key in identity.items():
        if key not in rep or (len(name), name) < (len(rep[key]), rep[key]):
            rep[key] = name
    return rep

SET_COLS = ["job", "units", "set_id", "hub_state", "hub", "hub_unit", "partner_1", "partner_2",
            "expectation", "interface_1", "interface_2"]
SITE_LADDER_COLS = ["entity", "site", "residues", "rank", "partner", "basis", "interface",
                    "score", "rel_confidence"]


def collect_interfaces(stage1: list[dict], stage2: list[dict], metric: str) -> list[dict]:
    """Stage 2 hits, plus stage 1 hits for pairs that stage 2 did not localise."""
    out = []
    localised = {frozenset((r["a"], r["b"])) for r in stage2 if r["hit"] == "True"}
    for source, rows in (("s2", stage2), ("s1", stage1)):
        for r in rows:
            if r["hit"] != "True":
                continue
            if source == "s1" and (frozenset((r["a"], r["b"])) in localised
                                   or r.get("state") == "mod"):
                continue
            ux, uy = r["units"].split(";")
            out.append({"id": r["job"], "source": source, "score": float(r[metric]),
                        "sides": [(ux, parse_ranges(r["footprint_x"]), uy),
                                  (uy, parse_ranges(r["footprint_y"]), ux)]})
    return out


def build_sites(interfaces: list[dict], overlap: float) -> list[dict]:
    """Cluster footprints per entity (single linkage on overlap coefficient)."""
    per_entity: dict[str, list[dict]] = {}
    for itf in interfaces:
        for unit, footprint, partner in itf["sides"]:
            if footprint:
                per_entity.setdefault(Unit.parse(unit).entity, []).append(
                    {"interface": itf["id"], "unit": unit, "partner": partner,
                     "footprint": footprint, "score": itf["score"], "source": itf["source"]})
    sites = []
    for entity, items in per_entity.items():
        clusters: list[list[dict]] = []
        for item in sorted(items, key=lambda x: min(x["footprint"])):
            linked = [c for c in clusters if any(
                len(item["footprint"] & o["footprint"]) /
                min(len(item["footprint"]), len(o["footprint"])) >= overlap for o in c)]
            merged = [item] + [o for c in linked for o in c]
            clusters = [c for c in clusters if c not in linked] + [merged]
        clusters.sort(key=lambda c: min(min(o["footprint"]) for o in c))
        for n, members in enumerate(clusters, 1):
            sites.append({"entity": entity, "site": f"{entity}.site{n}", "members": members,
                          "residues": set().union(*(m["footprint"] for m in members))})
    return sites


def site_rows(sites: list[dict]) -> list[dict]:
    return [{"entity": s["entity"], "site": s["site"], "residues": ranges_str(s["residues"]),
             "n_interfaces": len(s["members"]),
             "partners": ",".join(sorted({Unit.parse(m["partner"]).entity for m in s["members"]})),
             "interfaces": ",".join(m["interface"] for m in s["members"])} for s in sites]


def valency_rows(sites: list[dict], identity: dict[str, str] | None = None) -> list[dict]:
    """Sites and partners per entity, counting a protein's PTM-state/control twins
    as one molecule (so SNRPD3 vs SNRPD3_ADMA is not a contested site)."""
    identity = identity or {}
    rep = _rep_names(identity)
    rows = {}
    for s in sites:
        bait = identity.get(s["entity"], s["entity"])
        r = rows.setdefault(s["entity"], {"entity": s["entity"], "n_sites": 0, "partners": set(),
                                          "contested_sites": 0})
        partners = {identity.get(Unit.parse(m["partner"]).entity, Unit.parse(m["partner"]).entity)
                    for m in s["members"]}
        partners.discard(bait)                      # a molecule's own twin is not a partner
        r["n_sites"] += 1
        r["partners"] |= partners
        r["contested_sites"] += len(partners) > 1
    return [{**r, "n_partners": len(r["partners"]),
             "partners": ",".join(sorted(rep.get(k, k) for k in r["partners"]))}
            for r in rows.values()]


def modifiable_hubs(stage2: list[dict]) -> set[tuple[str, int, int]]:
    """(entity, start, end) of tiles that have a modified twin in stage 2, so a
    set built on that hub tile can be re-scored in the modified state."""
    out = set()
    for r in stage2:
        if r.get("state") == "mod" and r.get("kind") == "tile":
            out.add((r["a"], int(r["tile_start"]), int(r["tile_end"])))
    return out


def _flip_state(unit_str: str, state: str) -> str:
    u = Unit.parse(unit_str)
    return str(Unit(u.entity, u.start, u.end, state, u.kind, u.copies))


def build_sets(sites: list[dict], max_per_hub: int,
               modifiable: set[tuple[str, int, int]] = frozenset(),
               identity: dict[str, str] | None = None,
               better_low: bool = False) -> tuple[list[dict], int]:
    """Three-unit jobs: one hub construct plus two partners.

    Only partner pairs that bind the *same* hub construct are testable here;
    pairs on different constructs of one protein are counted and left untested.
    When the hub is a tile that carries a PTM (``modifiable``), the set is also
    emitted with the hub in its modified state and the same ``set_id``, so stage
    3 can ask whether the mark retunes the competition (PTM-switched valency).
    PTM-state / control twins of one molecule (same ``identity``) are never
    paired against each other or against their own hub.
    """
    identity = identity or {}

    def ident(unit_str: str) -> str:
        ent = Unit.parse(unit_str).entity
        return identity.get(ent, ent)

    by_entity: dict[str, list[tuple[str, dict]]] = {}
    for s in sites:
        for m in s["members"]:
            by_entity.setdefault(s["entity"], []).append((s["site"], m))
    rows, untested, seen, n_set = {}, 0, set(), 0
    for hub, items in by_entity.items():
        hub_id = identity.get(hub, hub)
        items = [(site, m) for site, m in items if ident(m["partner"]) != hub_id]  # not the hub's own twin
        candidates = []
        for (site1, m1), (site2, m2) in itertools.combinations(items, 2):
            # same molecule as a partner (a protein's PTM-state/control twin, or two
            # overlapping tiles of one protein) is not a two-partner competition test
            if ident(m1["partner"]) == ident(m2["partner"]):
                continue
            if m1["unit"] != m2["unit"]:
                untested += 1
                continue
            candidates.append((m1["score"] * m2["score"], site1 == site2, m1, m2))
        # most promising complexes first; direction-aware (for pae_min, lower is better)
        candidates.sort(key=lambda c: c[0] if better_low else -c[0])
        for _, same_site, m1, m2 in candidates[:max_per_hub]:
            units = [Unit.parse(u) for u in (m1["unit"], m1["partner"], m2["partner"])]
            key = tuple(sorted(str(u) for u in units))   # one complex, regardless of which unit is "hub"
            if key in seen:
                continue
            seen.add(key)
            sid = f"set{n_set}"
            n_set += 1
            expectation = "compete" if same_site else "co-bind"

            def _row(hub_unit, state):
                us = [Unit.parse(u) for u in (hub_unit, m1["partner"], m2["partner"])]
                job = job_name(3, us)
                return job, {"job": job, "units": ";".join(map(str, us)), "set_id": sid,
                             "hub_state": state, "hub": hub, "hub_unit": hub_unit,
                             "partner_1": m1["partner"], "partner_2": m2["partner"],
                             "expectation": expectation, "interface_1": m1["interface"],
                             "interface_2": m2["interface"]}

            hu = Unit.parse(m1["unit"])
            job, row = _row(m1["unit"], hu.state)        # state from the unit, not hard-coded
            rows[job] = row
            if hu.kind == "protein" and hu.state == "unmod" \
                    and (hu.entity, hu.start, hu.end) in modifiable:
                mjob, mrow = _row(_flip_state(m1["unit"], "mod"), "mod")
                rows.setdefault(mjob, mrow)
    return list(rows.values()), untested


def _valency_class(verdict: str) -> str:
    """The binding topology a verdict describes, ignoring wording: both partners
    bound, only one (and which), or neither. Used so a valency switch reflects a real
    change, not a cosmetic relabel (co-bind vs both-bound-overlapping)."""
    if verdict.startswith(("co-bind", "both-bound")):
        return "both"
    if "partner_1" in verdict:
        return "only-p1"
    if "partner_2" in verdict:
        return "only-p2"
    return "none"                                   # "both lost" / unscored


def sets_ptm_delta(rows: list[dict], metric: str) -> list[dict]:
    """For a set present in both hub states, the modified row gets the change in
    each hub-partner score and whether the verdict switched."""
    for r in rows:
        r.setdefault("delta_hub_p1", "")
        r.setdefault("delta_hub_p2", "")
        r.setdefault("valency_switch", "")
    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        by.setdefault(r.get("set_id", ""), {})[r.get("hub_state", "")] = r
    for grp in by.values():
        mo, un = grp.get("mod"), grp.get("unmod")
        if not (mo and un):
            continue
        for sk, dk in ((f"{metric}_hub_p1", "delta_hub_p1"), (f"{metric}_hub_p2", "delta_hub_p2")):
            try:
                mo[dk] = round(float(mo[sk]) - float(un[sk]), 3)
            except (KeyError, ValueError, TypeError):
                pass
        # a real valency switch is a change in binding topology, not verdict wording:
        # co-bind and both-bound-overlapping are both "both bound"; a state with no
        # interface ("both lost") cannot switch valency, so that is NA
        a, b = _valency_class(un.get("verdict", "")), _valency_class(mo.get("verdict", ""))
        mo["valency_switch"] = "NA" if "none" in (a, b) else str(a != b)
    return rows


def ladder_rows(sites: list[dict], identity: dict[str, str] | None = None,
                better_low: bool = False) -> list[dict]:
    """Competition ladder: at each contested site, the competing molecules ranked
    by interface confidence, with rel_confidence = score vs the strongest competitor's
    (best = 1.0). A confidence ordering, not a measured affinity or occupancy.
    ``better_low`` flips the direction for metrics where lower is stronger (pae_min):
    the best competitor is the lowest score, not the highest. PTM-state/control twins
    of one molecule are collapsed (best score kept), and a molecule is never listed as
    a competitor against its own site."""
    identity = identity or {}
    rep = _rep_names(identity)
    basis = {"s1": "full-length", "s2": "tile"}
    stronger = (lambda a, b: a < b) if better_low else (lambda a, b: a > b)
    out = []
    for s in sites:
        bait = identity.get(s["entity"], s["entity"])
        best: dict[str, tuple[float, str, str, str]] = {}
        for m in s["members"]:
            ent = Unit.parse(m["partner"]).entity
            k = identity.get(ent, ent)
            if k == bait:                       # a molecule's own twin is not a competitor
                continue
            if k not in best or stronger(m["score"], best[k][0]):
                best[k] = (m["score"], m["interface"], rep.get(k, ent), m.get("source", ""))
        if len(best) < 2:                       # a ladder needs competitors
            continue
        scores = [v[0] for v in best.values()]
        top = (min(scores) if better_low else max(scores)) or 1.0
        ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=not better_low)
        for rank, (k, (sc, itf, label, src)) in enumerate(ranked, 1):
            # best = 1.0; weaker competitors < 1.0 in both directions. rel_confidence
            # compares interface scores directly, so it is only clean within one basis
            # (full-length vs tile differ in token count) -- basis makes that visible.
            rel = (top / sc) if better_low else (sc / top)
            out.append({"entity": s["entity"], "site": s["site"],
                        "residues": ranges_str(s["residues"]), "rank": rank, "partner": label,
                        "basis": basis.get(src, src), "interface": itf, "score": round(sc, 3),
                        "rel_confidence": round(rel, 3)})
    return out


def score_sets(cfg: dict, combos: list[dict],
               entities: dict | None = None) -> tuple[list[dict], int]:
    out_dir = run_dir(cfg, "stage3") / "outputs"
    st = cfg["stage3"]
    rows, missing = [], 0
    for combo in combos:
        units = [Unit.parse(u) for u in combo["units"].split(";")]
        try:
            pred = Prediction(out_dir, combo["job"], units, cfg, entities)
        except FileNotFoundError:
            missing += 1
            continue
        p1, p2, p12 = pred.pair(0, 1), pred.pair(0, 2), pred.pair(1, 2)
        f1, f2 = pred.footprint(0, 1), pred.footprint(0, 2)
        shared = len(f1 & f2) / min(len(f1), len(f2)) if f1 and f2 else 0.0
        ok1, ok2 = (passes(p, st["metric"], st["threshold"]) for p in (p1, p2))
        if ok1 and ok2:
            verdict = "co-bind" if shared < st["site_overlap"] else "both-bound-overlapping"
        elif ok1 or ok2:
            verdict = f"exclusive (partner_{1 if ok1 else 2} retained)"
        else:
            verdict = "both lost"
        m = st["metric"]
        # "both lost" means no interface formed in either pair: it is no evidence for
        # or against the geometric expectation, so it is NA, not a disagreement
        if verdict == "both lost":
            agrees = "NA"
        else:
            agrees = str(verdict.split(" ")[0] ==
                         {"compete": "exclusive", "co-bind": "co-bind"}[combo["expectation"]])
        rows.append({**combo, f"{m}_hub_p1": p1[m], f"{m}_hub_p2": p2[m], f"{m}_p1_p2": p12[m],
                     "hub_footprint_p1": ranges_str(f1), "hub_footprint_p2": ranges_str(f2),
                     "footprint_overlap": round(shared, 2), "verdict": verdict, "agrees": agrees})
    sets_ptm_delta(rows, st["metric"])
    return rows, missing

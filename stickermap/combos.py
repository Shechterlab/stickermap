"""Enumerate jobs: stage 0/1 pairs and stage 2 tiles."""
from __future__ import annotations

import itertools
import random

from .common import NA_KINDS, Unit, job_name, read_tsv
from .entities import has_ptm, screen_unit, target_units

S1_COLS = ["job", "units", "a", "b", "state", "prior", "sources", "selection"]
S2_COLS = ["job", "units", "a", "b", "kind", "region", "tile_start", "tile_end", "state",
           "parent_job"]


def load_priors(path: str | None, entities: dict) -> dict[frozenset, dict]:
    """Priors TSV columns: a, b, source, weight (0-1). Combined by noisy-OR."""
    priors: dict[frozenset, dict] = {}
    if not path:
        return priors
    for row in read_tsv(path):
        if row["a"] not in entities or row["b"] not in entities:
            continue
        p = priors.setdefault(frozenset((row["a"], row["b"])), {"miss": 1.0, "sources": set()})
        p["miss"] *= 1.0 - float(row["weight"])
        p["sources"].add(row["source"])
    return priors


def stage1_pairs(cfg: dict, entities: dict) -> list[dict]:
    s0 = cfg["stage0"]
    priors = load_priors(cfg.get("priors"), entities)
    names = list(entities)
    pairs = list(itertools.combinations(names, 2))
    if s0["include_self"]:
        pairs += [(n, n) for n in names if entities[n]["kind"] == "protein"]
    # nucleic acid x nucleic acid pairs are out of scope
    pairs = [(a, b) for a, b in pairs
             if not (entities[a]["kind"] in NA_KINDS and entities[b]["kind"] in NA_KINDS)]

    def prior(pair):
        p = priors.get(frozenset(pair))
        return (1.0 - p["miss"], ",".join(sorted(p["sources"]))) if p else (0.0, "")

    if s0["mode"] == "all":
        chosen = [(p, "all") for p in pairs]
    else:  # prior-ranked, plus a random sample of the rest as an unbiased control
        ranked = sorted((p for p in pairs if prior(p)[0] > 0), key=lambda p: -prior(p)[0])
        top = ranked[:s0["prior_top_n"]]
        rest = [p for p in pairs if p not in set(top)]
        rng = random.Random(s0["rng_seed"])
        sample = rng.sample(rest, min(s0["random_n"], len(rest)))
        chosen = [(p, "prior") for p in top] + [(p, "random") for p in sample]

    rows = []
    for (a, b), selection in chosen:
        score, sources = prior((a, b))
        for state in cfg["stage1"]["ptm_states"]:
            ua, ub = (screen_unit(n, entities[n]) for n in (a, b))
            if state == "mod":
                flags = [u.kind == "protein" and has_ptm(entities[u.entity], u.start, u.end)
                         for u in (ua, ub)]
                if not any(flags):
                    continue
                ua, ub = (screen_unit(u.entity, entities[u.entity], "mod") if f else u
                          for u, f in zip((ua, ub), flags))
            rows.append({"job": job_name(1, [ua, ub]), "units": f"{ua};{ub}", "a": a, "b": b,
                         "state": state, "prior": f"{score:.3f}", "sources": sources,
                         "selection": selection})
    return rows


def tiles(start: int, end: int, length: int, step: int) -> list[tuple[int, int]]:
    """Overlapping windows over start..end; the last window is anchored at the end."""
    if end - start + 1 <= length:
        return [(start, end)]
    starts = list(range(start, end - length + 2, step))
    if starts[-1] != end - length + 1:
        starts.append(end - length + 1)
    return [(s, s + length - 1) for s in starts]


def stage2_tiles(cfg: dict, entities: dict, stage1_scores: list[dict],
                 use_all: bool = False) -> list[dict]:
    """For each stage 1 hit pair: IDR tiles of one partner x structured targets of the other.

    Protein-nucleic acid pairs also get each annotated domain x the nucleic acid.
    """
    s2 = cfg["stage2"]
    rows: dict[str, dict] = {}
    for hit in stage1_scores:
        if not use_all and hit["hit"] != "True":
            continue
        a, b = hit["a"], hit["b"]
        for x, y in ((a, b),) if a == b else ((a, b), (b, a)):
            ex, ey = entities[x], entities[y]
            if ex["kind"] != "protein":
                continue
            probes: list[tuple[Unit, str, str]] = []  # (unit, kind, region)
            for s, e in ex["idrs"]:
                for ts, te in tiles(s, e, s2["tile_len"], s2["tile_step"]):
                    probes.append((Unit(x, ts, te), "tile", f"{s}-{e}"))
                    if has_ptm(ex, ts, te):
                        probes.append((Unit(x, ts, te, "mod"), "tile", f"{s}-{e}"))
            if ey["kind"] in NA_KINDS:
                for d in ex["domains"]:
                    probes.append((Unit(x, d["start"], d["end"], copies=d["copies"]), "domain",
                                   f"{d['start']}-{d['end']}"))
            for probe, kind, region in probes:
                for target in target_units(y, ey):
                    if probe.entity == target.entity and probe.start <= target.end \
                            and target.start <= probe.end:
                        continue  # a tile inside its own target
                    job = job_name(2, [probe, target])
                    rows[job] = {"job": job, "units": f"{probe};{target}", "a": x, "b": y,
                                 "kind": kind, "region": region, "tile_start": probe.start,
                                 "tile_end": probe.end, "state": probe.state,
                                 "parent_job": hit["job"]}
    return list(rows.values())

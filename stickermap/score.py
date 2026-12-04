"""Parse AF3 outputs into per-interface scores and residue footprints.

Metrics per unit pair (X, Y):
  iptm     chain_pair_iptm from the top-ranked sample (best copy pair)
  pae_min  lowest chain_pair_pae_min in either direction
  contact_max  highest contact probability between the two units; it does not
           depend on token count, unlike ipTM (AF3 clamps pTM below 0.05 for
           chains under 20 tokens, and a modified residue is one token per atom)
  ipsae    ipSAE (d0res variant, Dunbrack 2025) re-implemented at token level
           from the PAE matrix; max over both directions. Cross-check against
           the DunbrackLab/IPSAE script before publishing numbers.
Footprints are residues whose contact probability to the partner is at least
score.contact_prob, reported in parent-sequence numbering.
"""
from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np

from .assemble import chain_ids
from .common import NA_KINDS, Unit, parse_ranges, ranges_str, read_json, run_dir

STANDARD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
               "A C G U DA DC DG DT UNK N DN".split())


def token_residues(cif_path: Path) -> list[tuple[str, int]]:
    """(chain, residue number) per token, from the model mmCIF.

    Standard residues are one token; modified residues are one token per atom.
    """
    cols, rows, in_loop = [], [], False
    for line in cif_path.read_text().splitlines():
        if line.startswith("_atom_site."):
            cols.append(line.strip().split(".")[1])
            in_loop = True
        elif in_loop:
            if line.startswith(("#", "loop_", "_")) or not line.strip():
                break
            rows.append(line.split())
    ci, si, ri = (cols.index(c) for c in ("label_asym_id", "label_seq_id", "label_comp_id"))
    tokens, last = [], None
    for r in rows:
        key = (r[ci], int(r[si]))
        if r[ri] in STANDARD:
            if key != last:
                tokens.append(key)
        else:
            tokens.append(key)
        last = key
    return tokens


def calc_d0(n: np.ndarray, nucleic: bool) -> np.ndarray:
    n = np.maximum(n.astype(float), 27.0)
    return np.maximum(2.0 if nucleic else 1.0, 1.24 * np.cbrt(n - 15.0) - 1.8)


def ipsae(pae: np.ndarray, rows: np.ndarray, cols: np.ndarray, cutoff: float,
          nucleic: bool) -> float:
    """Asymmetric ipSAE (rows aligned, cols scored), d0 from per-row pair counts."""
    sub = pae[np.ix_(rows, cols)]
    valid = sub < cutoff
    counts = valid.sum(axis=1)
    if not counts.any():
        return 0.0
    d0 = calc_d0(counts, nucleic)[:, None]
    ptm = np.where(valid, 1.0 / (1.0 + (sub / d0) ** 2), 0.0).sum(axis=1)
    return float(np.max(np.divide(ptm, counts, out=np.zeros_like(ptm), where=counts > 0)))


class Prediction:
    """Top-ranked AF3 prediction for one job, with per-sample summaries."""

    def __init__(self, out_dir: Path, job: str, units: list[Unit], cfg: dict,
                 entities: dict | None = None):
        d = out_dir / job
        self.job, self.units, self.cfg = job, units, cfg
        self.summary = read_json(d / f"{job}_summary_confidences.json")
        conf = read_json(d / f"{job}_confidences.json")
        self.pae = np.asarray(conf["pae"], dtype=float)
        self.contacts = np.asarray(conf["contact_probs"], dtype=float)
        self.tok_chain = np.asarray(conf["token_chain_ids"])
        self.chain_order = list(self.summary.get("chain_ids") or dict.fromkeys(self.tok_chain))
        self.ids = chain_ids(units, entities)  # entities: so duplex DNA's 2nd strand is included
        cif = d / f"{job}_model.cif"
        toks = token_residues(cif) if cif.exists() else []
        if len(toks) == len(self.tok_chain):
            self.tok_res = np.asarray([t[1] for t in toks])
        else:  # fall back to one token per residue, numbered within each chain
            self.tok_res = np.zeros(len(self.tok_chain), dtype=int)
            for c in self.chain_order:
                m = self.tok_chain == c
                self.tok_res[m] = np.arange(1, m.sum() + 1)
            self.approx_residues = True
        self.samples = [read_json(p) for p in sorted(d.glob("seed-*_sample-*/*summary_confidences.json"))]

    def _mask(self, i: int) -> np.ndarray:
        return np.isin(self.tok_chain, self.ids[i])

    def _best(self, summary: dict, key: str, i: int, j: int, fn):
        idx = self.chain_order.index
        vals = [summary[key][idx(a)][idx(b)] for a in self.ids[i] for b in self.ids[j]]
        vals += [summary[key][idx(b)][idx(a)] for a in self.ids[i] for b in self.ids[j]]
        vals = [v for v in vals if v is not None]
        return fn(vals) if vals else float("nan")

    def footprint(self, i: int, j: int) -> set[int]:
        """Parent residue numbers of unit i in contact with unit j."""
        mi, mj = self._mask(i), self._mask(j)
        near = self.contacts[np.ix_(mi, mj)].max(axis=1) >= self.cfg["score"]["contact_prob"]
        return {int(r) + self.units[i].offset for r in self.tok_res[mi][near]}

    def pair(self, i: int, j: int) -> dict:
        mi, mj = np.where(self._mask(i))[0], np.where(self._mask(j))[0]
        nucleic = any(self.units[k].kind in NA_KINDS for k in (i, j))
        cut = self.cfg["score"]["pae_cutoff"]
        per_sample = [self._best(s, "chain_pair_iptm", i, j, max) for s in self.samples]
        return {
            "iptm": round(self._best(self.summary, "chain_pair_iptm", i, j, max), 3),
            "iptm_mean": round(statistics.fmean(per_sample), 3) if per_sample else "",
            "iptm_sd": round(statistics.pstdev(per_sample), 3) if per_sample else "",
            "n_samples": len(per_sample),
            "pae_min": round(self._best(self.summary, "chain_pair_pae_min", i, j, min), 2),
            "contact_max": round(float(self.contacts[np.ix_(mi, mj)].max()), 3),
            "tokens": int(len(self.tok_chain)),
            "ipsae": round(max(ipsae(self.pae, mi, mj, cut, nucleic),
                               ipsae(self.pae, mj, mi, cut, nucleic)), 3),
            "footprint_x": ranges_str(self.footprint(i, j)),
            "footprint_y": ranges_str(self.footprint(j, i)),
        }


def passes(row: dict, metric: str, threshold: float) -> bool:
    """pae_min is better when lower; the other metrics are better when higher."""
    value = float(row[metric])
    return value <= threshold if metric == "pae_min" else value >= threshold


PAIR_COLS = ["iptm", "iptm_mean", "iptm_sd", "n_samples", "pae_min", "ipsae", "contact_max",
             "tokens", "ranking_score",
             "has_clash", "footprint_x", "footprint_y", "hit"]


def score_pairs(cfg: dict, stage: int, combos: list[dict],
                entities: dict | None = None) -> tuple[list[dict], int]:
    """Score two-unit jobs. Returns (rows, number of jobs with no output yet)."""
    out_dir = run_dir(cfg, f"stage{stage}") / "outputs"
    st = cfg[f"stage{stage}"]
    rows, missing = [], 0
    for combo in combos:
        units = [Unit.parse(u) for u in combo["units"].split(";")]
        try:
            pred = Prediction(out_dir, combo["job"], units, cfg, entities)
        except FileNotFoundError:
            missing += 1
            continue
        row = {**combo, **pred.pair(0, 1),
               "ranking_score": round(pred.summary.get("ranking_score", float("nan")), 3),
               "has_clash": pred.summary.get("has_clash", "")}
        row["hit"] = str(passes(row, st["metric"], st["threshold"]))
        rows.append(row)
    return rows, missing


def add_ptm_delta(rows: list[dict], metric: str) -> None:
    """On each modified-state row, add the score change versus the unmodified twin."""
    by_job = {r["job"]: r for r in rows}
    for r in rows:
        r["delta_mod"] = ""
        if r.get("state") == "mod":
            units = [Unit.parse(u) for u in r["units"].split(";")]
            twin = by_job.get("s2_" + "_".join(
                Unit(u.entity, u.start, u.end, "unmod", u.kind, u.copies).slug for u in units))
            if twin:
                r["delta_mod"] = round(float(r[metric]) - float(twin[metric]), 3)


def call_motifs(rows: list[dict], metric: str) -> list[dict]:
    """Merge overlapping hit tiles into motif regions per (protein, target, state)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["hit"] == "True" and r.get("kind") == "tile":
            target = r["units"].split(";")[1]
            groups.setdefault((r["a"], target, r["state"]), []).append(r)
    motifs = []
    for (protein, target, state), hits in groups.items():
        hits.sort(key=lambda r: int(r["tile_start"]))
        cluster: list[dict] = []
        for r in hits + [None]:
            if r is not None and (not cluster or int(r["tile_start"]) <=
                                  max(int(c["tile_end"]) for c in cluster)):
                cluster.append(r)
                continue
            best = (min if metric == "pae_min" else max)(cluster, key=lambda c: float(c[metric]))
            motifs.append({
                "protein": protein, "target": target, "state": state,
                "tiles_span": f"{cluster[0]['tile_start']}-{max(int(c['tile_end']) for c in cluster)}",
                "n_tiles": len(cluster), "best_job": best["job"], f"best_{metric}": best[metric],
                "motif_footprint": best["footprint_x"], "target_footprint": best["footprint_y"]})
            cluster = [r] if r is not None else []
    return motifs


# ---- putative PTM modulators -------------------------------------------------

MOD_COLS = ["sites_x", "sites_y", "modulators_x", "modulators_y", "n_modulators",
            "na_regions_x", "na_regions_y"]


def annotate_modulators(rows: list[dict], entities: dict, window: int) -> None:
    """Add context PTM sites to each scored pair, without modelling them.

    sites_x / sites_y   context sites inside each unit (tiles and domains only;
                        counts for full-length constructs)
    modulators_x / _y   context sites within ``window`` residues of the unit's
                        footprint: putative modulators of this interface; a
                        site with RNA/DNA evidence is tagged, e.g. R46me2a[rna]
    na_regions_x / _y   for a protein facing an RNA/DNA: PDB nucleic-acid-contacting
                        regions the footprint overlaps (support for the interface)
    """
    from .sitecontext import label, na_kind, sites_near

    def tag(s):
        k = na_kind(s)
        return f"{label(s)}[{k}]" if k else label(s)
    for r in rows:
        units = [Unit.parse(u) for u in r["units"].split(";")]
        n_mod = 0
        kinds = [u.kind for u in units]
        for side, unit in zip("xy", units):
            ent = entities.get(unit.entity, {})
            other = kinds[1] if side == "x" else kinds[0]
            fp = parse_ranges(r.get(f"footprint_{side}", ""))
            regs = [g for g in ent.get("na_regions", []) if g["na"] == other
                    and any(g["start"] - window <= p <= g["end"] + window for p in fp)]
            r[f"na_regions_{side}"] = ",".join(f"{g['start']}-{g['end']}" for g in regs)
            if unit.kind != "protein" or not ent.get("context_sites"):
                r[f"sites_{side}"] = r[f"modulators_{side}"] = ""
                continue
            inside = sites_near(ent, set(), 0, unit.start, unit.end)
            full = unit.start == 1 and unit.end == len(ent["sequence"])
            r[f"sites_{side}"] = str(len(inside)) if full else ",".join(map(tag, inside))
            near = [s for s in sites_near(ent, fp, window) if unit.start <= s["pos"] <= unit.end]
            r[f"modulators_{side}"] = ",".join(map(tag, near))
            n_mod += len(near)
        r["n_modulators"] = n_mod


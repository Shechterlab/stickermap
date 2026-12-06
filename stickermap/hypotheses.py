"""Turn PTM-dependent stage-2 results into a table of testable hypotheses.

Every modified-state tile with a ``delta_mod`` (a score change versus its
unmodified twin) is one row: the claim it supports, the assay that would test it,
the controls stickermap already builds, and the mark-specific perturbation. The
table is the "next steps" column of a screen, generated per run -- it never
asserts more than ``delta_mod`` does (a hypothesis, not a result).
"""
from __future__ import annotations

from .common import run_dir

# modification CCD -> mark
_CCD_MARK = {
    "2MR": "methylarginine", "DA2": "methylarginine", "NMM": "methylarginine",
    "SEP": "phosphorylation", "TPO": "phosphorylation", "PTR": "phosphorylation",
    "MLZ": "methyllysine", "MLY": "methyllysine", "M3L": "methyllysine",
    "ALY": "acetylation", "CIR": "citrullination",
}
# mark -> how to perturb the mark in a wet-lab test
_PERTURB = {
    "methylarginine": "R->K null; PRMT5 inhibition for SDMA (2MR) or type-I PRMT "
                      "inhibition for ADMA (DA2); reader aromatic-cage mutant",
    "phosphorylation": "S/T/Y->A (null) and ->D/E (phosphomimetic); kinase or phosphatase perturbation",
    "methyllysine": "K->A/R null; KMT inhibition; reader aromatic-cage mutant",
    "acetylation": "K->R (null) and ->Q (mimetic); HAT/HDAC perturbation; bromodomain reader mutant",
    "citrullination": "R->K/A; PAD inhibition",
}
_ASSAY = "FP or ITC on modified vs unmodified synthetic peptide; confirm in cells"

HYP_COLS = ["entity", "region", "partner", "mark", "sites", "metric", "score_unmod",
            "score_mod", "delta_mod", "direction", "hit", "claim", "assay", "controls",
            "perturbation", "parent_job", "job"]


def _marks_in(ent: dict, lo: int, hi: int) -> tuple[str, str]:
    """(mark label, site list) for the modified residues of ent within lo..hi."""
    sites, marks = [], []
    for s in ent.get("ptms", []):
        if lo <= s["pos"] <= hi:
            sites.append(f"{s['ccd']}{s['pos']}")
            m = _CCD_MARK.get(s["ccd"])
            if m and m not in marks:
                marks.append(m)
    return ("/".join(marks) or "unknown", ", ".join(sites))


def build(cfg: dict, entities: dict) -> list[dict]:
    from .common import read_tsv
    path = run_dir(cfg, "stage2") / "scores.tsv"
    if not path.exists():
        return []
    rows = read_tsv(path)
    metric = cfg["stage2"]["metric"]
    unmod = {(r["a"], r["tile_start"], r["tile_end"], r["b"]): r
             for r in rows if r.get("state") == "unmod"}
    out = []
    for r in rows:
        if r.get("state") != "mod" or (r.get("delta_mod") or "") in ("", None):
            continue
        twin = unmod.get((r["a"], r["tile_start"], r["tile_end"], r["b"]))
        d = float(r["delta_mod"])
        # a PTM-dependent hypothesis needs both an interface (a hit in either state)
        # and a PTM effect (a non-zero change); a no-change non-hit is not a lead
        hit = r.get("hit") == "True" or (twin or {}).get("hit") == "True"
        if d == 0 or not hit:
            continue
        ent = entities.get(r["a"], {})
        mark, sites = _marks_in(ent, int(r["tile_start"]), int(r["tile_end"]))
        better_low = metric == "pae_min"
        strengthens = (d < 0) if better_low else (d > 0)
        direction = "no change" if d == 0 else ("strengthens" if strengthens else "weakens")
        controls = "unmodified twin; composition scramble (controls)"
        if "methylarginine" in mark:
            controls = "unmodified twin; SDMA/ADMA isomeric control (controls --isomeric); scramble"
        perturb = "; ".join(_PERTURB.get(m, "modified residue->Ala") for m in mark.split("/"))
        where = sites or r["region"]
        claim = (f"{mark} at {where} on {r['a']} shows no predicted change to the interface "
                 f"with {r['b']} (delta {metric} {d:+.3f})" if direction == "no change" else
                 f"{mark} at {where} on {r['a']} is predicted to {direction} the interface "
                 f"with {r['b']} (delta {metric} {d:+.3f})")
        out.append({
            "entity": r["a"], "region": f"{r['tile_start']}-{r['tile_end']}", "partner": r["b"],
            "mark": mark, "sites": sites, "metric": metric,
            "score_unmod": (twin or {}).get(metric, ""), "score_mod": r.get(metric, ""),
            "delta_mod": f"{d:+.3f}", "direction": direction, "hit": r.get("hit", ""),
            "claim": claim, "assay": _ASSAY, "controls": controls, "perturbation": perturb,
            "parent_job": r.get("parent_job", ""), "job": r["job"],
        })
    # strongest predicted change first
    out.sort(key=lambda h: -abs(float(h["delta_mod"])))
    return out

"""Turn PTM-dependent stage-2 results into a table of testable hypotheses.

Each modified-state tile with a PTM effect is one row: the claim it supports, the
assay that would test it, the controls stickermap already builds, and the
mark-specific perturbation. The table is the "next steps" column of a screen,
generated per run -- it never asserts more than the score change does (a
hypothesis, not a result).

Two kinds of comparison, strongest and cleanest first:
  delta_iso  SDMA vs ADMA (symmetric vs asymmetric dimethylarginine): same residue,
             same token count, so the change is the methyl geometry -- the clean,
             token-matched readout. Needs an isomeric control twin in the run.
  delta_mod  modified vs unmodified: the modified residue adds atoms (tokens), which
             shifts ipTM/ipSAE on its own, so this is token-confounded. Used only
             where no isomeric twin exists, and labelled as such.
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

HYP_COLS = ["entity", "region", "partner", "mark", "sites", "metric", "comparison",
            "token_matched", "score_ref", "score_test", "delta", "delta_mod", "delta_iso",
            "direction", "hit", "claim", "assay", "controls", "perturbation",
            "parent_job", "job"]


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
    better_low = metric == "pae_min"
    thr = float(cfg["stage2"]["threshold"])

    def passes(v: float) -> bool:
        return (v <= thr) if better_low else (v >= thr)

    unmod = {(r["a"], r["tile_start"], r["tile_end"], r["b"]): r
             for r in rows if r.get("state") == "unmod"}
    out = []
    for r in rows:
        if r.get("state") != "mod":
            continue
        ent = entities.get(r["a"], {})
        lo, hi = int(r["tile_start"]), int(r["tile_end"])
        mark, sites = _marks_in(ent, lo, hi)
        region = f"{lo}-{hi}"
        where = sites or r.get("region", region)
        perturb = "; ".join(_PERTURB.get(m, "modified residue->Ala") for m in mark.split("/"))
        iso = r.get("delta_iso") or ""

        if iso not in ("", None):
            # SDMA vs ADMA: emit once per molecule/tile/partner, from the symmetric
            # (2MR) row, so the pair is not counted twice
            if not any(lo <= s["pos"] <= hi and s["ccd"] == "2MR" for s in ent.get("ptms", [])):
                continue
            d = float(iso)
            test = float(r[metric])           # SDMA
            ref = round(test - d, 3)          # ADMA (delta_iso = SDMA - ADMA)
            if d == 0 or not (passes(test) or passes(ref)):
                continue
            strengthens = (d < 0) if better_low else (d > 0)
            direction = "no change" if d == 0 else ("strengthens" if strengthens else "weakens")
            claim = (f"symmetric vs asymmetric dimethylation of {where} on {r['a']} is predicted "
                     f"to {direction} the interface with {r['b']} (SDMA-ADMA delta {metric} {d:+.3f})")
            out.append({
                "entity": r["a"], "region": region, "partner": r["b"], "mark": mark,
                "sites": sites, "metric": metric, "comparison": "SDMA vs ADMA",
                "token_matched": "True", "score_ref": f"{ref:g}", "score_test": f"{test:g}",
                "delta": f"{d:+.3f}", "delta_mod": "", "delta_iso": f"{d:+.3f}",
                "direction": direction, "hit": "True",
                "claim": claim, "assay": _ASSAY,
                "controls": "SDMA (PRMT5) vs ADMA (type-I PRMT) isomeric twins; unmodified; scramble",
                "perturbation": perturb, "parent_job": r.get("parent_job", ""), "job": r["job"]})
            continue

        # fall back to modified-vs-unmodified (token-confounded) where no isomeric twin
        if (r.get("delta_mod") or "") in ("", None):
            continue
        twin = unmod.get((r["a"], r["tile_start"], r["tile_end"], r["b"]))
        d = float(r["delta_mod"])
        # a PTM-dependent hypothesis needs both an interface (a hit in either state)
        # and a PTM effect (a non-zero change); a no-change non-hit is not a lead
        hit = r.get("hit") == "True" or (twin or {}).get("hit") == "True"
        if d == 0 or not hit:
            continue
        strengthens = (d < 0) if better_low else (d > 0)
        direction = "no change" if d == 0 else ("strengthens" if strengthens else "weakens")
        controls = "unmodified twin; composition scramble (controls)"
        if "methylarginine" in mark:
            controls = ("unmodified twin; add SDMA/ADMA isomeric control (controls --isomeric) "
                        "for a token-matched readout; scramble")
        claim = (f"{mark} at {where} on {r['a']} shows no predicted change to the interface "
                 f"with {r['b']} (delta {metric} {d:+.3f}; token-confounded)" if direction == "no change"
                 else f"{mark} at {where} on {r['a']} is predicted to {direction} the interface "
                 f"with {r['b']} (delta {metric} {d:+.3f}; token-confounded -- modified residue adds tokens)")
        out.append({
            "entity": r["a"], "region": region, "partner": r["b"], "mark": mark, "sites": sites,
            "metric": metric, "comparison": "modified vs unmodified", "token_matched": "False",
            "score_ref": (twin or {}).get(metric, ""), "score_test": r.get(metric, ""),
            "delta": f"{d:+.3f}", "delta_mod": f"{d:+.3f}", "delta_iso": "",
            "direction": direction, "hit": r.get("hit", ""),
            "claim": claim, "assay": _ASSAY, "controls": controls, "perturbation": perturb,
            "parent_job": r.get("parent_job", ""), "job": r["job"]})
    # token-matched (clean) comparisons first, then strongest predicted change
    out.sort(key=lambda h: (h["token_matched"] != "True", -abs(float(h["delta"]))))
    return out

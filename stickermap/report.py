"""A one-page REPORT.md per screen: counts, an empirical false-discovery estimate
from the stage-0 random control set, a controls checklist, and, for each stage,
the level of claim the outputs actually support.

The claim-level text is deliberately conservative and fixed. AF3 confidence is
evidence about interface *geometry*, not affinity; a screen of this kind is
hypothesis generation, strongest for interaction detection and binding-site
localisation (stages 1-2) and weakest for PTM-discrimination and protein-RNA
(see README "Known limits"). The report states that next to the numbers so a
conclusion never travels without its caveat.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import model_suffix, read_tsv, run_dir

CLAIMS = {
    1: ("Direct-interaction screen", "iptm/ipsae are evidence that a modellable "
        "interface exists, not proof of binding and not an affinity. Treat hits as "
        "candidates; expect false positives at any single threshold."),
    2: ("Binding-site localisation", "the strongest-supported output: fragment-vs-domain "
        "scanning localises an interface well. For the PTM effect, delta_iso (SDMA vs ADMA, "
        "token-matched) is the clean readout; delta_mod (modified vs unmodified) is a hypothesis "
        "only and is token-confounded. Both are leads, not results."),
    3: ("Geometric compatibility", "overlap -> compete, disjoint -> co-bind is a structural "
        "inference about two partners on one construct. It is not cellular valency, "
        "stoichiometry or phase behaviour."),
}


def _hits(rows, col="hit"):
    return sum(r.get(col) == "True" for r in rows)


def _fdr_block(s1: list[dict]) -> list[str]:
    """Empirical FDR from the stage-0 unbiased random set, if mode: prior was used."""
    by = {"prior": [r for r in s1 if r.get("selection") == "prior"],
          "random": [r for r in s1 if r.get("selection") == "random"]}
    if not by["prior"] or not by["random"]:
        return ["_No empirical FDR: stage 0 was not run in `mode: prior` (no unbiased "
                "random control set to compare against)._"]
    pr, rn = by["prior"], by["random"]
    p_rate = _hits(pr) / len(pr)
    r_rate = _hits(rn) / len(rn)
    fdr = min(1.0, r_rate / p_rate) if p_rate else float("nan")
    out = ["| set | jobs | hits | hit rate |", "|---|--:|--:|--:|",
           f"| prior-selected | {len(pr)} | {_hits(pr)} | {p_rate:.2f} |",
           f"| random control | {len(rn)} | {_hits(rn)} | {r_rate:.2f} |", "",
           f"**Estimated FDR among prior hits ≈ {fdr:.2f}** "
           "(background hit rate ÷ prior hit rate): the share of prior-set hits that the "
           "unbiased random set says could be background. Small random sets make this noisy; "
           "report the counts, not just the ratio."]
    if r_rate >= p_rate:
        out.append("\n> ⚠ The random set hits as often as the prior set: the priors are not "
                   "enriching for interactions at this threshold. Do not treat stage-1 hits as "
                   "better than chance here.")
    return out


def _controls(entities: dict, s2: list[dict]) -> list[str]:
    # scramble twins are named *_scr_* and isomeric twins *_iso by the controls command
    scramble = any("_scr_" in n for n in entities)
    isomeric = any(n.endswith("_iso") for n in entities)
    mod_tiles = [r for r in s2 if r.get("state") == "mod"]
    with_twin = [r for r in mod_tiles if r.get("delta_mod") not in ("", None)]
    with_iso = [r for r in mod_tiles if r.get("delta_iso") not in ("", None)]
    tick = lambda ok: "yes" if ok else "no"  # noqa: E731
    return [
        "| control | present | why it matters |",
        "|---|---|---|",
        f"| composition scramble (low-complexity tiles) | {tick(scramble)} | a GR/RGG hit must "
        "beat its own shuffled sequence to be sequence-specific (`controls`) |",
        f"| unmodified twin (for delta_mod) | {len(with_twin)} of {len(mod_tiles)} mod tiles | "
        "a PTM switch is read against the same tile unmodified; token-confounded |",
        f"| token-matched isomeric control (for delta_iso) | {len(with_iso)} of {len(mod_tiles)} "
        f"mod tiles{'' if (with_iso or not isomeric) else ' (no matched pair)'} | SDMA and ADMA "
        "are isomers (identical token count); a difference between them is chemistry, not the "
        "token confound (`controls --isomeric`) — the clean PTM readout |",
    ]


def build(cfg: dict) -> str:
    wd = Path(cfg["workdir"])
    ents = json.loads((wd / "entities.json").read_text()) if (wd / "entities.json").exists() else {}
    L = [f"# stickermap screen report", ""]
    model = cfg["af3"].get("model", "af3")
    L += [f"- Weights: **{model}**" + ("  (`work/…{}`)".format(model_suffix(cfg)) if model != "af3" else ""),
          f"- Entities: {len(ents)}",
          f"- Stage thresholds: " + ", ".join(
              f"stage{s} {cfg[f'stage{s}']['metric']}"
              f"{'≤' if cfg[f'stage{s}']['metric'] == 'pae_min' else '≥'}{cfg[f'stage{s}']['threshold']}"
              + ("*" if cfg.get("calibrated", {}).get(f"stage{s}") is not None else "")
              for s in (1, 2, 3)),
          "  (\\* = benchmark-calibrated; otherwise a placeholder — see README)", ""]
    run = wd / "run.json"
    if run.exists():
        p = json.loads(run.read_text()).get("ptm_pipeline_release", {})
        L += [f"- PTM_Pipeline release **{p.get('version')}** (UniProt {p.get('uniprot_snapshot')}, "
              f"commit {str(p.get('release_code_commit'))[:8]}), {len(p.get('files', {}))} tables "
              "checked by MD5 — see `run.json`", ""]

    for stage in (1, 2, 3):
        rows = _rows(cfg, stage)
        if rows is None:
            continue
        title, caveat = CLAIMS[stage]
        L += [f"## Stage {stage}: {title}", "",
              f"{len(rows)} jobs scored, {_hits(rows)} hit. _{caveat}_", ""]
        if stage == 1:
            L += _fdr_block(rows) + [""]
        if stage == 2:
            L += _controls(ents, rows) + [""]
            iso = [r for r in rows if r.get("delta_iso") not in ("", None)
                   and abs(float(r["delta_iso"])) > 0]
            switches = [r for r in rows if r.get("delta_mod") not in ("", None)
                        and abs(float(r["delta_mod"])) > 0]
            if iso:
                L += [f"{len(iso)} tiles show a token-matched isomer-dependent change "
                      "(`delta_iso` = SDMA − ADMA ≠ 0) — the clean PTM readout. Each is a "
                      "**hypothesis** needing a wet-lab test (FP/ITC, PRMT5 vs type-I PRMT "
                      "inhibitor, R→K), not a result.", ""]
            if switches:
                L += [f"{len(switches)} tiles show a modified-vs-unmodified change (`delta_mod` ≠ 0); "
                      "token-confounded (the modified residue adds tokens), so read against "
                      "`delta_iso` where an isomeric twin exists.", ""]

    L += ["## How to read this", "",
          "- Rank candidates; do not treat a single threshold as a decision boundary.",
          "- Calibrate thresholds on a post-cutoff positive/decoy set (not training-era "
          "structures) run through this same pipeline (`bench-score`).",
          "- Every hit should ship with its controls above; a hit that does not beat its "
          "scramble or its token-matched control is not reportable.",
          "- AF3 scores are not affinities and the model has no thermodynamics.", ""]
    return "\n".join(L)


def _rows(cfg: dict, stage: int):
    path = run_dir(cfg, f"stage{stage}") / "scores.tsv"
    return read_tsv(path) if path.exists() else None

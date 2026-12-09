"""Command-line entry point: python -m stickermap <command> -c config.yaml"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from . import (assemble, benchmark, calibrate, combos, entities, figures, interactions, localize,
               network, netview, scheduler, score, sitecontext, sites)
from .common import (MODELS, calibration_path, load_config, model_suffix, parse_ranges,
                     read_tsv, run_dir, workdir, write_tsv)


def _stage_file(cfg, stage, name) -> Path:
    return run_dir(cfg, f"stage{stage}") / name


def _need(path: Path, hint: str) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Missing {path}. {hint}")
    return read_tsv(path)


CONTEXT_COLS = ["entity", "gene", "uniprot", "context_sites", "modelled_ptms", "dense_regions",
                "reader_of", "condensates", "na_sites", "na_regions", "rbns_top", "rna_compartments"]


def context_rows(ents: dict) -> list[dict]:
    rows = []
    for name, e in ents.items():
        if e["kind"] != "protein":
            continue
        by_mark: dict[str, int] = {}
        for x in e.get("context_sites", []):
            by_mark[x["mark"]] = by_mark.get(x["mark"], 0) + 1
        conds = sorted(e.get("condensates", []), key=lambda c: -(c["score"] or 0))
        rows.append({
            "entity": name, "gene": e.get("gene") or "", "uniprot": e.get("uniprot") or "",
            "context_sites": "; ".join(f"{k}:{v}" for k, v in sorted(by_mark.items())),
            "modelled_ptms": len(e["ptms"]),
            "dense_regions": ",".join(f"{a}-{b}" for a, b in e.get("dense_regions", [])),
            "reader_of": "; ".join(sorted({f"{r['mark']} ({r['class']}, {r['basis']})"
                                           for r in e.get("reader_of", [])})),
            "condensates": "; ".join(f"{c['name'] or c['condensate']}:{c['role'] or '-'}:{c['score']}"
                                     for c in conds[:8]),
            "na_sites": ",".join(f"{sitecontext.label(x)}[{sitecontext.na_kind(x)}]"
                                 for x in e.get("context_sites", []) if sitecontext.na_kind(x)),
            "na_regions": ",".join(f"{r['start']}-{r['end']}:{r['na']}" for r in e.get("na_regions", [])),
            "rbns_top": ",".join((e.get("rbns") or {}).get("kmers", [])[:3]),
            "rna_compartments": "; ".join(f"{c['compartment']} ({c['map']}, OR {c['odds_ratio']:.1f})"
                                          for c in e.get("rna_compartments", []))})
    return rows


def cmd_fetch(cfg, args):
    ents = entities.resolve(cfg)
    for name, e in ents.items():
        extra = (f"domains={len(e['domains'])} idrs={len(e['idrs'])} ptms={len(e['ptms'])} "
                 f"msa={e['msa']}") if e["kind"] == "protein" else f"copies={e['copies']}"
        if e["kind"] == "protein" and (e.get("context_sites") or e.get("reader_of")):
            extra += (f" context_sites={len(e['context_sites'])}"
                      f" reader={'yes' if e['reader_of'] else 'no'}")
        print(f"{name:14s} {e['kind']:8s} len={len(e['sequence']):5d} {extra}")
    write_tsv(Path(cfg["workdir"]) / "context.tsv", context_rows(ents), CONTEXT_COLS)
    prov = cfg["site_context"].get("_provenance")
    if prov:
        (Path(cfg["workdir"]) / "run.json").write_text(json.dumps(
            {"ptm_pipeline_release": prov, "stickermap_model": cfg["af3"]["model"]}, indent=1))
        print(f"PTM_Pipeline release {prov['version']} "
              f"(UniProt {prov['uniprot_snapshot']}), {len(prov['files'])} tables checked by MD5; "
              f"provenance in {Path(cfg['workdir']) / 'run.json'}")


def cmd_context_priors(cfg, args):
    ents = entities.load(cfg)
    sc = cfg["site_context"]
    if not (sc["condensates"] or sc["partners"]
            or any(e["kind"] in ("rna", "dna") for e in ents.values())):
        raise SystemExit("Set site_context.condensates and/or site_context.partners in the config, "
                         "or add RNA/DNA entities for nucleic-acid priors.")
    accs = {e["uniprot"] for e in ents.values() if e.get("uniprot")}
    rows = sitecontext.context_priors(ents, sitecontext.load_condensates(sc["condensates"], accs),
                                      sitecontext.load_partners(sc["partners"], accs), args.min_score,
                                      compartment_penalty=args.compartment_penalty)
    path = Path(args.out) if args.out else Path(cfg["workdir"]) / "context_priors.tsv"
    write_tsv(path, rows, ["a", "b", "source", "weight", "detail"])
    print(f"Wrote {len(rows)} prior rows to {path}. Add it to 'priors:' in the config to use it.")


def cmd_site_priors(cfg, args):
    ents = entities.load(cfg)
    paths = cfg["site_context"]["site_interactions"]
    if not paths:
        raise SystemExit("No site_interactions tables. Set site_context.site_interactions, or "
                         "site_context.release with the mark in site_context.release_marks.")
    rows = interactions.build_priors(ents, paths)
    path = Path(args.out) if args.out else Path(cfg["workdir"]) / "priors_site_interactions.tsv"
    write_tsv(path, rows, ["a", "b", "source", "weight", "detail"])
    pairs = len({(r["a"], r["b"]) for r in rows})
    by_src = {}
    for r in rows:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print(f"Wrote {len(rows)} prior rows ({pairs} pairs) to {path}. Add it to 'priors:' in the "
          f"config. By source: " + (", ".join(f"{k} {v}" for k, v in sorted(by_src.items())) or "none"))
    if args.benchmark:
        brows = interactions.build_benchmark(ents, paths, seed=cfg["stage0"]["rng_seed"])
        bpath = Path(cfg["workdir"]) / "benchmark_site_interactions.tsv"
        write_tsv(bpath, brows, interactions.BENCH_INPUT_COLS)
        npos = sum(r["label"] == "positive" for r in brows)
        print(f"Wrote {bpath}: {npos} positives (observed PDB interfaces) + {len(brows) - npos} "
              f"matched decoys. Calibrate stage-1 with: bench-prepare --file {bpath}")


NA_ENTITY_COLS = ["entity", "kind", "protein", "source", "sequence", "detail"]


def cmd_context_nucleic_acids(cfg, args):
    ents = entities.load(cfg)
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()}
    frag, rows = sitecontext.nucleic_acid_entities(ents, kinds, args.max_windows, args.min_len,
                                                   args.rbns_repeats, duplex_dna=not args.ss_dna)
    for r in rows:
        if not r["entity"]:
            print(f"  [{r['protein']}] {r['detail']}")
    clash = [r["entity"] for r in rows if r["entity"] in ents
             and ents[r["entity"]].get("sequence") != r["sequence"].upper()]
    if clash:  # the same name with the same sequence is this file, already included
        raise SystemExit(f"Entity name(s) already used with another sequence: {', '.join(clash)}")
    out = Path(args.out) if args.out else Path(cfg["workdir"]) / "context_nucleic_acids.json"
    out.write_text(json.dumps(frag, indent=1))
    write_tsv(out.with_suffix(".tsv"), rows, NA_ENTITY_COLS)
    by = {}
    for r in rows:
        if r["entity"]:
            by[r["source"]] = by.get(r["source"], 0) + 1
    print(f"Wrote {sum(len(v) for v in frag.values())} nucleic-acid entities to {out} "
          f"({', '.join(f'{k} {v}' for k, v in sorted(by.items())) or 'none'}).")
    print("Add it under 'include:' in the entities file, then re-run fetch and context-priors.")


CONTROL_COLS = ["entity", "source", "region", "composition", "sequence"]


def cmd_controls(cfg, args):
    ents = entities.load(cfg)
    s2 = cfg["stage2"]
    if args.isomeric:
        frag, rows = sitecontext.isomeric_control_entities(ents)
        cols = ["entity", "source", "n_sites", "swaps"]
        kind, how = "isomeric-PTM", ("screen them against the same partners (model methylarginine) "
                                     "and compare to the SDMA/ADMA original: a token-matched switch test")
    else:
        frag, rows = sitecontext.control_entities(ents, s2["tile_len"], s2["tile_step"], args.top2_frac)
        cols = CONTROL_COLS
        kind, how = "composition-matched scramble", ("screen them against the same partners and "
                                                     "compare scores to the real tile")
    clash = [r["entity"] for r in rows if r["entity"] in ents
             and ents[r["entity"]].get("sequence") != r["sequence"]]
    if clash:
        raise SystemExit(f"Entity name(s) already used with another sequence: {', '.join(clash)}")
    default = "isomeric_control_entities.json" if args.isomeric else "control_entities.json"
    out = Path(args.out) if args.out else Path(cfg["workdir"]) / default
    out.write_text(json.dumps(frag, indent=1))
    write_tsv(out.with_suffix(".tsv"), rows, cols)
    print(f"Wrote {len(rows)} {kind} control entities to {out}.")
    if rows:
        print(f"Add it under 'include:' in the entities file, then re-run fetch; {how}.")


# Shell checks run after sourcing the site file. Each prints CHECK|name|status|detail.
# Site files use the variables documented in site/af3_run.sh.
_PREFLIGHT_SH = r"""
set +e
err=$( (source "$1") 2>&1 >/dev/null ); rc=$?   # a subshell: ${VAR:?} in the site file cannot kill us
if [ $rc -ne 0 ]; then
  echo "CHECK|env_sources|fail|$1 (exit $rc): $(echo "$err" | tail -1)"; exit 0
fi
source "$1" >/dev/null 2>&1
echo "CHECK|env_sources|ok|$1"
[ "$(type -t af3_run)" = function ] && echo "CHECK|af3_run_defined|ok|" \
  || echo "CHECK|af3_run_defined|fail|af3_run is not defined by the site file"
rt="${AF3_RUNTIME:-singularity}"
echo "RUNTIME|$rt"
case "$rt" in
  mock) echo "CHECK|runtime|ok|mock predictor (scores mean nothing)" ;;
  singularity|apptainer|docker)
    command -v "$rt" >/dev/null 2>&1 && echo "CHECK|runtime|ok|$rt $(command -v "$rt")" \
      || echo "CHECK|runtime|warn|$rt not on PATH here (fine if compute nodes have it)" ;;
  native) [ -n "${AF3_ENTRY:-}" ] && echo "CHECK|runtime|ok|native: $AF3_ENTRY" \
      || echo "CHECK|runtime|fail|AF3_RUNTIME=native needs AF3_ENTRY" ;;
  *) echo "CHECK|runtime|fail|unknown AF3_RUNTIME '$rt'" ;;
esac
[ "$rt" = mock ] && exit 0
case "$rt" in
  singularity|apptainer)
    if [ -z "${AF3_SIF:-}" ]; then echo "CHECK|image_readable|fail|AF3_SIF not set"
    elif [ -r "$AF3_SIF" ]; then echo "CHECK|image_readable|ok|$AF3_SIF"
    else echo "CHECK|image_readable|fail|$AF3_SIF"; fi ;;
  docker)
    if [ -z "${AF3_DOCKER_IMAGE:-}" ]; then echo "CHECK|image_readable|fail|AF3_DOCKER_IMAGE not set"
    elif docker image inspect "$AF3_DOCKER_IMAGE" >/dev/null 2>&1; then echo "CHECK|image_readable|ok|$AF3_DOCKER_IMAGE"
    else echo "CHECK|image_readable|warn|$AF3_DOCKER_IMAGE not found locally"; fi ;;
esac
# $2 = af3 | af3_la. AF3 loads the one model file in the directory and refuses two.
if [ "$2" = af3_la ]; then mdl="${AF3_MODELS_LA:-}"; want=af3_leaving_atom.bin; var=AF3_MODELS_LA
else mdl="${AF3_MODELS:-}"; want=af3.bin; var=AF3_MODELS; fi
if [ -z "$mdl" ]; then echo "CHECK|weights_readable|fail|$var not set (tools/fetch_weights.sh --variant $2 DIR, then export $var=DIR)"
elif [ -r "$mdl/$want" ]; then
  n=$(ls "$mdl" 2>/dev/null | grep -cE '\.bin(\.zst)?$')
  if [ "$n" -gt 1 ]; then echo "CHECK|weights_readable|fail|$mdl holds $n model files; AF3 needs exactly one per directory"
  else echo "CHECK|weights_readable|ok|$mdl/$want"; fi
elif [ -r "$mdl/$want.zst" ]; then
  echo "CHECK|weights_readable|fail|only $want.zst in $mdl: decompress it with 'zstd -d'"
elif [ -e "$mdl/$want" ]; then
  echo "CHECK|weights_readable|fail|$mdl/$want is not readable by $(id -un): ask the admins for read access, or point $var (Einstein: AF3_MODEL_DIR${2#af3}) at a readable copy (tools/fetch_weights.sh)"
else echo "CHECK|weights_readable|fail|no $want in $mdl (tools/fetch_weights.sh --variant $2 can fetch one)"; fi
db="${AF3_DB:-}"
if [ -z "$db" ]; then echo "CHECK|databases_readable|warn|AF3_DB not set: only MSA-free inference will work"
else
  [ -r "$db" ] && echo "CHECK|databases_readable|ok|$db" || echo "CHECK|databases_readable|fail|$db"
  if [ -d "$db/mmcif_files" ]; then
    { [ -r "$db/mmcif_files" ] && [ -x "$db/mmcif_files" ]; } \
      && echo "CHECK|mmcif_templates|ok|$db/mmcif_files" \
      || echo "CHECK|mmcif_templates|warn|$db/mmcif_files unreadable: templates off unless fixed; AF3_MSA_FLAGS=--norun_templates"
  fi
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  g=$(nvidia-smi -L 2>/dev/null | head -1)
  [ -n "$g" ] && echo "CHECK|gpu_visible|ok|$g" || echo "CHECK|gpu_visible|warn|nvidia-smi found but lists no GPU"
else echo "CHECK|gpu_visible|skip|no nvidia-smi (expected on a login or CPU node)"; fi
"""


def _report(checks, label):
    width = max(len(c[0]) for c in checks)
    mark = {"ok": "PASS", "fail": "FAIL", "warn": "WARN", "skip": "skip"}
    for name, status, detail in checks:
        print(f"  {mark.get(status, status):4}  {name:<{width}}  {detail}")
    failed = [c[0] for c in checks if c[1] == "fail"]
    print(f"{label}: {'FAILED: ' + ', '.join(failed) if failed else 'all hard checks passed'}")
    if failed:
        raise SystemExit(1)


def cmd_localize(cfg, args):
    ents = entities.load(cfg)
    marks = tuple(m.strip() for m in args.marks.split(",") if m.strip())
    rows = localize.site_rows(ents, marks)
    if not any(r["methylated"] == "yes" for r in rows):
        raise SystemExit(
            "No modified sites found. Set site_context.release (or .tables) so the sites "
            "load, and site_context.na_contacts (or the release) for PDB distances.")
    out = Path(args.out) if args.out else Path(cfg["workdir"]) / "site_localization.tsv"
    write_tsv(out, rows, localize.SITE_COLS)
    cutoffs = tuple(sorted({args.cutoff, 4.0, 5.0, 8.0}))
    enr = localize.enrichment(rows, cutoffs=cutoffs)
    write_tsv(out.with_name(out.stem + "_enrichment.tsv"), enr, localize.ENRICH_COLS)
    s = localize.summary(rows)
    print(f"Wrote {len(rows)} arginine rows ({s['methylated']} modified) to {out}")
    print(f"  structural context: {s['in_fold']} in a named domain (a pose is meaningful), "
          f"{s['in_idr']} in an IDR (it is not), {s['unannotated']} unannotated")
    print(f"  nucleic acid: {s['with_na_contact']} with a PDB contact, "
          f"{s['in_na_region']} inside a known binding region; {s['in_rgg']} in an RGG patch")
    print(f"  states: {s['states']}")
    mode = localize.distance_mode(rows)
    if mode == "contact_flags_only":
        print("  distances: none in the contact tables, only contact flags, so the cutoff "
              "does nothing and the test is the weaker binary one.")
    else:
        print(f"  distances: present, so the test is reported at every cutoff "
              f"({', '.join(str(c) for c in cutoffs)} A).")
    matched = [r for r in enr if r["background"] == "rgg_matched" and r["na_kind"] == "any"]
    if matched and not matched[0]["n_methylated"]:
        print("  matched null: no RGG patch holds both a modified and an unmodified arginine, "
              "so the comparison is not available on this set.")
    for r in matched:
        if r["n_methylated"]:
            print(f"  matched null at {r['cutoff_a']} A: {r['frac_methylated_near_na']} of "
                  f"modified vs {r['frac_unmethylated_near_na']} of unmodified arginines are "
                  f"near nucleic acid (p={r['p_fisher']}).")
    print("  Distances come from deposited structures only. An empty distance means the "
          "residue was not resolved in contact, never that it is far away.")


def cmd_network(cfg, args):
    paths = cfg["site_context"]["site_interactions"]
    if not paths:
        raise SystemExit(
            "No site_interactions tables. Set site_context.release with the marks you want in "
            "site_context.release_marks, or site_context.site_interactions explicitly.")
    # the mark a table covers is in its name (<mark>_site_interactions_<version>.tsv)
    marks = {p: Path(p).name.split("_site_interactions")[0] for p in paths}
    nodes, edges = network.build(paths, marks_by_path=marks, include=args.include)
    if not edges:
        raise SystemExit("No interaction records counted as evidence in those tables.")
    try:                      # annotate the proteins that are entities; the rest stand alone
        ents = entities.load(cfg)
        network.annotate(nodes, {e["uniprot"]: e for e in ents.values()
                                 if e.get("kind") == "protein" and e.get("uniprot")})
    except SystemExit:
        pass                  # no entity file: a network does not need one
    out = Path(args.out) if args.out else Path(cfg["workdir"]) / "network"
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / "nodes.tsv", nodes, network.NODE_COLS)
    write_tsv(out / "edges.tsv", edges, network.EDGE_COLS)
    (out / "network.html").write_text(netview.render(nodes, edges, title=args.title))
    s = network.summary(nodes, edges)
    print(f"Wrote {s['nodes']} nodes and {s['edges']} edges to {out}/")
    print(f"  open {out / 'network.html'} to look at it")
    print(f"  nodes: {s['proteins']} proteins ({s['modified_proteins']} carrying a modified "
          f"site), {s['nucleic_acids']} nucleic acid")
    print(f"  edges by kind: {s['by_kind']}")
    print(f"  edges by basis: {s['by_basis']}")
    print("  edges.tsv imports into Cytoscape as is (a, b, plus the attribute columns).")
    if not s["by_basis"].get("observed"):
        print("  No edge here is structure-backed: every one is predicted or reported.")


def _sequences_for(cfg, names: set[str]) -> dict[str, str]:
    """accession -> sequence, from the UniProt records `fetch` already cached.

    Network nodes are proteome-scoped, so most are not entities in the config; the
    cache is per accession, so a node that was never an entity simply has no entry
    and its pairs are skipped with a count rather than an error."""
    seqs = {}
    try:
        for e in entities.load(cfg).values():
            if e.get("kind") == "protein" and e.get("uniprot"):
                seqs[interactions.base_acc(e["uniprot"])] = e["sequence"]
    except SystemExit:
        pass
    cache = Path(cfg["workdir"]) / "uniprot"
    for acc in names - set(seqs):
        path = cache / f"{acc}.json"
        if path.exists():
            try:
                seqs[acc] = json.loads(path.read_text())["sequence"]["value"].upper()
            except (KeyError, ValueError):
                continue
    return seqs


def cmd_calibrate(cfg, args):
    edges_path = Path(args.edges) if args.edges else Path(cfg["workdir"]) / "network" / "edges.tsv"
    if not edges_path.exists():
        raise SystemExit(f"Missing {edges_path}. Run 'network' first.")
    edges = read_tsv(edges_path)
    names = {e[k] for e in edges for k in ("a", "b") if e.get("edge_kind") == "protein-protein"}
    seqs = _sequences_for(cfg, names)
    if not seqs:
        raise SystemExit(
            "No sequences available. Run 'fetch' with these proteins as entities, or point "
            "--edges at a network built from a set whose UniProt records are cached.")
    lengths = {n: len(s) for n, s in seqs.items()}
    rows, notes = calibrate.select_pairs(edges, lengths, n=args.n, seed=args.seed,
                                         max_residues=args.max_residues)
    if not rows:
        raise SystemExit(
            "No usable positives: the network has no protein-protein edge with basis "
            "'observed' whose sequences are available. Without known-true pairs there is "
            "nothing to calibrate against.")
    out = Path(args.out) if args.out else Path(cfg["workdir"]) / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / "manifest.tsv", rows, calibrate.MANIFEST_COLS)
    msa = {}
    if args.msa_dir:
        for n in names:
            cand = Path(args.msa_dir) / f"{n}.a3m"
            if cand.exists():
                msa[n] = str(cand)
    no_msa = calibrate.write_inputs(rows, seqs, out / "inputs", msa)
    s = calibrate.summary(rows)
    print(f"Wrote {s['jobs']} Boltz-2 jobs to {out / 'inputs'} "
          f"({s['positives']} positive, {s['decoys']} decoy)")
    if s["decoys"]:
        print(f"  median pair length: {s['median_residues_positive']} residues positive vs "
              f"{s['median_residues_decoy']} decoy (they should be close)")
    else:
        print("  no decoys: every candidate partner already has an edge to the bait, so this "
              "set cannot calibrate on its own")
    print(f"  estimated {calibrate.gpu_hours(rows):.1f} A100-GPU-hours, structure only, "
          "MSA time not included")
    if s["unpaired_positives"]:
        print(f"  {s['unpaired_positives']} positive(s) have no decoy; see the notes below")
    if no_msa:
        print(f"  {no_msa} chain(s) have no precomputed MSA: pass --use_msa_server to Boltz, "
              "which sends those sequences to a public server")
    for n in notes:
        print(f"  note: {n}")
    print("  Run them with Chaperone's boltz2 block, or `boltz predict <dir>` directly.")


def cmd_preflight(cfg, args):
    """Check the site file in seconds, before an array job can fail mid-run."""
    env = cfg["cluster"]["env"]
    if not Path(env).exists():
        raise SystemExit(f"preflight: site file not found: {env}")
    model = cfg["af3"]["model"]
    out = subprocess.run(["bash", "-c", _PREFLIGHT_SH, "_", env, model],
                         capture_output=True, text=True).stdout
    checks = [line.split("|", 3)[1:] for line in out.splitlines() if line.startswith("CHECK|")]
    if not any(c[0] == "env_sources" for c in checks):
        checks.insert(0, ["env_sources", "fail", f"checks did not run to the end: {env}"])
    runtime = next((ln.split("|", 1)[1] for ln in out.splitlines() if ln.startswith("RUNTIME|")), "")
    checks.append(["scheduler", *scheduler.submitter_available(cfg)])
    mock = runtime == "mock"
    if any(c[1] == "fail" for c in checks[:1]):
        pass                                   # the site file did not load: nothing to run
    elif args.no_run or mock:
        checks.append(["af3_run_help", "skip", "mock predictor" if mock else "--no-run given"])
    else:  # the real end-to-end check: start AF3 and print run_alphafold.py --help
        cmd = f'source "{env}" >/dev/null 2>&1 && AF3_GPU=0 AF3_VARIANT={model} AF3_LA_FLAGS= af3_run --help'
        try:
            r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                               timeout=args.timeout)
            text = r.stdout + r.stderr
            ok = r.returncode == 0 and "model_dir" in text
            checks.append(["af3_run_help", "ok" if ok else "fail",
                           "run_alphafold.py --help ran" if ok
                           else (r.stderr.strip().splitlines() or ["non-zero exit"])[-1][:160]])
            if ok and model == "af3_la":  # older AF3 releases lack the flag af3_la passes
                has = "fix_standalone_glycans" in text
                checks.append(["la_flag_supported", "ok" if has else "fail",
                               "--fix_standalone_glycans known" if has else
                               "this AF3 build has no --fix_standalone_glycans: update AF3, or "
                               "set AF3_LA_FLAGS='' to run af3_la without it"])
        except subprocess.TimeoutExpired:
            checks.append(["af3_run_help", "fail", f"timed out after {args.timeout}s"])
    print(f"site file: {env}  (runtime {runtime or '?'}, scheduler {cfg['cluster']['scheduler']}, "
          f"weights {model})")
    _report(checks, "preflight")


SMOKE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "smoke" / "inputs"


def cmd_smoke(cfg, args):
    """One pair, two states, MSA-free: proves runtime + GPU + weights work."""
    base = run_dir(cfg, "smoke")
    out = base / "outputs"
    names = sorted(p.stem for p in SMOKE_DIR.glob("*.json"))
    if args.check:
        checks = []
        for n in names:
            hits = list(out.glob(f"{n}/*summary_confidences.json")) or list(
                out.glob(f"**/{n}*summary_confidences.json"))
            checks.append([n, "ok" if hits else "fail",
                           str(hits[0]) if hits else f"no summary_confidences under {out}"])
        _report(checks, "smoke")
        return
    inputs = base / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for p in SMOKE_DIR.glob("*.json"):
        shutil.copy(p, inputs / p.name)
    (base / "tasks.txt").write_text(f"{inputs}\n")
    scheduler.submit(cfg, "infer", "af3_smoke", base / "tasks.txt", "infer", out,
                     workdir(cfg, "logs"), args.run)
    print(f"Then: stickermap -c {args.config} smoke --check")


def cmd_msa(cfg, args):
    print(json.dumps(assemble.write_msa_inputs(cfg, entities.load(cfg))))


def cmd_pairs(cfg, args):
    rows = combos.stage1_pairs(cfg, entities.load(cfg))
    write_tsv(_stage_file(cfg, 1, "combos.tsv"), rows, combos.S1_COLS)
    print(f"stage 1: {len(rows)} pair jobs")


def cmd_tiles(cfg, args):
    s1 = _need(_stage_file(cfg, 1, "scores.tsv"), "Run 'score --stage 1' first.")
    stats: dict = {}
    rows = combos.stage2_tiles(cfg, entities.load(cfg), s1, use_all=args.all, stats=stats)
    write_tsv(_stage_file(cfg, 2, "combos.tsv"), rows, combos.S2_COLS)
    s2 = cfg["stage2"]
    print(f"stage 2: {len(rows)} tile/domain jobs; tiles kept {stats['tiles_considered'] - stats['tiles_filtered']}"
          f" of {stats['tiles_considered']} (tile_filter: {s2['tile_filter']}); modified twins "
          f"{stats['twins']}, skipped {stats['twins_skipped']} (model_ptms: {s2['model_ptms']})")


def cmd_sets(cfg, args):
    s1 = _need(_stage_file(cfg, 1, "scores.tsv"), "Run 'score --stage 1' first.")
    s2_path = _stage_file(cfg, 2, "scores.tsv")
    s2 = read_tsv(s2_path) if s2_path.exists() else []
    interfaces = sites.collect_interfaces(s1, s2, cfg["stage3"]["metric"])
    found = sites.build_sites(interfaces, cfg["stage3"]["site_overlap"])
    site_table = sites.site_rows(found)
    ents = entities.load(cfg)
    window = cfg["site_context"]["window"]
    for row in site_table:
        ent = ents.get(row["entity"], {})
        near = sitecontext.sites_near(ent, parse_ranges(row["residues"]), window)
        row["modulators"] = ",".join(map(sitecontext.label, near))
    write_tsv(_stage_file(cfg, 3, "sites.tsv"), site_table,
              ["entity", "site", "residues", "n_interfaces", "partners", "modulators", "interfaces"])
    identity = sites.molecular_identity(ents)   # collapse PTM-state / control twins of one molecule
    write_tsv(_stage_file(cfg, 3, "valency.tsv"), sites.valency_rows(found, identity),
              ["entity", "n_sites", "n_partners", "contested_sites", "partners"])
    better_low = cfg["stage3"]["metric"] == "pae_min"
    ladder = sites.ladder_rows(found, identity, better_low)
    write_tsv(_stage_file(cfg, 3, "ladder.tsv"), ladder, sites.SITE_LADDER_COLS)
    modifiable = sites.modifiable_hubs(s2)
    rows, untested = sites.build_sets(found, cfg["stage3"]["max_sets_per_hub"], modifiable,
                                      identity, better_low)
    write_tsv(_stage_file(cfg, 3, "combos.tsv"), rows, sites.SET_COLS)
    mod_sets = sum(r["hub_state"] == "mod" for r in rows)
    print(f"stage 3: {len(interfaces)} interfaces, {len(found)} sites, {len(rows)} three-unit jobs "
          f"({mod_sets} modified-hub, {untested} partner pairs on different constructs left "
          f"untested); {len(ladder)} ladder rows")


def cmd_assemble(cfg, args):
    rows = _need(_stage_file(cfg, args.stage, "combos.tsv"), "Run pairs/tiles/sets first.")
    print(json.dumps(assemble.write_inputs(cfg, entities.load(cfg), args.stage, rows)))


def cmd_submit(cfg, args):
    step = "msa" if args.step == "msa" else "infer"
    if args.step == "msa":
        base = workdir(cfg, "msa")          # the data pipeline does not use the weights
    else:
        base = run_dir(cfg, "benchmark" if args.step == "bench" else f"stage{args.step[1:]}")
    scheduler.submit(cfg, step, f"af3_{args.step}", base / "tasks.txt", step, base / "outputs",
                     workdir(cfg, "logs"), args.run)


def cmd_bench_prepare(cfg, args):
    ents = entities.load(cfg)
    rows = benchmark.read_benchmark(args.file, ents)
    write_tsv(run_dir(cfg, "benchmark") / "combos.tsv", rows, benchmark.BENCH_COLS)
    n_pos = sum(r["label"] == "positive" for r in rows)
    n_dec = sum(r["label"] == "decoy" for r in rows)
    n_kd = sum(bool(r["kd_um"]) for r in rows)
    print(f"benchmark: {n_pos} positives, {n_dec} decoys, {n_kd} with a Kd "
          f"({len(rows) - n_pos - n_dec} unlabelled)")
    print(json.dumps(assemble.write_inputs(cfg, ents, "benchmark", rows)))


def cmd_bench_score(cfg, args):
    base = run_dir(cfg, "benchmark")
    rows, missing = benchmark.score_rows(cfg, _need(base / "combos.tsv", "Run bench-prepare first."),
                                         entities.load(cfg))
    write_tsv(base / "scores.tsv", rows)
    summary, curves, calibration = benchmark.evaluate(cfg, rows)
    write_tsv(base / "summary.tsv", summary, benchmark.SUMMARY_COLS)
    write_tsv(base / "curves.tsv", curves, benchmark.CURVE_COLS)
    print(f"benchmark: scored {len(rows)} jobs, {missing} without output")
    lad = benchmark.ladder(rows)
    if lad:
        write_tsv(base / "ladder.tsv", lad, benchmark.LADDER_COLS)
        print("affinity ladder (c_index: share of known-order pairs ranked correctly; 0.5 = chance):")
        for r in lad:
            if r["series"] == "ALL" or len({x["series"] for x in lad}) == 1:
                print(f"  {r['series']:8s} {r['metric']:11s} c_index={r['c_index'] or '-'} "
                      f"over {r['comparable_pairs']} pairs; same-modification pairs only: "
                      f"{r['c_index_mod_matched'] or '-'} over {r['mod_matched_pairs']}")
    for r in summary:
        print("  stage {stage} {metric:9s} n={n_positive}+/{n_decoy}-  AUROC={a}  AP={ap}  "
              "threshold={t} (precision {p}, recall {rc})".format(
                  a=r.get("auroc", "-"), ap=r.get("average_precision", "-"),
                  t=r.get("threshold", "none"), p=r.get("precision", "-"),
                  rc=r.get("recall", "-"), **r))
    if not calibration:
        print(f"No usable calibration: need >= {cfg['benchmark']['min_per_class']} positives and "
              f"decoys per stage, and a cutoff reaching precision "
              f"{cfg['benchmark']['target_precision']} for the stage's configured metric.")
    elif args.apply:
        path = calibration_path(cfg)
        path.write_text(json.dumps(calibration, indent=1))
        print(f"Wrote {path}: " + ", ".join(f"{k} {v['metric']}>={v['threshold']}"
              if v["metric"] != "pae_min" else f"{k} pae_min<={v['threshold']}"
              for k, v in calibration.items()))
    else:
        print("Calibration available; rerun with --apply to use it for later scoring.")


def cmd_bench_compare(cfg, args):
    """Compare two weight sets on one benchmark (default: af3 vs af3_la)."""
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    if len(names) != 2 or any(m not in MODELS for m in names):
        raise SystemExit(f"--models takes two of: {', '.join(MODELS)}")
    scored = []
    for m in names:
        c = dict(cfg, af3=dict(cfg["af3"], model=m))
        path = run_dir(c, "benchmark") / "scores.tsv"
        scored.append(_need(path, f"No scores for {m}: run bench-prepare, submit --step bench "
                                  f"and bench-score with --model {m}."))
    summary, lad, paired = benchmark.compare(*scored, n_boot=args.bootstrap)
    out = workdir(cfg, f"benchmark_compare_{names[0]}_vs_{names[1]}")
    write_tsv(out / "summary.tsv", summary, benchmark.COMPARE_SUMMARY_COLS)
    write_tsv(out / "ladder.tsv", lad, benchmark.COMPARE_LADDER_COLS)
    write_tsv(out / "paired.tsv", paired)
    ref, alt = names
    print(f"{alt} vs {ref} on {len(paired)} jobs scored under both (delta = {alt} - {ref}; "
          f"95% bootstrap CI over jobs)")
    for r in summary:
        print(f"  stage {r['stage']} {r['metric']:11s} AUROC {r['auroc_ref']} -> {r['auroc_alt']}"
              f"  delta {r['delta']:+} [{r['delta_ci_low']}, {r['delta_ci_high']}]")
    for r in lad:
        print(f"  {r['series']:8s} {r['metric']:11s} c_index {r['c_index_ref'] or '-'} -> "
              f"{r['c_index_alt'] or '-'} over {r['comparable_pairs']} pairs  "
              f"CI [{r['delta_ci_low']}, {r['delta_ci_high']}]; same-modification pairs "
              f"{r['c_index_mod_matched_ref'] or '-'} -> {r['c_index_mod_matched_alt'] or '-'}")
    print(f"Wrote {out}/summary.tsv, ladder.tsv, paired.tsv. A CI that spans 0 means the "
          "benchmark cannot tell the weights apart.")


def cmd_report(cfg, args):
    from . import report
    out = Path(cfg["workdir"]) / "REPORT.md"
    out.write_text(report.build(cfg))
    print(f"Wrote {out}")


def cmd_figures(cfg, args):
    written = figures.build(cfg, entities.load(cfg), sticker_entity=args.entity)
    print(f"Wrote {len(written) - 1} figures + report: {written.get('report')}")


def cmd_hypotheses(cfg, args):
    from . import hypotheses
    rows = hypotheses.build(cfg, entities.load(cfg))
    out = Path(cfg["workdir"]) / "hypotheses.tsv"
    write_tsv(out, rows, hypotheses.HYP_COLS)
    matched = sum(r["token_matched"] == "True" for r in rows)
    print(f"Wrote {len(rows)} PTM-dependent hypotheses ({matched} token-matched SDMA/ADMA) to {out}.")


def cmd_score(cfg, args):
    stage = args.stage
    rows = _need(_stage_file(cfg, stage, "combos.tsv"), "Run pairs/tiles/sets first.")
    if stage == 3:
        out, missing = sites.score_sets(cfg, rows, entities.load(cfg))
        write_tsv(_stage_file(cfg, 3, "scores.tsv"), out)
        print(f"stage 3: scored {len(out)} jobs, {missing} without output")
        return
    ents = entities.load(cfg)
    out, missing = score.score_pairs(cfg, stage, rows, ents)
    cols = (combos.S1_COLS if stage == 1 else combos.S2_COLS) + score.PAIR_COLS
    metric = cfg[f"stage{stage}"]["metric"]
    window = cfg["site_context"]["window"]
    score.annotate_modulators(out, ents, window)
    cols += score.MOD_COLS
    if stage == 2:
        score.add_ptm_delta(out, metric)
        score.add_iso_delta(out, metric, ents)
        cols += ["delta_mod", "delta_iso"]
        motifs = score.call_motifs(out, metric)
        for m in motifs:
            near = sitecontext.sites_near(ents.get(m["protein"], {}),
                                          parse_ranges(m["motif_footprint"]), window)
            m["modulators"] = ",".join(map(sitecontext.label, near))
        write_tsv(_stage_file(cfg, 2, "motifs.tsv"), motifs,
                  ["protein", "target", "state", "tiles_span", "n_tiles", "best_job",
                   f"best_{metric}", "motif_footprint", "target_footprint", "modulators"])
    write_tsv(_stage_file(cfg, stage, "scores.tsv"), out, cols)
    hits = sum(r["hit"] == "True" for r in out)
    source = "calibrated" if f"stage{stage}" in cfg["calibrated"] else "config"
    print(f"stage {stage}: scored {len(out)} jobs, {hits} hits ({metric} threshold "
          f"{cfg[f'stage{stage}']['threshold']}, {source}), {missing} without output")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stickermap", description=__doc__)
    ap.add_argument("-c", "--config", default="config.yaml")
    ap.add_argument("--model", choices=sorted(MODELS),
                    help="AF3 weights for this command (overrides af3.model): af3 or af3_la. "
                         "Runs under other weights live in their own directories (work/stage1_af3_la).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="stage 0: resolve entities (UniProt download)").set_defaults(fn=cmd_fetch)
    sub.add_parser("msa", help="write per-chain data-pipeline jobs").set_defaults(fn=cmd_msa)
    sub.add_parser("pairs", help="stage 0/1: rank and select pairs").set_defaults(fn=cmd_pairs)
    p = sub.add_parser("tiles", help="stage 2: tile IDRs of stage 1 hits")
    p.add_argument("--all", action="store_true", help="tile every stage 1 pair, not only hits")
    p.set_defaults(fn=cmd_tiles)
    sub.add_parser("sets", help="stage 3: sites, valency, three-unit jobs").set_defaults(fn=cmd_sets)
    p = sub.add_parser("assemble", help="write AF3 input JSONs for a stage")
    p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    p.set_defaults(fn=cmd_assemble)
    p = sub.add_parser("submit", help="print (or run) the array submission for a step")
    p.add_argument("--step", choices=("msa", "s1", "s2", "s3", "bench"), required=True)
    p.add_argument("--run", action="store_true", help="submit (or, for scheduler local, run) instead of printing")
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser("score", help="parse AF3 outputs for a stage")
    p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("context-priors", help="stage 0: priors from shared condensates and partners")
    p.add_argument("--min-score", type=float, default=2.0,
                   help="lowest CD-CODE confidence (0-5) for a shared condensate to count")
    p.add_argument("--out", help="output TSV (default: <workdir>/context_priors.tsv)")
    p.add_argument("--compartment-penalty", type=float, default=0.5,
                   help="weight multiplier when two proteins' eCLIP RNA targets gather in "
                        "disjoint compartments (1.0 = off)")
    p.set_defaults(fn=cmd_context_priors)
    p = sub.add_parser("site-priors", help="stage 0: priors (and a benchmark) from PTM_Pipeline site_interactions")
    p.add_argument("--benchmark", action="store_true",
                   help="also write a positive/decoy stage-1 benchmark from observed PDB interfaces")
    p.add_argument("--out", help="output priors TSV (default: <workdir>/priors_site_interactions.tsv)")
    p.set_defaults(fn=cmd_site_priors)
    p = sub.add_parser("preflight", help="check the site file (runtime, image, weights, databases) before submitting")
    p.add_argument("--no-run", action="store_true", help="skip starting the container")
    p.add_argument("--timeout", type=int, default=300, help="seconds for af3_run --help")
    p.set_defaults(fn=cmd_preflight)
    p = sub.add_parser("smoke", help="one-pair AF3 test of runtime, GPU and weights")
    p.add_argument("--run", action="store_true", help="submit instead of printing")
    p.add_argument("--check", action="store_true", help="check the smoke outputs exist")
    p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("controls",
                       help="stage 0: composition-matched scramble entities for low-complexity tiles")
    p.add_argument("--top2-frac", type=float, default=0.7,
                   help="a tile is low-complexity if its two commonest residues cover this fraction")
    p.add_argument("--isomeric", action="store_true",
                   help="instead, emit isomeric-PTM twins (SDMA<->ADMA): a token-matched control")
    p.add_argument("--out", help="output JSON (default: <workdir>/control_entities.json)")
    p.set_defaults(fn=cmd_controls)
    p = sub.add_parser("report", help="write work/REPORT.md: claim levels, empirical FDR, controls")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("figures", help="draft SVG figures + an HTML dashboard from the stage/benchmark tables")
    p.add_argument("--entity", help="protein for the sticker map (default: most-tiled with PTM sites)")
    p.set_defaults(fn=cmd_figures)
    p = sub.add_parser("hypotheses", help="write work/hypotheses.tsv: each PTM-dependent hit as a testable claim")
    p.set_defaults(fn=cmd_hypotheses)
    p = sub.add_parser("context-nucleic-acids",
                       help="stage 0: RNA/DNA entities from PDB contact windows and RNA Bind-n-Seq")
    p.add_argument("--kinds", default="rna", help="rna, dna or rna,dna (DNA is duplex unless --ss-dna)")
    p.add_argument("--max-windows", type=int, default=3, help="PDB windows per protein and kind (RNA, DNA)")
    p.add_argument("--min-len", type=int, default=8, help="shortest window kept (nt)")
    p.add_argument("--rbns-repeats", type=int, default=4, help="copies of the top 5-mer in a probe")
    p.add_argument("--ss-dna", action="store_true",
                   help="keep DNA windows single-stranded (default: add the complementary strand)")
    p.add_argument("--out", help="output JSON (default: <workdir>/context_nucleic_acids.json)")
    p.set_defaults(fn=cmd_context_nucleic_acids)
    p = sub.add_parser("localize",
                       help="place modified residues against nucleic-acid surfaces (no AF3 run)")
    p.add_argument("--marks", default="methylarginine", help="marks to place (comma-separated)")
    p.add_argument("--cutoff", type=float, default=5.0,
                   help="angstroms from a nucleic-acid atom that counts as a contact")
    p.add_argument("--out", help="output TSV (default: <workdir>/site_localization.tsv)")
    p.set_defaults(fn=cmd_localize)
    p = sub.add_parser("network",
                       help="interaction network of modified proteins and nucleic acids (no AF3 run)")
    p.add_argument("--include", default="all", choices=["all", "protein", "na"],
                   help="all edges, protein-protein only, or only edges touching a nucleic acid")
    p.add_argument("--title", default="Modification network", help="title on the HTML picture")
    p.add_argument("--out", help="output directory (default: <workdir>/network)")
    p.set_defaults(fn=cmd_network)
    p = sub.add_parser("calibrate",
                       help="pairs with a known answer, to read a co-folding screen by")
    p.add_argument("--n", type=int, default=250, help="positives to select (each gets a decoy)")
    p.add_argument("--seed", type=int, default=0, help="selection seed")
    p.add_argument("--max-residues", type=int, default=1600,
                   help="skip pairs longer than this (runtime grows with length squared)")
    p.add_argument("--edges", help="network edges.tsv (default: <workdir>/network/edges.tsv)")
    p.add_argument("--msa-dir", help="directory of <accession>.a3m files to reference")
    p.add_argument("--out", help="output directory (default: <workdir>/calibration)")
    p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("bench-prepare", help="benchmark: write jobs for positives and decoys")
    p.add_argument("--file", required=True, help="benchmark TSV (see stickermap/benchmark.py)")
    p.set_defaults(fn=cmd_bench_prepare)
    p = sub.add_parser("bench-score", help="benchmark: curves, AUROC and calibrated thresholds")
    p.add_argument("--apply", action="store_true",
                   help="write calibration.json so later scoring uses the calibrated thresholds")
    p.set_defaults(fn=cmd_bench_score)
    p = sub.add_parser("bench-compare", help="benchmark: compare two weight sets (af3 vs af3_la)")
    p.add_argument("--models", default="af3,af3_la", help="reference,alternative")
    p.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples for CIs")
    p.set_defaults(fn=cmd_bench_compare)
    args = ap.parse_args(argv)
    args.fn(load_config(args.config, model=args.model), args)

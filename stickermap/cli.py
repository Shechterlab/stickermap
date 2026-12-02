"""Command-line entry point: python -m stickermap <command> -c config.yaml"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from . import assemble, benchmark, combos, entities, score, sites
from .common import load_config, read_tsv, workdir, write_tsv


def _stage_file(cfg, stage, name) -> Path:
    return workdir(cfg, f"stage{stage}") / name


def _need(path: Path, hint: str) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Missing {path}. {hint}")
    return read_tsv(path)


def cmd_fetch(cfg, args):
    ents = entities.resolve(cfg)
    for name, e in ents.items():
        extra = (f"domains={len(e['domains'])} idrs={len(e['idrs'])} ptms={len(e['ptms'])} "
                 f"msa={e['msa']}") if e["kind"] == "protein" else f"copies={e['copies']}"
        print(f"{name:14s} {e['kind']:8s} len={len(e['sequence']):5d} {extra}")


def cmd_msa(cfg, args):
    print(json.dumps(assemble.write_msa_inputs(cfg, entities.load(cfg))))


def cmd_pairs(cfg, args):
    rows = combos.stage1_pairs(cfg, entities.load(cfg))
    write_tsv(_stage_file(cfg, 1, "combos.tsv"), rows, combos.S1_COLS)
    print(f"stage 1: {len(rows)} pair jobs")


def cmd_tiles(cfg, args):
    s1 = _need(_stage_file(cfg, 1, "scores.tsv"), "Run 'score --stage 1' first.")
    rows = combos.stage2_tiles(cfg, entities.load(cfg), s1, use_all=args.all)
    write_tsv(_stage_file(cfg, 2, "combos.tsv"), rows, combos.S2_COLS)
    print(f"stage 2: {len(rows)} tile/domain jobs")


def cmd_sets(cfg, args):
    s1 = _need(_stage_file(cfg, 1, "scores.tsv"), "Run 'score --stage 1' first.")
    s2_path = _stage_file(cfg, 2, "scores.tsv")
    s2 = read_tsv(s2_path) if s2_path.exists() else []
    interfaces = sites.collect_interfaces(s1, s2, cfg["stage3"]["metric"])
    found = sites.build_sites(interfaces, cfg["stage3"]["site_overlap"])
    write_tsv(_stage_file(cfg, 3, "sites.tsv"), sites.site_rows(found),
              ["entity", "site", "residues", "n_interfaces", "partners", "interfaces"])
    write_tsv(_stage_file(cfg, 3, "valency.tsv"), sites.valency_rows(found),
              ["entity", "n_sites", "n_partners", "contested_sites", "partners"])
    rows, untested = sites.build_sets(found, cfg["stage3"]["max_sets_per_hub"])
    write_tsv(_stage_file(cfg, 3, "combos.tsv"), rows, sites.SET_COLS)
    print(f"stage 3: {len(interfaces)} interfaces, {len(found)} sites, {len(rows)} three-unit "
          f"jobs ({untested} partner pairs on different constructs left untested)")


def cmd_assemble(cfg, args):
    rows = _need(_stage_file(cfg, args.stage, "combos.tsv"), "Run pairs/tiles/sets first.")
    print(json.dumps(assemble.write_inputs(cfg, entities.load(cfg), args.stage, rows)))


def cmd_submit(cfg, args):
    step = "msa" if args.step == "msa" else "infer"
    base = workdir(cfg, {"msa": "msa", "bench": "benchmark"}.get(args.step) or f"stage{args.step[1:]}")
    tasks = [t for t in (base / "tasks.txt").read_text().splitlines() if t]
    if not tasks:
        print("Nothing to submit.")
        return
    s = cfg["slurm"][step]
    logs = workdir(cfg, "logs")
    cmd = ["sbatch", f"--array=0-{len(tasks) - 1}%{s['max_parallel']}",
           f"--partition={s['partition']}", f"--cpus-per-task={s['cpus']}", f"--mem={s['mem']}",
           f"--time={s['time']}", f"--job-name=af3_{args.step}",
           f"--output={logs}/%x_%A_%a.out", f"--export=ALL,AF3_ENV={cfg['slurm']['env']}"]
    if s.get("gres"):
        cmd.append(f"--gres={s['gres']}")
    cmd += [str(Path(__file__).resolve().parents[1] / "slurm" / "af3_array.sbatch"), str(base / "tasks.txt"),
            step, str(base / "outputs")]
    print(shlex.join(cmd))
    if args.run:
        subprocess.run(cmd, check=True)


def cmd_bench_prepare(cfg, args):
    ents = entities.load(cfg)
    rows = benchmark.read_benchmark(args.file, ents)
    write_tsv(workdir(cfg, "benchmark") / "combos.tsv", rows, benchmark.BENCH_COLS)
    n_pos = sum(r["label"] == "positive" for r in rows)
    print(f"benchmark: {n_pos} positives, {len(rows) - n_pos} decoys")
    print(json.dumps(assemble.write_inputs(cfg, ents, "benchmark", rows)))


def cmd_bench_score(cfg, args):
    base = workdir(cfg, "benchmark")
    rows, missing = benchmark.score_rows(cfg, _need(base / "combos.tsv", "Run bench-prepare first."))
    write_tsv(base / "scores.tsv", rows)
    summary, curves, calibration = benchmark.evaluate(cfg, rows)
    write_tsv(base / "summary.tsv", summary, benchmark.SUMMARY_COLS)
    write_tsv(base / "curves.tsv", curves, benchmark.CURVE_COLS)
    print(f"benchmark: scored {len(rows)} jobs, {missing} without output")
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
        path = Path(cfg["workdir"]) / "calibration.json"
        path.write_text(json.dumps(calibration, indent=1))
        print(f"Wrote {path}: " + ", ".join(f"{k} {v['metric']}>={v['threshold']}"
              if v["metric"] != "pae_min" else f"{k} pae_min<={v['threshold']}"
              for k, v in calibration.items()))
    else:
        print("Calibration available; rerun with --apply to use it for later scoring.")


def cmd_score(cfg, args):
    stage = args.stage
    rows = _need(_stage_file(cfg, stage, "combos.tsv"), "Run pairs/tiles/sets first.")
    if stage == 3:
        out, missing = sites.score_sets(cfg, rows)
        write_tsv(_stage_file(cfg, 3, "scores.tsv"), out)
        print(f"stage 3: scored {len(out)} jobs, {missing} without output")
        return
    out, missing = score.score_pairs(cfg, stage, rows)
    cols = (combos.S1_COLS if stage == 1 else combos.S2_COLS) + score.PAIR_COLS
    metric = cfg[f"stage{stage}"]["metric"]
    if stage == 2:
        score.add_ptm_delta(out, metric)
        cols.append("delta_mod")
        write_tsv(_stage_file(cfg, 2, "motifs.tsv"), score.call_motifs(out, metric),
                  ["protein", "target", "state", "tiles_span", "n_tiles", "best_job",
                   f"best_{metric}", "motif_footprint", "target_footprint"])
    write_tsv(_stage_file(cfg, stage, "scores.tsv"), out, cols)
    hits = sum(r["hit"] == "True" for r in out)
    source = "calibrated" if f"stage{stage}" in cfg["calibrated"] else "config"
    print(f"stage {stage}: scored {len(out)} jobs, {hits} hits ({metric} threshold "
          f"{cfg[f'stage{stage}']['threshold']}, {source}), {missing} without output")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stickermap", description=__doc__)
    ap.add_argument("-c", "--config", default="config.yaml")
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
    p = sub.add_parser("submit", help="print (or run) the sbatch command for a step")
    p.add_argument("--step", choices=("msa", "s1", "s2", "s3", "bench"), required=True)
    p.add_argument("--run", action="store_true", help="execute sbatch instead of printing it")
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser("score", help="parse AF3 outputs for a stage")
    p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("bench-prepare", help="benchmark: write jobs for positives and decoys")
    p.add_argument("--file", required=True, help="benchmark TSV (see stickermap/benchmark.py)")
    p.set_defaults(fn=cmd_bench_prepare)
    p = sub.add_parser("bench-score", help="benchmark: curves, AUROC and calibrated thresholds")
    p.add_argument("--apply", action="store_true",
                   help="write calibration.json so later scoring uses the calibrated thresholds")
    p.set_defaults(fn=cmd_bench_score)
    args = ap.parse_args(argv)
    args.fn(load_config(args.config), args)

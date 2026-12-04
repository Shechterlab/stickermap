"""Turn combos (lists of units) into AF3 input JSONs, bucketed for Slurm arrays."""
from __future__ import annotations

import itertools
import json
import shutil
import string
from pathlib import Path

from . import msa, ptm
from .common import NA_KINDS, Unit, read_json, run_dir, workdir, write_tsv
from .entities import unit_sequence


def chain_ids(units: list[Unit], entities: dict | None = None) -> list[list[str]]:
    """Chain IDs per unit, in order: A, B, ... Z, AA, AB, ...

    A duplex DNA unit (entity with a ``complement``) gets one extra ID for its
    second strand.
    """
    letters = string.ascii_uppercase
    pool = itertools.chain(letters, ("".join(p) for p in itertools.product(letters, repeat=2)))
    def strands(u):
        return u.copies + (1 if u.kind == "dna" and entities and entities.get(u.entity, {}).get(
            "complement") else 0)
    return [[next(pool) for _ in range(strands(u))] for u in units]


def unit_tokens(unit: Unit, ent: dict) -> int:
    n = len(unit_sequence(unit, ent))
    if unit.kind in NA_KINDS:
        n += sum(ptm.extra_tokens(m["ccd"]) for m in ent["modifications"])
        n += len(ent.get("complement") or "")  # duplex DNA second strand
    elif unit.state == "mod":
        n += sum(ptm.extra_tokens(s["ccd"]) for s in ent["ptms"]
                 if unit.start <= s["pos"] <= unit.end)
    return n * unit.copies


class Assembler:
    def __init__(self, cfg: dict, entities: dict):
        self.cfg, self.ents = cfg, entities
        self.msa_out = Path(cfg["workdir"]) / "msa" / "outputs"
        self._cache: dict[str, dict] = {}

    def _msa_block(self, name: str, kind: str) -> dict:
        name = self.ents[name].get("msa_source", name)
        if name not in self._cache:
            job = msa.msa_job(name)
            path = self.msa_out / job / f"{job}_data.json"
            if not path.exists():
                raise FileNotFoundError(f"No MSA for {name}: expected {path}. Run the msa step.")
            self._cache[name] = read_json(path)["sequences"][0][kind]
        return self._cache[name]

    def chain(self, unit: Unit, ids: list[str]) -> list[dict]:
        ent = self.ents[unit.entity]
        if unit.kind in NA_KINDS:
            comp = ent.get("complement") or ""
            strand_ids = ids[:-1] if comp else ids  # last id is the complement strand
            block: dict = {"id": strand_ids if len(strand_ids) > 1 else strand_ids[0],
                           "sequence": unit_sequence(unit, ent)}
            if ent["modifications"]:
                block["modifications"] = [{"modificationType": m["ccd"], "basePosition": m["pos"]}
                                          for m in ent["modifications"]]
            if unit.kind == "rna":  # "" = MSA-free; DNA takes no MSA field
                if ent.get("msa_a3m"):            # a provided alignment, embedded verbatim
                    block["unpairedMsa"] = Path(ent["msa_a3m"]).read_text()
                elif ent["msa"]:                  # AF3 built it in the data pipeline step
                    block["unpairedMsa"] = self._msa_block(unit.entity, "rna")["unpairedMsa"]
                else:                             # MSA-free (single sequence)
                    block["unpairedMsa"] = ""
            out = [{unit.kind: block}]
            if comp:  # duplex: a second, complementary DNA chain
                out.append({"dna": {"id": ids[-1], "sequence": comp}})
            return out
        block = {"id": ids if len(ids) > 1 else ids[0], "sequence": unit_sequence(unit, ent)}

        if unit.state == "mod":
            mods = [{"ptmType": s["ccd"], "ptmPosition": s["pos"] - unit.offset}
                    for s in ent["ptms"] if unit.start <= s["pos"] <= unit.end]
            if mods:
                block["modifications"] = mods
        if not ent["msa"]:  # MSA-free and template-free (custom peptides, repeats)
            block.update(unpairedMsa="", pairedMsa="", templates=[])
            return [{"protein": block}]
        data = self._msa_block(unit.entity, "protein")
        if unit.start == 1 and unit.end == len(ent["sequence"]):
            block.update(unpairedMsa=data["unpairedMsa"], pairedMsa=data["pairedMsa"],
                         templates=data.get("templates") or [])
            return [{"protein": block}]
        else:
            cov = self.cfg["stage2"]["min_msa_coverage"]
            block.update(
                unpairedMsa=msa.slice_a3m(data["unpairedMsa"], unit.start, unit.end, cov),
                pairedMsa=msa.slice_a3m(data["pairedMsa"], unit.start, unit.end, cov),
                templates=msa.slice_templates(data.get("templates"), unit.start, unit.end))
        return [{"protein": block}]

    def job(self, name: str, units: list[Unit]) -> dict:
        return {"name": name, "modelSeeds": list(self.cfg["af3"]["seeds"]),
                "sequences": [c for u, ids in zip(units, chain_ids(units, self.ents))
                              for c in self.chain(u, ids)],
                "dialect": "alphafold3", "version": 2}

    def tokens(self, units: list[Unit]) -> int:
        return sum(unit_tokens(u, self.ents[u.entity]) for u in units)


def is_done(out_dir: Path, job: str) -> bool:
    return (out_dir / job / f"{job}_summary_confidences.json").exists()


def stage_dirname(stage) -> str:
    return stage if isinstance(stage, str) else f"stage{stage}"


def write_inputs(cfg: dict, entities: dict, stage, combos: list[dict]) -> dict:
    """Write input JSONs for unfinished jobs, grouped by token bucket into chunks.

    Each chunk directory is one array task, so JAX compiles once per task.
    """
    asm = Assembler(cfg, entities)
    stage_dir = run_dir(cfg, stage_dirname(stage))
    out_dir, in_dir = stage_dir / "outputs", stage_dir / "inputs"
    out_dir.mkdir(exist_ok=True)
    shutil.rmtree(in_dir, ignore_errors=True)
    in_dir.mkdir()
    buckets = sorted(cfg["af3"]["buckets"])
    by_bucket: dict[int, list[tuple[str, list[Unit]]]] = {}
    skipped, done = [], 0
    for row in combos:
        units = [Unit.parse(u) for u in row["units"].split(";")]
        if is_done(out_dir, row["job"]):
            done += 1
            continue
        n = asm.tokens(units)
        if n > cfg["af3"]["max_tokens"]:
            skipped.append({"job": row["job"], "tokens": n, "reason": "over af3.max_tokens"})
            continue
        bucket = next((b for b in buckets if b >= n), n)
        by_bucket.setdefault(bucket, []).append((row["job"], units))
    tasks, per = [], cfg["af3"]["jobs_per_task"]
    for bucket in sorted(by_bucket):
        jobs = by_bucket[bucket]
        for i in range(0, len(jobs), per):
            chunk = in_dir / f"b{bucket:04d}_c{i // per:03d}"
            chunk.mkdir()
            for name, units in jobs[i:i + per]:
                (chunk / f"{name}.json").write_text(json.dumps(asm.job(name, units)))
            tasks.append(str(chunk))
    (stage_dir / "tasks.txt").write_text("".join(t + "\n" for t in tasks))
    write_tsv(stage_dir / "skipped.tsv", skipped, ["job", "tokens", "reason"])
    return {"written": sum(len(v) for v in by_bucket.values()), "tasks": len(tasks),
            "already_done": done, "skipped": len(skipped),
            "by_bucket": {b: len(v) for b, v in sorted(by_bucket.items())}}


def write_msa_inputs(cfg: dict, entities: dict) -> dict:
    """One data-pipeline job per unique parent protein (or RNA with msa: true)."""
    msa_dir = workdir(cfg, "msa")
    out_dir, in_dir = msa_dir / "outputs", msa_dir / "inputs"
    out_dir.mkdir(exist_ok=True)
    shutil.rmtree(in_dir, ignore_errors=True)
    in_dir.mkdir()
    tasks, done, shared = [], 0, 0
    for name, ent in entities.items():
        if not ent.get("msa") or ent["kind"] == "dna" or ent.get("msa_a3m"):
            continue  # provided-A3M RNA embeds its own alignment; no pipeline job
        if ent.get("msa_source", name) != name:
            shared += 1
            continue
        job = msa.msa_job(name)
        if (out_dir / job / f"{job}_data.json").exists():
            done += 1
            continue
        chunk = in_dir / job
        chunk.mkdir()
        (chunk / f"{job}.json").write_text(json.dumps({
            "name": job, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
            "sequences": [{ent["kind"]: {"id": "A", "sequence": ent["sequence"]}}]}))
        tasks.append(str(chunk))
    (msa_dir / "tasks.txt").write_text("".join(t + "\n" for t in tasks))
    return {"written": len(tasks), "already_done": done, "sharing_another_msa": shared}

"""Submit array jobs to whatever runs them: Slurm, this machine, or a command template.

Every backend starts ``site/array_task.sh`` once per task, with the site file
(``cluster.env``) in ``AF3_ENV``. The task script reads its index from the
scheduler's own variable (Slurm, PBS, LSF, SGE), so adding a scheduler means
writing a submit command, not changing the pipeline.

``cluster.scheduler``:
  slurm     sbatch --array, built from the resource block (queue, cpus, mem,
            time, gpus or a raw gres, max_parallel, extra flags)
  local     run the tasks one after another here (workstation, cloud VM, dry run)
  template  a command with {placeholders}; ``cluster.template`` is one string or
            {msa: ..., infer: ...}. Placeholders: name n last max_parallel queue
            cpus mem mem_gb time time_hm time_hms gpus logs script tasks mode outdir env model.
            n counts tasks (for schedulers whose arrays start at 1); last = n-1
            (for arrays from 0). See site/examples/ for PBS Pro, LSF and SGE.
"""
from __future__ import annotations

import math
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from .common import REPO

TASK_SCRIPT = REPO / "site" / "array_task.sh"


def mem_gb(mem: str) -> int:
    """'64G' -> 64, '500M' -> 1, '1T' -> 1024 (rounded up to whole GB)."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]?)B?", str(mem).strip(), re.I)
    if not m:
        raise SystemExit(f"Cannot read memory '{mem}' (use e.g. 64G)")
    scale = {"K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1, "T": 1024, "": 1}[m.group(2).upper()]
    return max(1, math.ceil(float(m.group(1)) * scale))


def slurm_seconds(t: str) -> int:
    """Seconds from a Slurm time string. Slurm reads a value without '-' as
    minutes, minutes:seconds or hours:minutes:seconds, and one with '-' as
    days-hours[:minutes[:seconds]] (sbatch --time docs)."""
    t = str(t).strip()
    days = 0
    if "-" in t:
        d, _, t = t.partition("-")
        days = int(d)
        p = [int(x) for x in t.split(":")] + [0, 0, 0]
        h, m, s = p[0], p[1], p[2]
    else:
        p = [int(x) for x in t.split(":")]
        if len(p) == 1:
            h, m, s = 0, p[0], 0               # minutes
        elif len(p) == 2:
            h, m, s = 0, p[0], p[1]            # minutes:seconds
        else:
            h, m, s = p[0], p[1], p[2]         # hours:minutes:seconds
    return ((days * 24 + h) * 60 + m) * 60 + s


def time_hm(t: str) -> str:
    """Hours:minutes, rounded up to the minute (LSF -W). '30:00' (30 min) -> '0:30',
    '08:00:00' -> '8:00', '1-02:30:00' -> '26:30'."""
    mins = -(-slurm_seconds(t) // 60)          # ceil, so a limit is never under-requested
    return f"{mins // 60}:{mins % 60:02d}"


def time_hms(t: str) -> str:
    """HH:MM:SS (PBS walltime, SGE h_rt), normalised: '1-02:30:00' -> '26:30:00'."""
    s = slurm_seconds(t)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def count_tasks(tasks: Path) -> int:
    return sum(1 for line in tasks.read_text().splitlines() if line.strip())


def _fields(cfg: dict, step: str, name: str, tasks: Path, mode: str, outdir: Path,
            logs: Path) -> dict:
    res = cfg["cluster"][step]
    n = count_tasks(tasks)
    return {"name": name, "n": n, "last": n - 1, "max_parallel": res.get("max_parallel", n),
            "queue": res.get("queue", ""), "cpus": res.get("cpus", 1), "mem": res.get("mem", "8G"),
            "mem_gb": mem_gb(res.get("mem", "8G")), "time": res.get("time", "01:00:00"),
            "time_hm": time_hm(res.get("time", "01:00:00")),
            "time_hms": time_hms(res.get("time", "01:00:00")), "gpus": res.get("gpus", 0),
            "logs": str(logs), "script": str(TASK_SCRIPT), "tasks": str(tasks), "mode": mode,
            "outdir": str(outdir), "env": cfg["cluster"]["env"],
            "model": cfg["af3"].get("model", "af3")}


def slurm_command(f: dict, res: dict) -> list[str]:
    cmd = ["sbatch", f"--array=0-{f['last']}%{f['max_parallel']}", f"--job-name={f['name']}",
           f"--cpus-per-task={f['cpus']}", f"--mem={f['mem']}", f"--time={f['time']}",
           f"--output={f['logs']}/%x_%A_%a.out", f"--export=ALL,AF3_ENV={f['env']}"]
    if f["queue"]:
        cmd.append(f"--partition={f['queue']}")
    if res.get("gres"):                       # raw Slurm GRES, e.g. gpu:a100:1
        cmd.append(f"--gres={res['gres']}")
    elif int(f["gpus"] or 0) > 0:
        cmd.append(f"--gres=gpu:{f['gpus']}")
    cmd += [str(x) for x in res.get("extra") or []]   # e.g. --account=lab, --qos=normal
    return cmd + [f["script"], f["tasks"], f["mode"], f["outdir"], f["model"]]


def template_command(template, step: str, f: dict) -> str:
    if isinstance(template, dict):
        template = template.get(step)
    if not template:
        raise SystemExit(f"cluster.template has no command for step '{step}'.")
    quoted = {k: shlex.quote(str(v)) if k in ("logs", "script", "tasks", "outdir", "env") else v
              for k, v in f.items()}
    try:
        return " ".join(str(template).split()).format(**quoted)
    except KeyError as exc:
        raise SystemExit(f"cluster.template uses unknown placeholder {exc}") from None


def run_local(f: dict) -> None:
    for i in range(f["n"]):
        env = dict(os.environ, STICKERMAP_TASK_ID=str(i), AF3_ENV=f["env"])
        subprocess.run(["bash", f["script"], f["tasks"], f["mode"], f["outdir"], f["model"]],
                       env=env, check=True, stdout=subprocess.DEVNULL)


def submit(cfg: dict, step: str, name: str, tasks: Path, mode: str, outdir: Path,
           logs: Path, run: bool) -> str:
    """Print (and with run=True, start) the submission. Returns the command text."""
    kind = cfg["cluster"]["scheduler"]
    f = _fields(cfg, step, name, tasks, mode, outdir, logs)
    if f["n"] == 0:
        print("Nothing to submit.")
        return ""
    if kind == "slurm":
        cmd = slurm_command(f, cfg["cluster"][step])
        text = shlex.join(cmd)
        print(text)
        if run:
            subprocess.run(cmd, check=True)
    elif kind == "template":
        text = template_command(cfg["cluster"]["template"], step, f)
        print(text)
        if run:
            subprocess.run(text, shell=True, check=True)
    elif kind == "local":
        text = f"local: {f['n']} task(s) in sequence with {f['env']}"
        print(text)
        if run:
            run_local(f)
            print(f"local: ran {f['n']} task(s)")
    else:
        raise SystemExit(f"Unknown cluster.scheduler '{kind}' (slurm | local | template)")
    return text


def submitter_available(cfg: dict) -> tuple[str, str]:
    """(status, detail) for preflight: is the submit command on PATH?"""
    kind = cfg["cluster"]["scheduler"]
    if kind == "local":
        return "ok", "local: no scheduler needed"
    if kind == "slurm":
        exe = "sbatch"
    else:
        tpl = cfg["cluster"]["template"]
        tpl = next(iter(tpl.values()), "") if isinstance(tpl, dict) else (tpl or "")
        exe = (str(tpl).split() or [""])[0]
    if not exe:
        return "fail", "cluster.template is empty"
    return ("ok", f"{exe} found") if shutil.which(exe) else (
        "warn", f"{exe} not on PATH (expected on a login node)")

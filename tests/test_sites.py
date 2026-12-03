"""Site layer: profiles, config precedence, scheduler commands, the task script."""
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from stickermap import scheduler
from stickermap.cli import main
from stickermap.common import load_config

ROOT = Path(__file__).resolve().parents[1]
ENTS = ROOT / "examples" / "nucleolus.json"


def _cfg(tmp_path, body):
    p = tmp_path / "cfg.yaml"
    p.write_text(f"workdir: {tmp_path}/work\nentities: {ENTS}\n{body}")
    return p


def test_default_is_generic_slurm(tmp_path):
    cfg = load_config(_cfg(tmp_path, ""))
    assert cfg["cluster"]["scheduler"] == "slurm"
    assert cfg["cluster"]["env"] == str(ROOT / "site" / "generic.sh")
    assert cfg["cluster"]["infer"]["gpus"] == 1 and cfg["cluster"]["msa"]["gpus"] == 0


def test_site_profile_and_override(tmp_path):
    cfg = load_config(_cfg(tmp_path, "site: einstein\ncluster:\n  infer: {queue: a100, time: '02:00:00'}\n"))
    assert cfg["cluster"]["env"] == str(ROOT / "site" / "einstein.sh")
    inf = cfg["cluster"]["infer"]
    assert inf["queue"] == "a100" and inf["time"] == "02:00:00" and inf["gpus"] == 1  # rest kept


def test_old_slurm_section_still_works(tmp_path):
    cfg = load_config(_cfg(tmp_path, "slurm:\n  env: my.sh\n  infer: {partition: gpu2, gres: 'gpu:v100:1'}\n"))
    assert cfg["cluster"]["env"] == str(tmp_path / "my.sh")
    assert cfg["cluster"]["infer"]["queue"] == "gpu2"


def test_site_by_path_and_unknown(tmp_path):
    (tmp_path / "mysite.yaml").write_text("cluster: {scheduler: local, env: mysite.sh}\n")
    cfg = load_config(_cfg(tmp_path, "site: mysite.yaml\n"))
    assert cfg["cluster"]["scheduler"] == "local"
    assert cfg["cluster"]["env"] == str(tmp_path / "mysite.sh")
    with pytest.raises(SystemExit, match="Unknown site"):
        load_config(_cfg(tmp_path, "site: nowhere\n"))


def test_units():
    assert scheduler.mem_gb("64G") == 64 and scheduler.mem_gb("500M") == 1
    assert scheduler.mem_gb("1T") == 1024
    assert scheduler.time_hm("08:00:00") == "8:00"
    assert scheduler.time_hm("1-02:30:00") == "26:30"


def _tasks(tmp_path, n=3):
    t = tmp_path / "tasks.txt"
    t.write_text("".join(f"{tmp_path}/in{i}\n" for i in range(n)))
    return t


def test_slurm_command(tmp_path, capsys):
    cfg = load_config(_cfg(tmp_path, "site: einstein\ncluster:\n  infer: {extra: ['--account=lab']}\n"))
    scheduler.submit(cfg, "infer", "af3_s1", _tasks(tmp_path), "infer", tmp_path / "out",
                     tmp_path / "logs", run=False)
    cmd = shlex.split(capsys.readouterr().out.strip())
    assert cmd[0] == "sbatch" and "--array=0-2%20" in cmd and "--gres=gpu:1" in cmd
    assert "--partition=gpu" in cmd and "--account=lab" in cmd
    assert cmd[-4:] == [str(scheduler.TASK_SCRIPT), str(tmp_path / "tasks.txt"), "infer",
                        str(tmp_path / "out")]
    assert f"--export=ALL,AF3_ENV={ROOT / 'site' / 'einstein.sh'}" in cmd
    # msa step: no GPU request; raw gres wins over gpus
    scheduler.submit(cfg, "msa", "af3_msa", _tasks(tmp_path), "msa", tmp_path / "out",
                     tmp_path / "logs", run=False)
    assert not any(c.startswith("--gres") for c in shlex.split(capsys.readouterr().out))
    cfg["cluster"]["infer"]["gres"] = "gpu:a100:1"
    scheduler.submit(cfg, "infer", "x", _tasks(tmp_path), "infer", tmp_path, tmp_path, run=False)
    assert "--gres=gpu:a100:1" in capsys.readouterr().out


@pytest.mark.parametrize("example", ["pbs_pro", "lsf", "sge"])
def test_template_examples_render(tmp_path, capsys, example):
    cfg = load_config(_cfg(tmp_path, f"site: {ROOT}/site/examples/{example}.yaml\n"))
    for step in ("msa", "infer"):
        text = scheduler.submit(cfg, step, "af3", _tasks(tmp_path, 4), step, tmp_path / "out",
                                tmp_path / "logs", run=False)
        assert "{" not in text.replace("{print", "") and str(scheduler.TASK_SCRIPT) in text
    assert cfg["cluster"]["env"] == str(ROOT / "site" / "generic.sh")


def test_template_unknown_placeholder(tmp_path):
    cfg = load_config(_cfg(tmp_path, "cluster: {scheduler: template, template: 'qsub {bogus}'}\n"))
    with pytest.raises(SystemExit, match="bogus"):
        scheduler.submit(cfg, "infer", "x", _tasks(tmp_path), "infer", tmp_path, tmp_path, run=False)


def test_local_run_with_mock(tmp_path):
    """submit --run on scheduler local runs the real task script with the mock predictor."""
    inp = tmp_path / "work" / "stage1" / "inputs" / "t0"
    inp.mkdir(parents=True)
    job = {"name": "j1", "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
           "sequences": [{"protein": {"id": "A", "sequence": "MKRGRGRGK"}},
                         {"protein": {"id": "B", "sequence": "MSTNNYV"}}]}
    (inp / "j1.json").write_text(json.dumps(job))
    (tmp_path / "work" / "stage1" / "tasks.txt").write_text(f"{inp}\n")
    cfg = _cfg(tmp_path, "site: mock\n")
    main(["-c", str(cfg), "submit", "--step", "s1", "--run"])
    assert list((tmp_path / "work" / "stage1" / "outputs").glob("**/*summary_confidences.json"))


def test_smoke_and_preflight_with_mock(tmp_path):
    cfg = _cfg(tmp_path, "site: mock\n")
    main(["-c", str(cfg), "preflight"])
    main(["-c", str(cfg), "smoke", "--run"])
    main(["-c", str(cfg), "smoke", "--check"])
    (tmp_path / "empty").mkdir()
    cfg2 = tmp_path / "cfg2.yaml"
    cfg2.write_text(f"workdir: {tmp_path}/empty\nentities: {ENTS}\nsite: mock\n")
    with pytest.raises(SystemExit):
        main(["-c", str(cfg2), "smoke", "--check"])


@pytest.mark.parametrize("var,val,expect", [
    ("SLURM_ARRAY_TASK_ID", "1", "in1"), ("PBS_ARRAY_INDEX", "2", "in2"),
    ("LSB_JOBINDEX", "1", "in0"), ("SGE_TASK_ID", "3", "in2"), ("STICKERMAP_TASK_ID", "0", "in0")])
def test_task_index_from_any_scheduler(tmp_path, var, val, expect):
    env_file = tmp_path / "echo.sh"
    env_file.write_text('af3_run() { echo "RUN $AF3_WORK $*"; }\n')
    env = {k: v for k, v in os.environ.items()
           if k not in ("SLURM_ARRAY_TASK_ID", "PBS_ARRAY_INDEX", "LSB_JOBINDEX", "SGE_TASK_ID",
                        "STICKERMAP_TASK_ID", "AF3_WORK")}
    env.update({var: val, "AF3_ENV": str(env_file)})
    out = subprocess.run(["bash", str(scheduler.TASK_SCRIPT), str(_tasks(tmp_path)), "msa",
                          str(tmp_path / "w" / "stage1" / "outputs")],
                         env=env, capture_output=True, text=True, check=True).stdout
    run = next(line for line in out.splitlines() if line.startswith("RUN"))
    assert f"--input_dir={tmp_path}/{expect} " in run + " " and "--norun_inference" in run
    assert run.split()[1] == str(tmp_path / "w")   # AF3_WORK = the work directory


def test_af3_run_runtimes_dry(tmp_path):
    """af3_run builds the right command for each runtime (the runtime binary is stubbed)."""
    stub = tmp_path / "bin"
    stub.mkdir()
    for exe in ("singularity", "apptainer", "docker"):
        (stub / exe).write_text(f'#!/bin/bash\necho {exe} "$@"\n')
        (stub / exe).chmod(0o755)
    base = (f"AF3_MODELS={tmp_path}/m AF3_DB={tmp_path}/db AF3_WORK={tmp_path} "
            f"AF3_SIF=/img.sif AF3_DOCKER_IMAGE=af3img AF3_ENTRY='python /x/run.py'")
    def run(rt, gpu="1"):
        sh = (f"export PATH={stub}:$PATH {base} AF3_RUNTIME={rt} AF3_GPU={gpu}; "
              f"source {ROOT}/site/af3_run.sh; af3_run --input_dir=/i")
        return subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True).stdout
    s = run("singularity")
    assert s.startswith("singularity exec --nv --bind") and "/img.sif python /x/run.py" in s
    assert "--model_dir=/root/models" in s and "--input_dir=/i" in s
    assert "--nv" not in run("apptainer", gpu="0")
    d = run("docker")
    assert "--gpus all" in d and f"-v {tmp_path}/m:/root/models" in d and "af3img" in d
    n = subprocess.run(["bash", "-c", f"{base} AF3_RUNTIME=native; source {ROOT}/site/af3_run.sh; "
                        f"python() {{ echo py \"$@\"; }}; af3_run --x"],
                       capture_output=True, text=True, check=True).stdout
    assert f"--model_dir={tmp_path}/m" in n


def test_fetch_weights_script_syntax():
    subprocess.run(["bash", "-n", str(ROOT / "tools" / "fetch_weights.sh")], check=True)


def test_preflight_fails_when_site_file_aborts(tmp_path):
    """A ${VAR:?} in the site file must fail preflight, not silently skip every check."""
    env = tmp_path / "abort.sh"
    env.write_text('X="${NOT_SET_ANYWHERE:?module not loaded}"\naf3_run() { :; }\n')
    cfg = _cfg(tmp_path, f"cluster: {{env: {env}, scheduler: local}}\n")
    with pytest.raises(SystemExit) as exc:
        main(["-c", str(cfg), "preflight", "--no-run"])
    assert exc.value.code == 1

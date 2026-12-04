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
    assert cmd[-5:] == [str(scheduler.TASK_SCRIPT), str(tmp_path / "tasks.txt"), "infer",
                        str(tmp_path / "out"), "af3"]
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


# ---- AF3 Leaving Atom weights -------------------------------------------------------

def test_model_override_and_dirs(tmp_path):
    from stickermap.common import calibration_path, run_dir
    cfg = load_config(_cfg(tmp_path, ""))
    assert cfg["af3"]["model"] == "af3" and run_dir(cfg, "stage1").name == "stage1"
    la = load_config(_cfg(tmp_path, ""), model="af3_la")
    assert run_dir(la, "stage1").name == "stage1_af3_la"
    assert calibration_path(la).name == "calibration_af3_la.json"
    with pytest.raises(SystemExit, match="af3.model"):
        load_config(_cfg(tmp_path, "af3: {model: af2}\n"))


def test_af3_run_la_weights_and_flag(tmp_path):
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "singularity").write_text('#!/bin/bash\necho singularity "$@"\n')
    (stub / "singularity").chmod(0o755)
    base = (f"export PATH={stub}:$PATH AF3_MODELS={tmp_path}/std AF3_MODELS_LA={tmp_path}/la "
            f"AF3_DB={tmp_path}/db AF3_WORK={tmp_path} AF3_SIF=/img.sif; source {ROOT}/site/af3_run.sh; ")
    run = lambda extra: subprocess.run(["bash", "-c", base + extra + "af3_run --x"],  # noqa: E731
                                       capture_output=True, text=True)
    std = run("AF3_VARIANT=af3 ").stdout
    assert f"{tmp_path}/std:/root/models" in std and "fix_standalone_glycans" not in std
    la = run("AF3_VARIANT=af3_la ").stdout
    assert f"{tmp_path}/la:/root/models" in la and "--fix_standalone_glycans=true" in la
    assert "fix_standalone" not in run("AF3_VARIANT=af3_la AF3_LA_FLAGS= ").stdout
    missing = run("unset AF3_MODELS_LA; AF3_VARIANT=af3_la ")
    assert missing.returncode == 2 and "AF3_MODELS_LA" in missing.stderr


def test_task_script_passes_model(tmp_path):
    env_file = tmp_path / "echo.sh"
    env_file.write_text('af3_run() { echo "RUN $AF3_VARIANT"; }\n')
    env = dict(os.environ, STICKERMAP_TASK_ID="0", AF3_ENV=str(env_file))
    out = subprocess.run(["bash", str(scheduler.TASK_SCRIPT), str(_tasks(tmp_path)), "infer",
                          str(tmp_path / "w" / "s" / "outputs"), "af3_la"],
                         env=env, capture_output=True, text=True, check=True).stdout
    assert "RUN af3_la" in out


def test_preflight_la_checks_weights_dir(tmp_path):
    std, la = tmp_path / "std", tmp_path / "la"
    std.mkdir(); la.mkdir()
    (std / "af3.bin").write_text("x")
    (la / "af3_leaving_atom.bin").write_text("x")
    env = tmp_path / "site.sh"
    env.write_text(f"AF3_RUNTIME=native AF3_ENTRY=true AF3_MODELS={std} AF3_MODELS_LA={la} "
                   f"AF3_DB={tmp_path}\nsource {ROOT}/site/af3_run.sh\n")
    cfg = _cfg(tmp_path, f"cluster: {{env: {env}, scheduler: local}}\n")
    main(["-c", str(cfg), "--model", "af3_la", "preflight", "--no-run"])
    (la / "af3.bin").write_text("x")          # two models in one directory: AF3 refuses
    with pytest.raises(SystemExit):
        main(["-c", str(cfg), "--model", "af3_la", "preflight", "--no-run"])


def test_compare_identical_and_shifted():
    from stickermap import benchmark
    rows = [{"job": f"j{i}", "label": "positive" if i < 6 else "decoy", "stage": "2",
             "series": "S", "kd_um": str(10 * (i + 1)), "note": "", "mod_tokens": 12,
             **{m: str(1 - i / 20) for m in benchmark.METRICS}} for i in range(12)]
    for r in rows:
        r["pae_min"] = str(1 + int(r["job"][1:]))
    summ, lad, paired = benchmark.compare(rows, rows, n_boot=200)
    assert all(r["delta"] == 0 for r in summ) and all(r["delta"] == 0 for r in lad)
    assert len(paired) == 12 and paired[0]["iptm_delta"] == 0
    flipped = [dict(r, iptm=str(1 - float(r["iptm"]))) for r in rows]
    summ, lad, _ = benchmark.compare(rows, flipped, n_boot=200)
    iptm = next(r for r in summ if r["metric"] == "iptm")
    assert iptm["auroc_ref"] == 1.0 and iptm["auroc_alt"] == 0.0 and iptm["delta_ci_high"] < 0


# ---- PTM_Pipeline release resolution + provenance -----------------------------------

def _fake_release(tmp_path):
    """A tiny stand-in PTM_Pipeline release with real-shaped filenames and MD5SUMS."""
    import hashlib
    r = tmp_path / "rel" / "v9.9.9"
    (r / "supporting").mkdir(parents=True)
    (r / "analyses" / "clustering").mkdir(parents=True)
    files = {
        "human_methylarginine_sites_v9.9.9.tsv": "uniprot_accession\tposition\tmethyl_state\n",
        "human_phosphorylation_sites_v9.9.9.tsv": "canonical_UniProtAC\tposition\tresidue\tmark\n",
        "supporting/nucleic_acid_regions_v9.9.9.tsv": "uniprot_accession\tstart\tend\tnucleic_acid\n",
        "supporting/rna_bind_n_seq_v9.9.9.tsv": "uniprot_accession\ttop_5mers\n",
        "supporting/eclip_rna_compartments_v9.9.9.tsv":
            "uniprot_accession\tcompartment\tgathers\tq\todds_ratio\n",
        "supporting/protein_partners_v9.9.9.tsv": "uniprot_accession\tpartner_accession\tstring_score\n",
        "supporting/methylarginine_nucleic_acid_contacts_v9.9.9.tsv": "site_id\tnucleic_acid\n",
        "supporting/methylarginine_nucleic_acid_near_sites_v9.9.9.tsv": "site_id\tnucleic_acid\n",
        "supporting/methylarginine_nucleic_acid_proximal_sites_v9.9.9.tsv": "site_id\tnucleic_acid\n",
        "supporting/methylarginine_site_interactions_v9.9.9.tsv":
            "site_id\tpartner_kind\tpartner_accession\tevidence_type\tsource\tscore\tcounts_as_evidence\n",
        "supporting/phospho_site_interactions_v9.9.9.tsv":
            "site_id\tpartner_kind\tpartner_accession\tevidence_type\tsource\tscore\tcounts_as_evidence\n",
        "analyses/clustering/arg_methyl_multiscale_density_significant_regions.tsv":
            "canonical_UniProtAC\tbest_window_start\tbest_window_end\tq_value\n",
        "human_methylarginine_proteins_v9.9.9.tsv": "uniprot_accession\tcondensates\n",
    }
    lines = []
    for rel, body in files.items():
        (r / rel).write_text(body)
        lines.append(f"{hashlib.md5(body.encode()).hexdigest()}  {rel}")
    (r / "MD5SUMS").write_text("\n".join(lines) + "\n")
    (r / "release.json").write_text(json.dumps({
        "version": "v9.9.9", "release_date": "2026-01-01", "repository": "x/PTM_Pipeline",
        "release_code_commit": "abc123", "sources": {"ref": {"fasta": "x/uniprot_human_2099_01.fasta"}}}))
    return r


def test_release_resolves_tables_and_records_provenance(tmp_path):
    r = _fake_release(tmp_path)
    cfg = load_config(_cfg(tmp_path, f"site_context:\n  release: {r}\n"
                                     f"  release_marks: [methylarginine, phosphorylation]\n"))
    sc = cfg["site_context"]
    assert [os.path.basename(t) for t in sc["tables"]] == [
        "human_methylarginine_sites_v9.9.9.tsv", "human_phosphorylation_sites_v9.9.9.tsv"]
    assert len(sc["na_contacts"]) == 3 and os.path.basename(sc["na_regions"]).startswith("nucleic_acid")
    assert os.path.basename(sc["dense_regions"]) == "arg_methyl_multiscale_density_significant_regions.tsv"
    assert [os.path.basename(t) for t in sc["site_interactions"]] == [
        "methylarginine_site_interactions_v9.9.9.tsv", "phospho_site_interactions_v9.9.9.tsv"]
    prov = sc["_provenance"]
    assert prov["version"] == "v9.9.9" and prov["uniprot_snapshot"] == "uniprot_human_2099_01"
    assert len(prov["files"]) == (len(sc["tables"]) + len(sc["na_contacts"])
                                  + len(sc["site_interactions"]) + 6)  # + single-file roles


def test_release_explicit_path_overrides(tmp_path):
    r = _fake_release(tmp_path)
    mine = tmp_path / "mine_rbns.tsv"
    mine.write_text("uniprot_accession\ttop_5mers\n")
    cfg = load_config(_cfg(tmp_path, f"site_context:\n  release: {r}\n  rbns: {mine}\n"))
    assert cfg["site_context"]["rbns"] == str(mine)        # explicit path wins over the release


def test_release_bad_md5_is_fatal(tmp_path):
    r = _fake_release(tmp_path)
    (r / "supporting" / "rna_bind_n_seq_v9.9.9.tsv").write_text("tampered\n")
    with pytest.raises(SystemExit, match="MD5"):
        load_config(_cfg(tmp_path, f"site_context:\n  release: {r}\n"))


def test_release_pin_mismatch_warns_not_fatal(tmp_path, capsys):
    r = _fake_release(tmp_path)
    pin = tmp_path / "data_pin.json"
    pin.write_text(json.dumps({"release": "v1.6.0"}))
    load_config(_cfg(tmp_path, f"site_context:\n  release: {r}\n  pin: {pin}\n"))
    assert "v1.6.0" in capsys.readouterr().err        # warned, but load succeeded


def test_release_loaders_accept_resolved_files(tmp_path):
    from stickermap import sitecontext
    r = _fake_release(tmp_path)
    cfg = load_config(_cfg(tmp_path, f"site_context:\n  release: {r}\n"))
    sc = cfg["site_context"]
    # the resolved files have the columns the loaders require (no silent-empty, no crash)
    assert sitecontext.load_rbns(sc["rbns"], {"X"}) == {}
    assert sitecontext.load_na_regions(sc["na_regions"], {"X"}) == {}
    assert sitecontext.load_rna_compartments(sc["rna_compartments"], {"X"}, 0.05) == {}

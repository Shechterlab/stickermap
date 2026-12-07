"""Unit tests plus an offline end-to-end run (custom sequences, mock predictor)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stickermap import benchmark, combos, msa, ptm, score, sites  # noqa: E402
from stickermap.common import DEFAULTS, _merge  # noqa: E402
from stickermap.common import Unit, parse_ranges, ranges_str  # noqa: E402


def test_unit_roundtrip():
    for text in ("SMN1:84-147:unmod", "FUS:1-40:mod", "rna:U1", "dna:site_a*2",
                 "NPM1:1-120:unmod*5"):
        assert str(Unit.parse(text)) == text
    assert Unit.parse("NPM1:1-120:unmod*5").slug == "npm1-1-120x5"
    assert Unit.parse("SMN1:84-147:mod").offset == 83


def test_ranges():
    assert ranges_str({5, 1, 2, 3, 9}) == "1-3,5,9"
    assert parse_ranges("1-3,5,9") == {1, 2, 3, 5, 9}
    assert parse_ranges("") == set()


def test_tiles_cover_region_and_anchor_end():
    t = combos.tiles(10, 105, 40, 20)
    assert t[0] == (10, 49) and t[-1] == (66, 105)
    assert all(e - s + 1 == 40 for s, e in t)
    assert combos.tiles(1, 30, 40, 20) == [(1, 30)]


def test_slice_a3m_handles_gaps_and_insertions():
    a3m = ">q\nACDEFGHIKL\n>h1\nAC-EFabGHIKL\n>h2\n--------KL\n"
    out = msa.parse_a3m(msa.slice_a3m(a3m, 3, 7, min_coverage=0.5))
    assert out[0] == (">q", "DEFGH")
    assert out[1] == (">h1", "-EFabGH")          # insertion inside the slice is kept
    assert len(out) == 2                          # h2 has no coverage in the slice
    for _, row in out:                            # rectangular once insertions are removed
        assert sum(not c.islower() for c in row) == 5


def test_slice_templates_reindexes():
    t = [{"mmcif": "x", "queryIndices": list(range(0, 30)), "templateIndices": list(range(100, 130))}]
    out = msa.slice_templates(t, 11, 25)
    assert out[0]["queryIndices"][0] == 0 and out[0]["templateIndices"][0] == 110
    assert len(out[0]["queryIndices"]) == 15
    assert msa.slice_templates(t, 26, 40) == []   # fewer than 10 aligned residues left


def test_ptm_codes():
    assert ptm.to_ccd("SDMA") == "2MR" and ptm.to_ccd("adma") == "DA2"
    assert ptm.from_uniprot("Asymmetric dimethylarginine; alternate") == "DA2"
    assert ptm.from_uniprot("Phosphoserine; by PKA") == "SEP"
    assert ptm.from_uniprot("N-acetylalanine") is None
    with pytest.raises(ValueError):
        ptm.check_parent("2MR", "K", "test")


def test_ipsae_matches_formula():
    # 2 chains of 30 tokens, uniform inter-chain PAE of 4 A: every row has 30 valid
    # pairs, d0 = 1.24 * (30 - 15)^(1/3) - 1.8, score = 1 / (1 + (4 / d0)^2)
    pae = np.full((60, 60), 4.0)
    rows, cols = np.arange(30), np.arange(30, 60)
    d0 = 1.24 * 15 ** (1 / 3) - 1.8
    assert score.ipsae(pae, rows, cols, 10.0, False) == pytest.approx(1 / (1 + (4 / d0) ** 2))
    assert score.ipsae(np.full((60, 60), 20.0), rows, cols, 10.0, False) == 0.0
    # few valid pairs: the count is floored at 26 (DunbrackLab/IPSAE calc_d0_array), so
    # d0 = max(1.0, 1.24*(26-15)^(1/3)-1.8) = 1.0 for the protein floor
    few = np.full((60, 60), 20.0)
    few[np.ix_(rows, cols[:10])] = 4.0                 # 10 valid inter-chain pairs per row
    assert score.calc_d0(np.array([10]), False)[0] == pytest.approx(1.0)
    assert score.ipsae(few, rows, cols, 10.0, False) == pytest.approx(1 / (1 + (4 / 1.0) ** 2))
    assert score.calc_d0(np.array([10]), True)[0] == pytest.approx(2.0)   # nucleic floor


def test_sites_cluster_overlapping_footprints():
    def itf(i, ux, fx, uy, fy):
        return {"id": i, "source": "s2", "score": 0.5, "sides": [(ux, fx, uy), (uy, fy, ux)]}
    hub = "H:1-100:unmod"
    found = sites.build_sites([
        itf("i1", "A:1-40:unmod", {5, 6, 7}, hub, {10, 11, 12, 13}),
        itf("i2", "B:1-40:unmod", {8, 9}, hub, {12, 13, 14}),       # overlaps i1 on the hub
        itf("i3", "C:1-40:unmod", {1, 2}, hub, {60, 61, 62}),       # separate hub site
    ], overlap=0.5)
    hub_sites = [s for s in found if s["entity"] == "H"]
    assert [len(s["members"]) for s in hub_sites] == [2, 1]
    val = {r["entity"]: r for r in sites.valency_rows(found)}["H"]
    assert val["n_sites"] == 2 and val["contested_sites"] == 1 and val["n_partners"] == 3
    jobs, untested = sites.build_sets(found, 20)
    expect = {tuple(sorted((j["partner_1"], j["partner_2"]))): j["expectation"] for j in jobs}
    assert expect[("A:1-40:unmod", "B:1-40:unmod")] == "compete"
    assert expect[("A:1-40:unmod", "C:1-40:unmod")] == "co-bind"
    assert untested == 0


def test_benchmark_statistics():
    pos, neg = np.array([0.9, 0.8, 0.4]), np.array([0.7, 0.3, 0.2, 0.1])
    assert benchmark.auroc(pos, neg) == pytest.approx(11 / 12)
    points = benchmark.pr_curve(pos, neg)
    assert [p["cutoff"] for p in points][:3] == [0.9, 0.8, 0.7]
    assert points[2]["precision"] == pytest.approx(2 / 3) and points[2]["recall"] == pytest.approx(2 / 3)
    assert benchmark.pick_cutoff(points, 1.0)["cutoff"] == 0.8        # 2 TP, 0 FP
    assert benchmark.pick_cutoff(points, 0.75)["cutoff"] == 0.4       # 3 TP, 1 FP
    assert benchmark.average_precision(points) == pytest.approx(2 / 3 + (1 / 3) * 0.75)


def test_benchmark_evaluate_and_calibration():
    cfg = _merge(DEFAULTS, {"benchmark": {"target_precision": 1.0, "min_per_class": 3}})

    def row(label, ipsae, pae, group=""):
        return {"label": label, "stage": "2", "group": group, "iptm": 0.5, "iptm_mean": 0.5,
                "ipsae": ipsae, "pae_min": pae}
    rows = [row("positive", 0.8, 2.0, "g1"), row("decoy", 0.2, 15.0, "g1"),
            row("positive", 0.6, 3.0, "g2"), row("decoy", 0.7, 9.0, "g2"),
            row("positive", 0.9, 1.5), row("decoy", 0.1, 20.0)]
    summary, curves, calib = benchmark.evaluate(cfg, rows)
    by = {r["metric"]: r for r in summary}
    assert by["ipsae"]["auroc"] == pytest.approx(8 / 9, abs=1e-3)
    assert by["ipsae"]["matched_win_rate"] == 0.5 and by["ipsae"]["n_matched_groups"] == 2
    assert by["ipsae"]["threshold"] == 0.8                 # stricter than the 0.7 decoy
    assert by["pae_min"]["auroc"] == 1.0 and by["pae_min"]["threshold"] == 3.0   # lower is better
    assert by["iptm"]["auroc"] == 0.5 and by["iptm"]["usable"] == "False"        # no separation
    assert calib["stage2"]["metric"] == "ipsae" and calib["stage3"]["inherited_from"] == "stage2"
    assert "stage1" not in calib
    cfg["benchmark"]["min_per_class"] = 5                  # too few rows: nothing is calibrated
    assert benchmark.evaluate(cfg, rows)[2] == {}


def test_end_to_end_offline(tmp_path):
    """Stages 0-3 on custom sequences (no UniProt, no MSA) through the mock predictor."""
    rng = np.random.default_rng(0)
    rand = lambda n: "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), n))  # noqa: E731
    reader = rand(60)
    client = rand(30) + "GRGRGRGRGR" + rand(50)
    (tmp_path / "entities.json").write_text(json.dumps({
        "proteins": {
            "READER": {"sequence": reader, "domains": {"cage": [1, 60]}, "idrs": [],
                       "reads": ["methylarginine"]},
            "CLIENT": {"sequence": client, "idrs": [[1, 90]],
                       "ptms": [{"pos": 32, "type": "SDMA"}, {"pos": 34, "type": "SDMA"}]},
            "OLIGO": {"sequence": rand(50), "idrs": [],
                      "domains": {"core": {"range": [1, 50], "copies": 3}}},
            "GR10": {"repeat": {"unit": "GR", "n": 10}, "idrs": "all"}},
        "rnas": {"probe": {"sequence": "GGACUGGACU", "modifications": [{"pos": 3, "type": "m6A"}]}},
        "dnas": {"site": {"sequence": "GATTACAGATTACA"}}}))
    (tmp_path / "config.yaml").write_text(
        "entities: entities.json\naf3: {seeds: [1, 2], jobs_per_task: 50}\n"
        "stage1: {threshold: 0.0}\nstage2: {threshold: 0.0}\n"   # accept all: exercise every path
        f"slurm: {{env: {ROOT}/slurm/env_mock.sh}}\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT))

    def run(*args):
        return subprocess.run([sys.executable, "-m", "stickermap", "-c", "config.yaml", *args],
                              cwd=tmp_path, env=env, check=True, capture_output=True, text=True).stdout

    def local(step):
        subprocess.run([str(ROOT / "tools/run_local.sh"), "work", step], cwd=tmp_path, env=env,
                       check=True, capture_output=True)

    run("fetch")
    assert json.loads(run("msa"))["written"] == 0            # nothing needs an MSA
    run("pairs")
    for stage, make in ((1, None), (2, "tiles"), (3, "sets")):
        if make:
            run(make)
        info = json.loads(run("assemble", f"--stage={stage}"))
        assert info["written"] > 0 and info["skipped"] == 0
        local(f"stage{stage}")
        run("score", f"--stage={stage}")
        assert json.loads(run("assemble", f"--stage={stage}"))["written"] == 0   # resumable

    work = tmp_path / "work"
    # modified tile: SDMA at parent 32 and 34 -> positions 12 and 14 of tile 21-60
    job = json.loads(next(work.glob("stage2/outputs/s2_client-21-60m_reader-1-60")).joinpath(
        "s2_client-21-60m_reader-1-60_summary_confidences.json").read_text())
    assert job["chain_ids"] == ["A", "B"]
    s2 = {r["job"]: r for r in map(dict, __import__("csv").DictReader(
        open(work / "stage2/scores.tsv"), delimiter="\t"))}
    assert s2["s2_client-21-60m_reader-1-60"]["delta_mod"] != ""
    assert any("x3" in j for j in s2)                         # homo-trimer target was built
    assert any(j.endswith("_r-probe") for j in s2) and any(j.endswith("_d-site") for j in s2)
    for f in ("sites.tsv", "valency.tsv", "scores.tsv"):
        assert (work / "stage3" / f).stat().st_size > 50

    # benchmark: prepare, run, score; a hand-written calibration is then picked up
    (tmp_path / "bench.tsv").write_text(
        "# comment line\nlabel\tstage\tgroup\tunits\tnote\n"
        "positive\t2\tg\tCLIENT:21-60:mod;READER:1-60:unmod\t\n"
        "decoy\t2\tg\tCLIENT:21-60:unmod;READER:1-60:unmod\t\n"
        "decoy\t2\t\tGR10:1-20:unmod;rna:probe\t\n")
    assert "1 positives, 2 decoys" in run("bench-prepare", "--file=bench.tsv")
    local("benchmark")
    assert "scored 3 jobs" in run("bench-score", "--apply")
    assert not (work / "calibration.json").exists()          # too few rows to calibrate
    assert (work / "benchmark" / "summary.tsv").stat().st_size > 50
    (work / "calibration.json").write_text(json.dumps(
        {"stage2": {"metric": "ipsae", "threshold": 0.99}, "stage1": {"metric": "pae_min", "threshold": 1}}))
    out = run("score", "--stage=2")
    assert "threshold 0.99, calibrated" in out               # applied: metric matches
    assert "threshold 0.0, config" in run("score", "--stage=1")   # ignored: metric differs
    (tmp_path / "bad.tsv").write_text("label\tstage\tgroup\tunits\tnote\n"
                                      "maybe\t2\t\tNOPE:1-5:unmod;READER:1-999:unmod\t\n")
    bad = subprocess.run([sys.executable, "-m", "stickermap", "-c", "config.yaml", "bench-prepare",
                          "--file=bad.tsv"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert bad.returncode != 0 and "label must be" in bad.stderr


# ---- regression tests for review-found bugs -------------------------------------

def test_time_conversions_follow_slurm_rules():
    from stickermap.scheduler import slurm_seconds, time_hm, time_hms
    assert slurm_seconds("30:00") == 1800 and slurm_seconds("90") == 5400     # MM:SS, MM
    assert slurm_seconds("1-12") == 129600 and slurm_seconds("08:00:00") == 28800
    assert time_hm("30:00") == "0:30" and time_hm("90") == "1:30"             # not 30:00 / 0:90
    assert time_hm("1-02:30:00") == "26:30"
    assert time_hms("1-12") == "36:00:00" and time_hms("30:00") == "00:30:00"


def test_load_config_does_not_mutate_defaults(tmp_path):
    from stickermap import common
    before = common.DEFAULTS["stage1"]["threshold"]
    work = tmp_path / "w"
    work.mkdir()
    (work / "calibration.json").write_text(json.dumps({"stage1": {"metric": "iptm",
                                                                   "threshold": 0.83}}))
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(f"workdir: {work}\nentities: {ROOT}/examples/nucleolus.json\n")
    cfg = common.load_config(cfg_path)
    assert cfg["stage1"]["threshold"] == 0.83                 # calibration applied to this cfg
    assert common.DEFAULTS["stage1"]["threshold"] == before   # but DEFAULTS untouched
    assert cfg["stage1"] is not common.DEFAULTS["stage1"]


def test_old_slurm_env_shims_still_load(tmp_path):
    from stickermap import common
    for shim in ("env.sh", "env_mock.sh", "env_einstein.sh"):
        assert (ROOT / "slurm" / shim).exists(), shim
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(f"workdir: {tmp_path}/w\nentities: {ROOT}/examples/nucleolus.json\n"
                        f"slurm: {{env: {ROOT}/slurm/env_einstein.sh}}\n")
    cfg = common.load_config(cfg_path)                        # must not raise "site file not found"
    assert cfg["cluster"]["env"].endswith("env_einstein.sh")


def test_msa_source_prefers_an_msa_building_entity():
    from stickermap.entities import _assign_msa_sources
    out = {"P_scr": {"kind": "protein", "sequence": "MKLV", "msa": False},
           "P":     {"kind": "protein", "sequence": "MKLV", "msa": True},
           "P2":    {"kind": "protein", "sequence": "MKLV", "msa": True}}
    _assign_msa_sources(out)
    assert "msa_source" not in out["P_scr"]        # msa: false entity claims nothing
    assert out["P"]["msa_source"] == "P"           # first msa: true becomes the source
    assert out["P2"]["msa_source"] == "P"          # later identical one shares it


def test_rna_msa_tri_state(tmp_path):
    """RNA msa: false -> MSA-free (""), true/auto -> AF3 builds it via the data
    pipeline (embedded), msa_a3m -> a provided alignment embedded verbatim.
    RNA never gets a paired MSA or templates (AF3: protein-only)."""
    from stickermap import assemble, entities
    from stickermap.common import Unit
    from stickermap.msa import msa_job
    (tmp_path / "aln.a3m").write_text(">query\nGGACUU\n>h1\nGGGCUU\n")
    (tmp_path / "e.json").write_text(json.dumps({"rnas": {
        "free":  {"sequence": "GGACUU"},                       # default: MSA-free
        "built": {"sequence": "AUAUAU", "msa": "auto"},         # AF3 builds the MSA
        "given": {"sequence": "CCGGCC", "msa": True, "msa_a3m": "aln.a3m"}}}))
    cfg = {"entities": str(tmp_path / "e.json"), "workdir": str(tmp_path / "w"),
           "constructs": DEFAULTS["constructs"], "site_context": DEFAULTS["site_context"],
           "af3": {"seeds": [1]}, "stage2": {"min_msa_coverage": 0.5}}
    (tmp_path / "w").mkdir()
    out = entities.resolve(cfg)
    assert (out["free"]["msa"], out["free"]["msa_a3m"]) == (False, None)
    assert (out["built"]["msa"], out["built"]["msa_a3m"]) == (True, None)   # auto -> True
    assert out["given"]["msa"] is True and out["given"]["msa_a3m"].endswith("aln.a3m")

    # only the AF3-built RNA needs a data-pipeline job; free and provided-A3M do not
    info = assemble.write_msa_inputs(cfg, out)
    assert info["written"] == 1
    tasks = (tmp_path / "w" / "msa" / "tasks.txt").read_text()
    assert msa_job("built") in tasks and msa_job("free") not in tasks and msa_job("given") not in tasks

    # fake the pipeline output so the built RNA can embed it
    job = msa_job("built")
    d = tmp_path / "w" / "msa" / "outputs" / job
    d.mkdir(parents=True)
    (d / f"{job}_data.json").write_text(json.dumps(
        {"sequences": [{"rna": {"unpairedMsa": ">query\nAUAUAU\n>x\nAUGUAU\n"}}]}))
    asm = assemble.Assembler(cfg, out)
    blocks = {n: asm.chain(Unit(n, kind="rna"), ["A"])[0]["rna"] for n in ("free", "built", "given")}
    assert blocks["free"]["unpairedMsa"] == ""
    assert "AUGUAU" in blocks["built"]["unpairedMsa"]           # the pipeline-built alignment
    assert "GGGCUU" in blocks["given"]["unpairedMsa"]           # the provided A3M verbatim
    for b in blocks.values():                                  # RNA: no paired MSA, no templates
        assert "pairedMsa" not in b and "templates" not in b


def test_rna_msa_rejects_protein_only_fields(tmp_path):
    from stickermap import entities
    for bad in ({"sequence": "GGACUU", "templates": []},
                {"sequence": "GGACUU", "pairedMsa": "x"},
                {"sequence": "GGACUU", "msa_a3m": "x.a3m"}):      # msa_a3m without msa: true
        with pytest.raises(SystemExit):
            entities.resolve_na("r", bad, "rna")


_SI_HEADER = ("site_id\tevidence_type\tlocalisation\tpartner_kind\tpartner_accession\t"
              "partner_gene\tsource\tstructures\tscore\tdistance_a\tdetail\tcounts_as_evidence\n")


def _si_table(tmp_path):
    rows = [
        "P0A:R10\tpredicted_interface\tat_residue\tprotein\tP0B\tGENEB\tProtVar\t\t0.72\t\tm\ttrue",
        "P0A:R10\tpdb_protein\tat_residue\tprotein\tP0C\tGENEC\tPDBe-KB\t1abc\t\t\tobs\ttrue",
        "P0A:R10\trna_crosslink\tat_residue\trna\t\t\tpepR-MS\t\t\t\tx\ttrue",     # not protein
        "P0B:R5\tpredicted_contact\tat_residue\tprotein\tP0A\tGENEA\tProtVar\tP0B_P0A\t0.60\t3.5\tc\tfalse",
        "P0C:R9\tpredicted_interface\tat_residue\tprotein\tP0Z\tGENEZ\tProtVar\t\t0.40\t\tm\ttrue",  # P0Z not a screen entity
    ]
    path = tmp_path / "methylarginine_site_interactions_v1.tsv"
    path.write_text(_SI_HEADER + "\n".join(rows) + "\n")
    return str(path)


def _si_entities():
    def prot(acc):
        return {"kind": "protein", "uniprot": acc, "sequence": "M" * 40,
                "screen": {"start": 1, "end": 40, "copies": 1}}
    return {"A": prot("P0A"), "B": prot("P0B"), "C": prot("P0C-2"), "D": prot("P0D")}


def test_site_interaction_priors(tmp_path):
    from stickermap import interactions
    rows = interactions.build_priors(_si_entities(), [_si_table(tmp_path)])
    by_pair = {(r["a"], r["b"]): r for r in rows}
    assert set(by_pair) == {("A", "B"), ("A", "C")}            # self/rna/non-entity/counts-false dropped
    assert by_pair[("A", "B")]["source"] == "site_interactions:ProtVar"
    assert by_pair[("A", "B")]["weight"] == "0.720"            # pDockQ carried through
    assert by_pair[("A", "C")]["source"] == "site_interactions:PDBe-KB"
    assert by_pair[("A", "C")]["weight"] == "0.900"            # observed PDB interface (isoform-matched)


def test_site_interaction_benchmark(tmp_path):
    from stickermap import interactions
    from stickermap.common import Unit
    rows = interactions.build_benchmark(_si_entities(), [_si_table(tmp_path)], seed=0)
    pos = [r for r in rows if r["label"] == "positive"]
    dec = [r for r in rows if r["label"] == "decoy"]
    assert len(pos) == 1 and pos[0]["units"] == "A:1-40:unmod;C:1-40:unmod"  # observed A-C
    assert len(dec) == 1
    bait, partner = (Unit.parse(u).entity for u in dec[0]["units"].split(";"))
    assert bait == "A" and partner == "D"                      # same bait, no-evidence partner (not B/C)
    assert dec[0]["group"] == pos[0]["group"]                  # matched set


def test_figures_build_wellformed_svg(tmp_path):
    """figures.build writes report.html + per-figure SVGs, all well-formed XML."""
    import xml.dom.minidom as minidom
    from stickermap import figures
    work = tmp_path / "w"
    (work / "stage1").mkdir(parents=True)
    (work / "stage2").mkdir()
    (work / "benchmark").mkdir()
    (work / "stage1" / "scores.tsv").write_text(
        "a\tb\tstate\tiptm\thit\n"
        "P\tQ\tunmod\t0.80\tTrue\n"
        "P\tR\tunmod\t0.20\tFalse\n")
    (work / "stage2" / "scores.tsv").write_text(
        "a\tb\tkind\ttile_start\ttile_end\tstate\tipsae\thit\tdelta_mod\n"
        "P\tQ\ttile\t1\t40\tunmod\t0.10\tFalse\t\n"
        "P\tQ\ttile\t1\t40\tmod\t0.35\tTrue\t0.250\n")
    (work / "benchmark" / "curves.tsv").write_text(
        "stage\tmetric\tthreshold\tprecision\trecall\tfpr\ttp\tfp\n"
        "1\tiptm\t0.5\t1.0\t1.0\t0.0\t1\t0\n"
        "1\tiptm\t0.9\t1.0\t0.0\t0.0\t0\t0\n")
    (work / "benchmark" / "summary.tsv").write_text(
        "stage\tmetric\tn_positive\tn_decoy\tauroc\n1\tiptm\t1\t1\t1.0\n")
    cfg = {"workdir": str(work), "af3": {"model": "af3"},
           "stage1": {"metric": "iptm", "threshold": 0.5},
           "stage2": {"metric": "ipsae", "threshold": 0.3}}
    ents = {"P": {"kind": "protein", "sequence": "M" * 60,
                  "domains": [{"start": 10, "end": 30, "copies": 1}],
                  "idrs": [[31, 60]], "ptms": [{"pos": 45, "ccd": "2MR"}]},
            "Q": {"kind": "protein", "sequence": "M" * 40}}
    written = figures.build(cfg, ents)
    assert Path(written["report"]).exists()
    for key in ("funnel", "interactions", "sticker_P", "ptm_switch", "benchmark"):
        assert key in written, key                      # per-entity sticker map now keyed by name
        minidom.parse(written[key])                     # well-formed XML (no broken tags)
    report = Path(written["report"]).read_text()
    assert "<svg" in report
    assert "const DATA = [" in report                   # dashboard data is embedded
    assert '"bait": "P"' in report and '"partner": "Q"' in report


def test_residue_figures_from_model_files(tmp_path):
    """With AF3 model files on disk, build adds a PAE heatmap and a contact track,
    and the PAE off-diagonal block is darkest where contacts are strongest."""
    import json
    import xml.dom.minidom as minidom
    from stickermap import figures
    work = tmp_path / "w"
    job = "s2_p-1-6_q-1-4"
    jd = work / "stage2" / "outputs" / job
    jd.mkdir(parents=True)
    (work / "stage2" / "scores.tsv").write_text(
        "job\tunits\ta\tb\tkind\ttile_start\ttile_end\tstate\tipsae\ttokens\thit\tdelta_mod\n"
        f"{job}\tP:1-6:unmod;Q:1-4:unmod\tP\tQ\ttile\t1\t6\tunmod\t0.90\t10\tTrue\t\n")
    n = 10  # 6 (chain A) + 4 (chain B)
    chains = ["A"] * 6 + ["B"] * 4
    pae = [[2.0 if chains[i] == chains[j] else 25.0 for j in range(n)] for i in range(n)]
    contacts = [[0.0] * n for _ in range(n)]
    pae[5][6] = pae[6][5] = 1.0            # one confident cross-chain token pair
    contacts[5][6] = contacts[6][5] = 0.95  # ...and they contact
    (jd / f"{job}_confidences.json").write_text(json.dumps(
        {"pae": pae, "contact_probs": contacts, "token_chain_ids": chains}))
    (jd / f"{job}_summary_confidences.json").write_text(json.dumps({"chain_ids": ["A", "B"]}))
    cfg = {"workdir": str(work), "af3": {"model": "af3"},
           "stage1": {"metric": "iptm", "threshold": 0.5},
           "stage2": {"metric": "ipsae", "threshold": 0.3},
           "score": {"contact_prob": 0.5, "pae_cutoff": 10.0}}
    ents = {"P": {"kind": "protein", "sequence": "M" * 6},
            "Q": {"kind": "protein", "sequence": "M" * 4}}
    written = figures.build(cfg, ents)
    assert "pae" in written and "contacts" in written
    minidom.parse(written["pae"])
    minidom.parse(written["contacts"])
    assert "residue 6" in Path(written["contacts"]).read_text()  # contact labelled at the residue


def test_hypotheses_rows_are_testable_claims(tmp_path):
    """Each modified tile with a delta_mod becomes one hypothesis row, strongest
    change first, with the mark-specific controls and perturbation filled in."""
    from stickermap import hypotheses
    work = tmp_path / "w"
    (work / "stage2").mkdir(parents=True)
    (work / "stage2" / "scores.tsv").write_text(
        "a\tb\tregion\tkind\ttile_start\ttile_end\tstate\tipsae\thit\tdelta_mod\tjob\tparent_job\n"
        "P\tQ\t1-40\ttile\t1\t40\tunmod\t0.20\tFalse\t\ts2_a\t\n"
        "P\tQ\t1-40\ttile\t1\t40\tmod\t0.60\tTrue\t0.400\ts2_am\ts2_a\n"
        "P\tR\t1-40\ttile\t1\t40\tunmod\t0.50\tTrue\t\ts2_b\t\n"
        "P\tR\t1-40\ttile\t1\t40\tmod\t0.40\tFalse\t-0.100\ts2_bm\ts2_b\n")
    cfg = {"workdir": str(work), "af3": {"model": "af3"},
           "stage2": {"metric": "ipsae", "threshold": 0.3}}
    ents = {"P": {"kind": "protein", "ptms": [{"pos": 20, "ccd": "2MR"}]}}
    rows = hypotheses.build(cfg, ents)
    assert [r["delta_mod"] for r in rows] == ["+0.400", "-0.100"]  # sorted by |delta| desc
    strong = rows[0]
    assert strong["direction"] == "strengthens" and strong["mark"] == "methylarginine"
    assert "isomeric" in strong["controls"]           # SDMA/ADMA control for methylarginine
    assert "PRMT5" in strong["perturbation"]
    assert rows[1]["direction"] == "weakens"


def test_iso_delta_is_token_matched_and_headlines_hypotheses(tmp_path):
    """delta_iso = metric(SDMA/2MR tile) - metric(ADMA/DA2 tile) is computed for the
    matched isomeric twins of one molecule, and becomes the token-matched headline
    hypothesis (emitted once per pair), ahead of the token-confounded delta_mod."""
    from stickermap import score, hypotheses
    from stickermap.common import write_tsv
    ents = {
        "P":      {"kind": "protein", "uniprot": "P1", "ptms": [{"pos": 10, "ccd": "2MR"}]},   # SDMA
        "P_adma": {"kind": "protein", "uniprot": "P1", "ptms": [{"pos": 10, "ccd": "DA2"}]},   # ADMA twin
        "R":      {"kind": "protein", "uniprot": "R1", "ptms": [{"pos": 10, "ccd": "MLZ"}]},   # no iso twin
    }
    # add_iso_delta pairs P (2MR) with P_adma (DA2) on the same molecule/window/partner
    live = [
        {"job": "s2_pm", "units": "P:1-40:mod;Q:1-40:unmod", "a": "P", "b": "Q", "kind": "tile",
         "tile_start": "1", "tile_end": "40", "state": "mod", "ipsae": "0.70"},
        {"job": "s2_am", "units": "P_adma:1-40:mod;Q:1-40:unmod", "a": "P_adma", "b": "Q", "kind": "tile",
         "tile_start": "1", "tile_end": "40", "state": "mod", "ipsae": "0.40"},
    ]
    score.add_iso_delta(live, "ipsae", ents)
    assert {r["job"]: r["delta_iso"] for r in live} == {"s2_pm": 0.3, "s2_am": 0.3}  # 0.70-0.40

    work = tmp_path / "w"
    (work / "stage2").mkdir(parents=True)
    write_tsv(work / "stage2" / "scores.tsv", [
        {"a": "P", "b": "Q", "region": "1-40", "kind": "tile", "tile_start": "1", "tile_end": "40",
         "state": "mod", "ipsae": "0.70", "hit": "True", "delta_mod": "0.200", "delta_iso": "0.300",
         "job": "s2_pm", "parent_job": ""},
        {"a": "P_adma", "b": "Q", "region": "1-40", "kind": "tile", "tile_start": "1", "tile_end": "40",
         "state": "mod", "ipsae": "0.40", "hit": "True", "delta_mod": "0.100", "delta_iso": "0.300",
         "job": "s2_am", "parent_job": ""},
        {"a": "R", "b": "Q", "region": "1-40", "kind": "tile", "tile_start": "1", "tile_end": "40",
         "state": "unmod", "ipsae": "0.55", "hit": "True", "delta_mod": "", "delta_iso": "",
         "job": "s2_ru", "parent_job": ""},
        {"a": "R", "b": "Q", "region": "1-40", "kind": "tile", "tile_start": "1", "tile_end": "40",
         "state": "mod", "ipsae": "0.40", "hit": "False", "delta_mod": "-0.150", "delta_iso": "",
         "job": "s2_rm", "parent_job": "s2_ru"},
    ], ["a", "b", "region", "kind", "tile_start", "tile_end", "state", "ipsae", "hit",
        "delta_mod", "delta_iso", "job", "parent_job"])
    cfg = {"workdir": str(work), "af3": {"model": "af3"},
           "stage2": {"metric": "ipsae", "threshold": 0.3}}
    rows = hypotheses.build(cfg, ents)

    iso = [r for r in rows if r["comparison"] == "SDMA vs ADMA"]
    assert len(iso) == 1                                       # one per pair, not per isomer row
    assert iso[0]["entity"] == "P" and iso[0]["token_matched"] == "True"
    assert iso[0]["delta"] == "+0.300" and iso[0]["direction"] == "strengthens"
    assert rows[0] is iso[0]                                   # token-matched sorts first
    # P_adma emits no row of its own; R (no isomeric twin) falls back to delta_mod
    assert not any(r["entity"] == "P_adma" for r in rows)
    rmod = [r for r in rows if r["entity"] == "R"]
    assert len(rmod) == 1 and rmod[0]["token_matched"] == "False"
    assert "token-confounded" in rmod[0]["claim"]


def test_stage3_ptm_switched_valency_and_ladder():
    """A modifiable hub tile yields a paired modified set (same set_id); the delta
    pass fills the modified row; the ladder ranks competitors by interface confidence."""
    from stickermap import sites
    members = [
        {"interface": "i_a", "unit": "H:1-40:unmod", "partner": "A:1-30:unmod",
         "footprint": {5, 6}, "score": 0.8},
        {"interface": "i_b", "unit": "H:1-40:unmod", "partner": "B:1-30:unmod",
         "footprint": {5, 6}, "score": 0.4},
    ]
    found = [{"entity": "H", "site": "H.site1", "members": members, "residues": {5, 6}}]

    rows, _ = sites.build_sets(found, 20, modifiable={("H", 1, 40)})
    assert len(rows) == 2                                   # unmod set + its modified twin
    assert {r["hub_state"] for r in rows} == {"unmod", "mod"}
    assert len({r["set_id"] for r in rows}) == 1           # paired under one set_id
    assert all(r["expectation"] == "compete" for r in rows)  # same site
    mod = next(r for r in rows if r["hub_state"] == "mod")
    assert "H:1-40:mod" in mod["units"]

    # no modified twin when the hub tile is not modifiable
    plain, _ = sites.build_sets(found, 20, modifiable=set())
    assert len(plain) == 1 and plain[0]["hub_state"] == "unmod"

    scored = [
        {"set_id": "set0", "hub_state": "unmod", "ipsae_hub_p1": "0.2", "ipsae_hub_p2": "0.6",
         "verdict": "co-bind"},
        {"set_id": "set0", "hub_state": "mod", "ipsae_hub_p1": "0.5", "ipsae_hub_p2": "0.1",
         "verdict": "exclusive (partner_1 retained)"},
    ]
    sites.sets_ptm_delta(scored, "ipsae")
    m = scored[1]
    assert m["delta_hub_p1"] == 0.3 and m["delta_hub_p2"] == -0.5
    assert m["valency_switch"] == "True"                   # verdict changed with the mark
    assert scored[0]["delta_hub_p1"] == ""                 # the unmod row carries no delta

    ladder = sites.ladder_rows(found)
    assert [r["partner"] for r in ladder] == ["A", "B"]    # ranked by score (higher first)
    assert [r["rank"] for r in ladder] == [1, 2]
    assert ladder[0]["rel_confidence"] == 1.0 and ladder[1]["rel_confidence"] == 0.5

    # pae_min (lower is better): the lowest score is the strongest competitor, rank 1
    low = sites.ladder_rows(found, better_low=True)
    assert [r["partner"] for r in low] == ["B", "A"]       # 0.4 beats 0.8 when lower is better
    assert low[0]["rel_confidence"] == 1.0 and low[1]["rel_confidence"] == 0.5  # 0.4/0.8


def test_twin_collapse_by_molecular_identity():
    """PTM-state / control twins of one molecule (same UniProt) collapse to one
    partner in valency, the ladder, and set construction."""
    from stickermap import sites
    ents = {
        "BAIT": {"kind": "protein", "uniprot": "P1", "sequence": "M" * 50},
        "PX": {"kind": "protein", "uniprot": "P2", "sequence": "AAA"},
        "PX_ADMA": {"kind": "protein", "uniprot": "P2", "sequence": "AAA"},  # same molecule
    }
    identity = sites.molecular_identity(ents)
    assert identity["PX"] == identity["PX_ADMA"] == "P2"
    members = [
        {"interface": "i1", "unit": "BAIT:1-50:unmod", "partner": "PX:1-3:unmod",
         "footprint": {5}, "score": 0.8},
        {"interface": "i2", "unit": "BAIT:1-50:unmod", "partner": "PX_ADMA:1-3:unmod",
         "footprint": {5}, "score": 0.4},
    ]
    found = [{"entity": "BAIT", "site": "BAIT.site1", "members": members, "residues": {5}}]

    val = sites.valency_rows(found, identity)[0]
    assert val["n_partners"] == 1 and val["contested_sites"] == 0  # one molecule, not contested
    assert val["partners"] == "PX"                                 # shortest name represents

    assert sites.ladder_rows(found, identity) == []               # only one distinct competitor
    rows, _ = sites.build_sets(found, 20, identity=identity)
    assert rows == []                                             # a twin pair is not a competition

    # without the identity map the twins look like two partners (the pre-fix behaviour)
    assert sites.valency_rows(found)[0]["n_partners"] == 2


def test_idr_edges_skip_nested_domains(tmp_path):
    from stickermap import entities
    cfg = {"entities": str(tmp_path / "e.json"), "workdir": str(tmp_path / "w"),
           "constructs": {"domain_pad": 0, "min_idr_len": 5, "tile_unannotated": True},
           "site_context": DEFAULTS["site_context"]}
    (tmp_path / "w").mkdir()
    seq = "M" * 80
    (tmp_path / "e.json").write_text(json.dumps({"proteins": {
        "P": {"sequence": seq, "domains": {"big": [1, 60], "inner": [20, 40]}}}}))
    ent = entities.resolve(cfg)["P"]
    # the only gap is 61-80; no IDR may intrude into the merged domain 1-60
    assert ent["idrs"] == [[61, 80]]
    assert all(s > 60 for s, e in ent["idrs"])


def test_build_sets_rejects_same_entity_partners_and_dedupes():
    def itf(i, partner, fx, fy):
        hub = "H:1-100:unmod"
        return {"id": i, "source": "s2", "score": 0.6, "sides": [(partner, fx, hub),
                                                                  (hub, fy, partner)]}
    found = sites.build_sites([
        itf("i1", "C:1-40:unmod", {5}, {10, 11}),
        itf("i2", "C:41-80:unmod", {6}, {11, 12}),      # another tile of the SAME protein C
        itf("i3", "D:1-40:unmod", {7}, {30, 31}),
    ], overlap=0.5)
    jobs, _ = sites.build_sets(found, 20)
    pairs = [tuple(sorted((j["partner_1"], j["partner_2"]))) for j in jobs]
    assert all(Unit.parse(a).entity != Unit.parse(b).entity for a, b in pairs)   # no C+C job
    assert len(pairs) == len(set(pairs))                                         # no duplicate complex


def test_score_sets_forwards_entities(tmp_path, monkeypatch):
    from stickermap import sites as sites_mod
    seen = {}

    class FakePred:
        def __init__(self, out_dir, job, units, cfg, entities=None):
            seen["entities"] = entities
        def pair(self, a, b):
            return {"ipsae": 0.1}
        def footprint(self, a, b):
            return set()
    monkeypatch.setattr(sites_mod, "Prediction", FakePred)
    cfg = _merge(DEFAULTS, {"workdir": str(tmp_path), "stage3": {"metric": "ipsae"}})
    combo = {"job": "j", "units": "H:1-100:unmod;dna:site;D:1-40:unmod", "expectation": "co-bind"}
    sites_mod.score_sets(cfg, [combo], {"H": {}, "site": {}, "D": {}})
    assert seen["entities"] == {"H": {}, "site": {}, "D": {}}   # entities reach Prediction/chain_ids


def test_isomeric_control_entities_are_token_matched():
    from stickermap import sitecontext, ptm
    ents = {"P": {"kind": "protein", "sequence": "M" * 50, "uniprot": "P12345",
                  "ptms": [{"pos": 10, "ccd": "2MR"}, {"pos": 20, "ccd": "NMM"}],
                  "idrs": [[1, 50]], "domains": []}}
    frag, rows = sitecontext.isomeric_control_entities(ents)
    twin = frag["proteins"]["P_iso"]
    assert twin == {"uniprot": "P12345",
                    "ptms": [{"pos": 10, "type": "DA2"}, {"pos": 20, "type": "NMM"}]}  # swap 2MR; keep NMM
    assert ptm.extra_tokens("2MR") == ptm.extra_tokens("DA2")                   # same token count
    assert rows[0]["swaps"] == "10:2MR->DA2" and rows[0]["n_sites"] == 1
    # no isomeric site -> nothing emitted
    assert sitecontext.isomeric_control_entities(
        {"Q": {"kind": "protein", "sequence": "M", "ptms": [{"pos": 1, "ccd": "SEP"}]}})[0] == {}


def test_report_claims_fdr_and_controls(tmp_path):
    from stickermap import report
    from stickermap.common import write_tsv
    cfg = _merge(DEFAULTS, {"workdir": str(tmp_path),
                            "stage1": {"metric": "iptm", "threshold": 0.5}})
    (tmp_path / "entities.json").write_text(json.dumps(
        {"A": {"kind": "protein"}, "A_scr_1_40": {"kind": "protein"}, "B_iso": {"kind": "protein"}}))
    s1 = [{"selection": "prior", "hit": "True"}, {"selection": "prior", "hit": "True"},
          {"selection": "prior", "hit": "False"}, {"selection": "prior", "hit": "False"},
          {"selection": "random", "hit": "True"}, {"selection": "random", "hit": "False"},
          {"selection": "random", "hit": "False"}, {"selection": "random", "hit": "False"}]
    d = tmp_path / "stage1"
    d.mkdir()
    write_tsv(d / "scores.tsv", s1, ["selection", "hit"])
    write_tsv((tmp_path / "stage2"), [], []) if False else None
    s2d = tmp_path / "stage2"
    s2d.mkdir()
    write_tsv(s2d / "scores.tsv", [{"state": "mod", "delta_mod": "0.1", "units": "A:1-40:mod;B_iso"}],
              ["state", "delta_mod", "units"])
    text = report.build(cfg)
    assert "Stage 1: Direct-interaction screen" in text and "8 jobs scored, 3 hit" in text
    # prior hit rate 0.5, random hit rate 0.25 -> FDR ~0.5
    assert "Estimated FDR among prior hits ≈ 0.50" in text
    assert "scramble" in text and "yes" in text        # A_scr_* detected
    assert "isomeric" in text                           # B_iso detected
    assert "NOT affinity" not in text                   # (sanity: no stray text)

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
from stickermap import combos, msa, ptm, score, sites  # noqa: E402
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


def test_end_to_end_offline(tmp_path):
    """Stages 0-3 on custom sequences (no UniProt, no MSA) through the mock predictor."""
    rng = np.random.default_rng(0)
    rand = lambda n: "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), n))  # noqa: E731
    reader = rand(60)
    client = rand(30) + "GRGRGRGRGR" + rand(50)
    (tmp_path / "entities.json").write_text(json.dumps({
        "proteins": {
            "READER": {"sequence": reader, "domains": {"cage": [1, 60]}, "idrs": []},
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

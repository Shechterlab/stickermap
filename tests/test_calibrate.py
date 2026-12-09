"""Tests for calibrate: the positive/decoy design and the Boltz-2 inputs."""
from pathlib import Path

from stickermap import calibrate


def _edge(a, b, basis="observed", kind="protein-protein", **kw):
    return {"a": a, "b": b, "edge_kind": kind, "basis": basis,
            "weight": kw.get("weight", "0.900"), "source": kw.get("source", "PDBe-KB"),
            "evidence_type": kw.get("evidence_type", "pdb_protein"),
            "sites": kw.get("sites", "")}


def _lengths(**kw):
    return dict(kw)


# ---- what counts as a positive and what blocks a decoy -------------------------

def test_only_observed_protein_pairs_are_positives():
    edges = [_edge("A", "B"), _edge("A", "C", basis="predicted"),
             _edge("A", "rna:U1", kind="protein-rna")]
    observed, any_edge = calibrate.known_pairs(edges)
    assert set(observed) == {("A", "B")}
    assert any_edge == {("A", "B"), ("A", "C")}      # the rna edge is not a protein pair


def test_an_edge_of_any_basis_disqualifies_a_decoy():
    # A-C is only "reported", but that is still a claim of interaction, so C must
    # never be offered as a negative partner for A
    edges = [_edge("A", "B"), _edge("A", "C", basis="reported")]
    rows, _ = calibrate.select_pairs(edges, _lengths(A=100, B=100, C=100, D=100), n=5)
    decoy = next(r for r in rows if r["label"] == "decoy")
    assert decoy["b"] == "D"


def test_the_strongest_observed_record_represents_a_pair():
    edges = [_edge("A", "B", weight="0.500", source="s1"),
             _edge("A", "B", weight="0.900", source="s2")]
    observed, _ = calibrate.known_pairs(edges)
    assert observed[("A", "B")]["source"] == "s2"


# ---- length matching -----------------------------------------------------------

def test_the_decoy_partner_is_length_matched_to_the_one_it_replaces():
    edges = [_edge("A", "B")]
    # C is far too short, D is the same length as B
    rows, _ = calibrate.select_pairs(edges, _lengths(A=200, B=400, C=50, D=390), n=5)
    decoy = next(r for r in rows if r["label"] == "decoy")
    assert decoy["b"] == "D" and decoy["matched_to"] == "pos_A_B"


def test_a_positive_with_no_matched_partner_is_kept_and_reported():
    edges = [_edge("A", "B")]
    rows, notes = calibrate.select_pairs(edges, _lengths(A=200, B=400, C=50), n=5)
    assert [r["label"] for r in rows] == ["positive"]
    assert any("no length-matched decoy" in n for n in notes)
    assert calibrate.summary(rows)["unpaired_positives"] == 1


def test_one_protein_is_not_reused_as_a_decoy_for_the_same_bait():
    edges = [_edge("A", "B"), _edge("A", "C")]
    rows, _ = calibrate.select_pairs(edges, _lengths(A=100, B=100, C=100, D=100, E=100), n=5)
    decoys = [r["b"] for r in rows if r["label"] == "decoy"]
    assert len(decoys) == len(set(decoys))


# ---- skipping ------------------------------------------------------------------

def test_pairs_without_a_sequence_are_counted_not_crashed_on():
    edges = [_edge("A", "B"), _edge("A", "Z")]
    rows, notes = calibrate.select_pairs(edges, _lengths(A=100, B=100, D=100), n=5)
    assert all(r["b"] != "Z" for r in rows)
    assert any("no sequence" in n for n in notes)


def test_pairs_over_the_length_cap_are_skipped_with_a_reason():
    edges = [_edge("A", "B")]
    rows, notes = calibrate.select_pairs(edges, _lengths(A=1000, B=1000), n=5,
                                         max_residues=1600)
    assert rows == []
    assert any("over 1600 residues" in n for n in notes)


def test_a_decoy_partner_may_not_push_a_pair_over_the_cap():
    edges = [_edge("A", "B")]
    lengths = _lengths(A=700, B=700, C=740)      # A+C = 1440 ok; cap at 1400 forbids it
    rows, _ = calibrate.select_pairs(edges, lengths, n=5, max_residues=1400)
    assert [r["label"] for r in rows] == ["positive"]


# ---- determinism ---------------------------------------------------------------

def test_selection_is_deterministic_for_a_seed_and_changes_with_it():
    edges = [_edge("A", f"B{i}") for i in range(6)]
    lengths = {"A": 100, **{f"B{i}": 100 for i in range(6)}, **{f"D{i}": 100 for i in range(6)}}
    first = calibrate.select_pairs(edges, lengths, n=3, seed=1)[0]
    assert first == calibrate.select_pairs(edges, lengths, n=3, seed=1)[0]
    assert first != calibrate.select_pairs(edges, lengths, n=3, seed=2)[0]


# ---- Boltz-2 inputs ------------------------------------------------------------

def test_the_yaml_names_two_chains_and_their_sequences():
    row = {"a": "A", "b": "B", "job": "pos_A_B"}
    y = calibrate.boltz_yaml(row, {"A": "MKV", "B": "GGR"})
    assert "version: 1" in y
    assert "id: A" in y and "id: B" in y
    assert "sequence: MKV" in y and "sequence: GGR" in y
    assert "msa:" not in y                        # none given, so none claimed


def test_a_precomputed_msa_is_referenced_per_chain():
    row = {"a": "A", "b": "B", "job": "pos_A_B"}
    y = calibrate.boltz_yaml(row, {"A": "MKV", "B": "GGR"}, {"A": "/msa/A.a3m"})
    assert "msa: /msa/A.a3m" in y
    assert y.count("msa:") == 1                   # B has none and does not fake one


def test_write_inputs_writes_one_file_per_job_and_counts_missing_msas(tmp_path):
    rows = [{"a": "A", "b": "B", "job": "pos_A_B"}, {"a": "A", "b": "C", "job": "dec_A_C"}]
    missing = calibrate.write_inputs(rows, {"A": "MKV", "B": "GGR", "C": "WWW"},
                                     tmp_path / "in", {"A": "/msa/A.a3m"})
    assert sorted(p.name for p in (tmp_path / "in").iterdir()) == ["dec_A_C.yaml", "pos_A_B.yaml"]
    assert missing == 2                            # B and C, A has one in both jobs


# ---- cost estimate -------------------------------------------------------------

def test_the_gpu_estimate_matches_the_benchmark_point_it_is_anchored_on():
    # one 858-residue pair is the benchmark's 24.9 s
    assert round(calibrate.gpu_hours([{"total_residues": 858}]) * 3600, 1) == 24.9
    # and doubling length roughly quadruples it
    assert round(calibrate.gpu_hours([{"total_residues": 1716}]) * 3600, 1) == 99.6


def test_summary_reports_both_medians_so_matching_can_be_checked():
    rows = [{"label": "positive", "total_residues": 800},
            {"label": "decoy", "total_residues": 820}]
    s = calibrate.summary(rows)
    assert s == {"positives": 1, "decoys": 1, "jobs": 2,
                 "median_residues_positive": 800, "median_residues_decoy": 820,
                 "total_residues": 1620, "unpaired_positives": 0}


# ---- the command ---------------------------------------------------------------

def _write_edges(path: Path, edges):
    cols = ["a", "b", "edge_kind", "basis", "weight", "source", "evidence_type", "sites"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\t".join(cols) + "\n"
                    + "\n".join("\t".join(str(e.get(c, "")) for c in cols) for e in edges) + "\n")


def test_calibrate_command_writes_a_manifest_and_inputs(tmp_path, monkeypatch, capsys):
    import argparse

    from stickermap import cli, entities
    from stickermap.common import read_tsv

    work = tmp_path / "work"
    _write_edges(work / "network" / "edges.tsv", [_edge("A", "B")])
    monkeypatch.setattr(entities, "load", lambda cfg: {
        "ea": {"kind": "protein", "uniprot": "A", "sequence": "M" * 100},
        "eb": {"kind": "protein", "uniprot": "B", "sequence": "K" * 100},
        "ed": {"kind": "protein", "uniprot": "D", "sequence": "R" * 100}})
    cli.cmd_calibrate({"workdir": str(work)},
                      argparse.Namespace(n=5, seed=0, max_residues=1600, edges=None,
                                         msa_dir=None, out=None))
    manifest = read_tsv(work / "calibration" / "manifest.tsv")
    assert [r["label"] for r in manifest] == ["positive", "decoy"]
    assert list(manifest[0]) == calibrate.MANIFEST_COLS
    assert (work / "calibration" / "inputs" / "pos_A_B.yaml").exists()
    out = capsys.readouterr().out
    assert "2 Boltz-2 jobs" in out and "A100-GPU-hours" in out
    assert "public server" in out                  # the no-MSA warning is not silent


def test_calibrate_command_refuses_without_a_network(tmp_path):
    import argparse

    import pytest
    from stickermap import cli

    with pytest.raises(SystemExit, match="Run 'network' first"):
        cli.cmd_calibrate({"workdir": str(tmp_path)},
                          argparse.Namespace(n=5, seed=0, max_residues=1600, edges=None,
                                             msa_dir=None, out=None))


def test_calibrate_command_refuses_when_nothing_is_structure_backed(tmp_path, monkeypatch):
    import argparse

    import pytest
    from stickermap import cli, entities

    work = tmp_path / "work"
    _write_edges(work / "network" / "edges.tsv", [_edge("A", "B", basis="reported")])
    monkeypatch.setattr(entities, "load", lambda cfg: {
        "ea": {"kind": "protein", "uniprot": "A", "sequence": "M" * 100},
        "eb": {"kind": "protein", "uniprot": "B", "sequence": "K" * 100}})
    with pytest.raises(SystemExit, match="nothing to calibrate against"):
        cli.cmd_calibrate({"workdir": str(work)},
                          argparse.Namespace(n=5, seed=0, max_residues=1600, edges=None,
                                             msa_dir=None, out=None))

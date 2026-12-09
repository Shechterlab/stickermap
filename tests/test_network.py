"""Tests for network: nucleic acids as nodes, proteome scope, and provenance."""
from stickermap import network

HEADER = ["site_id", "partner_kind", "partner_accession", "evidence_type", "source",
          "score", "counts_as_evidence"]


def _table(tmp_path, rows, name="methylarginine_site_interactions_v1.tsv"):
    p = tmp_path / name
    p.write_text("\t".join(HEADER) + "\n"
                 + "\n".join("\t".join(str(r.get(c, "")) for c in HEADER) for r in rows) + "\n")
    return str(p)


def _row(site, kind, partner, **kw):
    return {"site_id": site, "partner_kind": kind, "partner_accession": partner,
            "counts_as_evidence": "true", **kw}


# ---- nucleic acids are nodes, not a dropped row kind ---------------------------

def test_rna_and_dna_partners_become_nodes():
    # the same records that interactions.build_priors throws away
    rows = [_row("Q13227:R100", "rna", "U1 snRNA", evidence_type="pdb_rna", source="PDBe-KB"),
            _row("Q13227:R100", "dna", "", evidence_type="dna_crosslink", source="IntAct")]
    nodes, edges = network.build_from_rows(rows)
    kinds = {n["node"]: n["kind"] for n in nodes}
    assert kinds["Q13227"] == "protein"
    assert kinds["rna:U1 snRNA"] == "rna"
    assert kinds["dna:unnamed"] == "dna"
    assert {e["edge_kind"] for e in edges} == {"protein-rna", "protein-dna"}


def test_unnamed_nucleic_acid_rows_collect_on_one_node():
    rows = [_row("Q13227:R100", "rna", "", evidence_type="rna_crosslink", source="IntAct"),
            _row("P35637:R200", "rna", "", evidence_type="rna_crosslink", source="IntAct")]
    nodes, edges = network.build_from_rows(rows)
    assert sum(1 for n in nodes if n["kind"] == "rna") == 1   # no invented transcripts
    assert len(edges) == 2
    rna = next(n for n in nodes if n["kind"] == "rna")
    assert rna["n_partners_protein"] == 2 and rna["degree"] == 2


def test_a_protein_nucleic_acid_edge_always_runs_protein_first():
    rows = [_row("Q13227:R100", "rna", "AAA", evidence_type="pdb_rna", source="PDBe-KB")]
    _, edges = network.build_from_rows(rows)
    assert edges[0]["a"] == "Q13227" and edges[0]["a_kind"] == "protein"
    assert edges[0]["b"] == "rna:AAA" and edges[0]["b_kind"] == "rna"


# ---- proteome scope, not screen scope -----------------------------------------

def test_partners_outside_any_screen_are_kept():
    rows = [_row("Q13227:R100", "protein", "P62318", evidence_type="pdb_protein",
                 source="PDBe-KB")]
    nodes, edges = network.build_from_rows(rows)
    assert {n["node"] for n in nodes} == {"Q13227", "P62318"}
    assert len(edges) == 1


def test_isoform_suffixes_collapse_onto_one_node():
    rows = [_row("Q13227-2:R100", "protein", "P62318-1", evidence_type="pdb_protein",
                 source="PDBe-KB")]
    nodes, _ = network.build_from_rows(rows)
    assert {n["node"] for n in nodes} == {"Q13227", "P62318"}


def test_self_and_other_partner_kinds_are_not_edges():
    rows = [_row("Q13227:R100", "self", "Q13227", evidence_type="pdb_protein", source="PDBe-KB"),
            _row("Q13227:R100", "other", "x", evidence_type="pdb_protein", source="PDBe-KB")]
    nodes, edges = network.build_from_rows(rows)
    assert edges == [] and nodes == []


def test_rows_that_do_not_count_as_evidence_are_skipped():
    rows = [_row("Q13227:R100", "protein", "P62318", evidence_type="pdb_protein",
                 source="PDBe-KB", counts_as_evidence="false")]
    assert network.build_from_rows(rows) == ([], [])


# ---- provenance ---------------------------------------------------------------

def test_basis_separates_observed_predicted_and_reported():
    rows = [_row("Q13227:R1", "protein", "P00001", evidence_type="pdb_protein", source="PDBe-KB"),
            _row("Q13227:R2", "protein", "P00002", evidence_type="predicted_interface",
                 source="AFDB", score="0.62"),
            _row("Q13227:R3", "protein", "P00003", evidence_type="binding_region",
                 source="IntAct")]
    _, edges = network.build_from_rows(rows)
    # protein-protein ends are sorted, so the partner is not always `b`; the modified
    # end stays recoverable from `sites`
    basis = {(set((e["a"], e["b"])) - {"Q13227"}).pop(): e["basis"] for e in edges}
    assert basis == {"P00001": "observed", "P00002": "predicted", "P00003": "reported"}
    pred = next(e for e in edges if "P00002" in (e["a"], e["b"]))
    assert pred["sites"] == "Q13227:R2"
    assert pred["score"] == "0.62" and pred["weight"] == "0.620"


def test_a_predicted_source_without_a_score_is_not_called_predicted():
    rows = [_row("Q13227:R1", "protein", "P00001", evidence_type="predicted_interface",
                 source="AFDB")]
    _, edges = network.build_from_rows(rows)
    assert edges[0]["basis"] == "reported"


def test_records_of_one_source_collapse_and_keep_the_strongest():
    rows = [_row("Q13227:R1", "protein", "P00001", evidence_type="predicted_interface",
                 source="AFDB", score="0.30"),
            _row("Q13227:R9", "protein", "P00001", evidence_type="predicted_interface",
                 source="AFDB", score="0.80")]
    _, edges = network.build_from_rows(rows)
    assert len(edges) == 1
    assert edges[0]["weight"] == "0.800" and edges[0]["n_records"] == 2
    assert edges[0]["sites"] == "Q13227:R1,Q13227:R9"


def test_different_sources_stay_separate_edges():
    rows = [_row("Q13227:R1", "protein", "P00001", evidence_type="pdb_protein", source="PDBe-KB"),
            _row("Q13227:R1", "protein", "P00001", evidence_type="binding_region",
                 source="IntAct")]
    _, edges = network.build_from_rows(rows)
    assert len(edges) == 2
    assert {e["source"] for e in edges} == {"PDBe-KB", "IntAct"}


# ---- filtering and counts -----------------------------------------------------

def test_include_protein_drops_nucleic_acid_edges_and_the_reverse():
    rows = [_row("Q13227:R1", "protein", "P00001", evidence_type="pdb_protein", source="PDBe-KB"),
            _row("Q13227:R1", "rna", "U1", evidence_type="pdb_rna", source="PDBe-KB")]
    _, prot = network.build_from_rows(rows, include="protein")
    _, na = network.build_from_rows(rows, include="na")
    assert {e["edge_kind"] for e in prot} == {"protein-protein"}
    assert {e["edge_kind"] for e in na} == {"protein-rna"}


def test_node_counts_separate_protein_and_nucleic_acid_partners():
    rows = [_row("Q13227:R1", "protein", "P00001", evidence_type="pdb_protein", source="PDBe-KB"),
            _row("Q13227:R2", "protein", "P00002", evidence_type="pdb_protein", source="PDBe-KB"),
            _row("Q13227:R3", "rna", "U1", evidence_type="pdb_rna", source="PDBe-KB")]
    nodes, edges = network.build_from_rows(rows)
    hub = next(n for n in nodes if n["node"] == "Q13227")
    assert hub["n_partners_protein"] == 2 and hub["n_partners_na"] == 1
    assert hub["degree"] == 3 and hub["n_sites"] == 3 and hub["modified"] == "yes"
    s = network.summary(nodes, edges)
    assert s["proteins"] == 3 and s["nucleic_acids"] == 1 and s["modified_proteins"] == 1
    assert s["by_kind"] == {"protein-protein": 2, "protein-rna": 1}


def test_marks_are_recorded_per_table():
    rows = [_row("Q13227:R1", "protein", "P00001", evidence_type="pdb_protein", source="PDBe-KB")]
    nodes, _ = network.build_from_rows(rows, mark="methylarginine")
    assert next(n for n in nodes if n["node"] == "Q13227")["marks"] == "methylarginine"


def test_build_reads_a_real_table_from_disk(tmp_path):
    path = _table(tmp_path, [
        _row("Q13227:R1", "protein", "P62318", evidence_type="pdb_protein", source="PDBe-KB"),
        _row("Q13227:R1", "rna", "U1 snRNA", evidence_type="pdb_rna", source="PDBe-KB"),
    ])
    nodes, edges = network.build([path], marks_by_path={path: "methylarginine"})
    assert len(nodes) == 3 and len(edges) == 2
    assert next(n for n in nodes if n["node"] == "Q13227")["marks"] == "methylarginine"


# ---- annotation ----------------------------------------------------------------

def test_annotate_fills_gene_and_states_only_for_known_proteins():
    rows = [_row("Q13227:R1", "protein", "P62318", evidence_type="pdb_protein", source="PDBe-KB")]
    nodes, _ = network.build_from_rows(rows)
    network.annotate(nodes, {"Q13227": {
        "kind": "protein", "gene": "GPS2",
        "context_sites": [{"state": "me2s"}, {"state": "me2a"}],
        "na_regions": [{"na": "rna", "start": 1, "end": 9}]}})
    known = next(n for n in nodes if n["node"] == "Q13227")
    other = next(n for n in nodes if n["node"] == "P62318")
    assert known["gene"] == "GPS2" and known["states"] == "me2a,me2s"
    assert known["na_types"] == "rna"
    assert other["gene"] == "" and other["states"] == ""


def test_annotate_does_not_overwrite_a_type_the_table_already_gave():
    rows = [_row("Q13227:R1", "rna", "U1", evidence_type="pdb_rna", source="PDBe-KB")]
    nodes, _ = network.build_from_rows(rows)
    network.annotate(nodes, {"Q13227": {"kind": "protein", "gene": "G",
                                        "na_regions": [{"na": "dna", "start": 1, "end": 9}]}})
    assert next(n for n in nodes if n["node"] == "Q13227")["na_types"] == "rna"


# ---- the command ---------------------------------------------------------------

def test_network_command_writes_both_tables(tmp_path, monkeypatch, capsys):
    import argparse
    from stickermap import cli, entities
    from stickermap.common import read_tsv

    path = _table(tmp_path, [
        _row("Q13227:R1", "protein", "P62318", evidence_type="pdb_protein", source="PDBe-KB"),
        _row("Q13227:R1", "rna", "U1 snRNA", evidence_type="pdb_rna", source="PDBe-KB"),
    ])
    monkeypatch.setattr(entities, "load", lambda cfg: {})
    cfg = {"workdir": str(tmp_path / "work"),
           "site_context": {"site_interactions": [path]}}
    cli.cmd_network(cfg, argparse.Namespace(include="all", out=None, title="T"))
    out = tmp_path / "work" / "network"
    assert [r["node"] for r in read_tsv(out / "nodes.tsv")] == ["P62318", "Q13227", "rna:U1 snRNA"]
    assert list(read_tsv(out / "edges.tsv")[0]) == network.EDGE_COLS
    text = capsys.readouterr().out
    assert "3 nodes and 2 edges" in text and "Cytoscape" in text


def test_network_command_says_when_nothing_is_structure_backed(tmp_path, monkeypatch, capsys):
    import argparse
    from stickermap import cli, entities

    path = _table(tmp_path, [_row("Q13227:R1", "protein", "P62318",
                                  evidence_type="binding_region", source="IntAct")])
    monkeypatch.setattr(entities, "load", lambda cfg: {})
    cli.cmd_network({"workdir": str(tmp_path / "w"), "site_context": {"site_interactions": [path]}},
                    argparse.Namespace(include="all", out=None, title="T"))
    assert "No edge here is structure-backed" in capsys.readouterr().out


def test_network_command_refuses_without_tables(tmp_path):
    import argparse
    import pytest
    from stickermap import cli

    with pytest.raises(SystemExit, match="site_context.release"):
        cli.cmd_network({"workdir": str(tmp_path), "site_context": {"site_interactions": []}},
                        argparse.Namespace(include="all", out=None, title="T"))


def test_a_nucleic_acid_node_carries_its_degree():
    rows = [_row("Q13227:R1", "rna", "U1", evidence_type="pdb_rna", source="PDBe-KB"),
            _row("P35637:R2", "rna", "U1", evidence_type="pdb_rna", source="PDBe-KB")]
    nodes, _ = network.build_from_rows(rows)
    rna = next(n for n in nodes if n["node"] == "rna:U1")
    assert rna["n_partners_protein"] == 2 and rna["degree"] == 2


def test_an_observed_nucleic_acid_contact_weighs_the_same_as_a_protein_one():
    # interactions.edge_weight only knows pdb_protein, so a pdb_rna row would
    # otherwise be called observed and weighted as "other"
    rows = [_row("Q13227:R1", "protein", "P62318", evidence_type="pdb_protein", source="PDBe-KB"),
            _row("Q13227:R1", "rna", "U1", evidence_type="pdb_rna", source="PDBe-KB"),
            _row("Q13227:R1", "dna", "site", evidence_type="pdb_dna", source="PDBe-KB")]
    _, edges = network.build_from_rows(rows)
    assert {e["weight"] for e in edges} == {"0.900"}
    assert {e["basis"] for e in edges} == {"observed"}


def test_the_command_takes_the_mark_from_the_table_name(tmp_path, monkeypatch):
    import argparse
    from stickermap import cli, entities
    from stickermap.common import read_tsv

    path = _table(tmp_path, [_row("Q13227:R1", "protein", "P62318",
                                  evidence_type="pdb_protein", source="PDBe-KB")])
    monkeypatch.setattr(entities, "load", lambda cfg: {})
    cli.cmd_network({"workdir": str(tmp_path / "w"), "site_context": {"site_interactions": [path]}},
                    argparse.Namespace(include="all", out=None, title="T"))
    nodes = read_tsv(tmp_path / "w" / "network" / "nodes.tsv")
    assert next(n for n in nodes if n["node"] == "Q13227")["marks"] == "methylarginine"


def test_the_fixture_run_produces_the_documented_tables(tmp_path):
    """demo/context/run.sh is the fastest way to see the output shape, so it is
    covered: if the fixture or either command drifts, this fails."""
    import shutil
    import subprocess
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / "demo" / "context"
    work = tmp_path / "context"
    shutil.copytree(src, work, ignore=shutil.ignore_patterns("work", "__pycache__"))
    import os
    import sys
    repo = str(Path(__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": repo,
           "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")}
    r = subprocess.run(["bash", "run.sh"], cwd=work, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    for rel in ("work/network/nodes.tsv", "work/network/edges.tsv",
                "work/site_localization.tsv", "work/site_localization_enrichment.tsv"):
        assert (work / rel).exists(), rel
    assert "8 nodes and 10 edges" in r.stdout
    assert "distances: present" in r.stdout          # the JSON round-trip bug would undo this


# ---- the picture ---------------------------------------------------------------

def test_the_html_picture_is_self_contained_and_shows_every_node():
    from stickermap import netview

    rows = [_row("Q13227:R1", "protein", "P62318", evidence_type="pdb_protein", source="PDBe-KB"),
            _row("Q13227:R2", "rna", "U1 snRNA", evidence_type="pdb_rna", source="PDBe-KB"),
            _row("Q13227:R3", "dna", "", evidence_type="dna_crosslink", source="IntAct"),
            _row("Q13227:R4", "protein", "P00001", evidence_type="predicted_interface",
                 source="AFDB", score="0.7")]
    nodes, edges = network.build_from_rows(rows)
    html = netview.render(nodes, edges, title="T")
    assert html.startswith("<!DOCTYPE html>")
    assert "<script" not in html and "http://" not in html and "https://" not in html
    assert html.count("<title>") == 1 + len(nodes) + len(edges)   # doc + one tooltip each
    assert "U1 snRNA" in html and "DNA (unnamed)" in html
    for basis in ("Observed interface (structure)", "Predicted (pDockQ / ipTM)",
                  "Reported (no structure)"):
        assert basis in html
    assert 'data-theme="dark"' in html          # dark mode is selected, not an auto flip


def test_the_layout_is_deterministic():
    from stickermap import netview

    rows = [_row(f"Q1322{i}:R1", "protein", f"P0000{i}", evidence_type="pdb_protein",
                 source="PDBe-KB") for i in range(5)]
    nodes, edges = network.build_from_rows(rows)
    assert netview.layout(nodes, edges) == netview.layout(nodes, edges)


def test_the_picture_survives_an_empty_or_single_node_graph():
    from stickermap import netview

    assert netview.layout([], []) == {}
    nodes, edges = network.build_from_rows(
        [_row("Q13227:R1", "protein", "P62318", evidence_type="pdb_protein", source="PDBe-KB")])
    assert "<svg" in netview.render(nodes, edges)


def test_the_command_writes_the_picture_beside_the_tables(tmp_path, monkeypatch, capsys):
    import argparse
    from stickermap import cli, entities

    path = _table(tmp_path, [_row("Q13227:R1", "rna", "U1", evidence_type="pdb_rna",
                                  source="PDBe-KB")])
    monkeypatch.setattr(entities, "load", lambda cfg: {})
    cli.cmd_network({"workdir": str(tmp_path / "w"), "site_context": {"site_interactions": [path]}},
                    argparse.Namespace(include="all", out=None, title="My network"))
    html = (tmp_path / "w" / "network" / "network.html").read_text()
    assert "My network" in html
    assert "open" in capsys.readouterr().out

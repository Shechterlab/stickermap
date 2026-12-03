"""Site context (PTM and nucleic-acid), funnel filters and the Kd-ladder statistics.

Fixture tables follow the PTM_Pipeline release schema (only the columns used).
"""
import hashlib

import pytest

from stickermap import benchmark, combos, sitecontext

SEQ = "MSRGGRGGFGRSKAAAAAAAAAAAAAAAAAAASPPRGGYRK"  # 41 aa: R3, R6, R11, S33, R36, R40


def _write(path, header, rows):
    path.write_text("# comment line\n" + "\t".join(header) + "\n"
                    + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    return str(path)


@pytest.fixture
def tables(tmp_path):
    md5 = hashlib.md5(SEQ.encode()).hexdigest().upper()
    rme = _write(tmp_path / "rme.tsv",
                 ["uniprot_accession", "position", "methyl_state", "methyl_states_reported",
                  "dimethyl_type_neutral_loss", "reference_sequence_md5", "interaction_evidence",
                  "bound_nucleic_acid", "bound_nucleic_acid_types", "bound_sequence",
                  "bound_sequence_molecule", "bound_sequence_entries"],
                 [["P1", 3, "Rme2", "Rme2s", "SDMA", md5, "rna_crosslink", "rna",
                   "snrna", "AAAUGG[A]UUUUUGGAGC", "U2 snRNA", 12],
                  ["P1", 6, "Rme1_Rme2", "Rme1;Rme2", "", md5, "", "", "", "", "", ""],
                  ["P1", 11, "Rme2", "Rme2a", "ADMA", md5, "", "", "", "", "", ""],
                  ["P1", 36, "Rme1", "Rme1", "", "BADMD5", "", "", "", "", "", ""],  # wrong isoform
                  ["P2", 5, "Rme1", "Rme1", "", "", "", "", "", "", "", ""]])          # not screened
    pho = _write(tmp_path / "pho.tsv", ["canonical_UniProtAC", "position", "residue", "mark", "state"],
                 [["P1", 33, "S", "phosphorylation", ""], ["P1", 34, "S", "phosphorylation", ""]])
    contacts = _write(tmp_path / "contacts.tsv",
                      ["site_id", "pdb_id", "nucleic_acid", "nucleic_acid_type", "molecule_name",
                       "closest_distance_a", "window_marked"],
                      [["P1:S33", "1abc", "dna", "other_dna", "DNA (20-MER)", "3.1", "ACGTAC[G]TACGTACGT"],
                       ["P1:S33", "2abc", "dna", "other_dna", "DNA (20-MER)", "2.9", "CCGTAC[G]TACGTACGG"]])
    regions = _write(tmp_path / "regions.tsv",
                     ["uniprot_accession", "start", "end", "nucleic_acid", "n_entries", "segment_types"],
                     [["P1", 1, 12, "rna", 4, "snrna"], ["P1", 30, 35, "dna", 2, "other_dna"]])
    rbns = _write(tmp_path / "rbns.tsv",
                  ["uniprot_accession", "encode_experiment", "concentration", "top_5mers", "top_5mer_R"],
                  [["P1", "ENCSR0", "80 nM", "UGCAU; GCAUG", "4.1; 3.2"],
                   ["P3", "ENCSR1", "80 nM", "GGGGG", "1.6"]])
    return {"rme": rme, "pho": pho, "contacts": contacts, "regions": regions, "rbns": rbns}


@pytest.fixture
def protein(tables):
    sites = sitecontext.load_sites([tables["rme"], tables["pho"]], {"P1"})["P1"]
    warnings = []
    kept = sitecontext.check_sites(sites, SEQ, "P1", warnings.append)
    sitecontext.merge_na_contacts(kept, sitecontext.load_na_contacts([tables["contacts"]], {"P1"})["P1"])
    return {"kind": "protein", "uniprot": "P1", "gene": "GENE-1", "sequence": SEQ,
            "context_sites": sorted(kept, key=lambda s: s["pos"]), "warnings": warnings,
            "na_regions": sitecontext.load_na_regions(tables["regions"], {"P1"})["P1"],
            "rbns": sitecontext.load_rbns(tables["rbns"], {"P1"})["P1"],
            "dense_regions": [], "ptms": [], "idrs": [[1, 41]], "domains": []}


def test_sites_states_labels_and_checks(protein):
    by_pos = {s["pos"]: s for s in protein["context_sites"]}
    # R36 has the wrong MD5, S34 is not a serine in SEQ (A): both dropped with a warning
    assert sorted(by_pos) == [3, 6, 11, 33]
    assert "dropped 2" in protein["warnings"][0]
    assert by_pos[3]["state"] == "Rme2s" and sitecontext.site_ccd(by_pos[3], "DA2") == "2MR"
    assert by_pos[11]["state"] == "Rme2a" and sitecontext.site_ccd(by_pos[11], "DA2") == "DA2"
    assert sitecontext.label(by_pos[6]) == "R6me1/2"
    assert sitecontext.label(by_pos[33]) == "pS33" and sitecontext.site_ccd(by_pos[33], "DA2") == "SEP"
    assert sitecontext.site_ccd({"mark": "ubiquitination", "state": "", "residue": "K"}, "DA2") is None


def test_nucleic_acid_evidence(protein):
    by_pos = {s["pos"]: s for s in protein["context_sites"]}
    assert sitecontext.na_kind(by_pos[3]) == "rna"          # site row: PDB RNA + crosslink
    assert sitecontext.na_kind(by_pos[33]) == "dna"         # merged from the contacts table
    assert by_pos[33]["na"]["window"] == "CCGTAC[G]TACGTACGG"  # closest contact wins
    assert by_pos[33]["na"]["entries"] == "2"
    assert sitecontext.na_kind(by_pos[11]) == ""
    assert sitecontext.na_evidence(protein) == {"rna": 3, "dna": 2}  # site + region + RBNS


def test_nucleic_acid_entities_and_priors(protein):
    ents = {"P1": protein}
    frag, rows = sitecontext.nucleic_acid_entities(ents, {"rna", "dna"}, 3, 8, 4)
    assert frag["rnas"]["GENE_1_pdbrna1"]["sequence"] == "AAAUGGAUUUUUGGAGC"
    assert frag["dnas"]["GENE_1_pdbdna1"]["sequence"] == "CCGTACGTACGTACGG"
    assert frag["rnas"]["GENE_1_rbns"]["sequence"] == "UGCAU" * 4
    ctrl = frag["rnas"]["GENE_1_rbnsctrl"]
    assert sorted(ctrl["sequence"]) == sorted("UGCAU" * 4)
    assert "UGCAU" not in ctrl["sequence"] and "GCAUG" not in ctrl["sequence"]
    assert "origin" not in ctrl  # the control must not inherit the own-data prior
    # priors: own data 0.9; the control and others get the weak kind-level prior only
    ents.update({n: {"kind": "rna", **v} for n, v in frag["rnas"].items()})
    ents.update({n: {"kind": "dna", **v} for n, v in frag["dnas"].items()})
    pri = {(r["b"], r["source"]): r["weight"] for r in sitecontext.nucleic_acid_priors(ents)}
    assert pri[("GENE_1_rbns", "na_origin")] == 0.9
    assert pri[("GENE_1_rbnsctrl", "rna_contacts")] == pytest.approx(0.2)
    assert pri[("GENE_1_pdbdna1", "na_origin")] == 0.9


def test_homopolymer_rbns_has_no_control(tables):
    ent = {"kind": "protein", "gene": "G3", "context_sites": [],
           "rbns": sitecontext.load_rbns(tables["rbns"], {"P3"})["P3"]}
    frag, rows = sitecontext.nucleic_acid_entities({"P3": ent}, {"rna"}, 3, 8, 4)
    assert list(frag["rnas"]) == ["G3_rbns"]
    assert any(r["source"] == "rbns_control" and not r["entity"] for r in rows)


def test_overlapping_windows_deduplicated():
    site = lambda pos, w: {"pos": pos, "residue": "R", "mark": "methylarginine", "state": "Rme1",  # noqa: E731
                           "na": {"contact": "rna", "window": w, "entries": "1", "types": ["snrna"]}}
    ent = {"kind": "protein", "gene": "G", "rbns": None,
           "context_sites": [site(1, "CCCCAAAU[G]UGGGAAAC"), site(9, "CCAAAUGU[G]GGAAACUC")]}
    frag, _ = sitecontext.nucleic_acid_entities({"G": ent}, {"rna"}, 3, 8, 4)
    assert list(frag["rnas"]) == ["G_pdbrna1"]


def test_tile_filters(protein):
    s2 = {"tile_filter": "sites", "tile_marks": [], "min_sites": 1, "na_tile_filter": "evidence"}
    assert combos.keep_tile(protein, 1, 10, s2)
    assert not combos.keep_tile(protein, 14, 28, s2)
    # RNA partner: region 1-12 or an RNA-evidence site; DNA partner: region 30-35 or S33
    assert combos.keep_na_tile(protein, 5, 20, "rna", s2)
    assert not combos.keep_na_tile(protein, 28, 41, "rna", s2)
    assert combos.keep_na_tile(protein, 28, 41, "dna", s2)
    assert not combos.keep_na_tile(protein, 14, 28, "dna", s2)
    # a protein without nucleic-acid evidence falls back to tile_filter
    bare = {**protein, "na_regions": [], "context_sites": [s for s in protein["context_sites"]
                                                          if not sitecontext.na_kind(s)]}
    assert combos.keep_na_tile(bare, 5, 20, "rna", s2) == combos.keep_tile(bare, 5, 20, s2)


def test_model_twin_reader_gating(protein):
    probe = {**protein, "ptms": [{"pos": 3, "ccd": "2MR", "source": "context: R3me2s"}]}
    reader = {"reader_of": [{"mark": "methylarginine"}]}
    phospho_reader = {"reader_of": [{"mark": "phosphorylation"}]}
    assert combos.model_twin(probe, 1, 10, reader, "readers")
    assert not combos.model_twin(probe, 1, 10, phospho_reader, "readers")
    assert not combos.model_twin(probe, 1, 10, {}, "readers")
    assert combos.model_twin(probe, 1, 10, {}, "all")
    assert not combos.model_twin(probe, 1, 10, reader, "none")
    explicit = {**probe, "ptms": [{"pos": 3, "ccd": "2MR", "source": "config"}]}
    assert combos.model_twin(explicit, 1, 10, phospho_reader, "readers")


def test_parse_kd_and_concordance():
    assert benchmark.parse_kd("4.2 ± 0.3") == (4.2, False)
    assert benchmark.parse_kd(">300") == (300.0, True)
    assert benchmark.parse_kd("NB") == (float("inf"), True)
    assert benchmark.parse_kd("") is None
    kds = [(1.0, False), (10.0, False), (300.0, True), (float("inf"), True)]
    # two censored Kds are never ordered: 5 comparable pairs, not 6
    c, n = benchmark.concordance([0.9, 0.5, 0.2, 0.1], kds)
    assert (c, n) == (1.0, 5)
    c, n = benchmark.concordance([0.1, 0.2, 0.5, 0.9], kds)
    assert (c, n) == (0.0, 5)
    # matched: only pairs with equal modification tokens count
    c, n = benchmark.concordance([0.9, 0.5, 0.2, 0.1], kds, matched=[12, 12, 11, 11])
    assert n == 1 and c == 1.0  # (1 uM, 10 uM); the two censored Kds stay unordered


def test_reverse_complement_and_duplex_entities():
    from stickermap.common import reverse_complement
    assert reverse_complement("AAAGGGTTTCCC") == "GGGAAACCCTTT"
    site = {"pos": 10, "residue": "R", "mark": "methylarginine", "state": "Rme1",
            "na": {"contact": "dna_near", "window": "ACGT[A]CGTACGTACGT", "entries": "2",
                   "types": ["other_dna"], "molecule": "DNA (20-MER)"}}
    ent = {"kind": "protein", "gene": "G", "rbns": None, "context_sites": [site]}
    frag, _ = sitecontext.nucleic_acid_entities({"G": ent}, {"dna"}, 3, 8, 4, duplex_dna=True)
    assert frag["dnas"]["G_pdbdna1"]["duplex"] is True
    frag_ss, _ = sitecontext.nucleic_acid_entities({"G": ent}, {"dna"}, 3, 8, 4, duplex_dna=False)
    assert "duplex" not in frag_ss["dnas"]["G_pdbdna1"]


def test_duplex_dna_assembly_emits_second_strand():
    from stickermap.assemble import Assembler, chain_ids
    from stickermap.common import Unit, reverse_complement
    ents = {"P": {"kind": "protein", "sequence": "MRGRGG", "msa": False, "ptms": [],
                  "idrs": [], "domains": []},
            "D": {"kind": "dna", "sequence": "AAAGGGTTTCCC", "complement": reverse_complement("AAAGGGTTTCCC"),
                  "modifications": [], "copies": 1, "msa": False, "origin": "", "origin_detail": ""}}
    units = [Unit("P", 1, 6, "unmod"), Unit("D", kind="dna")]
    assert [len(x) for x in chain_ids(units, ents)] == [1, 2]  # P: 1 chain, D: 2 strands
    a = Assembler.__new__(Assembler)
    a.cfg = {"af3": {"seeds": [1]}, "stage2": {"min_msa_coverage": 0.5}}
    a.ents = ents
    a._cache = {}
    seqs = a.job("t", units)["sequences"]
    dna = [s["dna"] for s in seqs if "dna" in s]
    assert len(dna) == 2
    assert dna[0]["sequence"] == "AAAGGGTTTCCC" and dna[1]["sequence"] == "GGGAAACCCTTT"
    assert {dna[0]["id"], dna[1]["id"]} == {"B", "C"}
    assert a.tokens(units) == 6 + 12 + 12


def test_low_complexity_and_control_entities():
    from stickermap.common import low_complexity
    assert low_complexity("GRGRGRGRGRGR")[0] and low_complexity("GRGRGRGRGRGR")[1] in ("G/R", "R/G")
    assert not low_complexity("MKTAYIAKQRQISFVK")[0]
    seq = "GRGRGRGRGRGRGRGRGRGR" + "MKTAYIAKQRQISFVKSHF"  # first 20 low-complexity, rest not
    ent = {"kind": "protein", "gene": "RGGP", "sequence": seq, "idrs": [[1, len(seq)]]}
    frag, rows = sitecontext.control_entities({"P": ent}, tile_len=20, tile_step=20, top2_frac=0.7)
    assert [r["region"] for r in rows] == ["1-20"]  # only the GR tile is low-complexity
    src = frag["proteins"]["RGGP_scr_1_20"]
    assert sorted(src["sequence"]) == sorted(seq[:20])      # composition preserved
    assert src["sequence"] != seq[:20]                      # actually shuffled
    assert src["msa"] is False and src["context"] is False
    assert rows[0]["composition"] in ("G/R", "R/G")


def test_compartment_downweights_priors():
    from stickermap import sitecontext as sc
    # two proteins, disjoint eCLIP compartments; one RNA built from protein B's data
    ents = {
        "A": {"kind": "protein", "uniprot": "A1", "rna_compartments": [{"compartment": "Nucleolus"}],
              "context_sites": [{"na": {"contact": "rna"}}], "na_regions": [], "rbns": None},
        "B": {"kind": "protein", "uniprot": "B1", "rna_compartments": [{"compartment": "ER membrane"}],
              "context_sites": [], "na_regions": [], "rbns": None},
        "B_rna": {"kind": "rna", "origin": "B"},
    }
    rows = {(r["a"], r["b"]): r for r in sc.nucleic_acid_priors(ents, compartment_penalty=0.5)}
    assert rows[("B", "B_rna")]["weight"] == 0.9                     # own data, not down-weighted
    aw = rows[("A", "B_rna")]                                        # A vs B's RNA: disjoint
    assert aw["weight"] == pytest.approx(0.05) and "disjoint" in aw["detail"]
    csets = sc._compartment_sets(ents)
    assert sc.compartment_factor("A", "B", csets, 0.5) == 0.5
    assert sc.compartment_factor("A", "A", csets, 0.5) == 1.0        # shares with itself


def test_duplex_dna_scoring_includes_complement(tmp_path):
    """Regression: the scorer must see the complement strand (chain C), not just B."""
    import json

    import numpy as np

    from stickermap.common import Unit, reverse_complement
    from stickermap.score import Prediction
    ents = {"P": {"kind": "protein", "sequence": "MK", "msa": False, "ptms": [],
                  "idrs": [], "domains": []},
            "D": {"kind": "dna", "sequence": "AC", "complement": reverse_complement("AC"),
                  "modifications": [], "copies": 1, "msa": False, "origin": "", "origin_detail": ""}}
    units = [Unit("P", 1, 2, "unmod"), Unit("D", kind="dna")]
    job = "j"
    d = tmp_path / job
    d.mkdir()
    # 3 chains A(protein,2 tok), B+C (dna, 2 tok each) -> 6 tokens
    tok_chain = ["A", "A", "B", "B", "C", "C"]
    n = len(tok_chain)
    contacts = np.zeros((n, n))
    contacts[0, 4] = contacts[4, 0] = 0.9  # protein token 0 contacts complement strand C only
    (d / f"{job}_confidences.json").write_text(json.dumps({
        "pae": np.ones((n, n)).tolist(), "contact_probs": contacts.tolist(),
        "token_chain_ids": tok_chain}))
    order = ["A", "B", "C"]
    iptm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    iptm[0][2] = iptm[2][0] = 0.7  # A-C interface
    (d / f"{job}_summary_confidences.json").write_text(json.dumps({
        "chain_ids": order, "chain_pair_iptm": iptm,
        "chain_pair_pae_min": [[1, 1, 1], [1, 1, 1], [1, 1, 1]], "ranking_score": 0.5}))
    pred = Prediction(tmp_path, job, units, {"score": {"contact_prob": 0.5, "pae_cutoff": 10.0}}, ents)
    assert pred.ids == [["A"], ["B", "C"]]
    r = pred.pair(0, 1)
    assert r["contact_max"] == 0.9   # the A-C contact is seen (would be 0 if C were dropped)
    assert r["iptm"] == 0.7          # the A-C ipTM is seen
    # without entities the complement is dropped and the contact is missed
    bad = Prediction(tmp_path, job, units, {"score": {"contact_prob": 0.5, "pae_cutoff": 10.0}})
    assert bad.ids == [["A"], ["B"]]
    assert bad.pair(0, 1)["contact_max"] == 0.0


def test_preflight_mock_passes_and_missing_weights_fail(tmp_path):
    from stickermap.cli import main
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"workdir: {tmp_path}/work\nentities: {root}/examples/nucleolus.json\n"
                   f"slurm: {{env: {root}/slurm/env_mock.sh}}\n")
    main(["-c", str(cfg), "preflight"])  # mock: no container run, passes
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "af3.bin.zst").write_text("x")
    env = tmp_path / "env.sh"
    env.write_text(f"export AF3_MODELS={tmp_path}/models\naf3_run() {{ echo usage; }}\n")
    cfg.write_text(f"workdir: {tmp_path}/work\nentities: {root}/examples/nucleolus.json\n"
                   f"slurm: {{env: {env}}}\n")
    with pytest.raises(SystemExit) as exc:
        main(["-c", str(cfg), "preflight", "--no-run"])
    assert exc.value.code == 1  # weights only compressed -> hard fail

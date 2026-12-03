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

"""Tests for localize: RGG patches, structural context, and the matched null."""
from stickermap import localize


def _protein(seq, *, sites=(), contacts=None, domains=(), idrs=(), na_regions=(), rbns=None):
    return {
        "kind": "protein", "uniprot": "P00001", "sequence": seq,
        "domains": [{"name": n, "start": a, "end": b} for n, a, b in domains],
        "idrs": [list(x) for x in idrs],
        "context_sites": [{"pos": p, "residue": "R", "mark": "methylarginine", "state": st,
                           "studies": "3", "evidence": "", "na": {}} for p, st in sites],
        "na_contacts": contacts or {},
        "na_regions": [{"start": a, "end": b, "na": k, "types": [], "entries": 1,
                        "segments": []} for a, b, k in na_regions],
        "rbns": rbns,
    }


def _contact(d, na="rna", near=False):
    return [{"na": na, "type": na.upper(), "molecule": "U1 snRNA", "pdb": "1ABC",
             "window": "", "near": near, "distance": d}]


# ---- RGG patches ---------------------------------------------------------------

def test_rgg_patch_needs_two_motifs_within_the_gap():
    # two RG motifs 2 apart -> one patch; a lone RG far away -> not a patch
    seq = "AARGARGAA" + "Q" * 30 + "RGAA"
    assert localize.rgg_patches(seq) == [(3, 7)]


def test_rgg_patch_spans_the_outermost_motifs_only():
    seq = "MMRGRGRGMM"
    assert localize.rgg_patches(seq) == [(3, 8)]


def test_no_rgg_patch_without_rg():
    assert localize.rgg_patches("MKKLAARRAA") == []


def test_rgg_gap_boundary_is_inclusive():
    # the gap is the residues lying between two RG motifs: 7 still joins them, 8 does not
    assert localize.rgg_patches("RG" + "A" * 7 + "RG") == [(1, 11)]
    assert localize.rgg_patches("RG" + "A" * 8 + "RG") == []


# ---- structural context --------------------------------------------------------

def test_fold_beats_idr_and_reports_the_domain_name():
    ent = _protein("R" * 40, domains=[("RRM", 1, 20)], idrs=[(15, 40)])
    assert localize.residue_context(10, ent) == ("RRM", "fold")
    assert localize.residue_context(30, ent) == ("IDR 15-40", "idr")
    ent2 = _protein("R" * 40)
    assert localize.residue_context(10, ent2) == ("", "other")


def test_rows_cover_every_arginine_not_only_the_modified_ones():
    ents = {"P": _protein("RGRGRG", sites=[(1, "me2s")])}
    rows = localize.site_rows(ents)
    assert [r["pos"] for r in rows] == [1, 3, 5]
    assert [r["methylated"] for r in rows] == ["yes", "no", "no"]
    assert rows[0]["state"] == "SDMA"
    assert all(r["rgg_patch"] == 1 for r in rows)


def test_state_labels_normalise_and_unknown_is_explicit():
    ents = {"P": _protein("RGRGRG", sites=[(1, "me2a"), (3, ""), (5, "me1")])}
    states = {r["pos"]: r["state"] for r in localize.site_rows(ents)}
    assert states == {1: "ADMA", 3: "unknown", 5: "MMA"}


def test_distance_and_region_come_through():
    ents = {"P": _protein("RGRGRG", sites=[(1, "me2s")], contacts={1: _contact(3.1)},
                          na_regions=[(1, 6, "rna")], rbns={"consensus": "GGACU"})}
    r = localize.site_rows(ents)[0]
    assert r["na_distance_a"] == 3.1 and r["na_contact"] == "rna"
    assert r["in_na_region"] == "yes" and r["na_region"] == "1-6 rna"
    assert r["na_molecule"] == "U1 snRNA" and r["rbns_consensus"] == "GGACU"


def test_near_contacts_are_marked_and_not_counted_as_contacts():
    ents = {"P": _protein("RGRGRG", sites=[(1, "me2s")],
                          contacts={1: _contact(7.5, near=True)})}
    r = localize.site_rows(ents)[0]
    assert r["na_contact"] == "rna_near"
    # a proximal row at 7.5 A is outside a 5 A cutoff
    assert localize._near(r, 5.0, "any") is False
    assert localize._near(r, 8.0, "any") is True


def test_unresolved_residue_has_no_distance_and_does_not_count_as_near():
    ents = {"P": _protein("RGRGRG", sites=[(1, "me2s")])}
    r = localize.site_rows(ents)[0]
    assert r["na_distance_a"] == "" and r["na_contact"] == ""
    assert localize._near(r, 5.0, "any") is False


# ---- the matched null ----------------------------------------------------------

def test_matched_null_only_uses_patches_holding_both_states():
    # patch 1 (pos 1-6): modified R1 in contact, unmodified R3/R5 not.
    # patch 2 (pos 41-46): unmodified only, so it must be excluded from rgg_matched.
    seq = "RGRGRG" + "Q" * 34 + "RGRGRG"
    ents = {"P": _protein(seq, sites=[(1, "me2s")], contacts={1: _contact(3.0),
                                                              41: _contact(3.0)})}
    rows = localize.site_rows(ents)
    enr = {(r["background"], r["na_kind"]): r for r in localize.enrichment(rows)}
    matched = enr[("rgg_matched", "any")]
    assert matched["n_methylated"] == 1 and matched["n_unmethylated"] == 2
    allr = enr[("all_arginines", "any")]
    assert allr["n_unmethylated"] == 5          # R3 R5 R41 R43 R45
    assert allr["n_unmethylated_near_na"] == 1  # only R41


def test_matched_null_absent_when_no_patch_holds_both():
    ents = {"P": _protein("RGRG", sites=[(1, "me2s"), (3, "me2s")])}
    matched = [r for r in localize.enrichment(localize.site_rows(ents))
               if r["background"] == "rgg_matched"]
    assert all(r["n_methylated"] == 0 and r["n_unmethylated"] == 0 for r in matched)


def test_enrichment_separates_rna_from_dna():
    ents = {"P": _protein("RGRGRG", sites=[(1, "me2s")], contacts={1: _contact(3.0, "dna")})}
    enr = {(r["background"], r["na_kind"]): r for r in localize.enrichment(localize.site_rows(ents))}
    assert enr[("all_arginines", "dna")]["n_methylated_near_na"] == 1
    assert enr[("all_arginines", "rna")]["n_methylated_near_na"] == 0


def test_fisher_matches_a_hand_computed_table():
    # [[2, 0], [0, 2]]: right tail = C(2,2)C(2,0)/C(4,2) = 1/6
    assert round(localize._fisher_right(2, 0, 0, 2), 6) == round(1 / 6, 6)
    # no variation in either margin -> p = 1
    assert localize._fisher_right(0, 0, 3, 1) == 1.0
    assert localize._fisher_right(2, 2, 0, 0) == 1.0


def test_fisher_is_one_when_the_effect_runs_the_other_way():
    # methylated residues are *less* often in contact: right tail is near 1
    assert localize._fisher_right(0, 3, 3, 0) == 1.0


def test_summary_counts_context_kinds():
    ents = {"P": _protein("RGRGRG", sites=[(1, "me2s"), (3, "me2a")],
                          domains=[("RRM", 1, 2)], idrs=[(3, 6)],
                          contacts={1: _contact(3.0)})}
    s = localize.summary(localize.site_rows(ents))
    assert s == {"arginines": 3, "methylated": 2, "in_fold": 1, "in_idr": 1,
                 "unannotated": 0, "with_na_contact": 1, "in_na_region": 0,
                 "in_rgg": 2, "states": {"SDMA": 1, "ADMA": 1}}


def test_median_handles_even_and_empty():
    assert localize._median([]) == ""
    assert localize._median([1.0, 3.0]) == "2.0"
    assert localize._median([5.0, 1.0, 3.0]) == "3.0"


# ---- the command ---------------------------------------------------------------

def test_localize_command_writes_both_tables(tmp_path, monkeypatch, capsys):
    import argparse
    from stickermap import cli, entities

    ents = {"P": _protein("RGRGRG" + "Q" * 34 + "RGRGRG", sites=[(1, "me2s")],
                          contacts={1: _contact(3.0), 41: _contact(3.0)},
                          domains=[("RRM", 1, 3)])}
    monkeypatch.setattr(entities, "load", lambda cfg: ents)
    cfg = {"workdir": str(tmp_path)}
    cli.cmd_localize(cfg, argparse.Namespace(marks="methylarginine", cutoff=5.0, out=None))

    main = tmp_path / "site_localization.tsv"
    enr = tmp_path / "site_localization_enrichment.tsv"
    assert main.exists() and enr.exists()
    header = main.read_text().splitlines()[0].split("\t")
    assert header == localize.SITE_COLS            # the private _kinds key stays out
    out = capsys.readouterr().out
    assert "6 arginine rows (1 modified)" in out
    assert "matched null" in out
    assert "never that it is far away" in out


def test_localize_command_refuses_a_run_with_no_sites(tmp_path, monkeypatch):
    import argparse
    import pytest
    from stickermap import cli, entities

    monkeypatch.setattr(entities, "load", lambda cfg: {"P": _protein("RGRGRG")})
    with pytest.raises(SystemExit, match="site_context.release"):
        cli.cmd_localize({"workdir": str(tmp_path)},
                         argparse.Namespace(marks="methylarginine", cutoff=5.0, out=None))


# ---- cutoff sweep and distance mode -------------------------------------------

def test_distance_mode_reports_flags_when_the_release_has_no_distances():
    with_dist = {"P": _protein("RGRGRG", sites=[(1, "me2s")], contacts={1: _contact(3.0)})}
    no_dist = {"P": _protein("RGRGRG", sites=[(1, "me2s")], contacts={1: _contact(None)})}
    assert localize.distance_mode(localize.site_rows(with_dist)) == "distances"
    assert localize.distance_mode(localize.site_rows(no_dist)) == "contact_flags_only"


def test_a_contact_without_a_distance_still_counts_as_near():
    rows = localize.site_rows({"P": _protein("RGRGRG", sites=[(1, "me2s")],
                                             contacts={1: _contact(None)})})
    assert rows[0]["na_distance_a"] == "" and rows[0]["na_contact"] == "rna"
    assert localize._near(rows[0], 4.0, "any") is True


def test_one_cutoff_only_when_there_are_no_distances():
    rows = localize.site_rows({"P": _protein("RGRGRG", sites=[(1, "me2s")],
                                             contacts={1: _contact(None)})})
    enr = localize.enrichment(rows)
    assert {r["cutoff_a"] for r in enr} == {4.0}
    assert {r["distance_mode"] for r in enr} == {"contact_flags_only"}


def test_the_sweep_shows_a_call_that_flips_with_the_cutoff():
    # modified R1 at 6 A: outside 4 and 5, inside 8
    rows = localize.site_rows({"P": _protein("RGRGRG", sites=[(1, "me2s")],
                                             contacts={1: _contact(6.0)})})
    near = {r["cutoff_a"]: r["n_methylated_near_na"]
            for r in localize.enrichment(rows)
            if r["background"] == "all_arginines" and r["na_kind"] == "any"}
    assert near == {4.0: 0, 5.0: 0, 8.0: 1}


def test_command_keeps_a_user_cutoff_in_the_sweep(tmp_path, monkeypatch, capsys):
    import argparse
    from stickermap import cli, entities
    from stickermap.common import read_tsv

    ents = {"P": _protein("RGRGRG", sites=[(1, "me2s")], contacts={1: _contact(3.0)})}
    monkeypatch.setattr(entities, "load", lambda cfg: ents)
    cli.cmd_localize({"workdir": str(tmp_path)},
                     argparse.Namespace(marks="methylarginine", cutoff=6.5, out=None))
    enr = read_tsv(tmp_path / "site_localization_enrichment.tsv")
    assert {r["cutoff_a"] for r in enr} == {"4.0", "5.0", "6.5", "8.0"}
    assert "distances: present" in capsys.readouterr().out


def test_contacts_survive_the_entities_json_round_trip():
    """entities.load caches to entities.json, and JSON makes every key a string, so
    an int-keyed contact table comes back string-keyed. The lookup must still hit."""
    import json

    ent = _protein("RGRGRG", sites=[(1, "me2s")], contacts={1: _contact(3.1)})
    round_tripped = json.loads(json.dumps({"P": ent}))
    assert list(round_tripped["P"]["na_contacts"]) == ["1"]      # the shape that broke it
    rows = localize.site_rows(round_tripped)
    assert rows[0]["na_distance_a"] == 3.1 and rows[0]["na_contact"] == "rna"
    assert localize.distance_mode(rows) == "distances"

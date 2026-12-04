"""Resolve PTM_Pipeline release tables by role, with MD5 provenance.

Instead of hand-listing every table path in config.yaml, point
``site_context.release`` at a PTM_Pipeline release directory (the folder holding
``release.json`` and ``MD5SUMS``). stickermap then finds each table it needs by
role, checks its MD5 against the release's own ``MD5SUMS``, and records what it
used in ``<workdir>/run.json``. Explicit paths in config still win, so a single
table can be overridden without giving up provenance on the rest.

Optionally give ``site_context.pin`` the path to a PTMcontext ``data_pin.json``
(repository, release, commit); stickermap warns if the release directory's
version does not match the pin, which is how a stale pin (the shipped one is
v1.6.0) is caught.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

# role -> filename glob inside the release. {v} is the release's version tag.
_SINGLE = {
    "na_regions": "supporting/nucleic_acid_regions_{v}.tsv",
    "rbns": "supporting/rna_bind_n_seq_{v}.tsv",
    "rna_compartments": "supporting/eclip_rna_compartments_{v}.tsv",
    "partners": "supporting/protein_partners_{v}.tsv",
    # methyl-dense regions: the clustering analysis file, whose columns match the loader
    "dense_regions": "analyses/clustering/arg_methyl_multiscale_density_significant_regions.tsv",
    # per-protein CD-CODE membership lives on the methylarginine proteins table
    # (methylated proteins only; the release has no standalone member table)
    "condensates": "human_methylarginine_proteins_{v}.tsv",
}
# site tables and nucleic-acid contact tables, per mark the user asks for
_SITES = {
    "methylarginine": "human_methylarginine_sites_{v}.tsv",
    "phosphorylation": "human_phosphorylation_sites_{v}.tsv",
    "methyllysine": "human_methyllysine_sites_{v}.tsv",
    "acetylation": "human_acetylation_sites_{v}.tsv",
    "ubiquitination": "human_ubiquitination_sites_{v}.tsv",
    "sumoylation": "human_sumoylation_sites_{v}.tsv",
}
# site-table mark -> nucleic-acid-contact filename prefix (marks absent here, e.g.
# ubiquitination/sumoylation, have no NA-contact tables in the release)
_NA_CONTACTS = {
    "methylarginine": "methylarginine", "phosphorylation": "phospho",
    "methyllysine": "methyllysine", "acetylation": "lysine",
}
# site-table mark -> site-set name used in <set>_site_interactions_<v>.tsv
# (PTM_Pipeline scripts/64; predicted interfaces are populated for methylarginine only)
_SITE_SET = {
    "methylarginine": "methylarginine", "phosphorylation": "phospho",
    "methyllysine": "methyllysine", "acetylation": "lysine",
}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Release:
    def __init__(self, root: str, pin: str | None = None, warn=lambda m: None):
        self.root = Path(root).resolve()
        meta_path = self.root / "release.json"
        if not meta_path.exists():
            raise SystemExit(f"site_context.release: no release.json in {self.root}")
        self.meta = json.loads(meta_path.read_text())
        self.version = self.meta.get("version") or "unknown"
        self.md5sums = self._read_md5sums()
        self.used: dict[str, str] = {}      # relative path -> md5, for provenance
        self._warn = warn
        if pin:
            want = json.loads(Path(pin).read_text()).get("release")
            if want and want != self.version:
                warn(f"  [release] pin {Path(pin).name} asks for {want} but the release "
                     f"directory is {self.version}")

    def _read_md5sums(self) -> dict[str, str]:
        path = self.root / "MD5SUMS"
        out: dict[str, str] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                md5, _, rel = line.partition("  ")
                if rel:
                    out[rel.strip()] = md5.strip()
        return out

    def _resolve(self, template: str) -> Path | None:
        rel = template.format(v=self.version)
        path = self.root / rel
        if not path.exists():  # fall back to a version glob, e.g. a differently tagged copy
            matches = sorted(self.root.glob(rel.replace(self.version, "*")))
            if not matches:
                return None
            path, rel = matches[0], str(matches[0].relative_to(self.root))
        want = self.md5sums.get(rel)
        if want is not None:
            got = _md5(path)
            if got != want:
                raise SystemExit(f"site_context.release: {rel} MD5 {got} != MD5SUMS {want}")
            self.used[rel] = want
        else:
            self._warn(f"  [release] {rel} not in MD5SUMS; used without a checksum")
            self.used[rel] = _md5(path)
        return path

    def single(self, role: str) -> str | None:
        p = self._resolve(_SINGLE[role]) if role in _SINGLE else None
        return str(p) if p else None

    def site_tables(self, marks: list[str]) -> list[str]:
        out = []
        for m in marks:
            if m not in _SITES:
                raise SystemExit(f"site_context.release_marks: unknown mark '{m}'. "
                                 f"Known: {', '.join(sorted(_SITES))}")
            p = self._resolve(_SITES[m])
            if p:
                out.append(str(p))
        return out

    def na_contact_tables(self, marks: list[str]) -> list[str]:
        out = []
        for m in marks:
            prefix = _NA_CONTACTS.get(m)
            if not prefix:
                continue  # this mark has no nucleic-acid contact tables in the release
            for kind in ("contacts", "near_sites", "proximal_sites"):
                p = self._resolve(f"supporting/{prefix}_nucleic_acid_{kind}_{{v}}.tsv")
                if p:
                    out.append(str(p))
        return out

    def site_interaction_tables(self, marks: list[str]) -> list[str]:
        out = []
        for m in marks:
            setname = _SITE_SET.get(m)
            if not setname:
                continue  # this mark has no site_interactions table in the release
            p = self._resolve(f"supporting/{setname}_site_interactions_{{v}}.tsv")
            if p:
                out.append(str(p))
        return out

    def provenance(self) -> dict:
        return {"repository": self.meta.get("repository"), "version": self.version,
                "release_date": self.meta.get("release_date"),
                "release_code_commit": self.meta.get("release_code_commit"),
                "uniprot_snapshot": self._uniprot_snapshot(),
                "files": dict(sorted(self.used.items()))}

    def _uniprot_snapshot(self) -> str | None:
        # the reviewed-human FASTA name encodes the snapshot, e.g. ..._2026_03.fasta
        def find(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k == "fasta" and isinstance(v, str) and v.endswith(".fasta"):
                        return Path(v).stem
                    r = find(v)
                    if r:
                        return r
            return None
        return find(self.meta)

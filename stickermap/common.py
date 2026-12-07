"""Shared helpers: config, TSV I/O, unit identifiers."""
from __future__ import annotations

import csv
import sys
import copy
import json
import re
import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULTS = {
    "workdir": "work",
    "entities": "entities.yaml",
    "priors": None,
    "af3": {
        "model": "af3",            # af3 | af3_la (Leaving Atom weights); see README "Model weights"
        "seeds": [1, 2, 3],
        "buckets": [256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120],
        "max_tokens": 3072,
        "jobs_per_task": 20,
    },
    "constructs": {"domain_pad": 10, "min_idr_len": 20, "tile_unannotated": True},
    "stage0": {"mode": "all", "prior_top_n": 500, "random_n": 100, "rng_seed": 0,
               "include_self": False},
    "stage1": {"metric": "iptm", "threshold": 0.5, "ptm_states": ["unmod"]},
    "stage2": {"tile_len": 40, "tile_step": 20, "metric": "ipsae", "threshold": 0.3,
               "min_msa_coverage": 0.5,
               "tile_filter": "all",      # all | sites | dense
               "tile_marks": [],          # marks counted by tile_filter: sites ([] = every mark)
               "min_sites": 1,
               "model_ptms": "readers",  # readers | all | none: which tiles get a modified twin
               "na_tile_filter": "same"},  # same | evidence: tiles for protein x RNA/DNA pairs
    "stage3": {"metric": "ipsae", "threshold": 0.3, "site_overlap": 0.5,
               "max_sets_per_hub": 20},
    "score": {"contact_prob": 0.5, "pae_cutoff": 10.0},
    "benchmark": {"target_precision": 0.9, "min_per_class": 5},
    "site_context": {
        "release": None,           # a PTM_Pipeline release directory: resolve tables by role + MD5
        "pin": None,               # optional PTMcontext data_pin.json, to flag a version mismatch
        "release_marks": ["methylarginine"],  # marks to pull from the release (site + NA-contact tables)
        "tables": [],              # PTM site tables (PTM_Pipeline release schema); override the release
        "site_interactions": [],   # <mark>_site_interactions tables: stage-0 priors (see `site-priors`)
        "dense_regions": None,     # methyl-dense regions table (PTM_Pipeline clustering analysis)
        "readers": None,           # reader catalogue TSV (see examples/readers.tsv)
        "condensates": None,       # CD-CODE membership table with roles and confidence
        "partners": None,          # protein partner table with string_score
        "model_marks": ["methylarginine"],  # marks whose sites may be modelled explicitly
        "rme2_default": "DA2",     # CCD for a dimethylarginine whose type is not known
        "window": 5,               # residues either side of a footprint that count as modulators
        "dense_max_q": 0.05,
        # nucleic-acid context (PTM_Pipeline supporting tables)
        "na_contacts": [],         # <mark>_nucleic_acid_contacts / _near_sites tables
        "na_regions": None,        # nucleic_acid_regions table (PDB RNA/DNA-contacting stretches)
        "rbns": None,              # rna_bind_n_seq table (ENCODE top 5-mers)
        "rna_compartments": None,  # eclip_rna_compartments table
        "rna_compartments_max_q": 0.05,
    },
    "site": None,                  # a profile in site/<name>.yaml, or a path to one
    "cluster": {                   # ("slurm:" is accepted as an old name for this section)
        "scheduler": "slurm",      # slurm | local | template (see stickermap/scheduler.py)
        "template": None,          # template scheduler: a command, or {msa: ..., infer: ...}
        "env": None,               # site file defining af3_run (default: site/generic.sh)
        "msa": {"queue": "cpu", "cpus": 8, "mem": "64G", "time": "12:00:00",
                "max_parallel": 50, "gpus": 0},
        "infer": {"queue": "gpu", "cpus": 8, "mem": "64G", "time": "08:00:00",
                  "max_parallel": 20, "gpus": 1},
    },
}

REPO = Path(__file__).resolve().parents[1]

# AF3 weight sets. Each needs its own directory (AF3 refuses a directory holding two).
MODELS = {"af3": "AlphaFold3 (af3.bin)",
          "af3_la": "AlphaFold3 Leaving Atom (af3_leaving_atom.bin)"}


def _cluster_section(raw: dict) -> dict:
    """The cluster section of a config or site file, accepting the old 'slurm:' name
    and the old resource key 'partition' (now 'queue')."""
    sec = _merge(raw.pop("slurm", None) or {}, raw.pop("cluster", None) or {})
    for step in ("msa", "infer"):
        res = sec.get(step)
        if isinstance(res, dict) and "partition" in res and "queue" not in res:
            res["queue"] = res.pop("partition")
    return sec


def _site_profile(name: str, root: Path) -> tuple[dict, str | None]:
    """Load site/<name>.yaml (or a path to a profile). Returns (cluster section, env path)."""
    path = REPO / "site" / f"{name}.yaml"
    if not path.exists():
        path = (root / name).resolve()
    if not path.exists():
        known = sorted(p.stem for p in (REPO / "site").glob("*.yaml"))
        raise SystemExit(f"Unknown site '{name}'. Known: {', '.join(known)}; or give a path.")
    sec = _cluster_section(yaml.safe_load(path.read_text()) or {})
    env = sec.pop("env", None)
    return sec, (str((path.parent / env).resolve()) if env else None)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path: str | Path, model: str | None = None) -> dict:
    path = Path(path).resolve()
    root = path.parent
    user = yaml.safe_load(path.read_text()) or {}
    user_cluster = _cluster_section(user)
    user_env = user_cluster.pop("env", None)
    site_cluster, site_env = _site_profile(user["site"], root) if user.get("site") else ({}, None)
    # precedence: defaults < site profile < this config
    cfg = _merge(copy.deepcopy(DEFAULTS), {**user, "cluster": _merge(site_cluster, user_cluster)})
    cfg["cluster"]["env"] = (str((root / user_env).resolve()) if user_env
                             else site_env or str(REPO / "site" / "generic.sh"))
    if model:
        cfg["af3"]["model"] = model
    if cfg["af3"]["model"] not in MODELS:
        raise SystemExit(f"af3.model must be one of {', '.join(MODELS)} (got '{cfg['af3']['model']}')")
    cfg["root"] = str(root)
    for key in ("workdir", "entities"):
        if cfg.get(key):
            cfg[key] = str((root / cfg[key]).resolve())
    priors = cfg.get("priors") or []
    cfg["priors"] = [str((root / p).resolve()) for p in ([priors] if isinstance(priors, str) else priors)]
    sc = cfg["site_context"]
    for key in ("tables", "na_contacts", "site_interactions"):
        sc[key] = [str((root / p).resolve()) for p in sc.get(key) or []]
    for key in ("dense_regions", "readers", "condensates", "partners", "na_regions", "rbns",
                "rna_compartments"):
        if sc.get(key):
            sc[key] = str((root / sc[key]).resolve())
    if sc.get("release"):
        _apply_release(sc, root, lambda m: print(m, file=sys.stderr))
    apply_calibration(cfg)
    return cfg


def _apply_release(sc: dict, root: Path, warn) -> None:
    """Fill unset table paths from a PTM_Pipeline release, with MD5 provenance.

    Explicit paths already in the config are left untouched; only roles the user
    did not set are resolved from the release. Provenance is stashed under
    ``_provenance`` for ``fetch`` to write to run.json.
    """
    from .release import Release
    rel = Release(str((root / sc["release"]).resolve()),
                  pin=str((root / sc["pin"]).resolve()) if sc.get("pin") else None, warn=warn)
    marks = sc.get("release_marks") or []
    if not sc["tables"]:
        sc["tables"] = rel.site_tables(marks)
    if not sc["na_contacts"]:
        sc["na_contacts"] = rel.na_contact_tables(marks)
    if not sc["site_interactions"]:
        sc["site_interactions"] = rel.site_interaction_tables(marks)
    for role in ("dense_regions", "condensates", "partners", "na_regions", "rbns", "rna_compartments"):
        if not sc.get(role):
            sc[role] = rel.single(role)
    sc["_provenance"] = rel.provenance()


def apply_calibration(cfg: dict) -> None:
    """Override stage thresholds with benchmark-calibrated ones, if present.

    ``bench-score --apply`` writes <workdir>/calibration.json (calibration_<model>.json
    for other weights: thresholds are per model). A calibrated
    threshold is used only when it was derived for the metric the stage is
    configured to use. Delete the file to return to config.yaml values.
    """
    path = calibration_path(cfg)
    cfg["calibrated"] = {}
    if not path.exists():
        return
    for stage, entry in json.loads(path.read_text()).items():
        if stage in cfg and entry.get("metric") == cfg[stage]["metric"]:
            cfg[stage]["threshold"] = entry["threshold"]
            cfg["calibrated"][stage] = entry["threshold"]


def model_suffix(cfg: dict) -> str:
    """'' for the standard weights, '_af3_la' etc. otherwise."""
    m = cfg["af3"].get("model", "af3")
    return "" if m == "af3" else f"_{m}"


def calibration_path(cfg: dict) -> Path:
    return Path(cfg["workdir"]) / f"calibration{model_suffix(cfg)}.json"


def run_dir(cfg: dict, name: str) -> Path:
    """Per-model directory for a stage, benchmark or smoke run (work/stage1, work/stage1_af3_la).
    MSAs, entities and caches are shared between models; predictions and scores are not."""
    return workdir(cfg, name + model_suffix(cfg))


def workdir(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["workdir"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_tsv(path: str | Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_tsv(path: str | Path, rows: list[dict], columns: list[str] | None = None) -> None:
    columns = columns or (list(rows[0]) if rows else [])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, columns, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


NA_KINDS = ("rna", "dna")


@dataclass(frozen=True)
class Unit:
    """One entity of a job: a protein range in a PTM state, or a whole RNA/DNA.

    Text form: ``SMN1:84-147:unmod`` (protein), ``rna:NAME`` or ``dna:NAME``.
    A ``*N`` suffix means N identical copies (homo-oligomer), e.g.
    ``NPM1:1-120:unmod*5``. Protein residue numbers are 1-based and refer to
    the parent sequence.
    """

    entity: str
    start: int = 0
    end: int = 0
    state: str = "unmod"
    kind: str = "protein"
    copies: int = 1

    @classmethod
    def parse(cls, text: str) -> "Unit":
        text, _, n = text.partition("*")
        copies = int(n or 1)
        parts = text.split(":")
        if parts[0] in NA_KINDS:
            return cls(parts[1], kind=parts[0], copies=copies)
        start, end = parts[1].split("-")
        return cls(parts[0], int(start), int(end), parts[2], copies=copies)

    def __str__(self) -> str:
        tail = f"*{self.copies}" if self.copies > 1 else ""
        if self.kind in NA_KINDS:
            return f"{self.kind}:{self.entity}{tail}"
        return f"{self.entity}:{self.start}-{self.end}:{self.state}{tail}"

    @property
    def slug(self) -> str:
        name = self.entity.lower().replace("_", "-")
        tail = f"x{self.copies}" if self.copies > 1 else ""
        if self.kind in NA_KINDS:
            return f"{self.kind[0]}-{name}{tail}"
        return f"{name}-{self.start}-{self.end}{'m' if self.state == 'mod' else ''}{tail}"

    @property
    def offset(self) -> int:
        """Add to a 1-based chain position to get the parent residue number."""
        return 0 if self.kind in NA_KINDS else self.start - 1


def job_name(stage: int, units: list[Unit]) -> str:
    """Lower-case, AF3-safe job name (AF3 sanitises names for output paths)."""
    return f"s{stage}_" + "_".join(u.slug for u in units)


def molecular_identity(entities: dict | None) -> dict[str, str]:
    """entity name -> a key that is the same molecule in any modification or
    control state: its base UniProt accession, else its sequence, else its name.
    Used to stop a protein's PTM-state / isomeric-control twins (same UniProt,
    same sequence, e.g. SNRPD3 and SNRPD3_ADMA) counting as separate partners."""
    out: dict[str, str] = {}
    for name, e in (entities or {}).items():
        acc = (e.get("uniprot") or "").split("-")[0].upper()
        seq = e.get("sequence") or ""
        out[name] = acc or (f"seq:{hashlib.sha1(seq.encode()).hexdigest()[:12]}" if seq else name)
    return out


def ranges_str(residues) -> str:
    """Compact text for a residue set, e.g. ``84-90,95``."""
    res = sorted(set(residues))
    if not res:
        return ""
    out, lo, prev = [], res[0], res[0]
    for r in res[1:]:
        if r != prev + 1:
            out.append(f"{lo}-{prev}" if lo != prev else str(lo))
            lo = r
        prev = r
    out.append(f"{lo}-{prev}" if lo != prev else str(lo))
    return ",".join(out)


def parse_ranges(text: str) -> set[int]:
    out: set[int] = set()
    for part in filter(None, (text or "").split(",")):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


_DNA_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def reverse_complement(seq: str) -> str:
    """Reverse complement of a DNA sequence (5'->3' of the opposite strand)."""
    return seq.upper().translate(_DNA_COMPLEMENT)[::-1]


def low_complexity(seq: str, top2_frac: float = 0.7) -> tuple[bool, str]:
    """(is low-complexity, composition tag like 'R/G').

    True when the two most common residue types cover at least ``top2_frac`` of
    the sequence: this catches GR/PR/RGG/poly-charged tiles that AF3 handles
    poorly and that need a composition-matched negative.
    """
    if not seq:
        return False, ""
    counts: dict[str, int] = {}
    for c in seq:
        counts[c] = counts.get(c, 0) + 1
    top = sorted(counts, key=lambda c: -counts[c])[:2]
    frac = sum(counts[c] for c in top) / len(seq)
    return frac >= top2_frac, "/".join(top)

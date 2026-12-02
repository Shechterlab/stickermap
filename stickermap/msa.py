"""Reuse per-protein MSAs: slice the parent alignment for domains and tiles."""
from __future__ import annotations

from pathlib import Path

from .common import read_json


def msa_job(name: str) -> str:
    return f"msa_{name.lower().replace('_', '-')}"


def parse_a3m(text: str) -> list[tuple[str, str]]:
    entries, header, seq = [], None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if header is not None:
                entries.append((header, "".join(seq)))
            header, seq = line, []
        elif line.strip():
            seq.append(line.strip())
    if header is not None:
        entries.append((header, "".join(seq)))
    return entries


def slice_a3m(text: str, start: int, end: int, min_coverage: float = 0.5) -> str:
    """Keep query columns start..end (1-based, inclusive) of an A3M alignment.

    Lower-case letters are insertions relative to the query and are kept only
    when they fall strictly inside the slice. Hits covering less than
    ``min_coverage`` of the slice are dropped; the query row is always kept.
    """
    if not text:
        return text
    out = []
    width = end - start + 1
    for idx, (header, seq) in enumerate(parse_a3m(text)):
        col, kept = 0, []
        for ch in seq:
            if ch.islower():
                if start <= col < end:  # insertion after an inner kept column
                    kept.append(ch)
            else:
                col += 1
                if start <= col <= end:
                    kept.append(ch)
                elif col > end:
                    break
        row = "".join(kept)
        aligned = sum(1 for ch in row if ch.isupper())
        if idx == 0 or aligned >= min_coverage * width:
            out.append(f"{header}\n{row}")
    return "\n".join(out) + "\n"


def slice_templates(templates: list[dict], start: int, end: int, min_len: int = 10) -> list[dict]:
    """Re-index structural templates onto a sub-range of the query."""
    out = []
    for t in templates or []:
        pairs = [(q - (start - 1), ti) for q, ti in zip(t["queryIndices"], t["templateIndices"])
                 if start - 1 <= q < end]  # indices are 0-based
        if len(pairs) >= min_len:
            new = {k: v for k, v in t.items() if k not in ("queryIndices", "templateIndices")}
            new["queryIndices"] = [p[0] for p in pairs]
            new["templateIndices"] = [p[1] for p in pairs]
            out.append(new)
    return out


def load_chain_data(msa_out: Path, name: str) -> dict:
    """Protein block of the AF3 data-pipeline output for one parent protein."""
    job = msa_job(name)
    path = msa_out / job / f"{job}_data.json"
    if not path.exists():
        raise FileNotFoundError(f"No MSA for {name}: expected {path}. Run the msa step first.")
    return read_json(path)["sequences"][0]["protein"]

#!/usr/bin/env python3
"""Mock of run_alphafold.py for testing the pipeline without AlphaFold3.

Writes files with the same names and keys as AF3 (data JSON, confidences,
summary confidences, model mmCIF). All numbers are pseudo-random, seeded by
the chain sequences, and carry NO biological meaning.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stickermap import ptm  # noqa: E402

AA3 = dict(zip("ACDEFGHIKLMNPQRSTVWY", "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN "
               "ARG SER THR VAL TRP TYR".split()))
HIT_RATE = 0.35
VARIANT = "af3"


def rng_for(*parts) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16))


def data_pipeline(job: dict, out: Path) -> None:
    for entry in job["sequences"]:
        (kind, block), = entry.items()
        seq, rng = block["sequence"], rng_for("msa", block["sequence"])
        if kind == "protein" and block.get("unpairedMsa") is None:
            hits = [f">query\n{seq}"]
            for i in range(8):  # fake hits with gaps and insertions
                s = rng.randrange(len(seq))
                e = rng.randrange(s, len(seq))
                row = ["-"] * len(seq)
                for k in range(s, e + 1):
                    row[k] = seq[k] if rng.random() > 0.2 else rng.choice("ACDEFGHIKLMNPQRSTVWY")
                    if rng.random() < 0.03:
                        row[k] += "g"
                hits.append(f">hit{i}/{s + 1}-{e + 1} OX={9000 + i}\n{''.join(row)}")
            block.update(unpairedMsa="\n".join(hits) + "\n", pairedMsa=f">query\n{seq}\n",
                         templates=[])
        elif kind == "rna" and block.get("unpairedMsa") is None:
            block["unpairedMsa"] = f">query\n{seq}\n"
    d = out / job["name"]
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{job['name']}_data.json").write_text(json.dumps(job))


def inference(job: dict, out: Path) -> None:
    name = job["name"]
    chains = []  # (chain id, key, [(seq_id, comp, n_tokens)])
    for entry in job["sequences"]:
        (kind, block), = entry.items()
        ids = block["id"] if isinstance(block["id"], list) else [block["id"]]
        mods = {m.get("ptmPosition", m.get("basePosition")): m.get("ptmType", m.get("modificationType"))
                for m in block.get("modifications", [])}
        residues = []
        for i, ch in enumerate(block["sequence"], 1):
            if i in mods:
                residues.append((i, mods[i], ptm.extra_tokens(mods[i]) + 1))
            else:
                comp = AA3.get(ch, "UNK") if kind == "protein" else ("D" + ch if kind == "dna" else ch)
                residues.append((i, comp, 1))
        key = block["sequence"] + json.dumps(mods, sort_keys=True)
        chains += [(cid, key, residues) for cid in ids]

    tok_chain, spans, atoms = [], {}, []
    for cid, _, residues in chains:
        start = len(tok_chain)
        res_tok = []
        for seq_id, comp, n in residues:
            res_tok.append((len(tok_chain) - start, n))
            tok_chain += [cid] * n
            atoms += [(cid, seq_id, comp)] * n
        spans[cid] = (start, len(tok_chain), res_tok)
    n = len(tok_chain)
    base = rng_for("noise", name)
    pae = [[round(base.uniform(22, 30), 1) for _ in range(n)] for _ in range(n)]
    contacts = [[0.0] * n for _ in range(n)]
    for cid, _, _ in chains:
        s, e, _ = spans[cid]
        for i in range(s, e):
            for j in range(s, e):
                pae[i][j] = round(min(25.0, 1.0 + 0.3 * abs(i - j)), 1)
                contacts[i][j] = 1.0 if abs(i - j) < 3 else 0.0
    ids = [c[0] for c in chains]
    k = len(ids)
    iptm = [[0.0] * k for _ in range(k)]
    pae_min = [[0.0] * k for _ in range(k)]
    for a in range(k):
        iptm[a][a] = 0.8
        for b in range(a + 1, k):
            r = rng_for("pair", *sorted((chains[a][1], chains[b][1])))
            hit = r.random() < HIT_RATE
            val = round(r.uniform(0.6, 0.9) if hit else r.uniform(0.05, 0.35), 2)
            if VARIANT != "af3":  # other weights: a small, job-specific shift (still meaningless)
                val = round(min(1.0, max(0.0, val + rng_for(VARIANT, name, a, b).uniform(-0.08, 0.08))), 2)
            iptm[a][b] = iptm[b][a] = val
            pm = round(r.uniform(1, 4) if hit else r.uniform(12, 25), 1)
            pae_min[a][b] = pae_min[b][a] = pm
            if hit:  # a contact patch whose position depends only on the two chains
                (sa, ea, _), (sb, eb, _) = spans[ids[a]], spans[ids[b]]
                wa, wb = min(8, ea - sa), min(8, eb - sb)
                oa = sa + rng_for("patch", chains[a][1], chains[b][1]).randrange(ea - sa - wa + 1)
                ob = sb + rng_for("patch", chains[b][1], chains[a][1]).randrange(eb - sb - wb + 1)
                for i in range(oa, oa + wa):
                    for j in range(ob, ob + wb):
                        pae[i][j] = pae[j][i] = pm
                        contacts[i][j] = contacts[j][i] = 0.9
    off = [iptm[a][b] for a in range(k) for b in range(k) if a != b]
    summary = {"chain_ids": ids, "chain_pair_iptm": iptm, "chain_pair_pae_min": pae_min,
               "chain_ptm": [0.8] * k, "chain_iptm": [max(r[:i] + r[i + 1:], default=0)
                                                      for i, r in enumerate(iptm)],
               "iptm": max(off, default=0.0), "ptm": 0.6, "fraction_disordered": 0.2,
               "has_clash": False}
    summary["ranking_score"] = round(0.8 * summary["iptm"] + 0.2 * summary["ptm"] + 0.1, 3)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}_summary_confidences.json").write_text(json.dumps(summary))
    (d / f"{name}_confidences.json").write_text(json.dumps({
        "pae": pae, "contact_probs": contacts, "token_chain_ids": tok_chain,
        "atom_chain_ids": [a[0] for a in atoms], "atom_plddts": [70.0] * len(atoms)}))
    cif = ["data_" + name, "#", "loop_", "_atom_site.group_PDB", "_atom_site.id",
           "_atom_site.label_atom_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id",
           "_atom_site.label_seq_id", "_atom_site.Cartn_x", "_atom_site.Cartn_y",
           "_atom_site.Cartn_z"]
    cif += [f"ATOM {i} X{i % 50} {comp} {cid} {seq_id} 0.0 0.0 0.0"
            for i, (cid, seq_id, comp) in enumerate(atoms, 1)]
    (d / f"{name}_model.cif").write_text("\n".join(cif) + "\n#\n")
    lines = ["seed,sample,ranking_score"]
    for seed in job["modelSeeds"]:  # real AF3 also writes full confidences and a CIF per sample
        for sample in range(5):
            jit = rng_for("sample", name, seed, sample)
            s = dict(summary, chain_pair_iptm=[[round(max(0.0, min(1.0, v + jit.uniform(-0.05, 0.05))), 2)
                                                for v in row] for row in iptm])
            sd = d / f"seed-{seed}_sample-{sample}"
            sd.mkdir(exist_ok=True)
            (sd / f"{name}_seed-{seed}_sample-{sample}_summary_confidences.json").write_text(json.dumps(s))
            lines.append(f"{seed},{sample},{summary['ranking_score']}")
    (d / f"{name}_ranking_scores.csv").write_text("\n".join(lines) + "\n")


def main(argv):
    opts = {}
    for a in argv:
        key, _, val = a.lstrip("-").partition("=")
        opts[key] = val or True
    global VARIANT
    VARIANT = str(opts.get("mock_variant", "af3"))
    out = Path(opts["output_dir"])
    files = sorted(Path(opts["input_dir"]).glob("*.json")) if "input_dir" in opts \
        else [Path(opts["json_path"])]
    for f in files:
        job = json.loads(f.read_text())
        if "norun_inference" in opts:
            data_pipeline(job, out)
        else:
            inference(job, out)


if __name__ == "__main__":
    main(sys.argv[1:])

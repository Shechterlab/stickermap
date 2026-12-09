# Fixture run: `network` and `localize`

```bash
./run.sh
```

Runs both commands end to end in about a second. **No network access, no AF3 run
and no PTM_Pipeline release** — it is the fastest way to see the output shape
before pointing the commands at real data.

> **Every value in this directory is invented.** The three proteins
> (`DEMO_RBP1`, `DEMO_TUDOR1`, `DEMO_SMPROT`), their accessions `Q00001`–`Q00003`,
> their sequences, the PDB ids `6XYZ` / `7ABC`, the distances and every interaction
> record were written by hand to exercise the code paths. None of it is real data
> and none of it means anything biologically. `uniprot_seed/` holds synthetic
> stand-ins for the UniProt download, which is why nothing is fetched.

## What the fixture is built to show

- An RGG-rich IDR protein (`DEMO_RBP1`) whose methylated arginines sit in a
  nucleic-acid contact and whose unmethylated neighbours mostly do not, so the
  matched null has something to compare.
- One unmethylated arginine *in contact* (`Q00001:R66`) and one methylated
  arginine *not* in contact (`Q00001:R88`), so the comparison is not a clean sweep.
- A nucleic-acid record the release names (`U1 snRNA`) and one it does not, which
  collects on `dna:unnamed`.
- All three edge bases: `observed` (PDBe-KB), `predicted` (an AFDB ipTM of 0.71),
  `reported` (IntAct). One `counts_as_evidence=false` row, which is skipped.
- A `self` partner row, which is not an edge.

## What it demonstrates about the cutoff sweep

The matched null lands at p = 0.16 at 4 Å, 0.040 at 5 Å and 0.021 at 8 Å on the
same residues. Same data, different verdict. That is why `localize` reports every
cutoff instead of picking one — on real data, a result that only exists at one
cutoff is a result about the cutoff.

## The calibration set

`calibrate` turns the network's structure-backed edges into a reference set: each
`observed` pair is a positive, and each gets a **length-matched** decoy — another
protein with no edge of any basis to the same bait. Matching on length matters
because co-folding confidence tracks chain length, and solved complexes skew
toward shorter, better-behaved proteins, so an unmatched decoy set would measure
length as much as interaction. The fixture carries three extra methylated proteins
with no interaction records purely so there is a decoy pool to draw from; the run
prints both medians (260 vs 257 residues here) so the matching can be checked.

Output is `work/calibration/inputs/*.yaml`, one Boltz-2 job each, plus
`manifest.tsv`. Run them through Chaperone's `boltz2` block or `boltz predict`.

## Pointing the commands at a real release

Replace the four tables in `config.yaml` with a release, which resolves them by
role and checks each against the release's `MD5SUMS`:

```yaml
site_context:
  release: ../PTM_Pipeline/releases/v1.8.0
  release_marks: [methylarginine]
```

Then drop `uniprot_seed` from the picture — real accessions are fetched from
UniProt and cached under `work/uniprot/`.

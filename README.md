# stickermap

Staged co-folding screens that map binding sites ("stickers"), PTM switches
and valency across proteins and nucleic acids, using AlphaFold3 (AF3) on a
Slurm GPU cluster. This is a working skeleton for stages 0-3 of the funnel:

| Stage | Question | What runs |
|---|---|---|
| 0 | Who is plausibly near whom? | Resolve entities (UniProt download), rank pairs by experimental priors |
| 1 | Do they bind directly? | Pairwise AF3 on each entity's screen construct |
| 2 | Where, and does a PTM change it? | IDR tiles (modified and unmodified) against the partner's structured domains |
| 3 | Compatible or mutually exclusive? | Binding sites and valency from footprints; three-unit AF3 jobs to test them |

MSAs are computed once per parent protein and sliced for domains and tiles,
so the CPU cost scales with the number of entities, not the number of jobs.

## What has and has not been tested

- Tested: `pytest tests` and `demo/run_demo.sh`, which run every
  stage end to end through the real Slurm array script using
  `tools/mock_af3.py` in place of AF3. Mock scores are pseudo-random.
- Not tested: a real AF3 run. Input and output field names follow the AF3
  `docs/input.md` and `docs/output.md`, but no input JSON has been through
  AF3's own parser, and `slurm/env.sh` is a template for your site.
- All thresholds in `config.yaml` are placeholders until you calibrate them
  on a positive/decoy benchmark run through this pipeline.

## Quick start

```bash
pip install -r requirements.txt
./demo/run_demo.sh            # dry run with the mock predictor
```

On the cluster, edit `slurm/env.sh` and `config.yaml`, then:

```bash
S="python -m stickermap -c config.yaml"
$S fetch                                  # stage 0: sequences, domains, IDRs, PTM sites
$S msa && $S submit --step msa --run      # one CPU task per protein
$S pairs && $S assemble --stage 1 && $S submit --step s1 --run
$S score --stage 1
$S tiles && $S assemble --stage 2 && $S submit --step s2 --run
$S score --stage 2
$S sets  && $S assemble --stage 3 && $S submit --step s3 --run
$S score --stage 3
```

`submit` without `--run` only prints the `sbatch` command. `assemble` skips
jobs that already have output, so rerunning assemble + submit resumes a stage.

## Entity file (JSON or YAML)

```json
{
  "proteins": {
    "FUS":    {"uniprot": "P35637", "ptms_from_uniprot": ["dimethylarginine"]},
    "SNRPD3": {"uniprot": "P62318", "ptms": [{"pos": 0, "type": "SDMA"}]},
    "NPM1":   {"uniprot": "P06748",
               "domains": {"oligomerisation": {"range": [1, 120], "copies": 5}}},
    "GR20":   {"repeat": {"unit": "GR", "n": 20}, "idrs": "all"},
    "PEP":    {"sequence": "GSRGRGRGMGRG", "idrs": "all"}
  },
  "rnas": {"probe": {"sequence": "GGACU", "modifications": [{"pos": 3, "type": "m6A"}]}},
  "dnas": {"site":  {"sequence": "GATTACA", "copies": 1}}
}
```

(`"pos": 0` above is a placeholder: put real residue numbers.)

Protein keys, all optional except a sequence source:

| Key | Meaning | Default |
|---|---|---|
| `uniprot` / `sequence` / `repeat` | Sequence source | required (one of) |
| `screen` | Stage 1 construct: `[start, end]` or `{range, copies}` | full length |
| `domains` | Structured targets: `{name: [start, end] or {range, copies}}` | UniProt Domain and Zinc finger features, padded |
| `idrs` | Regions to tile: list of `[start, end]`, or `"all"` | UniProt Disordered regions plus gaps between domains |
| `ptms` | Explicit sites: `[{pos, type}]` | none |
| `ptms_from_uniprot` | Regexes matched against UniProt "Modified residue" text | none |
| `msa` | Run the data pipeline for this protein | true with `uniprot`, else false |

PTM types are CCD codes or aliases (`pS pT pY ADMA SDMA MMA Cit Kac Kme1 Kme2
Kme3 m6A Psi m5C`); see `stickermap/ptm.py` to add more. UniProt does not
annotate every known site (SmD3 has no methylarginine entries, for example),
so supply those with `ptms`. `copies` builds a homo-oligomer.

## Outputs (under `work/`)

| File | Content |
|---|---|
| `entities.json` | Resolved sequences, domains, IDRs, PTM sites, UniProt entry versions |
| `stage1/scores.tsv` | Per pair: prior, selection, ipTM (top sample, mean and SD over samples), min PAE, ipSAE, footprints, hit |
| `stage2/scores.tsv` | Per tile or domain job, plus `delta_mod` (modified minus unmodified score) |
| `stage2/motifs.tsv` | Overlapping hit tiles merged into motif regions with footprints |
| `stage3/sites.tsv`, `valency.tsv` | Binding sites per entity; number of sites and contested sites |
| `stage3/scores.tsv` | Three-unit jobs: expectation (compete / co-bind) versus AF3 verdict |

Footprints use parent-sequence residue numbering.

## Priors (stage 0)

TSV with columns `a  b  source  weight`. Weights from several sources combine
as 1 - product(1 - w). With `stage0.mode: prior` the top pairs are run together
with `random_n` randomly chosen other pairs; the `selection` column records
which is which, so a later classifier can be evaluated on the unbiased set.

## Benchmark: calibrating thresholds

Put known positives and decoys in a TSV (format in `stickermap/benchmark.py`,
example in `demo/benchmark.tsv`), using entities from your entities file:

```
label     stage  group     units                                        note
positive  2      smn_smd3  SMN1:81-161:unmod;SNRPD3:88-126:mod          SDMA tail
decoy     2      smn_smd3  SMN1:81-161:unmod;SNRPD3:88-126:unmod        unmodified
decoy     2      smn_smd3  SMN1:81-161:unmod;SNRPD3_ADMA:88-126:mod     ADMA tail
```

`stage` says which stage's threshold a row calibrates (1 = screen constructs,
2 = tile/domain constructs; stage 3 inherits from stage 2). Rows sharing a
`group` form a matched set. To test a different PTM on the same protein,
define a second entity with the same `uniprot` and other `ptms`; entities
with identical sequences share one MSA.

```bash
$S bench-prepare --file benchmark.tsv && $S submit --step bench --run
$S bench-score            # report only
$S bench-score --apply    # also write work/calibration.json
```

Outputs in `work/benchmark/`: `scores.tsv`, `summary.tsv` (per stage and
metric: AUROC, average precision, matched win rate, and the most permissive
threshold reaching `benchmark.target_precision`) and `curves.tsv`
(precision, recall and false-positive rate at every cutoff).

With `--apply`, later `score` runs use the calibrated threshold for each
stage whose configured metric matches, and print "calibrated" next to it.
Delete `work/calibration.json` to go back to `config.yaml`. A threshold is
only written when the stage has at least `benchmark.min_per_class` positives
and decoys. Precision depends on the decoy-to-positive ratio in your file, so
keep that ratio close to what you expect in the screen.

## Known limits of this skeleton

- Ligands and ions are not supported.
- ipSAE is a token-level re-implementation; check it against the DunbrackLab
  script on real output before reporting values.
- Stage 3 only tests two partners that bind the same hub construct. Partner
  pairs on different constructs of one protein are counted and left untested.
- Copies within one unit are not scored against each other.
- Nucleic acid x nucleic acid pairs are skipped.
- Very charged or low-complexity tiles (GR/PR repeats, RGG boxes) are a hard
  case for AF3; treat hits there as hypotheses and include decoy repeats
  (GA20 in `examples/nucleolus.json`) as controls.

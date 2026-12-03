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

On the cluster, set `slurm.env` in `config.yaml` to a site env file that defines
the `af3_run` function. `slurm/env.sh` is the generic Singularity template;
`slurm/env_einstein.sh` drives the Einstein HPC `alphafold3` module (it reads the
module's `AF3_IMAGE`/`AF3_MODELS`/`AF3_DATABASES`, drops `--nv` for the CPU data
pipeline, and lets `AF3_MODEL_DIR` point at a private weights copy until the
shared `af3.bin` is group-readable). Check the env in seconds with
`python -m stickermap -c config.yaml preflight` (image, weights, databases,
`mmcif_files`, GPU, and a real `af3_run --help`; `--no-run` skips the container
on a login node), run the one-pair smoke test in `benchmarks/smoke/`, then:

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
| `context` | Attach site-context data (below) to this protein | true |
| `model_context` | Model context sites of `site_context.model_marks` as residues | true unless `ptms`/`ptms_from_uniprot` given |
| `reads` | Extra marks this protein reads, e.g. `["methylarginine"]` | none |

RNA/DNA keys: `sequence`, `modifications`, `copies`, `msa`, and `origin` (the
protein whose data a sequence came from; set by `context-nucleic-acids`). A
top-level `include: [file, ...]` merges other entity files, relative to this one.

PTM types are CCD codes or aliases (`pS pT pY ADMA SDMA MMA Cit Kac Kme1 Kme2
Kme3 m6A Psi m5C`); see `stickermap/ptm.py` to add more. UniProt does not
annotate every known site (SmD3 has no methylarginine entries, for example),
so supply those with `ptms`. `copies` builds a homo-oligomer.

## Outputs (under `work/`)

| File | Content |
|---|---|
| `entities.json` | Resolved sequences, domains, IDRs, PTM sites, UniProt entry versions, site context |
| `context.tsv` | Per protein: context sites by mark, modelled PTMs, dense regions, reader classes, condensates, sites with RNA/DNA evidence, PDB nucleic-acid regions, RBNS top 5-mers, eCLIP compartments |
| `stage1/scores.tsv` | Per pair: prior, selection, ipTM (top sample, mean and SD over samples), min PAE, ipSAE, maximum contact probability, footprints, modulators, hit |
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

## Site context: PTMs and nucleic acids as modulators

A PTM does not have to be modelled to be useful. With `site_context` set, known
sites are carried as location and presence: every scored interface in stages 1
and 2 lists the sites inside or within `site_context.window` residues of its
footprint (`modulators_x`, `modulators_y`, e.g. `R495me1/2,pS106`). A site with
RNA/DNA evidence is tagged (`R46me2a[rna]`), since it may switch a protein-RNA
contact as well as a protein-protein one. For a protein facing an RNA/DNA,
`na_regions_x/_y` list the PDB nucleic-acid-contacting regions the footprint
overlaps.

The tables use the PTM_Pipeline release layout (columns are read from the
header, so any table with the same columns works):

```yaml
site_context:
  tables: [human_methylarginine_sites_v1.8.0.tsv, human_phosphorylation_sites_v1.8.0.tsv]
  dense_regions: analyses/clustering/arg_methyl_multiscale_density_significant_regions.tsv
  readers: examples/readers.tsv          # reader classes by gene or InterPro domain
  condensates: cdcode_condensate_members.tsv
  partners: supporting/protein_partners_v1.8.0.tsv
  na_contacts: [supporting/methylarginine_nucleic_acid_contacts_v1.8.0.tsv,
                supporting/methylarginine_nucleic_acid_near_sites_v1.8.0.tsv]
  na_regions: supporting/nucleic_acid_regions_v1.8.0.tsv
  rbns: supporting/rna_bind_n_seq_v1.8.0.tsv
  rna_compartments: supporting/eclip_rna_compartments_v1.8.0.tsv
```

Sites are checked against the sequence stickermap uses (the table's MD5 when
present, and the residue letter); mismatches are dropped with a warning.
Methylarginine states map to CCD as Rme2s -> 2MR, Rme2a -> DA2, Rme1 -> NMM; a
dimethylarginine of unknown type uses `site_context.rme2_default`. In
PTM_Pipeline v1.8.0 only ~180 of 11,632 methylarginine sites carry an
ADMA/SDMA call, so most dimethyl sites take the default. Ubiquitination and
SUMOylation are annotation only.

The context also narrows the funnel:

| Option | Values | Effect |
|---|---|---|
| `stage2.tile_filter` | `all`, `sites`, `dense` | Tile only where sites (of `stage2.tile_marks`, at least `stage2.min_sites`) or methyl-dense regions are. `dense` falls back to `sites` for a protein with no dense region |
| `stage2.model_ptms` | `readers`, `all`, `none` | Which tiles get a modified twin. `readers`: only when the partner reads a mark present in the tile, or the tile holds an explicit `ptms` site |
| `stage2.na_tile_filter` | `same`, `evidence` | Protein x RNA/DNA pairs. `evidence`: tile only where the protein has PDB regions or sites with evidence for that nucleic-acid kind; falls back to `tile_filter` if it has none |

Priors can be built from the context too: `context-priors` writes protein-protein
rows from shared condensates (weight = CD-CODE confidence / 5) and the partner
table, plus protein x RNA/DNA rows. A protein-protein weight is multiplied by
`--compartment-penalty` (default 0.5) when both proteins have eCLIP data and
their RNA targets gather in disjoint compartments.

`context-nucleic-acids` writes RNA/DNA entities from each protein's own data --
distinct PDB contact windows and the top RNA Bind-n-Seq 5-mer (with a shuffled
same-composition control) -- into a JSON you add under `include:`. DNA windows
are emitted as **duplex** (a complementary second strand is added at assembly,
since most DNA-binding modules engage dsDNA); `--ss-dna` keeps them single
-stranded, and `duplex: true` on any DNA entity does the same by hand. An entity
built from a protein's own data gets a strong prior (0.9) with that protein; a
protein with RNA/DNA evidence gets a weak prior (0.1-0.3) with every nucleic
acid of that kind, so RBPs rank above non-RBPs without favouring one RNA. A PDB
window records a contact in one structure, not a sequence preference.

`controls` writes composition-matched **scramble** entities for every
low-complexity IDR tile (GR/PR/RGG and poly-charged regions, which AF3 handles
poorly): a fully disordered protein with the tile's residues shuffled. Add them
under `include:`, screen them against the same partners, and compare scores to
the real tile -- a hit that survives the scramble is sequence-specific, not a
composition artefact. The fixed decoy repeat (GA20 in `examples/nucleolus.json`)
is a second control.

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

# stickermap

Staged co-folding screens that map binding sites ("stickers"), PTM switches
and valency across proteins and nucleic acids, using AlphaFold3 (AF3) on an
HPC cluster (Slurm built in; PBS Pro, LSF and SGE through templates), a GPU
workstation, or nowhere at all (mock predictor). This is a working skeleton for stages 0-3 of the funnel:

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
  stage end to end through the same task script the clusters use
  (`site/array_task.sh`), with `tools/mock_af3.py` in place of AF3. Mock
  scores are pseudo-random. Slurm `sbatch` commands are checked as text.
- Not tested: a real AF3 run (`smoke` below is the first one to do), and the
  PBS Pro, LSF and SGE templates in `site/examples/`, which are starting
  points to check against your scheduler's documentation.
- All thresholds in `config.yaml` are placeholders until you calibrate them
  on a positive/decoy benchmark run through this pipeline.

## Quick start

```bash
pip install -r requirements.txt     # or: conda env create -f environment.yml
./demo/context/run.sh        # the fixture run: a network picture, no AF3 and no release
./demo/run_demo.sh           # the full staged pipeline, with the mock predictor
```

On a cluster, pick a site profile in `config.yaml` (`site: einstein` is the
default; see [Sites](#sites-other-institutions-and-infrastructures)), then check
it and run the one-pair smoke test before a screen:

```bash
S="python -m stickermap -c config.yaml"
$S preflight              # runtime, image, weights, databases, mmcif_files, GPU, af3_run --help
$S smoke --run            # 2 MSA-free jobs: runtime + GPU + weights, end to end
$S smoke --check          # after the jobs finish
```

Add `--model af3_la` to any command to use the AF3 Leaving Atom weights instead
(see [Model weights](#model-weights-af3-and-af3-leaving-atom)).

`preflight --no-run` skips starting the container (login nodes with limits).
Then the screen:

```bash
$S fetch                                  # stage 0: sequences, domains, IDRs, PTM sites
$S msa && $S submit --step msa --run      # one CPU task per protein
$S pairs && $S assemble --stage 1 && $S submit --step s1 --run
$S score --stage 1
$S tiles && $S assemble --stage 2 && $S submit --step s2 --run
$S score --stage 2
$S sets  && $S assemble --stage 3 && $S submit --step s3 --run
$S score --stage 3
```

`submit` without `--run` only prints the submission (`sbatch ...`, or the
template command). `assemble` skips jobs that already have output, so rerunning
assemble + submit resumes a stage.

## Sites: other institutions and infrastructures

Everything that differs between places lives in `site/`; the pipeline itself
does not change. A site is two files:

| File | Holds | Example |
|---|---|---|
| `site/<name>.sh` | where AF3 is: runtime, image, weights, databases; then `source af3_run.sh` | `site/einstein.sh` |
| `site/<name>.yaml` | how jobs are submitted: scheduler, queues, CPUs, memory, time, GPUs | `site/einstein.yaml` |

Set `site: <name>` (or a path to a `.yaml`) in `config.yaml`; a `cluster:`
section there overrides any value of the profile (precedence: built-in
defaults < site profile < config).

| Profile | Scheduler | Runtime | AF3 image and weights |
|---|---|---|---|
| `einstein` | Slurm | Singularity | shared `/public/apps/alphafold3` (from `module load alphafold3/alphafold3`) |
| `generic` | Slurm | Singularity or Apptainer | your paths in `AF3_SIF`, `AF3_MODELS`, `AF3_DB` |
| `workstation_docker` | local (one task after another) | Docker | the official AF3 Docker image |
| `mock` | local | mock predictor | none |
| `site/examples/{pbs_pro,lsf,sge}.yaml` | template | any | copy and edit (untested) |

**Runtimes** (`AF3_RUNTIME` in the `.sh`; every variable is documented at the top
of `site/af3_run.sh`): `singularity`, `apptainer`, `docker`, or `native` (a
conda/venv install; set `AF3_ENTRY`, e.g. `python /opt/alphafold3/run_alphafold.py`).
The data-pipeline step runs without a GPU (`AF3_GPU=0`); inference with one.

**Schedulers** (`cluster.scheduler` in the `.yaml`):

- `slurm`: `sbatch --array` from the resource blocks. Per step: `queue`
  (partition), `cpus`, `mem`, `time`, `max_parallel`, `gpus` (→ `--gres=gpu:N`)
  or a raw `gres` such as `gpu:a100:1`, and `extra` for anything else
  (`["--account=mylab", "--qos=long"]`).
- `local`: runs the tasks in sequence on this machine (`submit --run`).
- `template`: any other scheduler. `cluster.template` is a command with
  placeholders (`{name} {n} {last} {max_parallel} {queue} {cpus} {mem} {mem_gb}
  {time} {time_hm} {gpus} {logs} {script} {tasks} {mode} {outdir} {env}`), one
  string or one per step (`msa:`, `infer:`). The task script reads its index
  from `SLURM_ARRAY_TASK_ID`, `PBS_ARRAY_INDEX`, `LSB_JOBINDEX` or
  `SGE_TASK_ID` (the last two start at 1 and are shifted), or
  `STICKERMAP_TASK_ID` for anything else.

**Adding an institution:** copy `site/generic.sh` and `site/generic.yaml` to
`site/<yours>.*`, fill in the paths and queues, then `preflight` and
`smoke --run`. If your cluster has an AF3 module, read the variables it exports
in the `.sh`, as `site/einstein.sh` does.

**Weights.** Use the copy your site provides where there is one: at Einstein
`site/einstein.sh` takes the shared `/public` weights from the module. If that
copy is unreadable to you, `preflight` says so; ask the administrators for read
access, or set `AF3_MODEL_DIR` (Einstein) / `AF3_MODELS` (other sites) to a
copy you can read. `tools/fetch_weights.sh DEST` fetches one from the link in
the [AF3 README](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters)
(checks and decompresses it, mode 600, `AF3_WEIGHTS_URL` overrides the source).
The weights are for non-commercial use under Google DeepMind's
[terms of use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md);
read them before downloading.

### Model weights: AF3 and AF3 Leaving Atom

`af3.model` (or `--model` on any command) picks the weights: `af3` (default) or
`af3_la`, the AlphaFold 3 Leaving Atom parameters that DeepMind released with
[AlphaProtein Novo](https://github.com/google-deepmind/alphaprotein-novo). The
documented purpose of AF3-LA is better handling of leaving atoms, i.e. covalent
intermediates and glycans; the AF3 README recommends running it with
`--fix_standalone_glycans=true`, which `site/af3_run.sh` passes (override with
`AF3_LA_FLAGS`). DeepMind documents nothing about modified polymer residues such as
methylarginine, so whether AF3-LA changes PTM modelling is an open question that
`bench-compare` tests rather than an expectation.

- Weights: point `AF3_MODELS_LA` (Einstein: `AF3_MODEL_DIR_LA`) at a directory
  holding only `af3_leaving_atom.bin`; AF3 loads the single model file in a
  directory and refuses two. `tools/fetch_weights.sh --variant af3_la DIR` fetches
  it (same terms of use as `af3.bin`). It is not known to be under `/public` at
  Einstein.
- Runs under `af3_la` go to their own directories (`work/stage1_af3_la/`,
  `work/benchmark_af3_la/`, `calibration_af3_la.json`); MSAs and entities are
  shared, so nothing is recomputed or overwritten.
- `preflight --model af3_la` checks the directory and that the AF3 build knows
  `--fix_standalone_glycans` (older builds do not).
- Comparison on a benchmark (example: `benchmarks/kd_ladder_liu2012`):

```bash
S="python -m stickermap -c config.yaml"
$S bench-prepare --file benchmark.tsv && $S submit --step bench --run   # af3
$S --model af3_la bench-prepare --file benchmark.tsv && $S --model af3_la submit --step bench --run
$S bench-score && $S --model af3_la bench-score     # after both finish
$S bench-compare                                     # af3_la - af3, paired bootstrap CIs
```

`work/benchmark_compare_af3_vs_af3_la/` holds `summary.tsv` (AUROC per stage and
metric, delta and 95% CI), `ladder.tsv` (c-index, overall and same-modification
pairs) and `paired.tsv` (every job's metrics under both weights).

The old `slurm:` config section and `slurm/env.sh`, `slurm/env_mock.sh` still
work (they now point into `site/`); `partition` is read as `queue`.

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
| `msa` | Build an MSA (`true`/`auto`, the data pipeline) or run MSA-free (`false`) | true with `uniprot`, else false |
| `context` | Attach site-context data (below) to this protein | true |
| `model_context` | Model context sites of `site_context.model_marks` as residues | true unless `ptms`/`ptms_from_uniprot` given |
| `reads` | Extra marks this protein reads, e.g. `["methylarginine"]` | none |

RNA/DNA keys: `sequence`, `modifications`, `copies`, `msa`, `msa_a3m`, and
`origin` (the protein whose data a sequence came from; set by
`context-nucleic-acids`). A top-level `include: [file, ...]` merges other entity
files, relative to this one.

For RNA, `msa` is three-way. `false` (the default) runs MSA-free — a single
sequence, correct and fast for short probes (SELEX/RBNS motifs, a few turns of a
helix). `true` or `auto` makes the data pipeline build an MSA for the RNA (AF3's
recommended path for a structured RNA: snRNA, rRNA, tRNA, a riboswitch, a long
structured UTR); run the `msa` step as for proteins and it is embedded at
inference. `msa_a3m: <file>` (with `msa: true`) embeds a curated A3M you provide
(e.g. an Rfam seed) instead. DNA never takes an MSA, and RNA takes no paired MSA
or templates (AF3: protein-only) — those keys on an RNA/DNA entity are an error.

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
| `stage3/ladder.tsv` | Competition ladder: partners ranked per contested site with an occupancy proxy |
| `stage3/scores.tsv` | Three-unit jobs: expectation (compete / co-bind) versus AF3 verdict, plus a modified-hub twin and its `delta_hub_*` / `valency_switch` when the hub tile carries a PTM |
| `figures/report.html` | Interactive dashboard (below) plus every figure as a standalone `.svg` |
| `hypotheses.tsv` | One row per PTM-dependent hit: the claim, assay, controls, and perturbation (below) |

Footprints use parent-sequence residue numbering.

## Priors (stage 0)

TSV with columns `a  b  source  weight`. Weights from several sources combine
as 1 - product(1 - w). With `stage0.mode: prior` the top pairs are run together
with `random_n` randomly chosen other pairs; the `selection` column records
which is which, so a later classifier can be evaluated on the unbiased set
(this is also what the empirical FDR in `report` is computed from).

Two commands write prior files you add to `priors:`:

- `site-priors` — from a PTM_Pipeline `site_interactions` table (set
  `site_context.site_interactions`, or just `site_context.release` with the mark
  in `release_marks`). Observed PDB interfaces (PDBe-KB) get weight 0.9;
  predicted interfaces carry their own pDockQ/ipTM as the weight; IntAct records
  get 0.4. Each pair keeps the strongest record per source, so redundant PDB
  entries do not inflate the noisy-OR. **Predicted interfaces are populated for
  methylarginine only** (PTM_Pipeline computes them for that mark); for other
  marks the table gives observed interfaces and cell evidence but no model
  scores. `site-priors --benchmark` also writes a stage-1 positive/decoy
  benchmark: each pair with an observed PDB interface is a positive, matched by
  the same bait against a protein with no interaction evidence to it.
- `context-priors` — from shared condensates and the partner table (below).

## The interaction network, with nucleic acids in it (`network`, no AF3 run)

```bash
python -m stickermap -c config.yaml network        # needs site_context only
```

Writes `work/network/network.html` — **open that first**, it is the picture:
proteins as circles, RNA as diamonds, DNA as squares, filled where the protein
carries a modified site, sized by number of partners, with solid/dashed/dotted
edges for observed/predicted/reported evidence and a hover tooltip on everything.
One self-contained file, no internet and no JavaScript library.

Beside it, `nodes.tsv` and `edges.tsv`. `edges.tsv` imports into Cytoscape as it
stands. Two things separate this from the priors that
`site-priors` builds from the same tables:

- **Proteome-scoped, not screen-scoped.** `site-priors` keeps an edge only when
  both ends are entities in your config, because a prior exists to rank AF3 jobs.
  Here every partner the release names is a node, screen or no screen.
- **Nucleic acids are not dropped.** `site_interactions` carries `rna` and `dna`
  partner records at the same per-site resolution as the protein ones, with the
  same evidence and score columns. `site-priors` discards them (`partner_kind !=
  protein`); `network` makes them nodes, so RNA and DNA need no separate layer.

Every edge carries a `basis`, which is the point of the table: `observed` is a
solved PDB interface, `predicted` is a pDockQ or ipTM from ProtVar/AFDB (the score
is kept in `score`), `reported` is interaction evidence with no structure behind it.
`sites` lists which modified residues the edge came from, so the modified end of a
protein-protein edge stays recoverable. `--include protein` or `--include na`
narrows to one layer. Where the release names no molecule for a nucleic-acid
record, it joins one `rna:unnamed` or `dna:unnamed` node rather than inventing a
transcript per row.

## Calibrating a complex screen (`calibrate`)

A co-folding confidence means nothing on its own: an ipTM of 0.6 on an unsolved
pair is only readable against what the *same* pipeline gives pairs you are sure
about. `calibrate` builds that reference set out of the network:

```bash
python -m stickermap -c config.yaml calibrate --n 250
```

- **Positives** are edges whose `basis` is `observed` — a solved interface exists.
- **Decoys** are, for each positive's bait, a protein with *no* edge of any basis
  to it, **length-matched** to the partner it replaces. Co-folding confidence
  tracks chain length and solved complexes skew short and well-behaved, so an
  unmatched decoy set would measure length as much as interaction. Each decoy
  records which positive it stands in for.

Writes `work/calibration/inputs/*.yaml` (one [Boltz-2](https://github.com/jwohlwend/boltz)
job each) and `manifest.tsv`. Boltz-2 rather than AF3 because its code *and*
weights are MIT, with no access agreement, and it emits ipTM, pTM, per-chain-pair
ipTM and full PAE — what `score.ipsae()` already reads. Run the jobs through
[Chaperone](https://github.com/RosettaCommons/chaperone)'s `boltz2` block, which
handles SLURM submission and chunking, or `boltz predict` directly.

Pairs are skipped when a sequence is missing or the pair exceeds `--max-residues`
(default 1600): Boltz-2 runtime grows roughly with the square of total length, so
a few very long pairs can cost more than all the rest. The command prints an A100
estimate anchored on the [NVIDIA Boltz-2 benchmark](https://docs.nvidia.com/nim/bionemo/boltz2/performance.md)
(858 residues in 24.9 s), structure only — MSA time is per protein, not per pair,
so it amortises over a screen. Pass `--msa-dir` to reference precomputed `.a3m`
files; chains without one are counted, because the fallback sends those sequences
to a public MSA server.

One thing this does not give you: Boltz-2's affinity output is for small-molecule
ligands. For protein–protein you get a confidence, never an affinity.

## Where the modified residues sit (`localize`, no AF3 run)

Before asking a model anything, ask the structures. `localize` writes one row per
arginine in the screened proteins — modified or not — saying where it sits and how
close it comes to nucleic acid in a deposited structure:

```bash
python -m stickermap -c config.yaml localize        # needs site_context only
```

`work/site_localization.tsv` holds, per residue: `state` (SDMA/ADMA/MMA/unknown),
`context` and `context_kind` (a named domain, so a pose is meaningful; an IDR, so
it is not; or unannotated), `rgg_patch`, `na_distance_a` and `na_pdb_entries` from
the release's PDB contact tables, `in_na_region`, and `rbns_consensus`.

`work/site_localization_enrichment.tsv` answers the regulator question, per
nucleic-acid kind, under two backgrounds:

- `all_arginines` — every arginine in the set. Read it, but do not believe it.
  Arginine methylation happens on RGG/RG, and RGG/RG is itself an RNA-binding
  motif, so an enrichment here can be a restatement of what RGG is.
- `rgg_matched` — only arginines inside an RGG patch that holds both a modified
  and an unmodified arginine. Composition is held fixed and only methylation
  status varies, so this is the comparison that carries information. If the
  modified ones sit closer to nucleic acid than their unmodified neighbours, that
  is a regulator hypothesis worth testing.

Every cutoff is reported rather than one being chosen — 4 Å (heavy-atom contact),
5 Å (the usual interface shell), 8 Å (proximity), plus whatever `--cutoff` adds. If
the call flips between them it is a cutoff artefact, which is worth seeing.
`distance_mode` says whether the release's contact tables carried ångström values
at all; with only contact flags the cutoff does nothing and the test is the weaker
binary one, reported once.

Two things the table will not do. Distances come from deposited structures only:
an empty `na_distance_a` means the residue was not resolved in contact, never that
it is far away. And a site in an RGG/RG disordered region is not placed at all —
those regions bind nucleic acid as a fuzzy, electrostatically driven ensemble with
no single pose, which is why `context_kind` is reported on every row. Sites in
structured folds are the ones a predicted or deposited pose can speak to.

## Site context: PTMs and nucleic acids as modulators

A PTM does not have to be modelled to be useful. With `site_context` set, known
sites are carried as location and presence: every scored interface in stages 1
and 2 lists the sites inside or within `site_context.window` residues of its
footprint (`modulators_x`, `modulators_y`, e.g. `R495me1/2,pS106`). A site with
RNA/DNA evidence is tagged (`R46me2a[rna]`), since it may switch a protein-RNA
contact as well as a protein-protein one. For a protein facing an RNA/DNA,
`na_regions_x/_y` list the PDB nucleic-acid-contacting regions the footprint
overlaps.

The simplest way to supply the tables is to point `release` at a PTM_Pipeline
release directory (see [Provenance](#provenance-ptm_pipeline-release-and-ptmcontext)):

```yaml
site_context:
  release: ../PTM_Pipeline/releases/v1.8.0   # resolves the tables below by role
  release_marks: [methylarginine, phosphorylation]
  readers: examples/readers.tsv              # not in the release: give it explicitly
```

Or list each table (same PTM_Pipeline release layout; columns are read from the
header, so any table with the same columns works, and an explicit path here
overrides the release):

```yaml
site_context:
  tables: [human_methylarginine_sites_v1.8.0.tsv, human_phosphorylation_sites_v1.8.0.tsv]
  dense_regions: analyses/clustering/arg_methyl_multiscale_density_significant_regions.tsv
  readers: examples/readers.tsv          # reader classes by gene or InterPro domain
  condensates: human_methylarginine_proteins_v1.8.0.tsv   # per-protein membership column
  partners: supporting/protein_partners_v1.8.0.tsv
  na_contacts: [supporting/methylarginine_nucleic_acid_contacts_v1.8.0.tsv,
                supporting/methylarginine_nucleic_acid_near_sites_v1.8.0.tsv,
                supporting/methylarginine_nucleic_acid_proximal_sites_v1.8.0.tsv]
  na_regions: supporting/nucleic_acid_regions_v1.8.0.tsv
  rbns: supporting/rna_bind_n_seq_v1.8.0.tsv
  rna_compartments: supporting/eclip_rna_compartments_v1.8.0.tsv
  site_interactions: [supporting/methylarginine_site_interactions_v1.8.0.tsv]  # stage-0 priors (`site-priors`)
```

Sites are checked against the sequence stickermap uses (the table's MD5 when
present, and the residue letter); mismatches are dropped with a warning.
Methylarginine states map to CCD as Rme2s -> 2MR (SDMA), Rme2a -> DA2 (ADMA),
Rme1 -> NMM (MMA); an Rme2 of unknown type uses `site_context.rme2_default`,
while sites of unknown or mixed degree (`Rme`, `Rme1_Rme2`) are carried as
annotation and never modelled. The default `rme2_default` is `DA2` (ADMA, the
type-I PRMT product); **set it to `2MR` for symmetric-reader screens** — SMN and
SND1 Tudor domains and the Sm proteins read SDMA, not ADMA. Ubiquitination and
SUMOylation are annotation only. CD-CODE membership in the release comes from
the methylarginine proteins table and so covers methylated proteins only; for
all proteins, give `condensates` a CD-CODE member export explicitly.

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

`controls --isomeric` writes the token-matched PTM control: for every protein
carrying an SDMA (2MR) or ADMA (DA2) site it emits a twin with those sites
switched to the other isomer. SDMA and ADMA have the same formula and tokenise
identically, so comparing a reader against the two is a clean switch test, free
of the token confound that makes a modified-vs-unmodified `delta_mod` hard to
read. The twin reuses the original's construct (same UniProt, or sequence plus
domains/IDRs), so its tiles line up with the original's one to one.

### Provenance: PTM_Pipeline release and PTMcontext

`site_context.release: <dir>` points at a PTM_Pipeline release (the folder with
`release.json` and `MD5SUMS`). stickermap then resolves each table by role,
rather than by hand-set paths:

- `release_marks` (default `[methylarginine]`) chooses which site tables,
  nucleic-acid contact tables and `site_interactions` tables to pull; the
  single-role tables (`na_regions`,
  `rbns`, `rna_compartments`, `dense_regions`, `partners`, `condensates`) are
  found automatically.
- every resolved file is checked against the release's own `MD5SUMS`; a mismatch
  is fatal, a file missing from `MD5SUMS` is used with a warning.
- `fetch` writes `work/run.json` recording the release version, date, code
  commit, the UniProt snapshot the release was built on, and the MD5 of every
  table used — so a screen's provenance travels with its outputs.
- an explicit path for any role overrides the release, keeping provenance on the
  rest.

`site_context.pin: <ptmcontext>/data_pin.json` (optional) names the
PTMcontext-pinned release; stickermap warns if the release directory's version
differs from the pin, which is how a stale pin is caught (the shipped
`data_pin.json` is v1.6.0, while the current release is v1.8.0).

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

## Report

`report` writes `work/REPORT.md`: per stage, the number of jobs and hits with a
fixed, conservative statement of what that stage's scores do and do not support
(interaction detection and site localisation are hypothesis generation; a
PTM-switch `delta_mod` and protein-RNA are leads needing wet-lab tests; stage 3
is geometric, not cellular, valency). When stage 0 was run in `mode: prior`, it
adds an **empirical FDR** from the unbiased random control set (background hit
rate / prior hit rate, with the counts). It lists which controls are present
(scramble, unmodified twin, token-matched isomeric) and, if `run.json` exists,
the PTM_Pipeline release and UniProt snapshot behind the sites. The point is
that a conclusion copied out of stickermap carries its caveats with it.

## Figures and dashboard

`figures` writes `work/figures/report.html`, a self-contained dashboard (no
server, no third-party code) drawn only from the stage and benchmark tables, so
no figure states more than its table. It holds: a **screen funnel** (jobs vs
hits per stage); an **interaction map** (best stage-1 score per pair, a ring on
hits, click a cell to jump to that protein's sticker map); a sortable,
filterable **hit table** (filter by mark or partner, click a row to jump to the
bait's sticker map); a **contested-sites** ladder (partners ranked per hub site
by occupancy proxy — valency beyond pairwise); a **sticker map** per tiled
protein (where each partner binds along the sequence, over domains, IDRs and PTM
sites); a **PTM-dependent change** dumbbell (`delta_mod` per modified tile); and,
when the top hit's AF3
model files are on disk, a residue-level **PAE heatmap** and a **per-residue
contact track** (the interface at residue resolution). Every figure is also
written as a standalone `.svg`, and the colours are colour-blind-safe in light
and dark themes.

## Hypotheses

`hypotheses` writes `work/hypotheses.tsv`, one row per PTM-dependent hit (a
modified tile with a `delta_mod`): the direction of the predicted change, the
claim it supports, the assay that would test it (FP/ITC on modified vs
unmodified peptide), the controls stickermap already builds (unmodified twin,
scramble, and for methylarginine the SDMA/ADMA isomeric control), and the
mark-specific perturbation (for methylarginine: R->K null, PRMT5 or type-I PRMT
inhibition, reader aromatic-cage mutant). Rows are sorted by the size of the
predicted change. It is the "next steps" column of the screen, and it never
asserts more than `delta_mod` does — a hypothesis, not a result.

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

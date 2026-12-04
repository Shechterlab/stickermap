# Methylarginine Kd-ladder benchmark

A first test of whether a co-folding model's scores follow measured
affinities for methylarginine readers. If they do not, the explicit
PTM-modelling layer of stickermap should not be trusted to discriminate
modification states, and PTMs should be carried as location and presence only
(the default for every reader-less tile).

## Source

Liu K, Guo Y, Liu H, Bian C, Lam R, Liu Y, et al. Crystal structure of TDRD3 and
methyl-arginine binding characterization of TDRD3, SMN and SPF30. *PLoS ONE*
7:e30375 (2012), Table 1. [doi:10.1371/journal.pone.0030375](https://doi.org/10.1371/journal.pone.0030375).
Fluorescence-polarisation Kd values; the SND1 values for the PIWIL1-R4 series and
H3R2me2s are from Liu et al. 2010 *PNAS* as cited in that table. Sequences,
constructs and values were transcribed from the table and checked against
UniProt (SMN1 Q16637 aa 80–170; SND1 Q7KZF4 aa 650–910; PIWIL1-R4 = PIWIL1
residues 2–17).

| Peptide | Sequence (modified R in bold) | SMN Kd (µM) | SND1 Kd (µM) |
|---|---|---|---|
| PIWIL1-R4 unmodified | TGRARARARGRARGQE | >300 | 94±6 |
| PIWIL1-R4me1 | TG**R**ARARARGRARGQE | >150 | 19±1 |
| PIWIL1-R4me2a | TG**R**ARARARGRARGQE | 97±3 | 42±2 |
| PIWIL1-R4me2s | TG**R**ARARARGRARGQE | 34±2 | 10±1 |
| SmD3 SDMA | GGRG**R**GRG | 94±4 | 56±8 |
| SmB165 SDMA (PGM) | YPPG**R**GGPPP | >300 | >500 |
| SmB214 SDMA (PGM) | PPGM**R**PPPPG | >400 | NB |
| SmB221 SDMA (PGM) | PPGM**R**GPPP | >500 | NB |
| H3R2me1 | A**R**TKQTARKSY | >300 | >300 |
| H3R2me2a | A**R**TKQTARKSY | >200 | >300 |
| H3R2me2s | A**R**TKQTARKSY | >150 | 99±6 |

TDRD3 and SPF30 are left out: every value in the table for them is a lower
bound or no binding, so no pair has a known order.

## Run

```bash
cd benchmarks/kd_ladder_liu2012
S="python -m stickermap -c config.yaml"     # with the repository on PYTHONPATH
$S fetch && $S msa && $S submit --step msa --run      # MSAs for SMN1 and SND1 only
$S bench-prepare --file benchmark.tsv && $S submit --step bench --run
$S bench-score
```

`work/benchmark/ladder.tsv` gives, per receptor and metric:

- `c_index`: of all pairs whose affinity order is known (censored values
  included: 34 µM is known to be tighter than >150 µM), the share the score
  ranks correctly. 0.5 is chance.
- `c_index_mod_matched`: the same, over pairs whose modified residues add the
  same number of tokens: same chemistry, different sequence (for SND1, SmD3 vs
  H3R2me2s vs the SmB PGM peptides, all one SDMA).
- `spearman_measured`: rank correlation with −log10 Kd over measured values.
- `expected_order` / `predicted_order`: the two rankings side by side.

## Read it with these caveats

- **Token count.** AlphaFold3 tokenises a modified residue per atom (SDMA: 13
  tokens) and clamps pTM below 0.05 for chains under 20 tokens. The unmodified
  PIWIL1 16-mer is 16 tokens; its SDMA form is 28. ipTM differences between
  modification states of one peptide are therefore confounded. Prefer
  `c_index_mod_matched`, and `contact_max`, `pae_min` and `ipsae` over `iptm`.
- **Small dynamic range.** The measured spread is about 10-fold (SND1: 10 to
  94 µM across the PIWIL1 states). A model may get the order of the strong and
  absent binders right and the middle wrong.
- **Training-set overlap.** Tudor–methylarginine structures exist from before
  AlphaFold3's training cutoff (2021-09-30), e.g. SMN and SPF30 with free SDMA
  and ADMA (PDB 4A4E–4A4H, 2011) and SND1 with PIWIL1 peptides (3OMC, 3OMG,
  2010). Good scores may partly reflect memorisation; there is no post-cutoff
  holdout for these readers.
- **Peptides, not proteins.** The 8–16-residue peptides are shorter than
  stickermap's 40-residue tiles. Do not use `bench-score --apply` on this
  benchmark alone to set stage 2 thresholds.

## Comparing AF3 and AF3 Leaving Atom weights

Run the benchmark twice, once per weight set, then compare (top-level README,
"Model weights"):

```bash
$S --model af3_la bench-prepare --file benchmark.tsv && $S --model af3_la submit --step bench --run
$S --model af3_la bench-score
$S bench-compare          # work/benchmark_compare_af3_vs_af3_la/
```

What it can and cannot show. The paired bootstrap CIs resample these 22 jobs,
so with ~27 (SMN1) and ~45 (SND1) comparable pairs only a large change in
c-index will exclude zero. A CI spanning zero means "no detectable difference on
this benchmark", not "no difference". The training-set overlap above applies to
both weight sets equally (AF3-LA is a fine-tune of AF3). DeepMind documents
AF3-LA for leaving atoms in covalent intermediates and glycans, not for modified
polymer residues; any effect on methylarginine is what this run measures.

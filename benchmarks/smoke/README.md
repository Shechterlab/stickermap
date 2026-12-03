# AF3 smoke test (one pair, two states)

Confirms that AF3 runs end to end on the cluster before a full screen: the
Singularity image, GPU passthrough and model weights. Nothing here depends on
the genetic databases or `mmcif_files`: the inputs are MSA-free and template-free.

| Job | Chains | Tokens |
|---|---|--:|
| `smoke_smn1tudor_smd3tail_unmod` | SMN1 80-170 (Tudor) + SmD3 88-126 | 130 |
| `smoke_smn1tudor_smd3tail_sdma` | same, SmD3 R118 as SDMA (CCD 2MR, chain position 31) | 142 |

R118 is typed Rme2s in PTM_Pipeline v1.8.0. SMN1 80-170 is the Tudor construct
used in Liu et al. 2012 (see `benchmarks/kd_ladder_liu2012`). The inputs were
written by stickermap's own assembler, so they match what a screen emits.

## Run

```bash
python -m stickermap -c config.yaml preflight     # on a login node: --no-run skips the container
sbatch benchmarks/smoke/run_smoke.sbatch
```

Pass = both `*_summary_confidences.json` files exist and the log ends with
`smoke test passed`. Expect a few minutes per job on one GPU, most of it JAX
compilation on the first run (cached in `.jax_cache` afterwards).

## What this does and does not show

It shows the container, GPU and weights work. It does not test the data
pipeline (run `submit --step msa` for that once `mmcif_files` is readable),
and its scores are not a result: MSA-free, one seed, one pair. Do not read
the SDMA-vs-unmodified difference as evidence; the token count differs by 12
(see the Kd-ladder README on the token confound).

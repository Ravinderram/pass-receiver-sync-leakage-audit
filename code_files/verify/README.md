# verify/ — reproducing the manuscript's numbers

Every number in the paper comes out of a script in here, and each one reads
machine-generated results rather than retraining its own model. If a script
disagrees with the manuscript, the manuscript is what is wrong.

These exist because the same defect was found repeatedly in review: numbers
quoted in the text came from a different training run than the numbers in the
tables and figures, so several models were described as though they were one.

## One command

```bash
python verify/reproduce_all.py --with-data --with-pretrain
```

That runs the canonical pipeline and then everything below, and writes
`work/reproduce_all_report.json` naming each stage, its exit code and duration.
Useful flags: `--quick` (reduced epochs and seeds, for plumbing only),
`--only=step23,section8`, `--skip=size_curve`, `--continue`.

## Or by hand

```bash
python step5_dataset.py            # samples, with per-pass identifiers
python step11_pretrain.py          # encoder (config.PRETRAIN_MATCHES only)
python step23_canonical.py         # THE canonical run -> per-pass predictions
python step7_baselines.py
python step12_ablation.py
python step17_leadsweep.py
python step24_cross_offset.py
python step25_ball_mask.py
python step30_size_curve.py
python step20_databallpy.py        # needs databallpy; separate env is fine

python verify/sample_flow.py          # the sample-flow table
python verify/section8_results.py     # every result-section metric
python verify/table4_ablation.py      # ablation gains, noise floor, additivity
python verify/table3_sync.py          # sync comparison and heterogeneity
python verify/architecture_checks.py  # the model is what the paper says
```

| Script | Produces |
|---|---|
| `sample_flow.py` | `work/sample_flow.csv`, `sample_flow_by_match.csv` — counted from the arrays; fails if training + validation + test does not equal the usable samples |
| `section8_results.py` | `work/canonical_metrics_summary.csv`, `per_position_metrics.csv`, `paired_tests.csv`, `strata_metrics.csv` — **all from one prediction file** |
| `table4_ablation.py` | `work/ablation_summary.csv`, `ablation_additivity.csv` — gains with paired seed spread, and composites compared with the sum of their own components |
| `table3_sync.py` | `work/table3_sync.csv`, `table3_heterogeneity.csv` — per-match probe table and the chi-square heterogeneity test |
| `architecture_checks.py` | pass/fail assertions: shapes, parameter count, masked logits, permutation equivariance, edge attention on and off |
| `data_provenance.py` | `work/data_provenance.json` — REAL or FIXTURE_OR_INCOMPLETE, checked against the frame counts in the dataset paper; exits 1 outside quick mode unless REAL |
| `no_quick_results.py` | `work/contamination_check.json` — fails if a quick-mode result reaches a paper-facing file |
| `real_run_summary.py` | `work/REAL_RUN_SUMMARY.md` — the whole run written up from the generated files, headed `Valid for paper reporting: YES/NO` |
| `reproduce_all.py` | `work/reproduce_all_report.json` — what actually ran |

## Real data or fixture

The canonical real-data command is

```bash
python verify/reproduce_all.py --with-data --with-pretrain
```

`--quick` (or `PRX_QUICK=1`) runs the same pipeline with reduced epochs, seeds
and grids, on whatever data are in `work/`. It exists to test the plumbing and
its numbers mean nothing about football. `data_provenance.py` runs before
anything trains and stops a non-quick run on fixture data;
`no_quick_results.py` is a required stage and fails the whole pipeline if a
quick-mode result has reached a paper-facing file.

## The stale-result guard

`provenance.canonical_run_id()` hashes the canonical configuration, the sample
arrays and the pretrained encoder. Every results CSV carries that id in its first
column. Each verify script recomputes the id and refuses to report a file that
does not match:

```
no predictions for run id 4f2ab9c113. Run step23_canonical.py first.
```

`--allow-stale` downgrades that to a warning, for inspecting an old run. Never
use it for anything that goes in the paper.

## What these scripts will not do

- They will not state a synchronisation offset measured against ground truth.
  No public dataset provides ball-contact times; every offset is relative to the
  frame the synchroniser emits (`config.ANCHOR`).
- They will not call an unresolved signal leakage. A probe that rises gradually
  towards the anchor is reported as unresolved, because legitimate decision
  execution produces the same curve (`step26_flatness_validation.py`).
- They will not report a cross-provider comparison from one provider. If the
  second provider's data are absent, `step29_cross_provider.py` records
  "dataset not available - not run".

## Known cost

`step23_canonical.py` trains one model per seed and caches it in
`work/checkpoints/`. The lead sweep, cross-offset matrix, ablation and size curve
reuse those checkpoints whenever the configuration matches, so the expensive part
is paid once. Deleting `work/checkpoints/` forces a full retrain.

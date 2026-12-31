# Synchronisation and Leakage in Pass-Receiver Prediction: code, version 2.0.0

Code, result tables and main predictions for the revised manuscript "Synchronisation and Leakage in Pass-Receiver Prediction: A Seven-Match Study".

## Why there is a version 2

Version 1.0.0 contains an error. Its low-pass filter ran forwards and backwards over a whole half, so the model inputs used tracking frames after the cutoff. Its results also came from a single split of the matches. **Do not use the numbers of version 1.0.0.**

| | Version 1.0.0 | Version 2.0.0 |
|---|---|---|
| Velocity filter | two-sided, reads later frames | quadratic fit over the nine most recent frames |
| Validation | one split, two test matches | seven leave-one-match-out folds |
| Seeds | 3 | 10 |
| Top-1 accuracy, window ends at the emitted frame | 83.1% | 69.3% |
| Top-1 accuracy, window ends 0.4 s earlier | 65.6% | 63.8% |
| Model without ball input | not trained | 63.2% and 60.9% |
| Timing reference | estimated kick time | human reference times (ELASTIC) for three matches |
| External data | none | three Metrica matches |

An offset does not guarantee that a window is free of leakage. With our synchroniser, 7.6% of the windows at 0.4 s still end after the human reference time.

## Archive and older files

Version 2.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.25838892

These files in this repository belong to version 1.0.0 and are kept only as a record. Their numbers are superseded: `Figures`, `results`, `report.html`, and in `code_files` the folder `Json_files`, `README.md`, `REAL_RUN_STATUS.md`, `UPDATE_NOTES.md`, `CHANGELOG.md` and `requirements.txt`. For version 2.0.0, install the `requirements.txt` in the top folder. The complete version 1.0.0 is under the tag `v1.0.0`.

## Quick check without raw data

```
pip install pandas pyarrow
python check_results.py
```

This recomputes the network accuracies of Table 9 from the saved predictions.

## Contents

| Folder in `code_files` | Content |
|---|---|
| top level, `providers`, `verify`, `reference` | Pipeline of version 1.0.0. The new code imports its loader, synchroniser and network, and the leakage tests need it. Its own results are superseded. |
| `revision/phase_01_audit` | Tests for future frames, past-only filters, corrected input tensors |
| `revision/phase_02_offset_validation` | Pass table, parameter-free probes, selection of the offset without the test match |
| `revision/phase_03_model_training` | Pretraining, network and baselines, cross-offset test, statistics, predictions for held-out matches |
| `revision/phase_04_ablation_analysis` | Models without ball or velocity inputs, masking, other filters |
| `revision/phase_05_validation` | Added settings, number of training matches, temporal-shape diagnostic, ELASTIC and Metrica tests |
| `revision/paper_figures` | Scripts of the data figures in the paper |

The CSV files in each folder are the result tables. The files `*protocol*` and `phase_05b_plan.md` are the plans, written before the tests they describe. Analyses added later are marked as exploratory.

`out_of_fold_predictions.parquet` has one row for each pass, offset and seed (4,226 passes, 5 offsets, 10 seeds) with the probabilities of all candidates.

## Data

No raw data are included. Please get them from their authors.

| Data | Source | Place |
|---|---|---|
| IDSSE, seven matches | Bassek et al. 2025, doi:10.6084/m9.figshare.28196177, CC BY 4.0 | any folder; set the environment variable `IDSSE_DATA_DIR` |
| ELASTIC reference times | Kim et al. 2026, doi:10.1145/3799682.3841035, repository of the authors | `revision/phase_05_validation/external_data/elastic` |
| Metrica sample data | https://github.com/metrica-sports/sample-data | `revision/phase_05_validation/external_data/metrica` |

The tables and predictions here are derived from these data. Player and match identifiers are those of the public IDSSE release.

## Run the analysis again

The analysis was run on Windows 11 with Python 3.12, PyTorch 2.5.1 (CUDA 12.1) and one RTX 4060 laptop GPU. Other systems were not tested. Install `requirements.txt`, then work in `code_files`:

1. `python step1_load.py --all`, `python step2_passes.py`, `python step3_sync.py` write the parsed matches and the synchronised passes to `work`.
2. `revision/phase_01_audit/code/run_all.ps1`
3. `revision/phase_02_offset_validation/scripts/run_all.ps1`
4. In `revision/phase_03_model_training/scripts`: scripts `01` to `04`, then `python run_phase_03.py --resume`, then `14_phase_04_manifest.py`.
5. In `revision/phase_04_ablation_analysis/scripts`: `01`, `02`, `prepare_filters.py`, then `python run_phase_04.py --resume`.
6. In `revision/phase_05_validation/scripts`: `python run_phase_05.py --resume`, then `analysis_5a.py`, `figures_5a.py`, `verify_5a.py`. For the external tests: `elastic_match.py`, `elastic_timing.py`, `elastic_models.py`, `metrica_convert.py`, `metrica_eval.py`, `external_analysis.py`.

The comparison with DataBallPy also expects the seven matches in the cache folder of DataBallPy, see `run_04_databallpy.py`.

A full run trains several thousand small models, about one day of computing on this laptop. Training stops and resumes without a change in the result. Another GPU, driver or PyTorch version can change the last digits.

The tests in the `tests` folders run with pytest on the CPU (`P3_DEVICE=cpu`). Most of them need the raw data and the files written by the steps above.

## Not included

Raw data, cached tensors, model weights, the predictions of the ablation runs, and the scripts that wrote internal reports. Some tables and plans name these files.

## Licence and citation

Code: MIT, see `LICENSE`. To cite this version, see `CITATION.cff` and the DOI on Zenodo.

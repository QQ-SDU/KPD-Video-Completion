# Matched Direct vs. CrossFit residual-supervision ablation (Table II)

This note documents the controlled ablation added after the initial video-completion experiments. It is distinct from the historical, **unpaired** Direct-vs-CrossFit ablation, which remains accessible through `RUN_TABLE_II_LEGACY.bat`.

## Hypothesis and treatment

We test whether learning from **held-out KPD prediction residuals** improves recovery compared with learning from **in-sample KPD fitting residuals**, when all target positions and training samples are identical.

**Shared between Direct and CrossFit:** initial observed-tube mask, train/strict-validation split, five fixed target folds, pseudo-missing target locations, visible-context masks, ordered spatiotemporal patch schedule, CNN architecture and initial weights, loss function, optimizer, number of steps, and final full-observation inference backbone. The same KPD solver seed is used for each fitting call; the KPD input observations necessarily differ.

**Only intentional intervention:** Direct's KPD backbone is estimated from all development-training tubes, including the pseudo-target fold; CrossFit's fold-specific KPD backbone is estimated without that fold. The resulting backbone features, visible residual values and target residual values differ by design. Target **locations** do not.

For both arms, the pseudo-target locations are removed from the CNN's visible-residual and observation-mask input channels. Direct's *backbone* has seen these targets, which is the in-sample effect under test. Both networks are evaluated with the same full-observation backbone and test masks. True missing measurements do **not** enter CNN training or model selection.

The exact shared patch schedule is saved as a NumPy array, with its SHA256 recorded in the output CSV. Same optimizer budget does not mean equal total runtime: CrossFit constructs multiple additional KPD fits.

## Running the reproducibility experiment

Videos are separately downloaded (not distributed in this repository). Put them under `benchmark_suite/data/formal23/`, using exactly the names in `development_manifest.csv`: `akiyo_qcif.y4m`, `foreman_qcif.y4m`, `mobile_cif.y4m`.

From a Windows Anaconda Prompt at the repository root:

```bat
python -m pytest -q tests\test_matched_ablation.py
experiments\02_residual_supervision_ablation\RUN_TABLE_II.bat
```

The launch script uses Akiyo, Foreman, Mobile; sampling rate 0.20; training fraction 0.80; KPD rank 4; 12 sweeps; five folds; 1200 CNN training steps; patch size (16,48,48); batch size 2; width 12; and seed **20261014**.

The results are saved under `results/table2_supervision_MATCHED/`: `RESULTS.csv`, `PAIRED_DELTAS.csv`, `PAIRED_SUMMARY.json`, per-video `*_PAIRED_PATCH_SCHEDULE.npy`, and training-history CSVs. Verify `paired_schedule_sha256` and the number of supervised voxels to audit matching.

## Observed outcome (one mask/seed only)

The following values are taken from the supplied `PAIRED_DELTAS.csv` for the controlled run at seed **20261014** (three development sequences, SR=0.2). PSNR and SSIM are full-video metrics; MAE is strict-validation MAE.

| Video | Direct PSNR / SSIM | CrossFit PSNR / SSIM |
|---|---|---|
| Akiyo | 25.911 / 0.6941 | 26.814 / 0.7385 |
| Foreman | 25.825 / 0.7632 | 25.894 / 0.7918 |
| Mobile | 20.348 / 0.6831 | 20.452 / 0.6910 |
| **Mean** | **24.028 / 0.7135** | **24.387 / 0.7404** |

Mean strict-validation MAE: Direct **0.051974**, CrossFit **0.048059**. Mean PSNR difference (CrossFit − Direct) is **+0.358 dB**.

**Limitations:** This is a paired, single-seed experiment on three development videos only. The mean PSNR benefit is disproportionately driven by Akiyo. It does not establish robustness across seeds, sampling rates, unseen videos or RGB sequences. KPD and Simple use the same nominal videos, sampling rate, rank, and evaluation definitions as Direct/CrossFit; they do not use CNN pseudo-target folds. However, the historical `RUN_TABLE_II_LEGACY.bat` did not pass an explicit `--seed`, whereas the matched experiment fixes `--seed 20261014`. The old KPD/Simple values cannot be certified to use exactly the same observation-mask realization unless their original seed is independently verified. To establish an exact common-mask comparison, re-evaluate only the two non-CNN baselines using `RUN_TABLE_II_BASELINES_SAME_SEED.bat` and reconcile the first two table rows if needed.

## Source layout

- `experiments/common_ablation/fair_paired_supervision.py`: shared target folds, shared patch schedule, leakage checks and identical training loop.
- `experiments/common_ablation/run_paper_ablation.py --study paired`: paired experiment orchestration and CSV output.
- `src/ours_v7/crossfit_tube_refiner.py`: optional shared solver seed for fold-wise KPD fits.
- `tests/test_matched_ablation.py`: consistency tests for matching and training parity.
- `experiments/02_residual_supervision_ablation/RUN_TABLE_II_LEGACY.bat`: prior historical experiment retained for reproducibility.

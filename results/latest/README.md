# PASTIS and ten-region external results

Updated December 6, 2026.

## PASTIS five-fold evaluation

| Model | Configuration (K, C, P) | σ (days) | Test mIoU, mean ± SD (%) | OA (%) | GFLOPs per patch |
|---|---|---:|---:|---:|---:|
| U-TAE | — | — | 63.66 ± 0.97 | 83.56 | 140.49 |
| U-TAE-E+ | — | — | 65.94 ± 1.36 | 84.24 | 140.49 |
| U-ESTAE-Light | (6, 16, 32) | 60 | 61.96 ± 1.17 | 83.14 | 5.07 |
| U-ESTAE-Medium | (12, 24, 64) | 60 | 64.53 ± 1.20 | 83.88 | 7.50 |
| U-ESTAE-High | (24, 24, 64) | 30 | 65.13 ± 1.28 | 84.14 | 10.05 |

K is the number of temporal windows, C is the number of shallow feature channels, σ is the window standard deviation in days, and P is the projection width. Light, Medium, and High use E1, 20% temporal dropout, and spatial flips. Five-fold results give equal weight to each held-out fold. SD is the sample standard deviation. Timing columns in the CSV give training and validation separately. GFLOPs use the same 46-date, 128 × 128 input and operator counting convention across models.

The [model table and checkpoint links](../../README.md#five-fold-checkpoints) give the CLI identifiers and the five weights for each paper model.

- [100-epoch results workbook](PASTIS_100_epoch_results.xlsx)
- [Five-fold summaries for 23 configurations](pastis_five_fold.csv)
- [115 held-out fold records](pastis_five_fold_per_fold.csv)

The archive includes the original U-ESTAE (32, 32, 32) with σ = 22.5 days and a five-fold test mIoU of 61.57 ± 1.27%.

## PASTIS missing-date evaluation

All configurations use the same date masks for each tile and repeat. The complete sequence is evaluated once per test fold. Each 10%–90% missing-date level is evaluated ten times per fold. The evaluation first averages across the five folds and then across repeats. The per-class curves cover enhanced U-TAE and U-ESTAE Light, Medium, and High.

- [Overall mIoU and decline for five models](pastis_missing_dates/overall_curves.csv)
- [Per-class IoU and decline for four models](pastis_missing_dates/per_class_curves.csv)
- [Date masks, checkpoint hashes, and per-fold results](pastis_missing_dates/protocol_and_runs.json)

## Ten-region external evaluation

Each model averages the class probabilities from its own five checkpoints. The paired comparison uses the same 618 labelled patches in both conditions. The restored condition uses the previously downloaded scenes and reinstates observations removed solely by the patch-level cloud filter. It uses the same radiometric calibration and valid coverage rule.

| Model | Cloud-filtered mIoU (%) | Restored mIoU (%) | Change (pp) |
|---|---:|---:|---:|
| U-TAE (original) | 57.21 | 57.35 | +0.14 |
| U-TAE (enhanced) | 59.53 | 59.38 | −0.15 |
| U-ESTAE Light | 56.31 | 56.41 | +0.11 |
| U-ESTAE Medium | 58.33 | 59.03 | +0.69 |
| U-ESTAE High | 60.76 | 60.57 | −0.19 |

The cloud-filtered ≥16-date cohort has 618 patches across ten regions. The cloud-filtered ≥24-date subset has 484 patches across nine regions. The paired comparison always uses the 618-patch cohort. All-region mIoU is computed from pooled confusion counts. Changes use unrounded scores. [Dataset and evaluation guide](../../external_test/README.md)

- [Paired ensemble metrics for all ten regions and the pooled cohort](external_ten_regions/paired_ensemble_comparison.csv)
- [Cloud-filtered results, including per-fold scores, class IoU, and confusion counts](external_ten_regions/filtered_results.json)
- [Cloud-restored results, including per-fold scores, class IoU, and confusion counts](external_ten_regions/cloud_restored_results.json)
- [Per-date, per-band radiometric coefficients](external_ten_regions/calibration.json)

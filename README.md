# Balancing Accuracy and Computational Efficiency in Satellite Time-Series Crop Mapping

This repository contains the U-ESTAE architecture, the original and enhanced U-TAE recipes, and 115 inference checkpoints for 23 completed 100-epoch PASTIS five-fold configurations.

## Latest results

The [results archive](results/latest/README.md) contains the [100-epoch workbook](results/latest/PASTIS_100_epoch_results.xlsx), [23 five-fold configurations](results/latest/pastis_five_fold.csv), [PASTIS missing-date curves](results/latest/pastis_missing_dates/overall_curves.csv), and the [paired ten-region external comparison](results/latest/external_ten_regions/paired_ensemble_comparison.csv).

## Five-fold checkpoints

The report uses `(K, C, P)` in model names. K is the number of temporal windows, C is the number of shallow feature channels, P is the projection width, and σ is the Gaussian window standard deviation in days. E+ combines boundary-weighted cross-entropy (E1), 20% temporal dropout (TD20), and spatial flipping.

| Model in the report | (K, C, P) | σ (days) | Aggregated channels 2KC | Checkpoint model ID | Five-fold weights |
|---|---:|---:|---:|---|---|
| U-TAE | — | — | — | `utae_cosine60` | [Folds 1–5](weights/five_fold/utae_cosine60/) |
| U-TAE-E+ | — | — | — | `utae_enhanced_flip_cosine40` | [Folds 1–5](weights/five_fold/utae_enhanced_flip_cosine40/) |
| U-ESTAE-Light | (6, 16, 32) | 60 | 192 | `u_estae_6x16_flip_cosine` | [Folds 1–5](weights/five_fold/u_estae_6x16_flip_cosine/) |
| U-ESTAE-Medium | (12, 24, 64) | 60 | 576 | `u_estae_12x24_sigma60_proj64` | [Folds 1–5](weights/five_fold/u_estae_12x24_sigma60_proj64/) |
| U-ESTAE-High | (24, 24, 64) | 30 | 1,152 | `u_estae_pro_24x24_sigma30_proj64` | [Folds 1–5](weights/five_fold/u_estae_pro_24x24_sigma30_proj64/) |

Light, Medium, and High all use E+. Each `fold_N.pt` stores the CPU inference state dictionary and the epoch selected by validation mIoU for test fold N. The validation fold is the preceding fold, with fold 5 preceding fold 1. The other three folds are used for training.

- [Checkpoint manifest and per-fold metrics](results/five_fold_checkpoints.json)
- [Five-fold confusion matrices](results/pastis_confusion_matrices.json)
- [Single-fold U-ESTAE ablations](results/uestae_ablations.json)

The results average the five held-out folds with equal weight. Typical train and validation times use the central 50% of each phase's measured durations. Latency is the mean across folds of the median of 30 synchronized BF16 forward passes after 5 warm-ups. FLOPs and latency use one 46-date, 128 × 128 patch. The unified FLOP counts include convolution, fused attention, and supported operators counted once, with two FLOPs per multiply–accumulate.

## U-ESTAE components

1. A pointwise convolution and GELU project the 10 input bands to C features per date.
2. A depthwise convolution, GELU, and pointwise convolution score each date for K Gaussian windows. The joint date and content scores pass through a masked temporal softmax.
3. Each window contributes a weighted feature mean (State) and a regularized weighted linear slope (Trend). A pointwise convolution, eight-group normalization, and ReLU project the 2KC summary channels to P. One 2D U-Net with encoder widths 32, 64, 96, and 128 produces class scores. [Model code](code/reference_model.py)
4. E1 triples the loss weight for valid pixels within one pixel of a reference semantic boundary. GPU temporal dropout masks each valid date with probability 0.2 and retains at least one date. The model samples a horizontal flip, vertical flip, both, or neither on projected features and applies the inverse to its logits. [Boundary loss](code/boundaries.py) and [training code](code/experiment.py)

Dates are measured from September 1, 2018. The K window centers are evenly spaced from day 16 to day 421. Trend regression uses a 365-day scale and a ridge coefficient of 0.001.

## Setup

Install PyTorch 2.8 with the build appropriate for your CPU or CUDA environment, plus NumPy. Obtain [PASTIS](https://github.com/VSainteuf/pastis-benchmark) separately. Its root must contain `metadata.geojson`, `NORM_S2_patch.json`, `DATA_S2/`, and `ANNOTATIONS/`. From this repository's root, set the dataset location. In PowerShell:

```powershell
$env:PASTIS_ROOT = "D:/datasets/PASTIS"
```

On Linux, run `export PASTIS_ROOT=/path/to/PASTIS`.

## Inference

Predict a held-out PASTIS patch. The script selects the appropriate checkpoint from the patch's fold and writes a 128 × 128 `uint8` class-index mask. `--device cpu` is available.

```bash
python code/predict_cv.py --model u_estae_pro_24x24_sigma30_proj64 --patch 40173 --output runs/high_40173.npy
python code/predict_cv.py --model u_estae_12x24_sigma60_proj64 --patch 40173 --output runs/medium_40173.npy
python code/predict_cv.py --model utae_cosine60 --patch 40173 --output runs/utae_cosine_40173.npy
python code/predict_cv.py --model utae_enhanced_flip_cosine40 --patch 40173 --output runs/utae_enhanced_40173.npy
```

For an external sequence, pass an `.npz` containing `s2` with shape `(T, 10, 128, 128)` and `dates` with `T` ISO `YYYY-MM-DD` strings in chronological order. Use the PASTIS reflectance scale and the band order B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12. For a patch with bottom or right padding, optionally include `valid_shape` as `[height, width]`. The script normalizes each member using its training folds' statistics, averages the five probability maps, and returns the class with the highest mean probability. Prepare and align external imagery before passing it to this entry point.

```bash
python code/predict_cv.py --model u_estae_pro_24x24_sigma30_proj64 --sequence inputs/patch.npz --output runs/ensemble.npy
```

## Training

The main training schedule in Section 4.5 of the report uses Adam for 100 epochs with a batch size of 2. The learning rate stays at 0.001 through epoch 60, then follows cosine decay from epoch 61 to 0.0001 at epoch 100. The [checkpoint manifest](results/five_fold_checkpoints.json) gives the recorded training settings for each released checkpoint set. The portable trainer uses bounded prefetch and requires a CUDA GPU with BF16 support. Reported timings use the original training pipeline on an NVIDIA GeForce RTX 5080.

Use `utae_cosine40` to train original U-TAE with the epoch-61 schedule. Its `current_training_recipe` in the manifest specifies the schedule for new runs. The `recipe` entry records the training settings of the released baseline checkpoints.

```bash
python code/train_cv.py --model utae_cosine40 --test-fold 1
python code/train_cv.py --model u_estae_pro_24x24_sigma30_proj64 --test-fold 1
python code/train_cv.py --model u_estae_12x24_sigma60_proj64 --test-fold 1
python code/train_cv.py --model utae_enhanced_flip_cosine40 --test-fold 5
python code/train_cv.py --model u_estae_e0_cosine40 --test-fold 1
```

Outputs go to `runs/five_fold/<model>/fold_<N>/` by default. An existing `last.pt` resumes the same configuration. Use separate output directories for concurrent runs. Class 0 is background, classes 1–18 are crop types, and class 19 is void. The main PASTIS mIoU convention removes the void row and column and averages the classes with nonzero union. The evaluation code also reports metrics with only the void target row excluded.

Cosine configurations validate from epoch 51. The published 12×24 final run validated every epoch for test fold 5, and the training entry point preserves that default for its historical configuration. Use `--validation-start` to change the validation schedule explicitly.

## Missing-observation evaluation on PASTIS

U-TAE, U-TAE-E+, Light, Medium, and High share the [same per-tile date masks](results/latest/pastis_missing_dates/protocol_and_runs.json). The complete sequence is evaluated once per held-out fold. Each 10%–90% missing-observation level is repeated ten times per fold. The [overall curves](results/latest/pastis_missing_dates/overall_curves.csv) cover five models. The [per-class curves](results/latest/pastis_missing_dates/per_class_curves.csv) cover U-TAE-E+ and the three U-ESTAE configurations. The evaluation records macro IoU on classes 0–18 after masking void targets. The entry point resumes from its output JSON and uses CUDA with BF16 support.

```bash
python code/evaluate_outages.py --model u_estae_pro_24x24_sigma30_proj64 --per-class --output runs/high_missing_dates.json
```

## Ten-region external evaluation

The five models compare quality-filtered sequences with all available candidate observations on the same 618 patches. Each model averages pixel class probabilities from its own five fold checkpoints. The all-region score uses pooled confusion counts. Boundary F1 uses a 1-pixel tolerance. Boundary and interior error rates use the reference boundary band within 2 pixels and its complement.

Use a prepared manifest containing `patches` with region, file, dates, and unpadded shape. NPZ files contain `s2`, `dates`, `bands`, and the audited `labels`. The manifest can also point to a separate `audited_label_file`. The evaluator uses the [ten-region radiometric coefficients](results/latest/external_ten_regions/calibration.json) and the PASTIS normalization statistics.

```bash
python code/evaluate_external.py --model u_estae_pro_24x24_sigma30_proj64 --manifest external_restored/manifest.json --output runs/high_external.json
```

See the [paired ten-region results](results/latest/external_ten_regions/paired_ensemble_comparison.csv) and the [historical Beauce and Angers missing-date results](results/temporal_dropout/external_summary.json).

## Earlier single-fold files

The original `code/predict.py`, `code/train_boundary.py`, and their two checkpoints remain available. Those files refer to the earlier single-fold comparison and are described in [results/checkpoints.json](results/checkpoints.json).

## Data and attribution

Download the PASTIS benchmark from [Zenodo](https://doi.org/10.5281/zenodo.5012942). The [external test dataset release](https://github.com/xiaoyuyuyu114514/Balancing-Accuracy-and-Computational-Efficiency-in-Satellite-Time-Series-Crop-Mapping/releases/tag/external-test-v1.0) contains the 162 Beauce and Angers patches, audited labels, and checksums. The [external dataset guide](external_test/README.md) documents its preparation. The [results archive](results/latest/README.md) also covers all ten external regions.

The U-TAE implementation is derived from [utae-paps](https://github.com/VSainteuf/utae-paps), with its MIT license in [`code/src/LICENSE`](code/src/LICENSE). The optional earlier Lovász variants use [LovaszSoftmax](https://github.com/bermanmaxim/LovaszSoftmax), with its license in [`code/LOVASZ_LICENSE`](code/LOVASZ_LICENSE).

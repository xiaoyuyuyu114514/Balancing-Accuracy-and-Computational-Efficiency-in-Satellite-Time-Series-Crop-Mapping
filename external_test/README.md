# Ten-region external test set

The dataset contains 618 georeferenced 128 × 128 Sentinel-2 time-series patches from ten regions in France. Each patch pairs 2018–2019 Level-2A observations at 10 m resolution with an audited crop-type mask based on the 2019 French Registre Parcellaire Graphique (RPG). Classes follow PASTIS.

## Files

Download the ten regional ZIP archives and three shared files from the [dataset release](https://github.com/xiaoyuyuyu114514/Balancing-Accuracy-and-Computational-Efficiency-in-Satellite-Time-Series-Crop-Mapping/releases/tag/external-ten-regions-v1.0). Verify the downloads with `sha256sum -c SHA256SUMS.txt` before extracting. Extract all archives into one directory and place `manifest.json` and `calibration.json` next to `patches/`. To evaluate only one region, extract its archive, use its `manifest-<region>.json`, and supply the shared calibration file.

| Path | Contents |
|---|---|
| `patches/*.npz` | Raw `s2` arrays with shape `(T, 10, 128, 128)`, the final `labels` masks with shape `(128, 128)`, ISO `dates`, `bands`, `crs`, and affine `transform`. Load with `np.load(path, allow_pickle=False)`. |
| `manifest.json` | The shared patch list, unpadded pixel dimensions, observation dates, earlier screened dates, and scene IDs. |
| `manifest-<region>.json` | Regional subset of the shared manifest, included inside each ZIP. |
| `calibration.json` | PASTIS-scale reflectance coefficients by region, date, and band. |
| `SHA256SUMS.txt` | SHA-256 checksums for the ten ZIPs and the two shared JSON files. |

Band order is B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12. Calibration applies `s2 * multiplier + additive_offset` per date and band. Label IDs are 0 for background, 1–18 for crop types, and 19 for void, including padded pixels. The released NPZ masks are ready for scoring.

## Evaluation

The paired comparison uses the same 618 patches and masks in both conditions. By default, the evaluator uses all 46–50 archived observations per patch that meet the 99% valid coverage rule. The archived candidate scenes retain the original cloud-based acquisition selection. No additional patch-level cloud filter or pixel-level cloud mask is applied in this condition. The `previous_dates` list identifies the observations retained by the earlier patch-level screen of at most 30% cloud or shadow pixels. With `--quality-filtered --minimum-dates 16`, the evaluator uses the earlier screened dates for all 618 patches. With a threshold of 24 it selects the corresponding 484-patch subset.

Set `PASTIS_ROOT` as in the [main README](../README.md#setup) so inference can load `NORM_S2_patch.json`. Use the [checkpoint table](../README.md#five-fold-checkpoints) to choose a model ID. The paired evaluation commands and results are linked from the [ten-region evaluation section](../README.md#ten-region-external-evaluation).

## Data sources and terms

- Contains modified Copernicus Sentinel data 2018–2019. Sentinel-2 Level-2A imagery was obtained through Element 84 Earth Search and resampled to 10 m. [Earth Search catalogue](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a) · [Copernicus Sentinel data terms](https://cds.climate.copernicus.eu/licences/ec-sentinel)
- Labels derive from 2019 RPG v2 parcels produced by Agence de services et de paiement (ASP) and distributed by Institut national de l’information géographique et forestière (IGN). The labels were clipped, rasterized, audited, and mapped to PASTIS class IDs. [RPG catalogue](https://cartes.gouv.fr/rechercher-une-donnee/dataset/IGNF_RPG) · [Etalab Open Licence 2.0](https://www.data.gouv.fr/pages/legal/licences/etalab-2-0) · [PASTIS benchmark](https://doi.org/10.5281/zenodo.5012942)

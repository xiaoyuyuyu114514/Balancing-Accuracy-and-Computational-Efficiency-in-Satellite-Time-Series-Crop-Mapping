# License and attribution

The repository's original software is licensed under the [MIT License](LICENSE).

| Component | Files | License |
|---|---|---|
| U-TAE / utae-paps by VSainteuf | `code/src/` | [Upstream MIT notice](code/src/LICENSE) |
| Lovász-Softmax by Maxim Berman | `code/lovasz_official.py` | [Upstream MIT notice](code/LOVASZ_LICENSE) |

Third-party dependencies are distributed under their own licenses. Dataset permissions follow their respective data sources.

- PASTIS benchmark, including its Sentinel-2 sequences and annotations. [Zenodo dataset and CC BY 4.0 terms](https://zenodo.org/records/5012942)
- External imagery contains modified Copernicus Sentinel data 2018–2019, obtained through Element 84 Earth Search and resampled to 10 m. [Copernicus Sentinel terms](https://cds.climate.copernicus.eu/licences/ec-sentinel)
- External labels derive from 2019 RPG v2 parcels produced by ASP and distributed by IGN. The labels are clipped, rasterized, and mapped to PASTIS class IDs. [RPG dataset](https://cartes.gouv.fr/rechercher-une-donnee/dataset/IGNF_RPG) · [Etalab Open Licence 2.0](https://www.data.gouv.fr/pages/legal/licences/etalab-2-0)

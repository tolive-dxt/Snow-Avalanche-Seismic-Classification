# Snow avalanche seismic classification

Code, trained weights and aggregate results for [*Uncertainty assessment for deep learning classification of snow avalanche seismic signals*](https://doi.org/10.1016/j.enggeo.2026.109286), published in *Engineering Geology*.

**Data access**  
Access to raw seismic records, waveform segments, sample-level features derived from the waveforms and individual window predictions requires prior approval from the corresponding author. This repository and its release exclude those materials, including the 59-feature sample table.

## Check the reported results

Use Python 3.11 or later in the source directory. These checks use only the standard library and the three aggregate tables in [results](results/).

```sh
python scripts/verify_archive.py
python scripts/reproduce_metrics.py
```

| Quantity | Result |
| --- | ---: |
| OAON-CNNonly mean test accuracy across four runs | 67.96% |
| Four-model ensemble test accuracy | 68.02% |
| Four-model ensemble expected calibration error | 0.1714 |
| Pooled Monte Carlo dropout expected calibration error | 0.1675 |

The test set contains 1,124 avalanche and 1,124 noise windows. Each run is scored separately before averaging. The ensemble is scored once after averaging the four probability vectors.

## Download trained models

Download **model_weights_v1.0.0.zip** and its SHA-256 checksum from [Release v1.0.0](https://github.com/tolive-dxt/Snow-Avalanche-Seismic-Classification/releases/tag/v1.0.0). The automatic source downloads contain the code and aggregate tables. Extract the weights into a separate directory named `weights_release` and run the following command from the source directory.

```sh
python scripts/verify_archive.py weights_release --strict
```

The archive contains 24 waveform-network checkpoints and eight autoencoder checkpoints. The fitted random forests were not retained.

## Navigate the study

- [Model definitions](src/models/) and [model names](config/model_names.json) identify the architectures and checkpoint directories.
- [Methods](methods/) covers preprocessing, training, feature extraction and uncertainty analysis. These scripts require separately authorized inputs.
- [Study settings](config/study_settings.json) and [training environment](config/training_environment_reported.json) record the experimental conditions.
- [Reproducibility notes](docs/REPRODUCIBILITY.md) explain metric calculations, weight loading and the limits of the public materials.
- [Rights and attribution](docs/RIGHTS.md) describes the original materials and third-party benchmark. See [CITATION.cff](CITATION.cff) for the authors and article citation.


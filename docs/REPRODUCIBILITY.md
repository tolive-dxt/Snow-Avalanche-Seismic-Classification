# Reproducing the reported metrics

## Classification and calibration

Run `python scripts/reproduce_metrics.py` from the source directory. Avalanche is the positive class. Each row of [model_confusion_counts.csv](../results/model_confusion_counts.csv) summarizes a complete run and split. The script reports unweighted means of the four test scores for each model. Validation counts for SAE+RF and TAE+RF are recorded separately. [Ensemble counts](../results/ensemble_confusion_counts.csv) summarize the classification obtained by averaging probabilities across four OAON-CNNonly models.

[Calibration bins](../results/calibration_bins.csv) use ten equal-width intervals. Bin `k` starts at `k/10` and excludes its upper edge, except that the final bin includes 1. Each row gives a count, the number of observed avalanches and the sum of predicted avalanche probabilities rounded to seven decimal places. Sum the absolute differences between the probability sum and the avalanche count across bins and divide by the total count to obtain expected calibration error.

The ensemble contributes 2,248 predictions. Monte Carlo dropout contributes four predictions for each of the same 2,248 windows, each averaged over 32 stochastic passes. Its pooled error uses 8,992 model–window pairs. These pairs share the same test set.

## Loading the weights

Extract `model_weights_v1.0.0.zip` into `weights_release` and verify it as described in the [README](../README.md). The following check loads one model on a CPU without any seismic input. Run it from the source directory with PyTorch 2.7.1.

```python
from pathlib import Path
import torch
from src.models.cnn_only import WaveCNN2D_CNN

folder = Path("weights_release/models/weights/cnn_only")
checkpoint = folder / "ANN-CNN-Only-OAON_best_model_0.pth"
network = WaveCNN2D_CNN()
network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
network.eval()
```

| Weight folder | Architecture or experiment |
| --- | --- |
| `oaon` | Full OAON |
| `remove_attention` | OAON without attention |
| `remove_lstm` | OAON without LSTM |
| `remove_attention_lstm` | OAON without attention and LSTM |
| `cnn_only` | OAON-CNNonly |
| `cnn_only_add` | Same architecture trained with the expanded avalanche class |
| `sae` and `tae` | Spectral and temporal autoencoders from the [adapted benchmark](../third_party/simeon_benchmark/train_origin.py) |

Each folder holds four checkpoints. For the waveform networks, suffixes 0–3 correspond to runs 1–4. The two autoencoder groups use noise groups 1–4 and store parameters under `state_dict` alongside the model name, group and hyperparameters. The release stores tensors on the CPU with their original values and dtypes.

## Limits and authorized local use

The public tables support the calculations above. They cannot reconstruct individual predictions, ranked uncertainty curves, window-level features or the training set. Repeating the original experiments requires prior approval from the corresponding author for access to restricted data. The fitted random forests for the two benchmark classifiers were not retained.

The waveform models were trained in batches of 16. The Monte Carlo dropout test loader used batches of 32 in a fixed order. Only the dropout layer after the 384-unit fully connected layer was active during stochastic inference. The benchmark autoencoders used their own settings in `train_origin.py`.

For authorized work, keep inputs and generated outputs outside the repository. Set `AVALANCHE_DATA_ROOT` to a local research directory for the scripts that use it. Check the path settings of individual scripts before use. The ensemble and dropout scripts expect the `models/weights/cnn_only` folder under the source root. Copy only that folder from the extracted weights if needed. `uncertainty_analysis.py` reads `EnsembleResults` and `MCDropoutResults` under the local research directory.

The requirements files cover the corresponding study workflows. See the [training environment](../config/training_environment_reported.json) and [external descriptor dependencies](RIGHTS.md). The third-party benchmark has its own requirements. Its original example splits refer to the upstream study.


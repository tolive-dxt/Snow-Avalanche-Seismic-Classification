# Changes in this deposit

The supplied benchmark is retained under its existing GPL-3.0 license. This curated copy omits visualization routines and their call sites: reconstruction panels, latent-space displays, confusion-matrix graphics, expert-score plots and ROC/precision-recall graphics. Classification reports, saved numerical predictions, threshold calculations and model computations remain.

`validate_autoencoder` retains its five-item return interface, with `None` in the former plotter position. The original diagnostic NumPy random draw is retained to avoid shifting the training random-number sequence. No training or inference results have been regenerated as part of packaging.

The benchmark packaging changes were made on 2026-11-24. No fitted random-forest objects were present in the retained experiment outputs.

On 2026-12-18, the documentation in `train_origin.py` was updated to describe the 200-point FFT used by the configured SAE run, the generated model report and the 2025 journal publication. No computation was changed.

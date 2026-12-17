"""Reproduce classification scores and calibration error using only aggregate counts."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def scores(row):
    tn, fp, fn, tp = (int(row[key]) for key in ("TN", "FP", "FN", "TP"))
    if tn + fp != 1124 or fn + tp != 1124:
        raise ValueError("Unexpected class counts for the balanced test set")
    return ((tn + tp) / (tn + fp + fn + tp), tp / (tp + fp),
            tp / (tp + fn), 2 * tp / (2 * tp + fp + fn))


def report(name, runs):
    metrics = [mean(col) for col in zip(*runs)]
    print(f"{name:<30}" + "".join(f"{value:>12.2%}" for value in metrics))


def main():
    models = defaultdict(dict)
    for row in rows("model_confusion_counts.csv"):
        if row["split"] == "test":
            models[row["model"]][int(row["run"])] = scores(row)
    if len(models) != 7 or any(set(runs) != {1, 2, 3, 4} for runs in models.values()):
        raise ValueError("Expected four runs for each of seven models")
    print(f"{'Model':<30}{'Accuracy':>12}{'Precision':>12}{'Recall':>12}{'F1':>12}")
    for name, runs in models.items():
        report(name, runs.values())
    ensemble, = rows("ensemble_confusion_counts.csv")
    report("OAON-CNNonly ensemble", [scores(ensemble)])

    bins = rows("calibration_bins.csv")
    for name, expected in [("ensemble", 2248), ("mc_dropout_pooled", 8992)]:
        group = [row for row in bins if row["method"] == name]
        n = sum(int(row["count"]) for row in group)
        if n != expected or sorted(int(row["bin"]) for row in group) != list(range(10)):
            raise ValueError(f"Check the calibration bins for {name}")
        # Bin count times the absolute difference between mean probability and frequency.
        error = sum(abs(float(row["probability_sum"]) - int(row["avalanche_count"]))
                    for row in group) / n
        print(f"{name} ECE = {error:.4f} (n = {n:,})")


if __name__ == "__main__":
    main()

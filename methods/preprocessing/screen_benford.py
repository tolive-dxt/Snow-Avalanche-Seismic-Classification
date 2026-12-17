"""Screen 100 Hz avalanche candidate segments. Inputs are read-only."""
import argparse
from collections import Counter
import csv
from datetime import time, timedelta
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = json.loads((ROOT / "config/study_settings.json").read_text(encoding="utf-8"))
RATE = SETTINGS["sampling_rate_hz"]
SIZE = SETTINGS["screening_window_samples"]
LIMIT = SETTINGS["amplitude_threshold_counts"]
CUTOFF = SETTINGS["benford_threshold"]
BEGIN = time.fromisoformat(SETTINGS["excluded_utc_start"])
END = time.fromisoformat(SETTINGS["excluded_utc_end"])
BENFORD = np.log10(1.0 + 1.0 / np.arange(1, 10))
FIELDS = ("source_file", "start_sample", "starttime", "endtime", "n_above",
          "fitness", "excluded_benford", "excluded_utc", "retained")


def fitness(samples):
    """Use only amplitudes strictly above LIMIT. The study clipped low fits at -1."""
    amplitudes = np.abs(np.asarray(samples, dtype=np.float64))
    if not np.isfinite(amplitudes).all():
        raise ValueError("Non-finite input amplitude")
    values = amplitudes[amplitudes > LIMIT]
    n = len(values)
    if not n:
        return 0, -1.0
    digits = np.floor(values / np.power(10.0, np.floor(np.log10(values)))).astype(int)
    if not np.all((digits >= 1) & (digits <= 9)):
        raise ValueError("Unexpected leading digit")
    counts = np.bincount(digits, minlength=10)[1:]
    expected = n * BENFORD
    score = 1.0 - np.sqrt(np.sum((counts - expected) ** 2 / (expected * n)))
    return n, max(-1.0, float(score))


def windows(name, data, start_utc):
    """One trace per segment. Ignore incomplete trailing windows at file boundaries."""
    for offset in range(0, len(data) - SIZE + 1, SIZE):
        n, score = fitness(data[offset:offset + SIZE])
        start = start_utc + timedelta(seconds=offset / RATE)
        end = start + timedelta(seconds=SIZE / RATE)
        by_time = BEGIN <= start.time() <= END
        by_score = score < CUTOFF
        yield (name, offset, start.strftime("%Y-%m-%d %H:%M:%S.%f")[:-4],
               end.strftime("%Y-%m-%d %H:%M:%S.%f")[:-4],
               n, score, int(by_score), int(by_time), int(not (by_time or by_score)))


def screen(folder, output):
    from obspy import read
    files = sorted(folder.glob("*.pri0"))
    if not files:
        raise FileNotFoundError(f"No .pri0 segments in {folder}")
    counts = Counter()
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for path in files:
            trace = read(str(path))[0]
            if not np.isclose(trace.stats.sampling_rate, RATE, rtol=0, atol=1e-5):
                raise ValueError(f"{path.name} must be sampled at {RATE} Hz")
            for row in windows(path.name, trace.data, trace.stats.starttime.datetime):
                writer.writerow(row)
                counts[("retained", "utc_only", "benford_only", "both")[2*row[-3] + row[-2]]] += 1
    print(json.dumps(dict(counts, total=sum(counts.values())), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing candidate .pri0 files")
    parser.add_argument("output", type=Path, help="New CSV file, including rejected windows")
    args = parser.parse_args()
    screen(args.folder, args.output)

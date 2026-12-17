"""Filter copies of .pri0 segments into a new, separate directory."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "config/study_settings.json").read_text(encoding="utf-8"))
FOLDERS = ("avalanche", "avalanche-precise", "avalanche-precise-complement", "noise")


def filter_copies(source, destination):
    source = Path(source).resolve(strict=True)
    destination = Path(destination).resolve()
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("Input and output trees must be separate")
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    files = [f for name in FOLDERS for f in sorted((source / name).glob("*.pri0"))]
    if not files:
        raise FileNotFoundError(f"No .pri0 files in the expected subdirectories of {source}")
    from obspy import read
    low, high = CONFIG["filter_bandpass_hz"]
    destination.mkdir(parents=True, exist_ok=False)
    for path in files:
        stream = read(str(path))
        for trace in stream:
            trace.filter("bandpass", freqmin=low, freqmax=high,
                         corners=CONFIG["filter_corners"], zerophase=CONFIG["filter_zerophase"])
        target = destination / (path.parent.name + "-filter") / path.name
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as out:
            stream.write(out, format=stream[0].stats._format)
    return len(files)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Parent directory of the segment groups")
    cli.add_argument("destination", type=Path, help="New directory outside the input tree")
    args = cli.parse_args()
    print(f"Filtered {filter_copies(args.source, args.destination)} files")

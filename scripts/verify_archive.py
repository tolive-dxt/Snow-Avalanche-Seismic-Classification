"""Verify file sizes and SHA-256 digests in the source tree or an extracted weights archive."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify(root, strict=False):
    ROOT = root.resolve()
    errors, listed = [], set()
    with (ROOT / "manifest.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["path"]
            file = (ROOT / name).resolve()
            if not file.is_relative_to(ROOT) or file.relative_to(ROOT).as_posix() != name:
                raise ValueError(f"Invalid archive path: {name}")
            if name in listed or name == "manifest.csv":
                raise ValueError(f"Invalid manifest entry: {name}")
            listed.add(name)
            if not file.is_file():
                errors.append(f"Missing: {name}")
                continue
            if file.stat().st_size != int(row["bytes"]):
                errors.append(f"Size mismatch: {name}")
                continue
            with file.open("rb") as data:
                if hashlib.file_digest(data, "sha256").hexdigest() != row["sha256"]:
                    errors.append(f"SHA-256 mismatch: {name}")
    if not listed:
        errors.append("Empty manifest")
    if strict:
        found = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.relative_to(ROOT).parts}
        errors.extend(f"Unlisted: {name}" for name in sorted(found - listed - {"manifest.csv"}))
    if errors:
        sys.exit("\n".join(errors))
    print(f"Verified sizes and SHA-256 for {len(listed)} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Reject unlisted files as well")
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args()
    verify(args.directory, args.strict)

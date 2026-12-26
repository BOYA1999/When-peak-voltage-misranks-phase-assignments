"""Verify Ausgrid CSVs offline against sources.json using the Python standard library."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def check_file(path, spec, strict=False):
    data = path.read_bytes()
    # Preserve every row and byte except line endings, just as prepare.py does.
    lines = data.splitlines()
    digest = hashlib.sha256(b"\n".join(lines)).hexdigest()
    rows = len(lines) - 2
    if digest != spec["normalized_sha256"] or rows != spec["raw_rows_excluding_title_header"]:
        raise ValueError(
            f"got {rows} data rows and normalized SHA-256 {digest}, "
            f"expected {spec['raw_rows_excluding_title_header']} and {spec['normalized_sha256']}"
        )
    raw_digest = hashlib.sha256(data).hexdigest()
    exact = [item["repository"] for item in spec["mirrors"]
             if item["sha256"] == raw_digest and item["size"] == len(data)]
    if strict and not exact:
        raise ValueError(f"normalized content matches but raw SHA-256 {raw_digest} is unlisted")
    label = "byte match with " + ", ".join(exact) if exact else "line endings normalized"
    return f"OK  {path}  {rows} data rows  {digest}  ({label})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", metavar="FOLDER",
                        help="folder(s) containing 2010.csv, 2011.csv and 2012.csv")
    parser.add_argument("--strict", action="store_true",
                        help="also require an exact original mirror SHA-256 and byte count")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))
    failed = False
    for name, spec in manifest["files"].items():
        try:
            paths = [folder / name for folder in args.folders if (folder / name).is_file()]
            if not paths:
                raise ValueError("file missing from the supplied folder(s)")
            if len(paths) > 1:
                raise ValueError("multiple copies found, supply a single copy of each year")
            print(check_file(paths[0], spec, args.strict))
        except (OSError, ValueError) as exc:
            print(f"FAIL  {name}  {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

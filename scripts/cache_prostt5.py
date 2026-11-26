"""Prepare ProstT5 residue states, optionally reusing a previous feature bank."""

import argparse
from pathlib import Path

from enz2prop.prostt5 import encode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--specs", nargs="+", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    encode(**vars(args))

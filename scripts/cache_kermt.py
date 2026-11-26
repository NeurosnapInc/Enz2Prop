"""Prepare frozen NV-KERMT-70M-v2 atom states on the execution host."""

import argparse
from pathlib import Path

from enz2prop.cache_atoms import prepare as prepare_atoms


def prepare(manifests, weights, output, *, device="cuda"):
    prepare_atoms("kermt", manifests, weights, output, device=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifests", "weights", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", default="cuda")
    prepare(**vars(parser.parse_args()))

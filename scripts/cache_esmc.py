"""Prepare the frozen ESMC-600M residue bank and matched endpoint manifests."""

import argparse
from pathlib import Path

from enz2prop.cache_proteins import prepare as prepare_proteins


def prepare(manifests, encoder, output, *, device="cuda"):
    prepare_proteins("esmc_600m", manifests, encoder, output, device=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifests", "encoder", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", default="cuda")
    prepare(**vars(parser.parse_args()))

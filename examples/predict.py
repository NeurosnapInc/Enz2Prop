"""Run on the machine containing the manifest and verified feature cache."""

import argparse
import json

from enz2prop import Predictor
from enz2prop.data import Dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("dataset")
    parser.add_argument("pairs", help="JSON rows containing sequence_sha256 and graph_key")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--endpoints", nargs="+", default=["km", "kcat", "kcat_over_km"])
    args = parser.parse_args()
    with open(args.pairs) as handle:
        pairs = json.load(handle)
    predictor = Predictor.from_manifest(args.manifest, device=args.device)
    print(
        json.dumps(predictor.predict(pairs, data=Dataset(args.dataset), endpoints=args.endpoints))
    )


if __name__ == "__main__":
    main()

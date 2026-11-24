"""Checkpoint-only prediction for the three-seed recursive enzyme kinetics model."""

import argparse
import json
from pathlib import Path

import torch
from .fragment_tree import decompose, forest_batch
from .joint_inference import JointPredictor, pack_checkpoint

from .models.recursive import RecursivePredictor

ARCH = "recursive_bridge_forest_v1"
FORMAT = "enz2prop-recursive-raw-v1"


def pack_recursive(protein, atoms, members, destination):
    pack_checkpoint(
        protein, atoms, members, destination, architecture=ARCH, checkpoint_format=FORMAT
    )


class RecursiveEnsemble(JointPredictor):
    expected_format = FORMAT

    def build_head(self, member):
        return RecursivePredictor()

    @torch.inference_mode()
    def encode(self, sequence, smiles):
        batch = super().encode(sequence, smiles)
        tree = decompose(smiles)
        if batch["atoms"].shape[1] != len(tree.block):
            raise ValueError("Raw atom ordering differs from topology")
        batch.update(forest_batch([tree], len(tree.block), self.device))
        return batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sequence")
    parser.add_argument("smiles")
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    print(
        json.dumps(
            RecursiveEnsemble(a.checkpoint, a.device).predict(a.sequence, a.smiles), allow_nan=False
        )
    )

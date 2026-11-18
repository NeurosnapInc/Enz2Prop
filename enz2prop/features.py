"""Verified cached ESM2 residues and native Chemprop graphs. No encoding/downloads."""

from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from .provenance import bound_path, read_json

FEATURE_CONTRACT = {
    "encoder": "esm2_t33_650M_UR50D",
    "layer": 33,
    "width": 1280,
    "max_length": 1023,
    "dtype": "float32",
}
GRAPH_CONTRACT = {"featurizer": "chemprop2.2.1-default-v2", "atom_dim": 72, "bond_dim": 14}


class FeatureStore:
    def __init__(self, feature_lock, graphs):
        self.lock_path = Path(feature_lock)
        self.features = read_json(feature_lock)
        # Graph payload stays on the execution machine.
        self.graphs = torch.load(graphs, map_location="cpu", weights_only=True)

    @lru_cache(maxsize=128)
    def protein(self, key):
        path = bound_path(self.features[key], self.lock_path.parent)
        value = (
            torch.from_numpy(np.load(path, allow_pickle=False))
            if path.suffix == ".npy"
            else torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        )
        if (
            value.dtype != torch.float32
            or value.ndim != 2
            or value.shape[1] != 1280
            or not 0 < len(value) <= 1023
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid cached ESM2 features: {key}")
        return value

    @lru_cache(maxsize=512)
    def graph(self, key):
        from chemprop.data import MolGraph

        g = self.graphs[key]
        v, e, edges, rev = (g[n] for n in ("V", "E", "edge_index", "rev_edge_index"))
        if (
            v.ndim != 2
            or v.shape[1] != 72
            or len(v) == 0
            or e.ndim != 2
            or e.shape[1] != 14
            or edges.shape != (2, len(e))
            or rev.shape != (len(e),)
        ):
            raise ValueError(f"Invalid native graph shapes: {key}")
        if not torch.isfinite(v).all() or not torch.isfinite(e).all():
            raise ValueError(f"Nonfinite graph: {key}")
        # Native Chemprop2.2.1 emits float32 atoms and float64 bonds; batching
        # converts both to float32 exactly as in the archived D01 data path.
        if v.dtype not in (torch.float32, torch.float64) or e.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise ValueError("Graph features must be floating point")
        if edges.dtype != torch.int64 or rev.dtype != torch.int64:
            raise ValueError("Graph indices must be int64")
        if len(e):
            if edges.min() < 0 or edges.max() >= len(v) or rev.min() < 0 or rev.max() >= len(e):
                raise ValueError("Graph index out of range")
            if not torch.equal(rev[rev], torch.arange(len(e))) or not torch.equal(
                edges[:, rev], edges.flip(0)
            ):
                raise ValueError("Invalid reverse-edge mapping")
        return MolGraph(*(x.numpy() for x in (v, e, edges, rev)))

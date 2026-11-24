"""Verified cached ESM2 residues and native Chemprop graphs. No encoding/downloads."""

from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from .provenance import bound_path, read_json

from .contracts import (  # noqa: F401  (historical import paths)
    PROTEIN_CONTRACTS,
    FEATURE_CONTRACT,
    ESMC_CONTRACT,
    PROSTT5_CONTRACT,
    GRAPH_CONTRACT,
    KERMT_CONTRACT,
)


class FeatureStore:
    def __init__(self, feature_lock, graphs, width=1280):
        self.width = width
        self.lock_path = Path(feature_lock)
        self.features = read_json(feature_lock)
        # Graph payload stays on the execution machine.
        self.graphs = torch.load(graphs, map_location="cpu", weights_only=True)

    @lru_cache(maxsize=128)
    def protein(self, key):
        return self._load_protein(key)

    def _load_protein(self, key):
        path = bound_path(self.features[key], self.lock_path.parent)
        value = (
            torch.from_numpy(np.load(path, allow_pickle=False))
            if path.suffix == ".npy"
            else torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        )
        if (
            value.dtype != torch.float32
            or value.ndim != 2
            or value.shape[1] != self.width
            or not 0 < len(value) <= 1023
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid cached protein features: {key}")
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


class CachedAtomStore(FeatureStore):
    """Both banks are immutable for one member; validate each tensor once on use."""

    def __init__(self, feature_lock, graphs, width, atom_width=KERMT_CONTRACT["width"]):
        super().__init__(feature_lock, graphs, width)
        self.proteins = {}
        for key, atoms in self.graphs.items():
            if (
                atoms.dtype != torch.float32
                or atoms.ndim != 2
                or not len(atoms)
                or atoms.shape[1] != atom_width
                or not torch.isfinite(atoms).all()
            ):
                raise ValueError(f"Invalid cached atom features: {key}")

    def protein(self, key):
        if key not in self.proteins:
            self.proteins[key] = self._load_protein(key)
        return self.proteins[key]

    def preload(self, device):
        """Keep immutable views in large contiguous slabs to limit allocator fragmentation."""

        def pack(items):
            result = {}
            chunk = []
            keys = []
            nbytes = 0

            def flush():
                slab = torch.cat(chunk).to(device)
                views = slab.split([len(t) for t in chunk])
                result.update(zip(keys, views, strict=True))
                chunk.clear()
                keys.clear()

            for key, tensor in items:
                chunk.append(tensor)
                keys.append(key)
                nbytes += tensor.nbytes
                if nbytes >= 128 * 1024**2:
                    flush()
                    nbytes = 0
            if chunk:
                flush()
            return result

        self.proteins = pack((key, self._load_protein(key)) for key in self.features)
        self.graphs = pack(self.graphs.items())
        self.device = torch.device(device)

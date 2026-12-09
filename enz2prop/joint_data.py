"""Align the configured target views by pair identity, retaining missing-label masks."""

from collections import defaultdict
from pathlib import Path
import torch

from .data import Dataset, to_device, train_scaler
from .contracts import ATOM_CONTRACTS, PROTEIN_CONTRACTS


class JointDataset:
    def __init__(self, data_dir, *, model):
        self.endpoints = model.endpoints
        self.views = {ep: Dataset(Path(data_dir) / f"{ep}.json") for ep in self.endpoints}
        train_identity = {}
        index_ids = {}
        labels = defaultdict(dict)
        self.validation, self.scalers, self.contracts = {}, {}, {}
        self.feature_view = self.views[self.endpoints[0]]
        first = self.feature_view.spec
        self.release = first["dataset_id"]
        for ep, ds in self.views.items():
            if (
                ds.endpoint != ep
                or set(ds.spec["splits"]) != {"train", "val"}
                or ds.spec["dataset_id"] != self.release
                or ds.spec["graph_contract"] != ATOM_CONTRACTS[model.molecule_encoder]
                or any(
                    ds.spec[key]["sha256"] != first[key]["sha256"] for key in ("graphs", "features")
                )
                or ds.spec["features_contract"] != PROTEIN_CONTRACTS[model.protein_encoder]
            ):
                raise ValueError(f"Unexpected endpoint dataset or feature contract: {ep}")
            train, val = ds.rows("train"), ds.rows("val")
            self.scalers[ep] = train_scaler(train)
            self.contracts[ep] = {
                "train": ds.contract("train", train),
                "val": ds.contract("val", val),
            }
            self.validation[ep] = val
            for row in train:
                ident, idx = row["pair_id"], row["row_index"]
                previous = train_identity.setdefault(ident, row)
                if index_ids.setdefault(idx, ident) != ident or any(
                    previous[k] != row[k] for k in ("row_index", "sequence_sha256", "graph_key")
                ):
                    raise ValueError("Inconsistent TRAIN pair identity across endpoints")
                labels[ident][ep] = row["target"]
        # Single-task shuffles start from the endpoint manifest's original row order.
        self.train = list(train_identity.values())
        if len(self.endpoints) > 1:
            self.train.sort(key=lambda row: row["row_index"])
        self.val = self.validation[self.endpoints[0]]

        def identity(row):
            return (row["pair_id"], row["row_index"], row["sequence_sha256"], row["graph_key"])

        order = [identity(r) for r in self.val]
        if any([identity(r) for r in rows] != order for rows in self.validation.values()) or any(
            r["pair_id"] in train_identity for r in self.val
        ):
            raise ValueError("Unexpected validation order or TRAIN/validation overlap")
        # Missing measurements stay NaN. Only the observed entries are ever used in a loss.
        self.targets = torch.tensor(
            [
                [labels[r["pair_id"]].get(ep, float("nan")) for ep in self.endpoints]
                for r in self.train
            ],
            dtype=torch.float32,
        )

    def preload(self, device):
        store = self.feature_view.resident_features(device)
        for ds in self.views.values():
            ds.resident_features(device, shared=store)

    def inputs(self, rows, device):
        batch = self.feature_view.batch(rows)
        del batch["target"]
        return to_device(batch, device)

    def batch(self, indices, device):
        batch = self.inputs([self.train[int(i)] for i in indices], device)
        targets = self.targets[indices]
        indices_by_ep, scaled = {}, {}
        for col, ep in enumerate(self.endpoints):
            values = targets[:, col]
            keep = torch.where(torch.isfinite(values))[0]
            if keep.numel():
                indices_by_ep[ep] = keep.to(device)
                s = self.scalers[ep]
                scaled[ep] = (values[keep].to(device) - s["mean"]) / s["std"]
        return batch, indices_by_ep, scaled

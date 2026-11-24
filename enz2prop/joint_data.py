"""Align the three measured target views by pair identity, retaining missing-label masks."""

from collections import defaultdict
from pathlib import Path
import torch

from .config import ENDPOINTS, from_dict
from .data import Dataset, to_device, train_scaler
from .contracts import ATOM_CONTRACTS
from .features import KERMT_CONTRACT, PROTEIN_CONTRACTS
from .provenance import read_json


class JointDataset:
    def __init__(self, data_dir, baseline=None, *, model=None):
        self.views = {ep: Dataset(Path(data_dir) / f"{ep}.json") for ep in ENDPOINTS}
        frozen = read_json(Path(baseline) / "frozen.json") if baseline is not None else None
        if frozen is None and (model is None or model.name != "enz2prop"):
            raise ValueError("Supply the joint model config for these endpoint views")
        if frozen is not None and (
            frozen["status"] != "frozen"
            or frozen["seeds"] != [0, 10, 20]
            or tuple(frozen["endpoints"]) != ENDPOINTS
        ):
            raise ValueError("Expected the fixed three-seed width-256 reference")
        train_identity = {}
        index_ids = {}
        labels = defaultdict(dict)
        self.validation, self.scalers, self.contracts = {}, {}, {}
        first = self.views[ENDPOINTS[0]].spec
        self.release = frozen["dataset_id"] if frozen else first["dataset_id"]
        for ep, ds in self.views.items():
            refs = frozen["references"][ep] if frozen else None
            cfg = from_dict(refs["config"]).model if refs else model
            atoms = KERMT_CONTRACT if refs else ATOM_CONTRACTS[cfg.molecule_encoder]
            if (
                ds.endpoint != ep
                or set(ds.spec["splits"]) != {"train", "val"}
                or ds.spec["dataset_id"] != self.release
                or ds.spec["graph_contract"] != atoms
                or any(
                    ds.spec[key]["sha256"] != first[key]["sha256"] for key in ("graphs", "features")
                )
                or ds.spec["features_contract"] != PROTEIN_CONTRACTS[cfg.protein_encoder]
            ):
                raise ValueError(f"Unexpected endpoint dataset or feature contract: {ep}")
            train, val = ds.rows("train"), ds.rows("val")
            if refs and (cfg.interaction_width != 256 or cfg.name != "kermt_cached"):
                raise ValueError("Reference architecture mismatch")
            self.scalers[ep] = train_scaler(train)
            contracts = {"train": ds.contract("train", train), "val": ds.contract("val", val)}
            if refs and (
                any(contracts[s] != refs[s] for s in contracts)
                or self.scalers[ep] != refs["scaler"]
            ):
                raise ValueError(f"Rows, masks, labels or TRAIN scaler differ from reference: {ep}")
            self.contracts[ep] = contracts
            self.validation[ep] = val
            for row in train:
                ident, idx = row["pair_id"], row["row_index"]
                previous = train_identity.setdefault(ident, row)
                if index_ids.setdefault(idx, ident) != ident or any(
                    previous[k] != row[k] for k in ("row_index", "sequence_sha256", "graph_key")
                ):
                    raise ValueError("Inconsistent TRAIN pair identity across endpoints")
                labels[ident][ep] = row["target"]
        self.train = sorted(train_identity.values(), key=lambda row: row["row_index"])
        self.val = self.validation[ENDPOINTS[0]]

        def identity(row):
            return (row["pair_id"], row["row_index"], row["sequence_sha256"], row["graph_key"])

        order = [identity(r) for r in self.val]
        if any([identity(r) for r in rows] != order for rows in self.validation.values()) or any(
            r["pair_id"] in train_identity for r in self.val
        ):
            raise ValueError("Unexpected validation order or TRAIN/validation overlap")
        # Missing measurements stay NaN. Only the observed entries are ever used in a loss.
        self.targets = torch.tensor(
            [[labels[r["pair_id"]].get(ep, float("nan")) for ep in ENDPOINTS] for r in self.train],
            dtype=torch.float32,
        )
        self.feature_view = self.views[ENDPOINTS[0]]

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
        for col, ep in enumerate(ENDPOINTS):
            values = targets[:, col]
            keep = torch.where(torch.isfinite(values))[0]
            if keep.numel():
                indices_by_ep[ep] = keep.to(device)
                s = self.scalers[ep]
                scaled[ep] = (values[keep].to(device) - s["mean"]) / s["std"]
        return batch, indices_by_ep, scaled

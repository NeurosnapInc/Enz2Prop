"""Bind a new encoder bank to the same endpoint rows on the execution host."""

import hashlib
from pathlib import Path

from .config import ENDPOINTS
from .data import Dataset
from .provenance import binding, bound_path, read_json, sha256, write_json


def endpoint_datasets(directory):
    return [Dataset(directory / f"{ep}.json") for ep in ENDPOINTS]


def raw_inputs(datasets, splits, *, field, key):
    values = {}
    for dataset in datasets:
        for split in splits:
            for row in dataset.rows(split):
                ident, value = row[key], row[field]
                if not value or values.setdefault(ident, value) != value:
                    raise ValueError(f"Inconsistent {field} for {ident}")
                if field == "sequence" and hashlib.sha256(value.encode()).hexdigest() != ident:
                    raise ValueError(f"Sequence differs from its row identity: {ident}")
    return values


def write_manifests(datasets, splits, output, *, field, bank, contract):
    other = "graphs" if field == "features" else "features"
    contract_field = "features_contract" if field == "features" else "graph_contract"
    bank_entry = binding(bank)
    for data in datasets:
        spec = dict(data.spec)
        spec[field], spec[contract_field] = bank_entry, contract
        spec[other] = binding(bound_path(spec[other], data.path.parent))
        spec["splits"] = {}
        for split in splits:
            entry = data.spec["splits"][split]
            spec["splits"][split] = {**entry, **binding(bound_path(entry, data.path.parent))}
        write_json(output / f"{data.endpoint}.json", spec, exclusive=True)


def verify_snapshot(name, directory):
    snapshot = read_json(Path(__file__).with_name("encoder_assets.json"))[name]
    for filename, expected in snapshot["files"].items():
        path = directory / filename
        if len(expected) == 64:  # LFS objects use the SHA-256 of the file.
            actual = sha256(path)
        else:  # Tokenizer/config files are ordinary Git blobs at the pinned revision.
            contents = path.read_bytes()
            actual = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected {name} snapshot file: {filename}")
    return snapshot

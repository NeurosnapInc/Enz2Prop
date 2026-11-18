import copy
import numpy as np
import pytest
import torch
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem

from enz2prop.data import Dataset, validate_rows
from enz2prop.features import FEATURE_CONTRACT, GRAPH_CONTRACT
from enz2prop.provenance import binding, write_json


@pytest.fixture
def dataset(tmp_path):
    feature = tmp_path / "protein.npy"
    np.save(feature, np.zeros((3, 1280), dtype=np.float32))
    lock = tmp_path / "features.json"
    write_json(lock, {"sequence": binding(feature)})
    g = SimpleMoleculeMolGraphFeaturizer()(Chem.MolFromSmiles("CCO"))
    graph = tmp_path / "graphs.pt"
    torch.save(
        {
            "molecule": {
                k: torch.from_numpy(getattr(g, k).copy())
                for k in ("V", "E", "edge_index", "rev_edge_index")
            }
        },
        graph,
    )
    rows = [
        dict(
            row_index=0,
            pair_id="p",
            sequence_sha256="sequence",
            graph_key="molecule",
            observed=True,
            target=1.0,
        )
    ]
    split = tmp_path / "rows.json"
    write_json(split, rows)
    spec = {
        "schema_version": 1,
        "dataset_id": "synthetic",
        "endpoint": "km",
        "target_space": "log10",
        "features_contract": FEATURE_CONTRACT,
        "graph_contract": GRAPH_CONTRACT,
        "features": binding(lock),
        "graphs": binding(graph),
        "splits": {
            "train": binding(split),
            "val": binding(split),
            "test": {"path": "must-not-be-opened.json", "sha256": "unread"},
        },
    }
    manifest = tmp_path / "dataset.json"
    write_json(manifest, spec)
    return manifest, spec, feature, rows


def test_cached_inputs_and_no_terminal_access(dataset):
    manifest, _, _, _ = dataset
    data = Dataset(manifest)
    batch = data.batch(data.rows("train"))
    assert batch["protein"].shape == (1, 3, 1280)
    assert batch["graph"].V.shape[1] == 72
    assert batch["graph"].E.shape[1] == 14
    assert batch["protein_valid"].all()
    assert batch["atom_counts"] == [3]


def test_changed_cache_and_wrong_contract_fail(dataset):
    manifest, spec, feature, _ = dataset
    data = Dataset(manifest)
    feature.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        data.batch(data.rows("train"))
    spec = copy.deepcopy(spec)
    spec["graph_contract"]["atom_dim"] = 75
    write_json(manifest, spec)
    with pytest.raises(ValueError, match="contract"):
        Dataset(manifest)


def test_duplicate_pair_and_missing_observation_rejected(dataset):
    _, _, _, rows = dataset
    with pytest.raises(ValueError, match="Duplicate"):
        validate_rows(rows + [{**rows[0], "row_index": 99}])
    with pytest.raises(ValueError, match="boolean"):
        validate_rows([{**rows[0], "observed": "False"}])

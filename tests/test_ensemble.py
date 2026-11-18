import copy
import pytest

from enz2prop.data import row_signature
from enz2prop.ensemble import aggregate, uniform_mean, read_manifest
from enz2prop.experiments import compare
from enz2prop.provenance import write_json


@pytest.fixture
def saved(tmp_path):
    rows = [
        dict(
            row_index=i,
            pair_id=str(i),
            sequence_sha256="s",
            graph_key="g",
            observed=True,
            target=float(i),
        )
        for i in range(3)
    ]
    contract = dict(
        dataset_id="synthetic",
        endpoint="km",
        split="val",
        target_space="log10",
        row_signature=row_signature(rows),
    )
    manifest = {
        "schema_version": 1,
        "status": "frozen",
        "dataset_id": "synthetic",
        "target_space": "log10",
        "seeds": [0, 10],
        "endpoints": ["km"],
        "members": [
            {
                "endpoint": "km",
                "seed": s,
                "checkpoint": {"sha256": str(s)},
                "weight": {"numerator": 1, "denominator": 2},
            }
            for s in [0, 10]
        ],
    }
    path = tmp_path / "manifest.json"
    write_json(path, manifest)
    docs, paths = [], []
    for seed, pred in [(0, [0.0, 1.0, 3.0]), (10, [0.0, 1.0, 1.0])]:
        doc = {
            "schema_version": 1,
            "contract": contract,
            "rows": rows,
            "predictions": pred,
            "member": {"checkpoint_sha256": str(seed)},
        }
        p = tmp_path / f"seed{seed}.json"
        write_json(p, doc)
        docs.append(doc)
        paths.append(p)
    return path, docs, paths


def test_aggregate_mean_not_mean_metric(saved, tmp_path):
    manifest, _, paths = saved
    result = aggregate(manifest, paths, "km", tmp_path / "result.json")
    assert result["metrics"]["mae"] == 0
    assert result["metrics"]["r2"] == 1
    assert uniform_mean([[0.1], [0.2]]) == [0.15]


@pytest.mark.parametrize("change", ["order", "label", "mask", "member", "split"])
def test_reject_mismatches(saved, tmp_path, change):
    manifest, docs, paths = saved
    doc = copy.deepcopy(docs[1])
    if change == "order":
        doc["rows"].reverse()
    elif change == "label":
        doc["rows"][0]["target"] = 9
    elif change == "mask":
        doc["rows"][0]["observed"] = False
    elif change == "member":
        doc["member"]["checkpoint_sha256"] = "0"
    else:
        doc["contract"]["split"] = "test"
    write_json(paths[1], doc)
    with pytest.raises(ValueError):
        aggregate(manifest, paths, "km", tmp_path / "result.json")


def test_comparison_contract(saved, tmp_path):
    manifest, _, paths = saved
    result = aggregate(manifest, paths, "km", tmp_path / "a.json")
    result["metrics"]["mae"] = 0.2
    write_json(tmp_path / "b.json", result)
    assert (
        compare(tmp_path / "a.json", tmp_path / "b.json")["deltas_candidate_minus_reference"]["mae"]
        == 0.2
    )
    result["contract"]["endpoint"] = "kcat"
    write_json(tmp_path / "b.json", result)
    with pytest.raises(ValueError):
        compare(tmp_path / "a.json", tmp_path / "b.json")


def test_bad_weights_fail(saved):
    manifest, _, _ = saved
    from enz2prop.provenance import read_json

    value = read_json(manifest)
    value["members"][0]["weight"]["numerator"] = 2
    write_json(manifest, value)
    with pytest.raises(ValueError):
        read_manifest(manifest)

"""Extra Trees control using pooled frozen protein/atom states and the neural arms' rows."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor

from enz2prop.config import ENDPOINTS
from enz2prop.data import Dataset
from enz2prop.evaluate import prediction_document, score
from enz2prop.metrics import decimal_audit
from enz2prop.provenance import binding, bound_path, read_json, write_json

PARAMS = dict(
    n_estimators=256,
    max_features="sqrt",
    min_samples_leaf=2,
    bootstrap=False,
    random_state=0,
    n_jobs=6,
)


def pool_features(data):
    store = data.store
    proteins = {}
    for key, entry in store.features.items():
        path = bound_path(entry, store.lock_path.parent)
        values = np.load(path, allow_pickle=False)
        assert values.dtype == np.float32 and values.ndim == 2 and values.shape[1] == store.width
        proteins[key] = values.mean(axis=0)
    atoms = {key: tensor.mean(dim=0).numpy() for key, tensor in store.graphs.items()}
    return proteins, atoms


def run(data_dir, root):
    torch.set_num_threads(1)
    base = Dataset(data_dir / "km.json")
    stages = [(data_dir, root / "ordinary/trees", "val")]
    plan = {
        "parameters": PARAMS,
        "sklearn": sklearn.__version__,
        "driver": binding(__file__),
        "model_fits": 3,
        "features": base.spec["features"],
        "graphs": base.spec["graphs"],
        "pooling": "concatenate mean valid residues and mean valid atoms",
        "test_access": False,
    }
    plan_path = root / "ordinary/trees/PLAN.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    if not plan_path.exists():
        write_json(plan_path, plan, exclusive=True)
    assert read_json(plan_path) == plan
    proteins, atoms = pool_features(base)

    def matrix(rows):
        return np.stack(
            [np.concatenate((proteins[r["sequence_sha256"]], atoms[r["graph_key"]])) for r in rows]
        )

    for manifests, out, split in stages:
        out.mkdir(parents=True, exist_ok=True)
        results = {}
        for ep in ENDPOINTS:
            ds = Dataset(manifests / f"{ep}.json")
            assert (
                ds.spec["features"]["sha256"] == base.spec["features"]["sha256"]
                and ds.spec["graphs"]["sha256"] == base.spec["graphs"]["sha256"]
            )
            train = ds.rows("train")
            rows = ds.rows(split)
            model_path = out / f"{ep}.joblib"
            vector_path = out / f"{ep}-predictions.json"
            assert not ({r["pair_id"] for r in train} & {r["pair_id"] for r in rows})
            if not model_path.exists():
                estimator = ExtraTreesRegressor(**PARAMS)
                estimator.fit(
                    matrix(train), np.asarray([r["target"] for r in train], dtype=np.float32)
                )
                temp = model_path.with_suffix(".part")
                joblib.dump(estimator, temp)
                temp.replace(model_path)
            if not vector_path.exists():
                estimator = joblib.load(model_path)
                estimator.n_jobs = 1
                prediction = estimator.predict(matrix(rows)).tolist()
                doc = prediction_document(
                    ds,
                    split,
                    rows,
                    prediction,
                    member={"checkpoint_sha256": binding(model_path)["sha256"]},
                )
                write_json(vector_path, doc, exclusive=True)
            doc = read_json(vector_path)
            preds = doc["predictions"]
            assert doc["contract"] == ds.contract(split, rows)
            metrics = score(rows, preds)
            audit = decimal_audit(
                [float(np.float32(r["target"])) if r["observed"] else None for r in rows],
                preds,
                [r["observed"] for r in rows],
                metrics,
            )
            assert audit["status"] == "passed"
            results[ep] = {
                "metrics": metrics,
                "decimal_audit": audit,
                "contract": doc["contract"],
                "input": binding(vector_path),
                "model": binding(model_path),
                "train_contract": ds.contract("train", train),
            }
            print(out, ep, metrics, flush=True)
        write_json(out / "RESULTS.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("ordinary-data", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    run(args.ordinary_data, args.output.resolve())

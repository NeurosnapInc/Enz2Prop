"""Check all saved scores and confirm OOD predictions are subsets of random test."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

data, out = Path("data"), Path("outputs")
receipt = json.loads((out / "complete.json").read_bytes())
assert hashlib.sha256((out / "metrics.csv").read_bytes()).hexdigest() == receipt["metrics_sha256"]
for name, checksum in receipt["input_sha256"].items():
    assert hashlib.sha256((data / name).read_bytes()).hexdigest() == checksum
rows = json.loads((data / "heldout/rows.json").read_bytes())
members = json.loads((data / "heldout/ood-membership.json").read_bytes())
with (out / "metrics.csv").open() as f:
    scores = list(csv.DictReader(f))
results = {(r["endpoint"], r["model"], r["cohort"]): r for r in scores}
assert len(results) == len(scores) == 63
checked = 0
for ep in ("km", "kcat", "kcat_over_km"):
    splits = json.loads((data / f"splits/{ep}/train-val.json").read_bytes())
    observed = [r for r in rows if r["observed"][ep]]
    truth = {s: np.array([r["target"] for r in rr if r["observed"]]) for s, rr in splits.items()}
    truth["test"] = np.array([r["targets"][ep] for r in observed])
    for model in ("median", "sequence", "sequence_substrate"):
        test_pred = np.load(out / f"{ep}-{model}-test-pred.npy")
        if model == "median":
            assert np.all(test_pred == np.median(truth["train"]))
        else:
            s = receipt["selected"][f"{ep}-{model}"]
            best = int(np.argmin(s["validation_mae"]))
            assert receipt["alphas"][best] == s["alpha"]
            assert np.isclose(s["validation_mae"][best], float(results[ep, model, "val"]["mae"]), rtol=1e-13)
        for cohort in (*splits, "test", *members):
            pred = np.load(out / f"{ep}-{model}-{cohort}-pred.npy")
            if cohort in members:
                keep = np.isin([r["pair_id"] for r in observed], members[cohort])
                np.testing.assert_allclose(pred, test_pred[keep], atol=1e-12, rtol=0)
                target = truth["test"][keep]
            else:
                target = truth[cohort]
            entry = results[ep, model, cohort]
            assert int(entry["n"]) == len(target) == len(pred) and np.isfinite(pred).all()
            if model == "median":
                assert np.all(pred == np.median(truth["train"])) and entry["spearman"] == ""
            else:
                rho = np.corrcoef(rankdata(target), rankdata(pred))[0, 1]
                np.testing.assert_allclose(rho, float(entry["spearman"]), atol=1e-12, rtol=0)
            err = pred - target
            vals = (np.abs(err).mean(), np.sqrt(np.square(err).mean()),
                    1 - np.sum(err**2) / np.sum((target - target.mean())**2))
            np.testing.assert_allclose(vals, [float(entry[k]) for k in ("mae", "rmse", "r2")], atol=1e-12, rtol=0)
            checked += 1
audit = {"verified_score_rows": checked, "ood_prediction_subsets_checked": 36,
         "metrics_sha256": receipt["metrics_sha256"], "status": "passed"}
(out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit))

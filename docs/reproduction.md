# Checkpoints and ensembles

## Freeze your trained ensemble

After [training the three reference seeds](../README.md#train-locally), run the following from the repository root. Each seed uses one joint checkpoint for all three endpoints. The selection records the checkpoint path and the digest saved when the fit finished.

```bash
uv run --locked python - <<'PY'
from pathlib import Path
from enz2prop.config import ENDPOINTS
from enz2prop.provenance import read_json, write_json

runs = Path("runs")
seeds = [0, 10, 20]
members = []
for seed in seeds:
    fit = runs / f"seed-{seed}"
    receipt = read_json(fit / "COMPLETE.json")
    checkpoint = {"path": f"seed-{seed}/best.pt", "sha256": receipt["checkpoint_sha256"]}
    for endpoint in ENDPOINTS:
        members.append({"endpoint": endpoint, "seed": seed, "checkpoint": checkpoint})

write_json(runs / "selection.json", {
    "dataset_id": read_json(runs / "seed-0" / "plan.json")["dataset_id"],
    "endpoints": list(ENDPOINTS), "seeds": seeds, "members": members,
}, exclusive=True)
PY
uv run --locked enz2prop freeze runs/selection.json runs/frozen.json
```

Use `runs/frozen.json` with [the prediction example](../README.md#predict-with-your-trained-ensemble).

## Freeze and terminal evaluation

Create a selection spec listing every intended endpoint/seed/checkpoint. The example shows one endpoint and two seeds. For the full Enz2Prop ensemble, list all three endpoints for seeds 0, 10, and 20. For the single-task ablation, each of the nine entries points to the checkpoint trained for that specific endpoint and seed.

```json
{
  "dataset_id": "the-exact-release-id",
  "endpoints": ["km"], "seeds": [0, 10],
  "members": [
    {"endpoint": "km", "seed": 0, "checkpoint": {"path": "/remote/bundles/km-seed0.pt", "sha256": "actual-sha256"}},
    {"endpoint": "km", "seed": 10, "checkpoint": {"path": "/remote/bundles/km-seed10.pt", "sha256": "actual-sha256"}}
  ]
}
```

```bash
uv run --locked enz2prop freeze /remote/specs/selection.json /remote/ensembles/frozen.json
uv run --locked enz2prop evaluate --checkpoint /remote/bundles/km-seed0.pt --sha256 ACTUAL_SHA256 \
  --dataset /remote/data/km.json --split test --device cuda:0 \
  --frozen-manifest /remote/ensembles/frozen.json --output /remote/predictions/km-seed0-test.json
```

Freeze checks exact membership, endpoint/seed identity, common recipe and scaler,
and writes exact uniform1/N weights. TEST/OOD evaluation requires membership in a
frozen manifest before reading those labels. Evaluate each selected member using
its hash and then pass all saved prediction files to aggregation:

```bash
uv run --locked enz2prop aggregate --manifest /remote/ensembles/frozen.json --endpoint km \
  --output /remote/results/km-test.json \
  /remote/predictions/km-seed0-test.json /remote/predictions/km-seed10-test.json
```

For validation, aggregate each training run's existing `best-val-<endpoint>.json`; no new
validation inference is necessary. Aggregation validates every row/label/mask,
requires exactly one vector per selected checkpoint, averages log predictions,
and writes compact metrics plus an audit and input hashes. It does not average
member metrics or derive efficiency from Km and kcat.

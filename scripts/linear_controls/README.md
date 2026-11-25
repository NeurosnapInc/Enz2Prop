# CatLog median and ridge regression controls

The constant predictor returns the median training target for each endpoint. The first ridge model uses a positional one-hot encoding of the first 1,023 residues. The second adds a 2,048-bit Morgan fingerprint with radius two and chirality enabled. For each model and endpoint, validation MAE selects the ridge penalty from 1, 10, 100 and 1,000.

The CSV gives MAE, RMSE, R², Spearman correlation and sample count for each endpoint, predictor and cohort. A blank correlation denotes a constant prediction. [Benchmark results](../../docs/results/linear-controls.csv)

Run on Linux with the fixed CatLog benchmark inputs. Start in the Enz2Prop checkout. Use a working directory containing the following files under `data/` and a fresh `outputs/` for the run.

- `manifests/<endpoint>.json` identifies the dataset and binds the train and validation split file by hash.
- `splits/<endpoint>/train-val.json` contains the ordered training and validation records with sequence, SMILES, pair ID, log₁₀ target and observation flag.
- `heldout/rows.json` contains the random-test records with targets and observation flags keyed by endpoint. `heldout/ood-membership.json` gives the test pair IDs for each sequence-identity cutoff.

The endpoint names are `km`, `kcat` and `kcat_over_km`.

```bash
controls="$PWD/scripts/linear_controls"
cd /path/to/catlog-benchmark
uv venv --python 3.11.13 .venv
uv pip install --python .venv/bin/python -r "$controls/requirements.txt"
.venv/bin/python "$controls/benchmark.py"
.venv/bin/python "$controls/verify.py"
```

`benchmark.py` writes `outputs/metrics.csv`. The verifier recomputes its scores from the saved predictions and checks that each out-of-distribution prediction matches its corresponding random-test prediction.

# Dataset and feature contract

For joint Enz2Prop training, put `km.json`, `kcat.json` and `kcat_over_km.json` in the dataset directory. All three views share one dataset ID and the same hash-bound residue and atom banks. Each has train and val splits. Training rows contain observed labels for that endpoint. Validation rows share the same pair order with endpoint-specific observation masks.

The reference graph contract is `ATOM_CONTRACTS["chemeleon"]` in [contracts.py](../enz2prop/contracts.py). Its graph payload maps molecule keys to FP32 tensors shaped [atoms, 2048]. KERMT uses 800 features per atom and Mole-BERT uses 300. Use the exact registered contract for each encoder. Protein locks bind the individual residue tensors by hash.

## Archived independent-endpoint format

Each endpoint has a JSON manifest. Paths resolve relative to the manifest; absolute
remote paths also work. All scientific payloads remain on the execution host.
Use distinct files for terminal splits so training need not parse their labels.

```json
{
  "schema_version": 1,
  "dataset_id": "measured-release-and-split-version",
  "endpoint": "km",
  "target_space": "log10",
  "features_contract": {
    "encoder": "esm2_t33_650M_UR50D", "layer": 33,
    "width": 1280, "max_length": 1023, "dtype": "float32"
  },
  "graph_contract": {
    "featurizer": "chemprop2.2.1-default-v2", "atom_dim": 72, "bond_dim": 14
  },
  "features": {"path": "FEATURE_LOCK.json", "sha256": "actual-sha256"},
  "graphs": {"path": "graphs.pt", "sha256": "actual-sha256"},
  "splits": {
    "train": {"path": "train.json", "sha256": "actual-sha256"},
    "val": {"path": "val.json", "sha256": "actual-sha256"},
    "test": {"path": "test.json", "sha256": "actual-sha256"}
  }
}
```

Split files contain ordered row dictionaries:

```json
{"row_index": 0, "pair_id": "stable-pair-id", "sequence_sha256": "sequence-hash",
 "graph_key": "stable-molecule-key", "observed": true, "target": 1.25}
```

TRAIN contains observed rows only. Other splits retain their full row list and
boolean endpoint mask; missing targets may be null and never become zero-valued
labels. No split creation, imputation or label correction occurs in this package.
Row indices and pair IDs must be unique within a split. Training rejects pair
overlap with validation. `kcat_over_km` denotes the independently measured target.

For archived TRAIN/VAL `rows.json`, a split binding can additionally contain
`"key": "train"` or `"key": "val"`. Such a file must contain TRAIN/VAL only.

`FEATURE_LOCK.json` maps sequence hashes to `{path, sha256}` entries. Each payload
is a float32 tensor `[L,1280]`, `0<L<=1023`, saved as `.pt` or `.npy`; paths resolve
relative to the lock. Values are checked for finiteness. The harness performs no
new truncation, tokenization or encoding. Shape checks alone do not establish an
encoder protocol: supply the existing audited feature cache and preserve its
upstream provenance before adding a future raw-sequence encoder.

`graphs.pt` maps graph keys to dictionaries of `V`, `E`, `edge_index`,
`rev_edge_index` tensors, with72 atom and14 bond dimensions. Native default-v2
emits float32 atom features and float64 bond features; Chemprop batching converts
both to float32. The loader accepts float32/float64 without changing stored bytes.
Indices are int64, in range, with consistent reversed edges.
Do not substitute the old75/13 graph format. The graph artifact hash covers the
whole mapping; each accessed graph is checked structurally.

Evaluation canonicalizes observed labels toFP32, exactly as reference training.
Comparison identities hash ordered row indices, pair IDs, sequence/molecule keys,
observed masks and canonical labels. Ensemble aggregation and comparisons reject
different identities even when row counts happen to match.

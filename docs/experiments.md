# Ablations and metrics

Use [the reference joint model](../configs/reference/enz2prop.toml) and its [15 ablations](../configs/ablations/joint) for the measured encoder and architecture comparisons. The train command takes a dataset directory containing the three endpoint manifests. Explicit joint plans use this directory for `dataset` and omit the molecule checkpoint field.

## Single-task training

The [single-task configs](../configs/ablations/single-task) use the same frozen ESM2-650M and CheMeleon features as the reference. Each fit reads only its endpoint's manifest and learns its own input projections, local layers, both residue–atom interaction blocks, and readout. The efficiency model trains on measured `kcat_over_km`. Set `DATASET` to the directory containing the cached endpoint manifests.

```bash
for endpoint in km kcat kcat_over_km; do
  for seed in 0 10 20; do
    uv run --locked enz2prop train --config "configs/ablations/single-task/${endpoint}.toml" \
      --dataset "$DATASET" --seed "$seed" --device cuda:0 \
      --output "runs/single-task/${endpoint}/seed-${seed}" || exit 1
  done
done
```

Each fit standardizes its observed training labels and selects the earliest checkpoint with the lowest validation MAE for its endpoint. The joint reference selects one epoch per seed using mean validation MAE across all three endpoints. To evaluate the single-task ensembles, list each of the nine selected checkpoints under its own endpoint and seed in the [freeze specification](reproduction.md#freeze-and-terminal-evaluation). Average the three predictions for each endpoint in log₁₀ space. [Matched results](results/README.md#joint-and-single-task-training)

## Explicit plans

An experiment plan lists every run, avoiding implicit expansion:

```json
{
  "reference": "../configs/reference/enz2prop.toml",
  "runs": [
    {
      "id": "no-skips-seed0",
      "config": "../configs/ablations/joint/no-global-skips.toml",
      "dataset": "/remote/data/esm2-650m-chemeleon",
      "seed": 0,
      "device": "cuda:0",
      "output": "/remote/runs/no-skips-seed0"
    }
  ]
}
```

Paths resolve relative to the plan. Resolve first, inspect the resulting receipt,
then execute on the allocated remote machine:

```bash
uv run --locked enz2prop plan /remote/plans/ablation.json /remote/plans/resolved.json
uv run --locked enz2prop run-plan /remote/plans/resolved.json --receipt /remote/plans/execution.json
```

Source hashes and dataset/asset hashes must still match. Duplicate run IDs/output
directories fail. Runs execute serially and stop on the first failure. No retries,
resumption, GPU provisioning, host leases or process supervision are hidden in the
runner. Use the existing external resource controller for those responsibilities.
Do not launch competing campaigns merely because a device has spare memory.

Each joint fit writes its resolved plan, training history, selected `best.pt`, and per-endpoint validation predictions. The three measured targets share the same selected epoch.

## Add metrics

Implement a function accepting observed target and prediction sequences, returning
a finite number or `None` for an undefined statistic. Register it before invoking
the Python training/evaluation interface:

```python
from enz2prop.metrics import register_metric

def max_absolute_error(targets, predictions):
    return max(abs(y-p) for y, p in zip(targets, predictions))

register_metric("max_absolute_error", max_absolute_error, direction="min", version="1")
```

For built-ins usable directly from the CLI, register the function in `metrics.py`
and add tests. Increment the metric version when its meaning changes. Add its name
to `training.metrics` to report it. Checkpoint selection separately uses
`selection_metric` and `selection_mode`; changing those is an explicit training
ablation. Undefined selection statistics fail the run. Reporting an undefined R²
or Spearman produces JSON null, never fabricated zero or nonstandard NaN.

Masking is shared across metrics. Spearman uses average ranks for ties. Ensemble
means use Decimal precision50; built-in MAE/MSE/RMSE/R² receive an independent
Decimal50 check. Custom metrics need their own numerical validation tests.

## Compare

```bash
uv run --locked enz2prop compare /remote/results/reference-km-val.json /remote/results/ablation-km-val.json
```

Both files are compact outputs of `aggregate`. Comparison requires identical
endpoint, dataset identity, split, rows, labels and masks; shared metric definitions
must match. Deltas are candidate minus reference. Report all relevant metrics and
tradeoffs. Use validation for design/promotion; terminal results are reports only.
The initial repository does not automatically redesign, promote, sweep or select seeds.

## Prepare the encoder features

Start with the three endpoint manifests for the same split. Each input row needs
`sequence`, `sequence_sha256`, `smiles`, and `graph_key`. Preparing one encoder
replaces its feature bank and writes new endpoint manifests that retain the other
bank, row order and observation masks. Pass the resulting directory to the next
encoder or to `enz2prop train`. Training and validation are the default splits.
For a separate holdout directory use `--splits test`. All extraction commands accept
`--device cpu` or `--device cuda`.

Install the encoder dependencies on the execution machine.

```bash
uv sync --locked --extra encoders
```

### Protein encoders

Use the encoder identifier from the recipe and its corresponding local Hugging Face
snapshot. The repository records the upstream repository, revision and file digests
for every snapshot. [Pinned protein assets](../enz2prop/encoder_assets.json)

| Protein encoder | Identifier | Features per residue |
| --- | --- | ---: |
| ESM2-150M | `esm2150` | 640 |
| ESM2-650M | `esm2_t33_650M_UR50D` | 1,280 |
| ESM2-3B | `esm23b` | 2,560 |
| ESMC-300M | `esmc300` | 960 |
| ESMC-600M | `esmc_600m` | 1,152 |
| ESMC-6B | `esmc6b` | 2,560 |
| ProstT5 | `prostt5_aa2fold` | 1,024 |

Substitute any identifier from the table and its corresponding snapshot in this command.

```bash
uv run --locked --extra encoders python -m enz2prop.cache_proteins \
  esmc_600m "$MANIFESTS" "$ESMC_600M_SNAPSHOT" "$PROTEIN_CACHE" --device cpu
```

ProstT5 uses the AA2fold direction token. Its cache contains only residue states.
All protein variants retain at most the first 1,023 residues.

### Molecular encoders

Use one of the commands below on the manifests for your chosen protein encoder.
The resulting `atoms.pt` holds one FP32 vector per RDKit atom. The extractor
checks the published checkpoint digest. [Molecular encoder contracts](../enz2prop/contracts.py)

**CheMeleon** uses the native 2,048-dimensional outputs from its Chemprop bond
message-passing encoder. [Authors’ checkpoint](https://zenodo.org/records/15460715/files/chemeleon_mp.pt)

```bash
uv run --locked --extra encoders python -m enz2prop.cache_atoms \
  chemeleon "$PROTEIN_CACHE" "$CHEMELEON_WEIGHTS" "$PAIR_CACHE" --device cpu
```

**Mole-BERT** uses the final 300-dimensional GIN atom states and the authors’
RDKit graph conversion. Use the same checkout for its code and weights. [Mole-BERT source](https://github.com/junxia97/Mole-BERT/tree/2feff8a33e3634b66b7408e2e2780fc9d960909f)

```bash
git clone https://github.com/junxia97/Mole-BERT.git "$MOLEBERT_SRC"
git -C "$MOLEBERT_SRC" checkout 2feff8a33e3634b66b7408e2e2780fc9d960909f
uv run --locked --extra encoders python -m enz2prop.cache_atoms \
  molebert "$PROTEIN_CACHE" "$MOLEBERT_SRC/model_gin/Mole-BERT.pth" "$PAIR_CACHE" \
  --source "$MOLEBERT_SRC" --device cpu
```

**KERMT** averages its atom-from-atom and atom-from-bond states to produce 800
features per atom. Install NVIDIA’s source at the pinned revision. Its RDKit route
imports CUIK MolMaker. The following commands make that dependency available in the
Python 3.12 environment on Linux. [NVIDIA source](https://github.com/NVIDIA-BioNeMo/KERMT/tree/e402473376ace30fa0092dad0578a88bf7f67287) · [Authors’ checkpoint](https://huggingface.co/nvidia/NV-KERMT-70M-v2/tree/7df5eb3179235fdea1e8124db73215da33d77dce)

```bash
git clone https://github.com/NVIDIA-BioNeMo/KERMT.git "$KERMT_SRC"
git -C "$KERMT_SRC" checkout e402473376ace30fa0092dad0578a88bf7f67287
micromamba create -y -p "$KERMT_DEPS" -c conda-forge python=3.12 'cuik_molmaker>=0.2,<0.3'
PYTHONPATH="$KERMT_SRC:$KERMT_DEPS/lib/python3.12/site-packages" \
LD_LIBRARY_PATH="$KERMT_DEPS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  .venv/bin/python -m enz2prop.cache_atoms kermt "$PROTEIN_CACHE" "$KERMT_WEIGHTS" "$PAIR_CACHE" --device cpu
```

### Train an encoder or architecture ablation

For an encoder comparison, use the config corresponding to the two banks. For
uniform attention, tied exchange, and zeroed encoder means, use the reference
ESM2-650M and CheMeleon banks with `uniform-attention.toml`, `tied-exchange.toml`,
and `no-global-skips.toml`, respectively. Each seed trains one joint model for all
three endpoints. Use seeds 0, 10 and 20 in separate output directories.

```bash
uv run --locked enz2prop train --config configs/ablations/joint/esmc-600m-molebert.toml \
  --dataset "$PAIR_CACHE" --seed 0 --device cuda --output runs/esmc-600m-molebert-0
```

The [three-seed ESMC-600M/KERMT driver](../scripts/run_shared_first.py) reproduces
the original fits with explicit attention and the unfused optimizer on the registered split.
For an existing three-member ESM2-650M/KERMT or ESMC-600M/KERMT raw-input bundle,
use the KERMT checkpoint reader on a host with the protein and molecular encoder
dependencies installed.

```bash
uv run --locked --extra inference python -m enz2prop.joint_inference "$CHECKPOINT" "$PROTEIN_SEQUENCE" "$SUBSTRATE_SMILES" --device cuda
```

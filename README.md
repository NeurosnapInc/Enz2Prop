# Enz2Prop

<p align="center">
  <img src="docs/figures/graphical-abstract.png" width="800" alt="An enzyme sequence and substrate SMILES pass through a shared interaction block and three task-specific branches to predict Km, kcat and measured kcat/Km.">
</p>

Enz2Prop predicts three measured enzyme kinetic quantities from a protein sequence and a substrate SMILES string: **Km**, **kcat**, and **kcat/Km**. Frozen ESM2-650M residue embeddings and CheMeleon atom embeddings feed a shared interaction block. Each endpoint has its own second interaction block and scalar head. The ensemble averages three predictions per endpoint in log₁₀ space.

[Architecture diagram and training details](docs/architecture.md)

## Predict

From the checkout, use uv to create the Python 3.12 environment with the locked PyTorch and raw-input dependencies.

```bash
uv sync --locked --extra inference
```

Supply the verified ensemble checkpoint on the execution machine. The bundle includes both encoders, all three fitted members, their training scalers, and the vocabulary. The checkpoint must be supplied separately. [Checkpoint identity](manifests/enz2prop.json)

```python
from enz2prop import Predictor

model = Predictor.from_checkpoint("Enz2Prop-ESM2-CheMeleon-x3.pt", device="cuda")
log10_kinetics = model.predict(sequence, substrate_smiles)
```

## Train and ablate

The reference config trains one joint model per seed. Supply a directory with the three endpoint manifests and matching frozen feature banks. Use separate output directories for seeds 0, 10, and 20. [Dataset format](docs/data-contract.md)

```bash
uv run --locked enz2prop config configs/reference/enz2prop.toml
uv run --locked enz2prop train --config configs/reference/enz2prop.toml \
  --dataset /data/catlog/esm2-650m-chemeleon --seed 0 --device cuda:0 --output runs/seed-0
```

The 15 joint ablation configs vary the encoders or interaction architecture. The single-task ablation trains a separate model for each endpoint with the same frozen ESM2-650M and CheMeleon features, for nine fits across three seeds. [Joint configs](configs/ablations/joint) · [Single-task training](docs/experiments.md#single-task-training) · [Prepare encoder features](docs/experiments.md#prepare-the-encoder-features) · [Training and selection](docs/architecture.md)

## Results

On the CatLog random holdout, reference MAE was **0.456** for Km, **0.507** for kcat, and **0.682** for measured efficiency. Each baseline comparison uses the same eligible rows for both models. We trained all five baselines from scratch on the CatLog training split using each method’s official training code. [Baseline repositories](docs/results/README.md#random-test)

![Table of four random-test metrics for Enz2Prop and matched baselines](docs/figures/benchmark-test.svg)

![Absolute MAE at four OOD sequence-identity cutoffs](docs/figures/benchmark-ood-mae.svg)

[Encoder and architecture results](docs/results/README.md) · [Joint vs. single-task MAE](docs/results/README.md#joint-and-single-task-training)

## Development

Run the tests and lint checks from the checkout.

```bash
uv run --locked --extra dev pytest
uv run --locked --extra dev ruff check .
```

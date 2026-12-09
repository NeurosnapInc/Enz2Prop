# Enz2Prop

<p align="center">
  <img src="docs/figures/graphical-abstract.png" width="800" alt="An enzyme sequence and substrate SMILES pass through a shared interaction block and three task-specific branches to predict Km, kcat and measured kcat/Km.">
</p>

Enz2Prop predicts three measured enzyme kinetic quantities from a protein sequence and a substrate SMILES string: **Km**, **kcat**, and **kcat/Km**. Frozen ESM2-650M residue embeddings and CheMeleon atom embeddings feed a shared interaction block. Each endpoint has its own second interaction block and scalar head. The ensemble averages three predictions per endpoint in log₁₀ space.

[Architecture diagram and training details](docs/architecture.md)

[Run Enz2Prop on Neurosnap](https://neurosnap.ai/service/Enz2Prop) to predict kinetics from enzyme sequences and substrate molecules in your browser.

## Train locally

To run Enz2Prop locally, train the ensemble on your own data. Prepare the three [endpoint manifests](docs/data-contract.md) and their [ESM2-650M and CheMeleon feature banks](docs/experiments.md#prepare-the-encoder-features). Set `DATASET` to the resulting directory and run the reference configuration once per seed.

```bash
DATASET=/path/to/your/prepared/dataset
for seed in 0 10 20; do
  uv run --locked enz2prop train --config configs/reference/enz2prop.toml \
    --dataset "$DATASET" --seed "$seed" --device cuda:0 --output "runs/seed-$seed" || break
done
```

## Predict with your trained ensemble

Each completed fit writes its selected checkpoint to `runs/seed-<seed>/best.pt`. After all three fits finish, [create the ensemble manifest](docs/reproduction.md#freeze-your-trained-ensemble) at `runs/frozen.json`.

For the pairs you want to score, prepare features with the same encoders and list the cache keys in `pairs.json`, for example `[{"sequence_sha256": "<sequence hash>", "graph_key": "<substrate key>"}]`. The three endpoints share feature banks, so the prediction command can use the `km.json` manifest to score all three. It returns the ensemble's log₁₀ predictions in input order.

```bash
PAIR_DATASET=/path/to/prepared/prediction/features
uv run --locked python examples/predict.py runs/frozen.json "$PAIR_DATASET/km.json" pairs.json --device cuda:0
```

## Ablations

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

# Enz2Prop

Training, inference and ablations for enzyme kinetics prediction. D01 uses frozen
ESM2 residue features, fine-tuned CheMeleon and bidirectional residue/atom attention.
Km, kcat and directly measured kcat/Km use independent models. Predictions are in
log10 space.

## Install

Install a PyTorch build compatible with your GPU, then:

```bash
python -m pip install -e '.[dev]'
pytest -q
ruff check .
```

## Predict

The selected weights are private: [Enz2Prop D01 weights](https://huggingface.co/dn-gh/EnzPred-D01).
The pinned revision is in [manifests/d01.json](manifests/d01.json).
Download directly to the machine holding your scientific inputs.

```python
from enz2prop import Predictor
from enz2prop.data import Dataset

data = Dataset('/remote/data/km.json')
predictor = Predictor.from_manifest('/remote/models/Enz2Prop-D01/ensemble.json', device='cuda:0')
predictions = predictor.predict(pairs, data=data, endpoints=['km', 'kcat', 'kcat_over_km'])
```

Pairs identify cached sequences and molecular graphs. Raw-sequence encoding is
not implemented. Each bundle includes its TRAIN scaler and fine-tuned molecular
encoder. Ensembles average log10 predictions; efficiency is not a derived quotient.

## Train and ablate

```bash
enz2prop train --config configs/reference/d01.toml \
  --dataset /remote/data/km.json --chemeleon /remote/assets/chemeleon_mp.pt \
  --seed 0 --device cuda:0 --output /remote/runs/d01-km-seed0
```

Ablations extend the reference TOML. Included examples remove global skips,
remove interaction blocks or freeze CheMeleon. Metrics are registered functions;
reporting metrics and checkpoint selection are separate settings. Explicit
experiment plans run through the same trainer, without automatic sweeps or retries.

## Documentation

- [Architecture](docs/architecture.md)
- [Input format](docs/data-contract.md)
- [Ablations and metrics](docs/experiments.md)
- [Checkpoints and ensembles](docs/reproduction.md)

Keep datasets, caches, weights and predictions outside Git on remote storage.
Tests use synthetic CPU inputs. Trained-checkpoint GPU parity through this package
has not been verified. There are no GitHub workflows.

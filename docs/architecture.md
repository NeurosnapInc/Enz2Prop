# D01 architecture

One independent scalar regressor per endpoint and seed.

| Stage | Reference |
|---|---|
| Protein input | Frozen ESM2 layer33 cached residues, width1280, prefix at most1023 |
| Molecular input | Official CheMeleon pretrained Chemprop2.2.1 BondMessagePassing, width2048, depth6, native72/14 graph features |
| Projection | Separate LayerNorm + Linear to256 for residues and atoms |
| Residue processing | Two masked depthwise kernel5 local blocks, dilations1 and2, residual FF256/512/256 |
| Interaction | Two simultaneous bidirectional atom/residue cross-attention blocks, four64-wide heads per direction |
| Attention residual | Separate learned sigmoid gates initialized to0.1; each stream then has a residual FF256/512/256 |
| Pooling | Masked mean and max for each updated stream:512+512 |
| Global skips | Raw residue mean and raw atom mean, each LayerNorm/Linear256/GELU |
| Head | Concatenated1536 ->256/LN/GELU/dropout ->128/LN/GELU/dropout ->1 |
| Output | Standardized scalar; inverse TRAIN scaler yields log10 target |

Dropout is 0.1 in new local, attention, feed-forward and head modules. The trunk
retains the pretrained asset's hyperparameters. Total:13,498,117 parameters,
114 parameter tensors, excluding frozen ESM2. Parameter names match the archived
D01 state dictionary. `build_model` strictly loads the native trunk; bundle loading
strictly loads all model tensors.

Training uses observed TRAIN labels cast toFP32, population mean/std, SmoothL1
beta0.5, AdamW (new3e-4/pretrained1e-5), decay1e-4 only for tensors with ndim>=2,
gradient clipping1, batch32/micro4, three-epoch warmup from0.1x to1x and cosine
decay to0.1x at epoch80. Selection is earliest strictly lower validation MAE;
patience12 starts at epoch1. Exactly one selected validation replay checks the
saved selection. No binning, SAM, calibration or shared endpoint head.

## Implemented ablation semantics

- `global_skips=false` removes both skip modules and changes the head input to1024.
  It does not retain disconnected parameters or zero-valued skip placeholders.
- `interaction_layers=0` removes the exchange stack while retaining pooling/skips.
- `local_layers=0` removes the local stack. One layer uses dilation1.
- `freeze_chem=true` freezes trunk parameters, excludes them from AdamW and keeps
  the trunk in evaluation mode while the rest of the model trains.
- `dropout` changes only newly introduced modules, not public-trunk hyperparameters.

Shape-changing ablations require fresh independent fits and strict bundle loading.
They do not reuse reference task weights. New model families should implement the
same batch-to-standardized-scalar interface and be added explicitly to configuration
validation/model construction. Do not hide a different architecture behind `d01`.

Learned attention is not a claim of physical residue/atom contact.

# Enz2Prop architecture

![Shared-first Enz2Prop diagram](figures/architecture.svg)

ESM2-650M supplies 1,280 features per residue from layer 33. Frozen CheMeleon supplies 2,048 features per atom. Separate projections produce 256-channel tokens. Two masked local convolutions process the residues with kernel size 5 and dilations 1 and 2. A bidirectional four-head attention block exchanges information between the two streams. Each direction learns its own residual scale, initialized at 0.1.

All three endpoints share that first exchange. Each endpoint then applies a private exchange, pools the valid residues and atoms by mean and maximum, and appends projected means of the original encoder features. The resulting 1,536 features enter a 256 → 128 → 1 regressor. Catalytic efficiency is trained directly on measured kcat/Km labels.

## Training and selection

Training joins the three endpoint views by enzyme–substrate pair. Each endpoint uses its own training mean and population standard deviation. Only measured targets contribute to the Smooth L1 loss (β = 0.5), with equal weight per endpoint over an epoch. AdamW uses a peak learning rate of 0.0003, weight decay of 0.0001 on matrices, and gradient clipping at 1. The batch size is 32. A three-epoch warmup precedes cosine decay.

Each seed selects the earliest epoch with the lowest arithmetic mean of the three validation MAEs in log₁₀ space. Training allows 80 epochs and stops after 12 without improvement. Reloading the selected state reproduces the saved validation predictions. The reference ensemble averages seeds 0, 10 and 20 after reversing the endpoint scalers.

## Architecture ablations

| Config | Change from Enz2Prop |
|---|---|
| Uniform attention | Zero queries and keys in both directions of every exchange. Valid keys receive equal weight before dropout. |
| Tied exchange | The three endpoint branches share the second exchange. Their skip projections and scalar heads remain private. |
| No global skips | Replace both projected raw means with zero vectors. The scalar head retains its 1,536 input channels. |

The encoder experiments hold the interaction network and training recipe fixed while changing the frozen input features. [Configs](../configs/ablations/joint) · [Results](results/README.md)

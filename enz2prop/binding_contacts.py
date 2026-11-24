"""Frozen ESM2 contact topology. The kinetic model consumes only indices and probabilities."""

from pathlib import Path

import torch

from .provenance import sha256

REVISION = "08e4846e537177426273712802403f7ba8261b6c"
WEIGHT_SHA = "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"
MAX_LENGTH = 1023
NEIGHBORS = 8
SEPARATION = 12


def sparse_contacts(matrix):
    length = matrix.shape[0]
    if not length or matrix.shape != (length, length):
        raise ValueError("Expected a nonempty square contact matrix")
    pos = torch.arange(length, device=matrix.device)
    eligible = (pos[:, None] - pos).abs() >= SEPARATION
    masked = matrix.masked_fill(~eligible, -1.0)
    # Stable sorting chooses the lower residue index at an exact tie.
    idx = masked.argsort(dim=-1, descending=True, stable=True)[:, :NEIGHBORS]
    weights = masked.gather(1, idx)
    idx = idx.masked_fill(weights < 0, 0)
    weights = weights.clamp_min(0)
    pad = NEIGHBORS - idx.shape[1]
    return torch.nn.functional.pad(idx, (0, pad)), torch.nn.functional.pad(weights, (0, pad))


class ContactEncoder:
    def __init__(self, model, vocab, device):
        self.model = model.eval().requires_grad_(False).to(device)
        self.vocab = {token: i for i, token in enumerate(vocab)}
        self.device = torch.device(device)
        if (model.config.num_hidden_layers, model.config.num_attention_heads) != (33, 20):
            raise ValueError("Unexpected ESM2 contact trunk")
        if self.vocab["<cls>"] != 0 or self.vocab["<eos>"] != 2:
            raise ValueError("Unexpected ESM2 alphabet")

    @classmethod
    def from_assets(cls, path, device):
        from safetensors import safe_open
        from transformers import EsmModel

        path = Path(path)
        weights = path / "model.safetensors"
        if sha256(weights) != WEIGHT_SHA:
            raise ValueError("ESM2 contact asset differs from the registered weights")
        model, info = EsmModel.from_pretrained(
            path,
            local_files_only=True,
            add_pooling_layer=False,
            attn_implementation="eager",
            dtype=torch.bfloat16,
            output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
            raise ValueError(f"Incomplete contact checkpoint: {info}")
        # Preserve the released precision of the logistic regression even though the trunk is BF16.
        with safe_open(weights, framework="pt", device="cpu") as f:
            head = {
                k: f.get_tensor("esm.contact_head.regression." + k).float()
                for k in ("weight", "bias")
            }
        model.contact_head.regression.float().load_state_dict(head, strict=True)
        return cls(model, (path / "vocab.txt").read_text().splitlines(), device)

    @torch.inference_mode()
    def probabilities(self, sequence, *, verify=False):
        from transformers.models.esm.modeling_esm import average_product_correct, symmetrize

        seq = sequence[:MAX_LENGTH]
        if not seq or any(c not in self.vocab for c in seq):
            raise ValueError("Invalid sequence for ESM2 contact topology")
        ids = torch.tensor([[0, *(self.vocab[c] for c in seq), 2]], device=self.device)
        mask = torch.ones_like(ids)
        attn = self.model(ids, attention_mask=mask, output_attentions=True).attentions
        regression = self.model.contact_head.regression
        weights = regression.weight.reshape(len(attn), -1)
        values = regression.bias.expand(len(seq), len(seq)).clone()
        # The native head is linear over APC-corrected symmetric channels. Summing
        # one layer at a time avoids allocating all 660 FP32 contact maps at once.
        for layer, a in enumerate(attn):
            x = a[0, :, 1:-1, 1:-1].float()
            x = average_product_correct(symmetrize(x))
            values.add_(torch.einsum("h,hij->ij", weights[layer], x))
        pred = values.sigmoid()
        if not torch.isfinite(pred).all():
            raise ValueError("Nonfinite ESM2 contact probabilities")
        if verify:
            native = self.model.contact_head(ids, torch.stack(attn, 1).float())[0]
            torch.testing.assert_close(pred, native, atol=2e-5, rtol=2e-5)
        return pred

    def neighbors(self, sequence, *, verify=False):
        return sparse_contacts(self.probabilities(sequence, verify=verify))

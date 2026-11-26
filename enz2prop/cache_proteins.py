"""Extract frozen protein residue states from a pinned local snapshot."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .cache import endpoint_datasets, raw_inputs, verify_snapshot, write_manifests
from .config import ENDPOINTS
from .contracts import FEATURE_CONTRACT, PROTEIN_CONTRACTS, PROSTT5_CONTRACT
from .provenance import binding, sha256, write_json


@torch.inference_mode()
def prepare(name, manifests, encoder, output, *, device="cuda", splits=("train", "val")):
    if name == PROSTT5_CONTRACT["encoder"]:
        from .prostt5 import encode

        specs = [manifests / f"{ep}.json" for ep in ENDPOINTS]
        return encode(encoder, output, specs, splits, device=device)

    from transformers import AutoModel, AutoTokenizer

    if output.exists():
        raise FileExistsError(output)
    contract = PROTEIN_CONTRACTS[name]
    snapshot = verify_snapshot(name, encoder)
    datasets = endpoint_datasets(manifests)
    sequences = raw_inputs(datasets, splits, field="sequence", key="sequence_sha256")
    reference = name == FEATURE_CONTRACT["encoder"]
    esm2 = name.startswith("esm2")
    dtype = torch.float32 if reference else torch.bfloat16
    options = {"add_pooling_layer": False} if esm2 else {}
    if reference:
        options["attn_implementation"] = "eager"
    tok = AutoTokenizer.from_pretrained(encoder, local_files_only=True, trust_remote_code=False)
    model, loading = AutoModel.from_pretrained(
        encoder,
        dtype=dtype,
        output_loading_info=True,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=any(f.endswith(".safetensors") for f in snapshot["files"]),
        **options,
    )
    if any(loading[k] for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete {name} encoder")
    if (model.config.hidden_size, model.config.num_hidden_layers) != (
        contract["width"],
        contract["layer"],
    ):
        raise ValueError(f"Unexpected {name} architecture")
    model.to(device).eval().requires_grad_(False)
    bank = output / "proteins"
    output.mkdir(parents=True, exist_ok=False)
    bank.mkdir()
    lock = {}
    keys = sorted(sequences, key=lambda k: (min(len(sequences[k]), contract["max_length"]), k))
    size = 1 if reference else (16 if name == "esmc_600m" else 8)
    for i in range(0, len(keys), size):
        batch = keys[i : i + size]
        seqs = [sequences[k][: contract["max_length"]] for k in batch]
        if reference:
            # The reference crops to 1,024 tokens after prepending CLS and appending EOS.
            # For a 1,023-residue sequence, all residues survive and the final EOS is dropped.
            residues = tok.convert_tokens_to_ids(list(seqs[0]))
            ids = [tok.cls_token_id, *residues, tok.eos_token_id][:1024]
            tokens = {"input_ids": torch.tensor([ids], device=device)}
        else:
            tokens = tok(seqs, padding=True, return_tensors="pt", return_token_type_ids=False)
            for j, seq in enumerate(seqs):
                ids = tokens.input_ids[j][tokens.attention_mask[j].bool()].tolist()
                expected = tok.convert_tokens_to_ids(list(seq))
                if (
                    tok.unk_token_id in expected
                    or ids[1:-1] != expected
                    or ids[0] not in (tok.bos_token_id, tok.cls_token_id)
                    or ids[-1] != tok.eos_token_id
                ):
                    raise ValueError(f"Residue alignment mismatch for {batch[j]}")
            tokens = tokens.to(device)
        values = model(**tokens).last_hidden_state.float().cpu().numpy()
        for j, (key, seq) in enumerate(zip(batch, seqs, strict=True)):
            residues = values[j, 1 : len(seq) + 1]
            if residues.shape != (len(seq), contract["width"]) or not np.isfinite(residues).all():
                raise ValueError(f"Invalid residue states for {key}")
            path = bank / f"{key}.npy"
            np.save(path, residues, allow_pickle=False)
            lock[key] = binding(path, output.resolve())
    path = output / "features.json"
    write_json(path, lock, exclusive=True)
    write_manifests(datasets, splits, output, field="features", bank=path, contract=contract)
    esmc_identity = {}
    if name == "esmc_600m":
        esmc_identity = {
            "weight_sha256": snapshot["files"]["model.safetensors"],
            "tokenizer_sha256": sha256(encoder / "tokenizer.json"),
        }
    write_json(
        output / "COMPLETE.json",
        {
            "proteins": len(lock),
            "features": binding(path),
            "contract": contract,
            "snapshot": snapshot["revision"],
            **esmc_identity,
            "compute_dtype": str(dtype).split(".")[-1],
            "splits": list(splits),
        },
        exclusive=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(PROTEIN_CONTRACTS))
    for arg in ("manifests", "encoder", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val")
    )
    prepare(**vars(parser.parse_args()))

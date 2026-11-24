"""Prepare an ESMC-600M residue bank and matched TRAIN/VAL manifests on the execution host."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from enz2prop.config import ENDPOINTS
from enz2prop.data import Dataset
from enz2prop.features import ESMC_CONTRACT
from enz2prop.provenance import binding, bound_path, sha256, write_json

WEIGHT_SHA256 = "526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce"


def prepare(manifests, encoder, output):
    from transformers import AutoModel, AutoTokenizer

    if sha256(encoder / "model.safetensors") != WEIGHT_SHA256:
        raise ValueError("ESMC weights do not match the registered revision")
    datasets = [Dataset(manifests / f"{ep}.json") for ep in ENDPOINTS]
    sequences = {}
    for data in datasets:
        for split in ("train", "val"):
            for row in data.rows(split):
                seq = row["sequence"]
                key = row["sequence_sha256"]
                if hashlib.sha256(seq.encode()).hexdigest() != key:
                    raise ValueError("Sequence differs from its row identity")
                sequences[key] = seq[:ESMC_CONTRACT["max_length"]]
    output.mkdir(parents=True, exist_ok=False)
    bank = output / "proteins"
    bank.mkdir()
    tok = AutoTokenizer.from_pretrained(encoder, local_files_only=True, trust_remote_code=False)
    model, loading = AutoModel.from_pretrained(
        encoder, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise ValueError(f"Incomplete ESMC trunk: {loading}")
    if model.config.hidden_size != 1152 or model.config.num_hidden_layers != 36:
        raise ValueError("Unexpected ESMC architecture")
    model.to("cuda").requires_grad_(False).eval()
    keys = sorted(sequences, key=lambda k: (len(sequences[k]), k))
    lock = {}
    with torch.inference_mode():
        for start in range(0, len(keys), 16):
            batch = keys[start:start + 16]
            seqs = [sequences[k] for k in batch]
            tokens = tok(seqs, padding=True, return_tensors="pt", return_token_type_ids=False)
            for i, seq in enumerate(seqs):
                ids = tokens["input_ids"][i, tokens["attention_mask"][i].bool()].tolist()
                expected = tok.convert_tokens_to_ids(list(seq))
                if tok.unk_token_id in expected or ids != [tok.bos_token_id, *expected, tok.eos_token_id]:
                    raise ValueError(f"Residue alignment mismatch for {batch[i]}")
            hidden = model(**tokens.to("cuda")).last_hidden_state
            values = hidden.float().cpu().numpy()
            for i, key in enumerate(batch):
                residues = values[i, 1:len(seqs[i]) + 1]
                if residues.shape != (len(seqs[i]), 1152) or not np.isfinite(residues).all():
                    raise ValueError(f"Invalid representation for {key}")
                path = bank / f"{key}.npy"
                np.save(path, residues, allow_pickle=False)
                lock[key] = binding(path, output.resolve())
            if start % 256 == 0 or len(lock) == len(keys):
                print(f"Encoded {len(lock)}/{len(keys)} proteins", flush=True)
    feature_lock = output / "features.json"
    write_json(feature_lock, lock, exclusive=True)
    for data in datasets:
        spec = dict(data.spec)
        spec["features_contract"] = ESMC_CONTRACT
        spec["features"] = binding(feature_lock)
        spec["graphs"] = binding(bound_path(spec["graphs"], data.path.parent))
        spec["splits"] = {
            split: {**entry, **binding(bound_path(entry, data.path.parent))}
            for split, entry in spec["splits"].items() if split in ("train", "val")
        }
        write_json(output / f"{data.endpoint}.json", spec, exclusive=True)
    write_json(output / "COMPLETE.json", {
        "proteins": len(lock), "features": binding(feature_lock), "contract": ESMC_CONTRACT,
        "compute_dtype": "bfloat16", "weight_sha256": WEIGHT_SHA256,
        "tokenizer_sha256": sha256(encoder / "tokenizer.json"),
    }, exclusive=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifests", "encoder", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.manifests, args.encoder, args.output)

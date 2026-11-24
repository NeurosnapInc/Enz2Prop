"""Encode unique sequence prefixes with frozen ProstT5, keeping residue-level AA2fold states."""

import argparse
import hashlib
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import torch

from enz2prop.data import Dataset
from enz2prop.features import PROSTT5_CONTRACT
from enz2prop.provenance import binding, bound_path, read_json, sha256, write_json


WEIGHTS = "85a7f30cbfdd6c685e31058ec0be04992df81726d8b626e5b51ef27bac32bd33"
MAX_PADDED_TOKENS = 8192


def sequences_from(specs, splits):
    sequences = {}
    for spec in specs:
        dataset = Dataset(spec)
        for split in splits:
            for row in dataset.rows(split):
                raw = row["sequence"]
                key = row["sequence_sha256"]
                if hashlib.sha256(raw.encode()).hexdigest() != key or not raw:
                    raise ValueError("Sequence does not match its registered row")
                prefix = raw.upper()[: PROSTT5_CONTRACT["max_length"]]
                sequences[key] = prefix.translate(str.maketrans("UZOB", "XXXX"))
    return sequences


def encode(assets, output, specs, splits, reuse=None):
    from transformers import T5Config, T5EncoderModel, T5Tokenizer

    assets = assets.resolve()
    output = output.resolve()
    receipt = read_json(assets / "ASSETS.json")
    if (
        receipt["revision"] != PROSTT5_CONTRACT["revision"]
        or receipt["files"]["pytorch_model.bin"]["sha256"] != WEIGHTS
    ):
        raise ValueError("Unexpected ProstT5 checkpoint")
    for name, info in receipt["files"].items():
        if sha256(assets / name) != info["sha256"]:
            raise ValueError(f"Changed encoder asset {name}")
    sequences = sequences_from(specs, splits)
    output.mkdir(parents=True, exist_ok=False)
    bank = output / "proteins"
    bank.mkdir()
    lock = {}
    if reuse is not None:
        base = read_json(reuse)
        if base["contract"] != PROSTT5_CONTRACT or base["assets"] != binding(
            assets / "ASSETS.json"
        ):
            raise ValueError("Incompatible existing protein bank")
        prior = read_json(bound_path(base["features"], reuse.parent))
        lock = {key: prior[key] for key in sequences.keys() & prior.keys()}
    todo = sorted(sequences.keys() - lock.keys(), key=lambda k: (len(sequences[k]), k))
    reused = len(lock)
    start = time.time()

    def progress():
        write_json(
            output / "progress.json",
            {
                "completed": len(lock) - reused,
                "to_encode": len(todo),
                "reused": reused,
                "started": start,
                "updated": time.time(),
            },
        )

    progress()
    batches = []
    if todo:
        tokenizer = T5Tokenizer.from_pretrained(
            assets, do_lower_case=False, legacy=True, local_files_only=True
        )
        prefix_id = tokenizer.convert_tokens_to_ids(PROSTT5_CONTRACT["prefix"])
        residues = sorted({c for key in todo for c in sequences[key]})
        residue_ids = {c: tokenizer.encode(c, add_special_tokens=False) for c in residues}
        if prefix_id == tokenizer.unk_token_id or any(
            len(ids) != 1 or ids[0] == tokenizer.unk_token_id for ids in residue_ids.values()
        ):
            raise ValueError("Unrecognized direction token or residue")
        tokens = {}
        batch = []
        for key in todo:
            seq = sequences[key]
            ids = tokenizer.encode(
                PROSTT5_CONTRACT["prefix"] + " " + " ".join(seq), add_special_tokens=True
            )
            expected = [prefix_id, *(residue_ids[c][0] for c in seq), tokenizer.eos_token_id]
            if ids != expected:
                raise ValueError(f"Residue alignment failed for {key}")
            tokens[key] = torch.tensor(ids, dtype=torch.long)
            if batch and ((len(batch) + 1) * len(ids) > MAX_PADDED_TOKENS or len(batch) == 32):
                batches.append(batch)
                batch = []
            batch.append(key)
        if batch:
            batches.append(batch)
        batches.sort(key=lambda group: group[0])
        write_json(
            output / "alignment.json",
            {
                "direction_token": PROSTT5_CONTRACT["prefix"],
                "prefix_id": prefix_id,
                "eos_id": tokenizer.eos_token_id,
                "checked_sequences": len(tokens),
                "batches": len(batches),
                "padded_token_cap": MAX_PADDED_TOKENS,
            },
            exclusive=True,
        )
        # The official checkpoint packs hundreds of tensor views into a single storage.
        # Opening that storage on CPU once avoids re-reading it per key during HF meta inspection.
        state = torch.load(
            assets / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True
        )
        model, loading = T5EncoderModel.from_pretrained(
            None,
            config=T5Config.from_pretrained(assets, local_files_only=True),
            state_dict=state,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            output_loading_info=True,
        )
        del state
        tied = {"encoder.embed_tokens.weight", "shared.weight"}
        missing = set(loading["missing_keys"])
        if (
            missing - tied
            or missing == tied
            or loading["mismatched_keys"]
            or loading["error_msgs"]
            or any(
                not (k.startswith("decoder.") or k == "lm_head.weight")
                for k in loading["unexpected_keys"]
            )
            or model.shared.weight is not model.encoder.embed_tokens.weight
        ):
            raise ValueError(f"Incomplete ProstT5 encoder ({sorted(missing)})")
        if (model.config.num_layers, model.config.d_model) != (24, 1024):
            raise ValueError("Wrong ProstT5 architecture")
        model.requires_grad_(False).eval().to("cuda")
        with torch.inference_mode():
            for index, group in enumerate(batches):
                ids = torch.nn.utils.rnn.pad_sequence(
                    [tokens[k] for k in group],
                    batch_first=True,
                    padding_value=tokenizer.pad_token_id,
                ).cuda()
                hidden = model(
                    input_ids=ids, attention_mask=ids.ne(tokenizer.pad_token_id)
                ).last_hidden_state
                values = hidden.float().cpu().numpy()
                for i, key in enumerate(group):
                    length = len(sequences[key])
                    real = values[i, 1 : length + 1]
                    if real.shape != (length, 1024) or not np.isfinite(real).all():
                        raise ValueError(f"Invalid residue states for {key}")
                    path = bank / f"{key}.npy"
                    np.save(path, real, allow_pickle=False)
                    lock[key] = binding(path)
                if index % 8 == 0 or index + 1 == len(batches):
                    progress()
    if set(lock) != set(sequences):
        raise ValueError("Incomplete residue bank")
    path = output / "FEATURE_LOCK.json"
    write_json(path, lock, exclusive=True)
    write_json(
        output / "COMPLETE.json",
        {
            "contract": PROSTT5_CONTRACT,
            "features": binding(path),
            "assets": binding(assets / "ASSETS.json"),
            "proteins": len(lock),
            "encoded": len(todo),
            "reused": reused,
            "forward_batches": len(batches),
            "splits": list(splits),
            "specs": [binding(spec) for spec in specs],
            "encoder_updates": 0,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "sentencepiece")
            },
        },
        exclusive=True,
    )
    print(f"Verified {len(lock)} proteins; newly encoded {len(todo)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--specs", nargs="+", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), required=True)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    encode(**vars(args))

"""Offline raw-sequence/SMILES inference for the three-seed KERMT encoder ablations."""

from argparse import Namespace
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch

from .config import ENDPOINTS, ModelConfig
from .features import ESMC_CONTRACT, FEATURE_CONTRACT, KERMT_CONTRACT
from .models.shared_first import Enz2Prop
from .provenance import sha256

FORMAT = "enz2prop-shared-first-raw-v1"
PROTEIN_WEIGHTS_SHA = "526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce"
ESM2_WEIGHTS_SHA = "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
ATOM_OPTIONS = (
    "backbone",
    "hidden_size",
    "depth",
    "dropout",
    "activation",
    "num_mt_block",
    "num_attn_head",
    "embedding_output_type",
    "bias",
    "dense",
    "undirected",
    "bond_drop_rate",
    "no_cache",
    "use_cuikmolmaker_featurization",
)


def frozen_pair_payload(protein_dir, atom_checkpoint, *, protein_encoder=ESMC_CONTRACT["encoder"]):
    """Read the matching frozen residue encoder, tokenizer and KERMT weights."""
    from transformers import AutoModel

    protein_dir = Path(protein_dir)
    esm2 = protein_encoder == FEATURE_CONTRACT["encoder"]
    expected = ESM2_WEIGHTS_SHA if esm2 else PROTEIN_WEIGHTS_SHA
    protein_config = json.loads((protein_dir / "config.json").read_text())
    if (
        protein_encoder not in (FEATURE_CONTRACT["encoder"], ESMC_CONTRACT["encoder"])
        or protein_config["model_type"] != ("esm" if esm2 else "esmc")
        or sha256(protein_dir / "model.safetensors") != expected
        or sha256(atom_checkpoint) != KERMT_CONTRACT["weights"]
    ):
        raise ValueError("Frozen public encoder weights differ from the feature contract")
    protein, loading = AutoModel.from_pretrained(
        protein_dir,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32 if esm2 else torch.bfloat16,
        output_loading_info=True,
        **({"add_pooling_layer": False, "attn_implementation": "eager"} if esm2 else {}),
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise ValueError(f"Incomplete {protein_encoder} encoder")
    with torch.serialization.safe_globals([Namespace]):
        raw = torch.load(atom_checkpoint, map_location="cpu", weights_only=True)
    atom_options = {key: getattr(raw["args"], key) for key in ATOM_OPTIONS}
    if atom_options["use_cuikmolmaker_featurization"] or atom_options["bond_drop_rate"]:
        raise ValueError("Expected deterministic RDKit molecular inference")
    return {
        "protein_config": protein_config,
        "protein_weights": protein.state_dict(),
        "tokenizer": {
            n: (protein_dir / n).read_text() for n in (("vocab.txt",) if esm2 else TOKENIZER_FILES)
        },
        "atom_options": atom_options,
        "atom_weights": {
            n.removeprefix("kermt."): v
            for n, v in raw["state_dict"].items()
            if n.startswith("kermt.")
        },
    }


def kermt_head(options, *, architecture=None):
    # Earlier joint KERMT bundles identify the head through its config and use explicit attention.
    if options.get("name") == "kermt_cached":
        if options.get("global_skips", True) is not True:
            raise ValueError("The original joint KERMT checkpoint includes both global skips")
        options = {**options, "name": "enz2prop", "molecule_encoder": "kermt", "freeze_chem": True}
        architecture = "shared_first_v1"
    config = ModelConfig(**options)
    if config.molecule_encoder != "kermt" or architecture not in (
        None,
        "enz2prop",
        "shared_first_v1",
    ):
        raise ValueError("Expected a joint KERMT checkpoint")
    return Enz2Prop(config, sdpa=architecture != "shared_first_v1")


def pack_checkpoint(
    protein_dir,
    atom_checkpoint,
    members,
    output,
    *,
    architecture="shared_first_v1",
):
    """Package only fitted weights, tokenizer information, architecture and TRAIN scalers."""
    output = Path(output)
    if architecture not in ("shared_first_v1", "enz2prop"):
        raise ValueError("Expected a joint KERMT checkpoint")
    if output.exists():
        raise FileExistsError(output)
    heads = []
    for seed, path, expected_sha in members:
        if sha256(path) != expected_sha:
            raise ValueError("A selected joint checkpoint changed")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if (
            ck["seed"] != seed
            or ck["architecture"] != architecture
            or ck["endpoints"] != list(ENDPOINTS)
            or ck["target_space"] != "log10"
            or (
                ck["config"]["model"].get("name") != "kermt_cached"
                and ck["config"]["model"].get("molecule_encoder") != "kermt"
            )
        ):
            raise ValueError("Invalid selected joint member")
        heads.append(
            {
                "seed": seed,
                "architecture": architecture,
                "weights": ck["state_dict"],
                "model": ck["config"]["model"],
                "scales": {
                    ep: {k: ck["scalers"][ep][k] for k in ("mean", "std")} for ep in ENDPOINTS
                },
            }
        )
    if [head["seed"] for head in heads] != [0, 10, 20] or any(
        h["scales"] != heads[0]["scales"] or h["model"] != heads[0]["model"] for h in heads
    ):
        raise ValueError("Expected registered seeds in order and common training scalers")
    value = {
        "format": FORMAT,
        "endpoints": list(ENDPOINTS),
        "target_space": "log10",
        **frozen_pair_payload(
            protein_dir, atom_checkpoint, protein_encoder=heads[0]["model"]["protein_encoder"]
        ),
        "heads": heads,
    }
    with NamedTemporaryFile(
        dir=output.parent, prefix=f".{output.name}.", suffix=".partial"
    ) as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, output)


class FrozenPairEncoder:
    """Recover the same residue and atom features from an offline checkpoint."""

    def __init__(self, cp, device):
        from kermt.model.models import KERMTEmbedding
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.device = torch.device(device)
        conf = dict(cp["protein_config"])
        model_type = conf.pop("model_type")
        self.esm2 = model_type == "esm"
        contract = FEATURE_CONTRACT if self.esm2 else ESMC_CONTRACT
        if model_type not in ("esm", "esmc") or (
            conf["num_hidden_layers"],
            conf["hidden_size"],
        ) != (contract["layer"], contract["width"]):
            raise ValueError("Invalid protein encoder architecture")
        if self.esm2:
            vocabulary = cp["tokenizer"]["vocab.txt"].splitlines()
            self.residue_ids = {residue: ix for ix, residue in enumerate(vocabulary)}
            if (
                len(self.residue_ids) != conf["vocab_size"]
                or self.residue_ids["<pad>"] != conf["pad_token_id"]
            ):
                raise ValueError("Invalid offline ESM2 vocabulary")
        else:
            if set(cp["tokenizer"]) != set(TOKENIZER_FILES):
                raise ValueError("Incomplete offline tokenizer")
            with TemporaryDirectory(prefix="enz2prop-tokenizer-") as temp:
                temp = Path(temp)
                (temp / "config.json").write_text(json.dumps(cp["protein_config"]))
                for name in TOKENIZER_FILES:
                    (temp / name).write_text(cp["tokenizer"][name])
                self.tokenizer = AutoTokenizer.from_pretrained(
                    temp, local_files_only=True, trust_remote_code=False
                )
        config = AutoConfig.for_model(model_type, **conf)
        self.protein = AutoModel.from_config(
            config,
            dtype=torch.float32 if self.esm2 else torch.bfloat16,
            trust_remote_code=False,
            **({"add_pooling_layer": False, "attn_implementation": "eager"} if self.esm2 else {}),
        )
        self.protein.load_state_dict(cp["protein_weights"], strict=True, assign=True)
        self.protein.to(self.device).eval().requires_grad_(False)
        self.atom_options = Namespace(**cp["atom_options"], cuda=self.device.type == "cuda")
        self.atoms = KERMTEmbedding(self.atom_options)
        self.atoms.load_state_dict(cp["atom_weights"], strict=True, assign=True)
        self.atoms.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode_protein(self, sequence):
        sequence = "".join(sequence.split()).upper()[: ESMC_CONTRACT["max_length"]]
        if not sequence:
            raise ValueError("A nonempty protein sequence is required")
        if self.esm2:
            alphabet = self.residue_ids
            ids = [alphabet.get(residue, alphabet["<unk>"]) for residue in sequence]
            # Match the reference extraction: crop tokens after adding BOS/EOS.
            tokens = ([alphabet["<cls>"], *ids, alphabet["<eos>"]])[:1024]
            batch = torch.tensor([tokens], device=self.device)
            return self.protein(input_ids=batch).last_hidden_state[:, 1 : len(ids) + 1].float()
        t = self.tokenizer
        tokens = t(sequence, return_tensors="pt", return_token_type_ids=False)
        ids = t.convert_tokens_to_ids(list(sequence))
        if t.unk_token_id in ids or tokens["input_ids"][0].tolist() != [
            t.bos_token_id,
            *ids,
            t.eos_token_id,
        ]:
            raise ValueError("Unrecognized residue or misaligned tokenization")
        return self.protein(**tokens.to(self.device)).last_hidden_state[:, 1:-1].float()

    @torch.inference_mode()
    def encode(self, sequence, smiles):
        from kermt.data import mol2graph
        from rdkit import Chem

        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError("A nonempty valid substrate SMILES is required")
        protein = self.encode_protein(sequence)
        context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with context:
            graph = mol2graph([smiles], {}, self.atom_options)
            if graph.a_scope.tolist() != [[1, molecule.GetNumAtoms()]]:
                raise ValueError("Invalid molecular token alignment")
            states = self.atoms(graph.get_components())
        atoms = ((states["atom_from_atom"] + states["atom_from_bond"]) * 0.5)[1:].unsqueeze(0)
        return {
            "protein": protein,
            "atoms": atoms,
            "protein_valid": torch.ones(protein.shape[:2], device=self.device, dtype=torch.bool),
            "atom_valid": torch.ones(atoms.shape[:2], device=self.device, dtype=torch.bool),
        }


class JointPredictor(FrozenPairEncoder):
    """All learned tensors come from the supplied checkpoint. Outputs are in log10 units."""

    def __init__(self, checkpoint, device="cpu"):
        cp = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if (
            cp.get("format") != FORMAT
            or cp["endpoints"] != list(ENDPOINTS)
            or cp["target_space"] != "log10"
            or [head["seed"] for head in cp["heads"]] != [0, 10, 20]
        ):
            raise ValueError("Unsupported Enz2Prop ensemble checkpoint")
        super().__init__(cp, device)
        self.heads = []
        for member in cp["heads"]:
            net = kermt_head(member["model"], architecture=member.get("architecture"))
            net.load_state_dict(member["weights"], strict=True, assign=True)
            net.to(self.device).eval().requires_grad_(False)
            self.heads.append((net, member["scales"]))

    @torch.inference_mode()
    def predict(self, sequence, smiles):
        batch = self.encode(sequence, smiles)
        scores = {ep: [] for ep in ENDPOINTS}
        for net, scales in self.heads:
            outputs = net(batch)
            for ep, z in outputs.items():
                value = (z * scales[ep]["std"] + scales[ep]["mean"]).item()
                if not math.isfinite(value):
                    raise ValueError("Nonfinite prediction")
                scores[ep].append(value)
        return {ep: math.fsum(v) / len(v) for ep, v in scores.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sequence")
    parser.add_argument("smiles")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(
        json.dumps(JointPredictor(args.checkpoint, args.device).predict(args.sequence, args.smiles))
    )

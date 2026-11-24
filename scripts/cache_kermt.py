"""Extract the frozen NV-KERMT-70M-v2 atom states for TRAIN/VAL on the execution host."""

import argparse
from pathlib import Path
import subprocess

import torch

from enz2prop.config import ENDPOINTS
from enz2prop.data import Dataset
from enz2prop.features import KERMT_CONTRACT
from enz2prop.provenance import binding, bound_path, sha256, write_json


def prepare(manifests, weights, output):
    from kermt.data import mol2graph
    from kermt.model import models
    from rdkit import Chem, rdBase

    source = Path(models.__file__).resolve().parents[2]
    rev = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if rev != KERMT_CONTRACT["source"] or sha256(weights) != KERMT_CONTRACT["weights"]:
        raise ValueError("Unexpected KERMT source or checkpoint")
    if subprocess.check_output(["git", "-C", source, "status", "--porcelain", "--", "kermt"]):
        raise ValueError("KERMT encoder source differs from release")
    datasets = [Dataset(manifests / f"{ep}.json") for ep in ENDPOINTS]
    smiles = {}
    for dataset in datasets:
        for split in ("train", "val"):
            for row in dataset.rows(split):
                key, value = row["graph_key"], row["smiles"]
                if smiles.setdefault(key, value) != value:
                    raise ValueError(f"Inconsistent molecular identity for {key}")
    if output.exists():
        raise FileExistsError(output)
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(weights, weights_only=True, map_location="cpu")
    args = checkpoint["args"]
    if args.use_cuikmolmaker_featurization or args.bond_drop_rate or args.hidden_size != 800:
        raise ValueError("Expected the released RDKit encoder settings")
    encoder = models.KERMTEmbedding(args)
    encoder.load_state_dict(
        {
            k.removeprefix("kermt."): v
            for k, v in checkpoint["state_dict"].items()
            if k.startswith("kermt.")
        },
        strict=True,
    )
    del checkpoint
    encoder.cuda().eval().requires_grad_(False)
    output.mkdir(parents=True)
    bank = {}
    with torch.inference_mode():
        for key, value in sorted(smiles.items()):
            graph = mol2graph([value], {}, args)
            atoms = Chem.MolFromSmiles(value).GetNumAtoms()
            if graph.a_scope.tolist() != [[1, atoms]] or atoms < 1:
                raise ValueError(f"Invalid atom alignment for {key}")
            states = encoder(graph.get_components())
            value = ((states["atom_from_atom"] + states["atom_from_bond"]) * 0.5)[1:].cpu()
            if value.shape != (atoms, 800) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid KERMT output for {key}")
            bank[key] = value.contiguous().clone()
            if len(bank) % 250 == 0:
                print(f"Encoded substrates {len(bank)}/{len(smiles)}", flush=True)
    path = output / "atoms.pt"
    torch.save(bank, path)
    atoms_binding = binding(path)
    for dataset in datasets:
        spec = dict(dataset.spec)
        spec["graph_contract"] = KERMT_CONTRACT
        spec["graphs"] = atoms_binding
        spec["features"] = binding(bound_path(spec["features"], dataset.path.parent))
        spec["splits"] = {
            s: {**e, **binding(bound_path(e, dataset.path.parent))}
            for s, e in spec["splits"].items()
            if s in ("train", "val")
        }
        write_json(output / f"{dataset.endpoint}.json", spec, exclusive=True)
    write_json(
        output / "COMPLETE.json",
        {
            "contract": KERMT_CONTRACT,
            "atom_bank": atoms_binding,
            "substrates": len(bank),
            "rdkit": rdBase.rdkitVersion,
            "encoder_parameters": sum(p.numel() for p in encoder.parameters()),
        },
        exclusive=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifests", "weights", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.manifests, args.weights, args.output)

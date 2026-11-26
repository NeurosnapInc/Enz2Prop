"""Prepare frozen CheMeleon, KERMT or Mole-BERT atom embeddings from endpoint manifests."""

import argparse
import ast
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import subprocess
import sys

import torch
from rdkit import Chem, rdBase

from .cache import endpoint_datasets, raw_inputs, write_manifests
from .contracts import ATOM_CONTRACTS
from .provenance import binding, sha256, write_json


def verify_checkout(source, revision, paths):
    rev = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", source, "diff", "HEAD", "--", *paths])
    if rev != revision or changed:
        raise ValueError(f"Encoder source must match revision {revision}")


def load_source(name, path, *, gin_only=False):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # PyG inspects the class's module when constructing MessagePassing.
    if gin_only:
        # Upstream imports torch_scatter for GCN. The reported GIN uses only native PyG.
        tree = ast.parse(path.read_text(), filename=str(path))
        tree.body = [
            node
            for node in tree.body
            if not (isinstance(node, ast.ImportFrom) and node.module == "torch_scatter")
        ]
        exec(compile(tree, str(path), "exec"), module.__dict__)
    else:
        spec.loader.exec_module(module)
    return module


def make_encoder(name, weights, source, device):
    if name == "molebert":
        from torch_geometric.data import Batch

        if source is None:
            raise ValueError("Mole-BERT requires its authors' checkout (--source)")
        verify_checkout(source, ATOM_CONTRACTS[name]["source"], ["loader.py", "model.py"])
        graph = load_source("enz2prop_molebert_loader", source / "loader.py")
        model = load_source("enz2prop_molebert_model", source / "model.py", gin_only=True)
        net = model.GNN(5, 300, JK="last", drop_ratio=0, gnn_type="gin")
        net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
        net.to(device).eval().requires_grad_(False)

        def encode(smiles, mols):
            batch = Batch.from_data_list([graph.mol_to_graph_data_obj_simple(m) for m in mols])
            batch = batch.to(device)
            return net(batch.x, batch.edge_index, batch.edge_attr)

        return encode, sum(p.numel() for p in net.parameters())

    if name == "chemeleon":
        from chemprop.data import BatchMolGraph
        from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
        from chemprop.nn import BondMessagePassing

        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        net = BondMessagePassing(**checkpoint["hyper_parameters"])
        net.load_state_dict(checkpoint["state_dict"], strict=True)
        net.to(device).eval().requires_grad_(False)
        featurize = SimpleMoleculeMolGraphFeaturizer()

        def encode(smiles, mols):
            graph = BatchMolGraph([featurize(m) for m in mols])
            graph.to(device)
            return net(graph)

        return encode, sum(p.numel() for p in net.parameters())

    from kermt.data import mol2graph
    from kermt.model import models

    verify_checkout(
        Path(models.__file__).resolve().parents[2], ATOM_CONTRACTS[name]["source"], ["kermt"]
    )
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(weights, weights_only=True, map_location="cpu")
    args = checkpoint["args"]
    args.cuda = device.type == "cuda"
    if args.use_cuikmolmaker_featurization or args.bond_drop_rate or args.hidden_size != 800:
        raise ValueError("Expected the released KERMT RDKit settings")
    net = models.KERMTEmbedding(args)
    net.load_state_dict(
        {
            k.removeprefix("kermt."): v
            for k, v in checkpoint["state_dict"].items()
            if k.startswith("kermt.")
        },
        strict=True,
    )
    net.to(device).eval().requires_grad_(False)

    def encode(smiles, mols):
        with torch.cuda.device(device) if args.cuda else nullcontext():
            graph = mol2graph(smiles, {}, args)
            if graph.a_scope.tolist() != [[1, mols[0].GetNumAtoms()]]:
                raise ValueError("KERMT atom indices differ from the input molecule")
            states = net(graph.get_components())
        return ((states["atom_from_atom"] + states["atom_from_bond"]) * 0.5)[1:]

    return encode, sum(p.numel() for p in net.parameters())


@torch.inference_mode()
def prepare(
    name, manifests, weights, output, *, source=None, device="cuda", splits=("train", "val")
):
    contract = ATOM_CONTRACTS[name]
    if output.exists():
        raise FileExistsError(output)
    if sha256(weights) != contract["weights"]:
        raise ValueError(f"Unexpected {name} checkpoint")
    datasets = endpoint_datasets(manifests)
    pairs = sorted(raw_inputs(datasets, splits, field="smiles", key="graph_key").items())
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    encode, parameter_count = make_encoder(name, weights, source, device)
    # The published KERMT extraction runs the graph encoder on one molecule at a time.
    size = 1 if name == "kermt" else 64
    bank = {}
    for start in range(0, len(pairs), size):
        keys, smiles = zip(*pairs[start : start + size], strict=True)
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        if any(m is None or not m.GetNumAtoms() for m in mols):
            raise ValueError(f"Invalid substrate in batch starting at {keys[0]}")
        counts = [m.GetNumAtoms() for m in mols]
        vectors = encode(list(smiles), mols).cpu()
        if (
            vectors.shape != (sum(counts), contract["width"])
            or vectors.dtype != torch.float32
            or not torch.isfinite(vectors).all()
        ):
            raise ValueError(f"Invalid {name} atom states for {keys[0]}")
        for key, values in zip(keys, vectors.split(counts), strict=True):
            bank[key] = values.contiguous().clone()
    output.mkdir(parents=True, exist_ok=False)
    path = output / "atoms.pt"
    torch.save(bank, path)
    write_manifests(datasets, splits, output, field="graphs", bank=path, contract=contract)
    write_json(
        output / "COMPLETE.json",
        {
            "contract": contract,
            "atom_bank": binding(path),
            "substrates": len(bank),
            "rdkit": rdBase.rdkitVersion,
            "encoder_parameters": parameter_count,
            "splits": list(splits),
        },
        exclusive=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(ATOM_CONTRACTS))
    for arg in ("manifests", "weights", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--source", type=Path, help="Mole-BERT authors' checkout")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val")
    )
    prepare(**vars(parser.parse_args()))

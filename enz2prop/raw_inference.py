"""Offline raw sequence and SMILES prediction with the released joint checkpoint."""

from dataclasses import replace
import math
import torch
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem
from transformers import AutoConfig, AutoModel

from .config import ENDPOINTS, from_dict
from .models.shared_first import Enz2Prop


class RawPredictor:
    def __init__(self, path, device):
        self.device = device
        p = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        if p["format"] != "shared-first-esm2-chem-v1" or [m["seed"] for m in p["members"]] != [
            0,
            10,
            20,
        ]:
            raise ValueError("Expected the released three-seed Enz2Prop checkpoint")
        opts = dict(p["protein_config"])
        if opts.pop("model_type") != "esm":
            raise ValueError("Expected an ESM2 protein encoder")
        self.esm = AutoModel.from_config(
            AutoConfig.for_model("esm", **opts),
            add_pooling_layer=False,
            attn_implementation="eager",
            dtype=torch.float32,
        )
        self.esm.load_state_dict(p["protein_state"], strict=True, assign=True)
        self.esm.to(device).eval()
        from chemprop.nn import BondMessagePassing

        self.chem = BondMessagePassing(**p["chem_hparams"])
        self.chem.load_state_dict(
            {k.removeprefix("chem."): v for k, v in p["chem_state"].items()}, strict=True
        )
        self.chem.to(device).eval()
        self.graph = SimpleMoleculeMolGraphFeaturizer()
        self.vocab = {v: i for i, v in enumerate(p["vocabulary"])}
        self.members = []
        for m in p["members"]:
            model = from_dict(m["config"]).model
            if model.name != "d01" or not model.freeze_chem:
                raise ValueError("Unexpected reference checkpoint configuration")
            net = Enz2Prop(replace(model, name="enz2prop"))
            net.load_state_dict(m["state_dict"], strict=True)
            self.members.append((net.to(device).eval(), m["scalers"]))

    @torch.inference_mode()
    def predict(self, seq, smiles):
        seq = "".join(seq.split()).upper()[:1023]
        molecule = Chem.MolFromSmiles(smiles)
        if not seq or molecule is None or not molecule.GetNumAtoms():
            raise ValueError("Expected a nonempty protein sequence and valid substrate SMILES")
        vocab = self.vocab
        ids = ([vocab["<cls>"]] + [vocab.get(x, vocab["<unk>"]) for x in seq] + [vocab["<eos>"]])[
            :1024
        ]
        protein = self.esm(torch.tensor([ids], device=self.device)).last_hidden_state[
            :, 1 : 1 + len(seq)
        ]
        g = BatchMolGraph([self.graph(molecule)])
        g.to(self.device)
        atoms = self.chem(g).unsqueeze(0)
        b = dict(
            protein=protein,
            atoms=atoms,
            protein_valid=torch.ones(protein.shape[:2], dtype=torch.bool, device=self.device),
            atom_valid=torch.ones(atoms.shape[:2], dtype=torch.bool, device=self.device),
        )
        values = {ep: [] for ep in ENDPOINTS}
        for net, scalers in self.members:
            y = net(b)
            for ep, s in scalers.items():
                values[ep].append((y[ep] * s["std"] + s["mean"]).item())
        return {ep: math.fsum(v) / len(v) for ep, v in values.items()}

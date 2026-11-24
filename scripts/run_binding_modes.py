"""Register six joint fits, check the real raw-input path, train, and freeze both readouts."""

import argparse
import gc
import math
from pathlib import Path
import traceback

import torch

from enz2prop.binding_contacts import ContactEncoder
from enz2prop.binding_data import BindingDataset, collate_registers, chemical_anchors
from enz2prop.binding_training import fit
from enz2prop.config import load_config, from_dict
from enz2prop.features import ESMC_CONTRACT, KERMT_CONTRACT
from enz2prop.joint_inference import FrozenPairEncoder, frozen_pair_payload
from enz2prop.models.binding_modes import ARMS, CHUNK, RANK, WIDTH, DELTA_PENALTY, BindingModes
from enz2prop.provenance import (
    binding,
    read_json,
    runtime_record,
    sha256,
    source_record,
    write_json,
)
from enz2prop.train import set_seed
from run_shared_first import finalize


@torch.inference_mode()
def real_check(data, root, protein, atom):
    from rdkit import Chem

    set_seed(5812)
    raw_encoder = FrozenPairEncoder(frozen_pair_payload(protein, atom), "cuda")
    topology = ContactEncoder.from_assets(root / "contact-encoder", "cuda")
    rows = [data.train[i] for i in (0, len(data.train) // 2, -1)]
    models = {arm: BindingModes(arm, data.scalers).cuda().eval() for arm in ARMS}
    err = {arm: 0.0 for arm in ARMS}
    p_rel = a_abs = 0.0
    for row in rows:
        raw = raw_encoder.encode(row["sequence"], row["smiles"])
        ids, weights = topology.neighbors(row["sequence"])
        cached = data.inputs([row], "cuda")
        assert torch.equal(ids, cached["neighbors"][0])
        torch.testing.assert_close(weights, cached["contact_p"][0], atol=2e-5, rtol=2e-5)
        local = chemical_anchors(Chem.MolFromSmiles(row["smiles"]))
        raw.update(collate_registers([(ids, weights)], [local], "cuda"))
        for key in ("anchor", "rooted", "protein_valid", "atom_valid"):
            assert torch.equal(raw[key], cached[key])
        p_rel = max(
            p_rel, float((raw["protein"] - cached["protein"]).norm() / cached["protein"].norm())
        )
        a_abs = max(a_abs, float((raw["atoms"] - cached["atoms"]).abs().max()))
        for arm, net in models.items():
            err[arm] = max(err[arm], float((net(raw)[0] - net(cached)[0]).abs().max()))
    assert p_rel < 0.03 and a_abs < 1e-4 and max(err.values()) < 0.025
    return {
        "passed": True,
        "train_positions": [0, len(data.train) // 2, -1],
        "contact_graphs": "identical neighbor indices",
        "protein_relative_l2": p_rel,
        "atom_max_abs": a_abs,
        "head_max_abs_log10": err,
    }


def run(root, base):
    torch.set_num_threads(3)
    set_seed(0)
    config_path = root / "harness/configs/ablations/esmc-kermt.toml"
    config = load_config(config_path)
    data = BindingDataset(base, root)
    protein = base.parent / "enz2prop-esmc600/encoder"
    atom = base / "weights/kermt_contrastive_v2.0.pt"
    contact = read_json(root / "CONTACT_COMPLETE.json")
    if (len(data.train), len(data.val), contact["sequences"]) != (30176, 3353, 13846):
        raise ValueError("Unexpected dev memberships")
    if (
        contact["plan_sha256"] != sha256(root / "CONTACT_PLAN.json")
        or contact["test_access"]
        or any(
            from_dict(v["config"]) != config
            for v in read_json(base / "frozen.json")["references"].values()
        )
    ):
        raise ValueError("Registered inputs or recipe differ")
    plan = {
        "campaign": root.name,
        "dataset_id": data.release,
        "arms": list(ARMS),
        "seeds": [0, 10, 20],
        "fit_count": 6,
        "training_pairs": len(data.train),
        "validation_pairs": len(data.val),
        "contracts": data.contracts,
        "scalers": data.scalers,
        "training": config.to_dict()["training"],
        "membership": {ep: binding(ds.path) for ep, ds in data.views.items()},
        "architecture": {
            "version": "binding_modes_v1",
            "patch_width": WIDTH,
            "rank": RANK,
            "residue_chunk": CHUNK,
            "local_sequence_radius": 2,
            "contact_neighbors": 8,
            "contact_min_separation": 12,
            "paired": "F = mean(exp(o + r)); A = mean(exp(o))",
            "separate": "F = A * mean(exp(r))",
            "efficiency_correction": "zero-initialized additive linear global terms; outputs in raw log10 units",
            "correction_penalty_standardized": DELTA_PENALTY,
            "dropout": 0,
            "chemical_groups": "both orientations of each covalent bond and singleton ions; rooted radius-2 chiral Morgan + bond features",
            "molecular_training": "frozen KERMT; only downstream scorers train",
        },
        "contacts": binding(root / "CONTACT_COMPLETE.json"),
        "selections": "earliest strict minimum mean of 3 raw validation MAEs per joint seed; patience 12",
        "loss": "mean of observed TRAIN-standardized SmoothL1 per endpoint plus squared standardized delta penalty",
        "protein_encoder": ESMC_CONTRACT,
        "molecular_encoder": KERMT_CONTRACT,
        "reference": binding(base / "frozen.json"),
        "max_optimizer_updates": 6
        * config.training.epochs
        * math.ceil(len(data.train) / config.training.batch_size),
        "technical_verification": "algebra, padding, chirality, gradients and real raw/cached matches at 3 fixed TRAIN positions",
        "validation_diagnostics": "paired enzyme-cluster bootstrap for MAE/MSE and within-enzyme substrate turnover changes at Km within twofold; 2000 draws, seed 20261120",
        "heldout": "freeze all six joint checkpoints first; score both predeclared arms once per split; subset saved test vectors for OOD",
        "raw_deployment": "single offline file containing both ensembles and all three frozen auxiliaries/encoders",
        "source": source_record()["files"],
        "driver": binding(__file__),
        "finalizer": binding(Path(__file__).with_name("run_shared_first.py")),
        "runtime": runtime_record("cuda"),
    }
    write_json(root / "PLAN.json", plan, exclusive=True)
    plan_sha = sha256(root / "PLAN.json")
    data.preload("cuda")
    receipt = real_check(data, root, protein, atom)
    write_json(root / "REAL_INPUT_CHECK.json", dict(receipt, plan_sha256=plan_sha), exclusive=True)
    gc.collect()
    torch.cuda.empty_cache()
    for seed in (0, 10, 20):
        for arm in ARMS:
            fit(config, data, arm, seed, root / arm / "fits" / str(seed), plan_sha)
        matched = [read_json(root / a / "fits" / str(seed) / "first-step.json") for a in ARMS]
        if any(
            matched[0][k] != matched[1][k]
            for k in ("initial_sha256", "first_batch_sha256", "adam_states")
        ):
            raise ValueError("Paired arms did not start from matched tensors and batch")
    for arm in ARMS:
        finalize(data, root / arm, base, plan_sha)
    write_json(
        root / "FROZEN_BOTH.json",
        {
            "plan_sha256": plan_sha,
            "arms": {a: binding(root / a / "frozen.json") for a in ARMS},
            "validation": {a: binding(root / a / "COMPLETE.json") for a in ARMS},
            "fits": 6,
            "test_access": False,
        },
        exclusive=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    try:
        run(args.root.resolve(), args.reference.resolve())
    except Exception:
        write_json(
            args.root / "TRAINING_FAILED.json", {"error": traceback.format_exc()}, exclusive=True
        )
        raise

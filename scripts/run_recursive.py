"""Run the three registered recursive fits on the matched development split."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from check_recursive_export import check
from enz2prop.config import ENDPOINTS, load_config
from enz2prop.fragment_tree import ForestDataset
from enz2prop.joint_training import fit_joint
from enz2prop.models.recursive import RecursivePredictor, WIDTH, SLOTS
from enz2prop.provenance import (
    binding,
    read_json,
    write_json,
    sha256,
    source_record,
    runtime_record,
)
from enz2prop.recursive_inference import ARCH
from enz2prop.train import set_seed
from run_shared_first import finalize, SEEDS


def run(root, base):
    torch.set_num_threads(3)
    set_seed(0)
    cfg = load_config(root / "harness/configs/ablations/esmc-kermt.toml")
    cache = read_json(root / "cache/COMPLETE.json")
    assert cache["proteins"] == cache["encoded"] == 13846
    data = ForestDataset(root / "cache", base)
    assert len(data.train) == 30176 and len(data.val) == 3353
    assert (
        sha256(base / "frozen.json")
        == "d2a78975e8377e9bae3950923bc9bea00367e39514531c927ddc2645e4dd1728"
    )
    out = root / "run"
    out.mkdir(exist_ok=False)
    scripts = Path(__file__).resolve().parent
    plan = {
        "campaign": root.name,
        "architecture": ARCH,
        "width": WIDTH,
        "protein_attention_slots": SLOTS,
        "seeds": list(SEEDS),
        "fits": 3,
        "train_pairs": len(data.train),
        "validation_pairs": len(data.val),
        "dataset_id": data.release,
        "recipe": cfg.to_dict()["training"],
        "max_optimizer_steps_per_seed": ((len(data.train) + 31) // 32) * cfg.training.epochs,
        "selection": "earliest strictly lowest equal-weight mean validation MAE across three measured endpoints",
        "scalers": data.scalers,
        "contracts": data.contracts,
        "cache": binding(root / "cache/COMPLETE.json"),
        "reference": binding(base / "frozen.json"),
        "source": source_record()["files"],
        "runtime": runtime_record("cuda"),
        "scripts": {
            s: binding(scripts / s)
            for s in (
                "run_recursive.py",
                "run_shared_first.py",
                "cache_recursive.py",
                "check_recursive_export.py",
            )
        },
        "raw_check": "Three predeclared TRAIN positions 0, midpoint, last. Exact encoder features and 1e-5 log10 prediction tolerance before and after fits.",
        "heldout": "Freeze all three first; then score train, random test and four existing OOD cohorts. Reuse validation and subset saved test predictions.",
        "comparators": ["ESMC-KERMT width 256, uniform3", "curated OmniESI, uniform10"],
    }
    write_json(out / "PLAN.json", plan, exclusive=True)
    digest = sha256(out / "PLAN.json")
    data.preload("cuda")
    with TemporaryDirectory(dir=root, prefix="technical-") as temp:
        d = Path(temp)
        members = []
        for s in SEEDS:
            set_seed(s)
            net = RecursivePredictor()
            path = d / f"technical-{s}.pt"
            torch.save(
                dict(
                    seed=s,
                    architecture=ARCH,
                    config=cfg.to_dict(),
                    endpoints=list(ENDPOINTS),
                    target_space="log10",
                    scalers=data.scalers,
                    state_dict=net.state_dict(),
                ),
                path,
            )
            members.append((s, path, sha256(path)))
        proof = check(root, base, data, members, d / "technical-ensemble.pt")
        proof["technical_checkpoint_sha256"] = proof.pop("checkpoint")["sha256"]
        write_json(root / "REAL_INPUT_CHECK.json", dict(proof, plan_sha256=digest), exclusive=True)
    for s in SEEDS:
        fit_joint(
            cfg,
            data,
            s,
            out / "fits" / str(s),
            digest,
            model_factory=RecursivePredictor,
            architecture=ARCH,
        )
    finalize(data, out, base, digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    run(a.root.resolve(), a.base.resolve())

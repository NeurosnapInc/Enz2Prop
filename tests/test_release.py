from pathlib import Path

import pytest
import torch

from enz2prop import Enz2Prop
from enz2prop.config import ENDPOINTS, load_config
from enz2prop.contracts import ATOM_CONTRACTS, PROTEIN_CONTRACTS

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
REFERENCE = CONFIGS / "reference/enz2prop.toml"
VARIANTS = sorted((CONFIGS / "ablations/joint").glob("*.toml"))


def test_all_reported_recipes_are_present():
    ref = load_config(REFERENCE).model
    models = [ref, *(load_config(path).model for path in VARIANTS)]
    grid = {
        (p, m)
        for p in (ref.protein_encoder, "esmc_600m", "prostt5_aa2fold")
        for m in ("chemeleon", "kermt", "molebert")
    }
    sizes = {(p, "chemeleon") for p in ("esm2150", "esm23b", "esmc300", "esmc6b")}
    expected = {(p, m, False, False, True) for p, m in grid | sizes}
    for uniform, tied, skips in ((True, False, True), (False, True, True), (False, False, False)):
        expected.add((ref.protein_encoder, ref.molecule_encoder, uniform, tied, skips))
    actual = {
        (
            m.protein_encoder,
            m.molecule_encoder,
            m.uniform_attention,
            m.tied_exchange,
            m.global_skips,
        )
        for m in models
    }
    assert len(models) == len(expected) and actual == expected


@pytest.mark.parametrize("path", [REFERENCE, *VARIANTS], ids=lambda p: p.stem)
def test_joint_recipe(path):
    cfg = load_config(path)
    model = Enz2Prop(cfg.model).eval()
    assert cfg.training.batch_size == cfg.training.microbatch == 32
    assert model.p_stem[1].in_features == PROTEIN_CONTRACTS[cfg.model.protein_encoder]["width"]
    assert model.a_stem[1].in_features == ATOM_CONTRACTS[cfg.model.molecule_encoder]["width"]
    branches = list(model.branches.values())
    assert len({id(b.exchange) for b in branches}) == (1 if cfg.model.tied_exchange else 3)
    assert all(b.global_skips == cfg.model.global_skips for b in branches)
    for exchange in [model.shared_exchange, *(b.exchange for b in branches)]:
        assert exchange.p_att.uniform == exchange.a_att.uniform == cfg.model.uniform_attention
    batch = {
        "protein": torch.randn(2, 3, model.p_stem[1].in_features),
        "atoms": torch.randn(2, 2, model.a_stem[1].in_features),
        "protein_valid": torch.tensor([[True, True, False], [True, True, True]]),
        "atom_valid": torch.tensor([[True, False], [True, True]]),
    }
    with torch.no_grad():
        out = model(batch)
    assert tuple(out) == ENDPOINTS
    assert all(v.shape == (2,) and v.isfinite().all() for v in out.values())


@pytest.mark.parametrize("via_plan", [False, True], ids=["train", "run-plan"])
def test_train_and_evaluate_joint_config(tmp_path, via_plan):
    """Train, freeze and score through the CLI on tiny synthetic cache manifests."""
    from enz2prop.cli import main
    from enz2prop import Predictor
    from enz2prop.data import Dataset
    from enz2prop.evaluate import evaluate_bundle
    from enz2prop.provenance import binding, read_json, write_json

    cfg = tmp_path / "smoke.toml"
    cfg.write_text(
        f'extends = "{REFERENCE}"\n[model]\ninteraction_width = 8\n'
        "[training]\nepochs = 1\nwarmup_epochs = 0\nbatch_size = 2\nmicrobatch = 2\n"
    )
    datasets = tmp_path / "data"
    datasets.mkdir()
    molecule = ATOM_CONTRACTS["chemeleon"]
    protein = PROTEIN_CONTRACTS["esm2_t33_650M_UR50D"]
    torch.save(torch.ones(2, protein["width"]), datasets / "seq.pt")
    write_json(datasets / "features.json", {"s": binding(datasets / "seq.pt")})
    torch.save({"a": torch.ones(2, molecule["width"])}, datasets / "atoms.pt")
    for ep in ENDPOINTS:
        splits = {}
        for split, start in (("train", 0), ("val", 4)):
            rows = [
                dict(
                    row_index=i,
                    pair_id=str(i),
                    target=float(i),
                    observed=True,
                    graph_key="a",
                    sequence_sha256="s",
                )
                for i in range(start, start + 4)
            ]
            path = datasets / f"{ep}-{split}.json"
            write_json(path, rows)
            splits[split] = binding(path)
        write_json(
            datasets / f"{ep}.json",
            dict(
                schema_version=1,
                endpoint=ep,
                dataset_id="smoke",
                target_space="log10",
                splits=splits,
                features_contract=protein,
                graph_contract=molecule,
                graphs=binding(datasets / "atoms.pt"),
                features=binding(datasets / "features.json"),
            ),
        )
    out = tmp_path / "seed-0"
    if via_plan:
        plan, resolved = tmp_path / "plan.json", tmp_path / "resolved.json"
        write_json(
            plan,
            {
                "reference": str(REFERENCE),
                "runs": [
                    {
                        "id": "smoke",
                        "config": str(cfg),
                        "dataset": str(datasets),
                        "output": str(out),
                        "seed": 0,
                        "device": "cpu",
                    }
                ],
            },
        )
        main(["plan", str(plan), str(resolved)])
        main(["run-plan", str(resolved), "--receipt", str(tmp_path / "execution.json")])
    else:
        main(
            [
                "train",
                "--config",
                str(cfg),
                "--dataset",
                str(datasets),
                "--output",
                str(out),
                "--seed",
                "0",
                "--device",
                "cpu",
            ]
        )
    checkpoint = binding(out / "best.pt")
    spec = tmp_path / "spec.json"
    write_json(
        spec,
        dict(
            dataset_id="smoke",
            endpoints=list(ENDPOINTS),
            seeds=[0],
            members=[dict(endpoint=ep, seed=0, checkpoint=checkpoint) for ep in ENDPOINTS],
        ),
    )
    frozen = tmp_path / "frozen.json"
    main(["freeze", str(spec), str(frozen)])
    with pytest.raises(FileExistsError):
        main(["freeze", str(spec), str(frozen)])
    data = Dataset(datasets / "km.json")
    with pytest.raises(ValueError, match="frozen"):
        evaluate_bundle(out / "best.pt", checkpoint["sha256"], data, "test", tmp_path / "test.json")
    predicted = Predictor.from_manifest(frozen).predict(data.rows("val"), data=data)
    for ep in ENDPOINTS:
        scored = tmp_path / f"{ep}-scored.json"
        main(
            [
                "evaluate",
                "--checkpoint",
                checkpoint["path"],
                "--sha256",
                checkpoint["sha256"],
                "--dataset",
                str(datasets / f"{ep}.json"),
                "--split",
                "val",
                "--output",
                str(scored),
                "--device",
                "cpu",
            ]
        )
        assert read_json(scored)["predictions"] == pytest.approx(
            read_json(out / f"best-val-{ep}.json")["predictions"], abs=1e-5
        )
        assert predicted[ep] == pytest.approx(read_json(scored)["predictions"], abs=1e-5)
        metrics = tmp_path / f"{ep}-metrics.json"
        main(
            [
                "aggregate",
                "--manifest",
                str(frozen),
                "--endpoint",
                ep,
                "--output",
                str(metrics),
                str(scored),
            ]
        )
        assert read_json(metrics)["metrics"]["n"] == 4

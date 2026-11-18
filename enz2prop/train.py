"""One bounded member fit. No host orchestration, automatic retry or TEST access."""

import math
from pathlib import Path
import random
import traceback
import numpy as np
import torch
from torch.nn import functional as F

from .checkpoints import CHEMELEON_SHA256, save_bundle
from .config import Config, differences
from .data import Dataset, train_scaler, to_device
from .evaluate import predict_member, score, prediction_document
from .metrics import METRICS
from .models.d01 import build_model
from .provenance import sha256, source_record, runtime_record, write_json


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def epoch_plans(seed, rows, epochs):
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(rows))
        rng.shuffle(order)
        yield np.asarray(order, dtype=np.int32)


def rate_factor(step, batches, config):
    warm, total = config.warmup_epochs * batches, config.epochs * batches
    if step < warm:
        return 0.1 + 0.9 * step / max(1, warm - 1)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm - 1)))


def make_optimizer(model, config):
    groups = []
    for pretrained in (False, True):
        for decay in (False, True):
            named = [
                (n, p)
                for n, p in model.named_parameters()
                if p.requires_grad
                and n.startswith("chem.") == pretrained
                and (p.ndim >= 2) == decay
            ]
            if named:
                lr = config.lr_pretrained if pretrained else config.lr_new
                groups.append(
                    {
                        "params": [p for _, p in named],
                        "lr": lr,
                        "max_lr": lr,
                        "weight_decay": config.weight_decay if decay else 0,
                        "names": [n for n, _ in named],
                    }
                )
    if not groups:
        raise ValueError("No trainable parameters")
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, foreach=False)


def loss_sum(prediction, target, config):
    if config.loss == "smooth_l1":
        return F.smooth_l1_loss(prediction, target, beta=config.beta, reduction="sum")
    if config.loss == "mse":
        return F.mse_loss(prediction, target, reduction="sum")
    return F.l1_loss(prediction, target, reduction="sum")


def fit(config, dataset, asset, output, *, seed, device="cuda"):
    """Fit one independent endpoint/seed into a new directory. Existing runs refuse."""
    c = config.training
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    names = list(dict.fromkeys([*c.metrics, c.selection_metric]))
    if any(n not in METRICS for n in names):
        raise ValueError("Unregistered metric")
    if METRICS[c.selection_metric].direction != c.selection_mode:
        raise ValueError("Selection mode disagrees with metric direction")
    if sha256(asset) != CHEMELEON_SHA256:
        raise ValueError("Public CheMeleon checkpoint hash mismatch")
    data = Dataset(dataset)
    train, val = data.rows("train"), data.rows("val")
    train_ids = {r["pair_id"] for r in train}
    if train_ids & {r["pair_id"] for r in val}:
        raise ValueError("TRAIN/VAL pair overlap")
    scale = train_scaler(train)
    batches = math.ceil(len(train) / c.batch_size)
    per_epoch = sum(
        math.ceil(min(c.batch_size, len(train) - i) / c.microbatch)
        for i in range(0, len(train), c.batch_size)
    )
    budget = {
        "factories": 1,
        "epochs": c.epochs,
        "train_fw": c.epochs * per_epoch,
        "backwards": c.epochs * per_epoch,
        "optimizer_steps": c.epochs * batches,
        "val_fw": (c.epochs + 1) * math.ceil(len(val) / c.microbatch),
        "test_fw": 0,
    }
    provenance = {
        "source": source_record(),
        "runtime": runtime_record(device),
        "dataset_manifest_sha256": data.manifest_sha256,
        "train": data.contract("train", train),
        "val": data.contract("val", val),
        "public_checkpoint_sha256": CHEMELEON_SHA256,
        "seed": seed,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        {
            "config": config.to_dict(),
            "reference_differences": differences(Config(), config),
            "provenance": provenance,
            "budget": budget,
            "metrics": {
                n: {"version": METRICS[n].version, "direction": METRICS[n].direction} for n in names
            },
        },
        exclusive=True,
    )
    counts = {
        "factories": 0,
        "train_fw": 0,
        "backwards": 0,
        "optimizer_steps": 0,
        "val_fw": 0,
        "test_fw": 0,
    }
    try:
        torch.set_num_threads(3)
        set_seed(seed)
        counts["factories"] += 1
        model, hp = build_model(config.model, checkpoint=asset)
        write_json(
            output / "model.json",
            {
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "parameter_tensors": len(list(model.parameters())),
            },
            exclusive=True,
        )
        model.to(device)
        opt = make_optimizer(model, c)
        # Match original training's reset after construction/optimizer creation.
        set_seed(seed)
        best = math.inf if c.selection_mode == "min" else -math.inf
        step, patience, history = 0, 0, []
        selection = None
        for epoch, order in enumerate(epoch_plans(seed, len(train), c.epochs), 1):
            model.train()
            objective = 0.0
            for start in range(0, len(order), c.batch_size):
                ix = order[start : start + c.batch_size]
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:
                    group["lr"] = group["max_lr"] * rate_factor(step, batches, c)
                for j in range(0, len(ix), c.microbatch):
                    batch = to_device(
                        data.batch([train[int(k)] for k in ix[j : j + c.microbatch]]), device
                    )
                    counts["train_fw"] += 1
                    pred = model(batch)
                    loss = loss_sum(
                        pred, (batch["target"] - scale["mean"]) / scale["std"], c
                    ) / len(ix)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    counts["backwards"] += 1
                    loss.backward()
                    objective += float(loss.detach()) * len(ix)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), c.clip_norm, error_if_nonfinite=True
                )
                opt.step()
                counts["optimizer_steps"] += 1
                step += 1
            pred = predict_member(
                model,
                data,
                val,
                scale,
                device=device,
                microbatch=c.microbatch,
                counts=counts,
                count_key="val_fw",
            )
            met = score(val, pred, names)
            value = met[c.selection_metric]
            if value is None:
                raise ValueError("Checkpoint-selection metric is undefined")
            improved = value < best if c.selection_mode == "min" else value > best
            current = {"epoch": epoch, "step": step, "metric": c.selection_metric, "value": value}
            if improved:
                best, patience, selection = value, 0, current
                save_bundle(
                    output / "best.pt",
                    model,
                    config=config,
                    endpoint=data.endpoint,
                    scaler=scale,
                    chem_hparams=hp,
                    provenance=provenance,
                    selection=current,
                )
                write_json(
                    output / "best-val.json",
                    prediction_document(
                        data,
                        "val",
                        val,
                        pred,
                        member={"seed": seed, "checkpoint_sha256": sha256(output / "best.pt")},
                    ),
                )
            else:
                patience += 1
            save_bundle(
                output / "last.pt",
                model,
                config=config,
                endpoint=data.endpoint,
                scaler=scale,
                chem_hparams=hp,
                provenance=provenance,
                selection=current,
            )
            history.append(
                {
                    **current,
                    "metrics": met,
                    "improved": improved,
                    "train_objective": objective / len(train),
                    "patience_used": patience,
                }
            )
            write_json(output / "history.json", history)
            write_json(output / "counts.json", counts)
            if patience >= c.patience:
                break
        selected = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(selected["state_dict"], strict=True)
        replay = predict_member(
            model,
            data,
            val,
            scale,
            device=device,
            microbatch=c.microbatch,
            counts=counts,
            count_key="val_fw",
        )
        from .provenance import read_json

        original = read_json(output / "best-val.json")["predictions"]
        delta = max(abs(a - b) for a, b in zip(original, replay))
        if delta > 1e-5:
            raise ValueError("Selected validation replay differs")
        if any(counts[k] > budget[k] for k in counts):
            raise ValueError("Operation budget exceeded")
        write_json(output / "counts.json", counts)
        write_json(
            output / "COMPLETE.json",
            {
                "selected": selection,
                "checkpoint_sha256": sha256(output / "best.pt"),
                "validation_sha256": sha256(output / "best-val.json"),
                "replay_max_abs": delta,
                "counts": counts,
            },
            exclusive=True,
        )
        return output / "best.pt"
    except Exception:
        write_json(
            output / "FAILED.json",
            {"error": traceback.format_exc(), "counts": counts},
            exclusive=True,
        )
        raise

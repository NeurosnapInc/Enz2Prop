"""Fit and freeze one weights-only model per seed, selecting one epoch for all endpoints."""

import math
import time

import torch

from .config import ENDPOINTS
from .evaluate import prediction_document, score
from .models.shared_first import SharedFirst
from .provenance import read_json, sha256, write_json
from .train import epoch_plans, loss_sum, make_optimizer, rate_factor, set_seed

METRICS = ("mae", "mse", "rmse", "r2", "spearman")


def equal_endpoint_loss(predictions, targets, scales, n_rows, batch_size, recipe):
    # An epoch contributes the mean observed standardized loss of each endpoint equally.
    return sum(
        loss_sum(value, targets[ep], recipe)
        * (n_rows / (len(ENDPOINTS) * batch_size * scales[ep]["n"]))
        for ep, value in predictions.items()
    )


@torch.inference_mode()
def predict_validation(model, data, device, batch_size):
    model.eval()
    predictions = {ep: [] for ep in ENDPOINTS}
    for i in range(0, len(data.val), batch_size):
        out = model(data.inputs(data.val[i : i + batch_size], device))
        for ep in ENDPOINTS:
            scale = data.scalers[ep]
            x = out[ep] * scale["std"] + scale["mean"]
            if x.shape != (min(batch_size, len(data.val) - i),) or not torch.isfinite(x).all():
                raise ValueError(f"Invalid {ep} validation predictions")
            predictions[ep].extend(x.tolist())
    return predictions


def fit_joint(
    config,
    data,
    seed,
    directory,
    plan_sha,
    *,
    device="cuda",
    model_factory=None,
    architecture="shared_first_v1",
):
    c = config.training
    directory.mkdir(parents=True, exist_ok=False)
    if plan_sha is None:
        plan = directory / "plan.json"
        write_json(
            plan,
            {
                "config": config.to_dict(),
                "seed": seed,
                "dataset_id": data.release,
                "contracts": data.contracts,
                "scalers": data.scalers,
                "manifests": {ep: ds.manifest_sha256 for ep, ds in data.views.items()},
            },
            exclusive=True,
        )
        plan_sha = sha256(plan)
    set_seed(seed)
    model = (SharedFirst(config.model) if model_factory is None else model_factory()).to(device)
    optimizer = make_optimizer(
        model, c, fused=config.model.name == "enz2prop" and torch.device(device).type == "cuda"
    )
    set_seed(seed)
    batches = math.ceil(len(data.train) / c.batch_size)
    epochs = epoch_plans(seed, len(data.train), c.epochs)
    write_json(
        directory / "model.json",
        {
            "seed": seed,
            "parameters": sum(p.numel() for p in model.parameters()),
            **(
                {
                    "shared_parameters": sum(
                        p.numel()
                        for k, p in model.named_parameters()
                        if not k.startswith("branches.")
                    ),
                    "private_parameters_per_head": sum(
                        p.numel() for p in model.branches[ENDPOINTS[0]].parameters()
                    ),
                }
                if model_factory is None
                else {"architecture": architecture}
            ),
            "parameter_tensors": len(list(model.parameters())),
            "plan_sha256": plan_sha,
        },
        exclusive=True,
    )
    history, best, stale, step = [], math.inf, 0, 0
    for epoch, order in enumerate(epochs, 1):
        started = time.monotonic()
        model.train()
        for batch_number, start in enumerate(range(0, len(order), c.batch_size), 1):
            ix = order[start : start + c.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = group["max_lr"] * rate_factor(step, batches, c)
            for j in range(0, len(ix), c.microbatch):
                batch, masks, targets = data.batch(ix[j : j + c.microbatch], device)
                predictions = model(batch, masks)
                loss = equal_endpoint_loss(
                    predictions, targets, data.scalers, len(order), len(ix), c
                )
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.clip_norm, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1:
                grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
                write_json(
                    directory / "first-step.json",
                    {
                        "seed": seed,
                        "step": step,
                        "finite_gradients": sum(bool(g.isfinite().all()) for g in grads.values()),
                        "nonzero_gradients": sum(bool(g.count_nonzero()) for g in grads.values()),
                        "adam_states": len(optimizer.state),
                        "observed_heads": list(masks),
                        "loss": loss.detach().item(),
                        "device": str(next(model.parameters()).device),
                    },
                    exclusive=True,
                )
            if batch_number == 1 or batch_number % 25 == 0 or batch_number == batches:
                elapsed = time.monotonic() - started
                eta = (batches - batch_number) * elapsed / batch_number
                write_json(
                    directory / "progress.json",
                    {
                        "seed": seed,
                        "epoch": epoch,
                        "epoch_cap": c.epochs,
                        "batch": batch_number,
                        "batches": batches,
                        "epoch_seconds_elapsed": elapsed,
                        "train_epoch_seconds_remaining": eta,
                        "optimizer_steps": step,
                        "phase": "train" if batch_number < batches else "validation",
                    },
                )
                print(
                    f"seed {seed:02} | epoch {epoch:02}/{c.epochs} | batch {batch_number}/{batches} "
                    f"({100 * batch_number / batches:.0f}%) | training epoch ETA {eta:.0f}s",
                    flush=True,
                )
        preds = predict_validation(model, data, device, c.microbatch)
        metrics = {ep: score(data.validation[ep], preds[ep], METRICS) for ep in ENDPOINTS}
        macro = math.fsum(metrics[ep]["mae"] for ep in ENDPOINTS) / len(ENDPOINTS)
        improved = macro < best
        current = {"epoch": epoch, "step": step, "macro_mae": macro, "metrics": metrics}
        if improved:
            stale, best = 0, macro
            cp = {
                "architecture": architecture,
                "state_dict": model.state_dict(),
                "config": config.to_dict(),
                "endpoints": list(ENDPOINTS),
                "scalers": data.scalers,
                "seed": seed,
                "selection": current,
                "plan_sha256": plan_sha,
                "target_space": "log10",
            }
            if architecture == "enz2prop":
                cp["schema_version"] = 1
                cp["dataset_contracts"] = data.contracts
            temp = directory / "best.pt.partial"
            torch.save(cp, temp)
            temp.replace(directory / "best.pt")
            cp_hash = sha256(directory / "best.pt")
            for ep in ENDPOINTS:
                doc = prediction_document(
                    data.views[ep],
                    "val",
                    data.validation[ep],
                    preds[ep],
                    member={"seed": seed, "checkpoint_sha256": cp_hash},
                )
                write_json(directory / f"best-val-{ep}.json", doc)
        else:
            stale += 1
        elapsed = time.monotonic() - started
        history.append(dict(**current, improved=improved, patience=stale, seconds=elapsed))
        write_json(directory / "history.json", history)
        print(
            f"seed {seed} epoch {epoch} | "
            + " | ".join(f"{ep} MAE {metrics[ep]['mae']:.5f}" for ep in ENDPOINTS)
            + f" | best mean {best:.5f} | patience {stale}/{c.patience} | {elapsed:.1f}s",
            flush=True,
        )
        if stale >= c.patience:
            break
    selected = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(selected["state_dict"], strict=True)
    replay = predict_validation(model, data, device, c.microbatch)
    cp_hash = sha256(directory / "best.pt")
    deltas, files = {}, {}
    for ep in ENDPOINTS:
        path = directory / f"best-val-{ep}.json"
        doc = read_json(path)
        if doc["member"] != {"seed": seed, "checkpoint_sha256": cp_hash}:
            raise ValueError("Saved vector checkpoint mismatch")
        deltas[ep] = max(abs(x - y) for x, y in zip(doc["predictions"], replay[ep], strict=True))
        if deltas[ep] > 1e-5:
            raise ValueError(f"Selected checkpoint replay failed for {ep}: {deltas[ep]}")
        files[ep] = sha256(path)
    write_json(
        directory / "COMPLETE.json",
        {
            "plan_sha256": plan_sha,
            "seed": seed,
            "selected": selected["selection"],
            "epochs": len(history),
            "steps": step,
            "checkpoint_sha256": cp_hash,
            "prediction_sha256": files,
            "replay_max_abs": deltas,
            "test_forwards": 0,
        },
        exclusive=True,
    )

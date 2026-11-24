"""Joint observed-label supervision for both predeclared kinetic pooling rules."""

import hashlib
import math
from pathlib import Path
import time

import torch

from .config import ENDPOINTS
from .evaluate import prediction_document, score
from .joint_training import METRICS, equal_endpoint_loss
from .models.binding_modes import BindingModes, DELTA_PENALTY
from .provenance import sha256, write_json
from .train import epoch_plans, make_optimizer, rate_factor, set_seed


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def predict(model, rows, inputs, device, batch_size):
    model.eval()
    outputs = []
    for i in range(0, len(rows), batch_size):
        values, _ = model(inputs(rows[i : i + batch_size], device))
        outputs.append(values.cpu())
    values = torch.cat(outputs)
    if values.shape != (len(rows), len(ENDPOINTS)) or not torch.isfinite(values).all():
        raise ValueError("Invalid kinetic model output")
    return {ep: values[:, k].tolist() for k, ep in enumerate(ENDPOINTS)}


def fit(config, data, arm, seed, directory, plan_sha, device="cuda"):
    c = config.training
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    model = BindingModes(arm, data.scalers).to(device)
    initial = state_digest(model)
    optimizer = make_optimizer(model, c)
    set_seed(seed)
    steps = 0
    n = len(data.train)
    batches = math.ceil(n / c.batch_size)
    history = []
    best = math.inf
    stale = 0
    write_json(
        directory / "model.json",
        {
            "arm": arm,
            "seed": seed,
            "parameters": sum(v.numel() for v in model.parameters()),
            "initial_sha256": initial,
            "plan_sha256": plan_sha,
        },
        exclusive=True,
    )
    for epoch, order in enumerate(epoch_plans(seed, n, c.epochs), 1):
        t = time.time()
        model.train()
        for batch_no, start in enumerate(range(0, n, c.batch_size), 1):
            ix = order[start : start + c.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = group["max_lr"] * rate_factor(steps, batches, c)
            for j in range(0, len(ix), c.microbatch):
                batch, masks, targets = data.batch(ix[j : j + c.microbatch], device)
                raw, delta = model(batch)
                standardized = {
                    ep: (raw[mask, ENDPOINTS.index(ep)] - data.scalers[ep]["mean"])
                    / data.scalers[ep]["std"]
                    for ep, mask in masks.items()
                }
                loss = equal_endpoint_loss(standardized, targets, data.scalers, n, len(ix), c)
                loss = loss + DELTA_PENALTY * (
                    delta / data.scalers["kcat_over_km"]["std"]
                ).square().sum() / len(ix)
                loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), c.clip_norm, error_if_nonfinite=True
            )
            optimizer.step()
            steps += 1
            if steps == 1:
                grads = [p.grad for p in model.parameters()]
                if (
                    not math.isfinite(float(loss.detach()))
                    or not all(g is not None and g.isfinite().all() for g in grads)
                    or len(optimizer.state) != len(grads)
                    or state_digest(model) == initial
                ):
                    raise ValueError(
                        "The first update failed its gradient, state or finite-output check"
                    )
                write_json(
                    directory / "first-step.json",
                    {
                        "arm": arm,
                        "seed": seed,
                        "step": steps,
                        "plan_sha256": plan_sha,
                        "initial_sha256": initial,
                        "gradient_tensors": len(grads),
                        "nonzero_gradients": sum(bool(g.count_nonzero()) for g in grads),
                        "adam_states": len(optimizer.state),
                        "gradient_norm": float(gnorm),
                        "loss": float(loss.detach()),
                        "masked_observations": {ep: len(v) for ep, v in targets.items()},
                        "device": str(next(model.parameters()).device),
                        "first_batch_sha256": hashlib.sha256(ix.tobytes()).hexdigest(),
                    },
                    exclusive=True,
                )
            if batch_no == 1 or batch_no % 25 == 0 or batch_no == batches:
                elapsed = time.time() - t
                write_json(
                    directory / "progress.json",
                    {
                        "arm": arm,
                        "seed": seed,
                        "epoch": epoch,
                        "epoch_cap": c.epochs,
                        "batch": batch_no,
                        "batches": batches,
                        "phase": "train" if batch_no < batches else "validation",
                        "epoch_started": t,
                        "train_eta": (batches - batch_no) * elapsed / batch_no,
                    },
                )
        preds = predict(model, data.val, data.inputs, device, c.microbatch)
        metrics = {ep: score(data.validation[ep], preds[ep], METRICS) for ep in ENDPOINTS}
        macro = math.fsum(m["mae"] for m in metrics.values()) / len(ENDPOINTS)
        current = {"epoch": epoch, "step": steps, "macro_mae": macro, "metrics": metrics}
        improved = macro < best
        if improved:
            best, stale = macro, 0
            ck = {
                "architecture": "binding_modes_v1",
                "arm": arm,
                "seed": seed,
                "state_dict": model.state_dict(),
                "endpoints": list(ENDPOINTS),
                "scalers": data.scalers,
                "selection": current,
                "plan_sha256": plan_sha,
            }
            tmp = directory / "best.pt.partial"
            torch.save(ck, tmp)
            tmp.replace(directory / "best.pt")
            digest = sha256(directory / "best.pt")
            for ep in ENDPOINTS:
                doc = prediction_document(
                    data.views[ep],
                    "val",
                    data.validation[ep],
                    preds[ep],
                    member={"seed": seed, "checkpoint_sha256": digest},
                )
                write_json(directory / f"best-val-{ep}.json", doc)
        else:
            stale += 1
        history.append(dict(current, improved=improved, patience=stale, seconds=time.time() - t))
        write_json(directory / "history.json", history)
        print(
            f"{arm} seed {seed} epoch {epoch} mean validation MAE {macro:.5f} best {best:.5f} patience {stale}/{c.patience}",
            flush=True,
        )
        if stale >= c.patience:
            break
    path = directory / "best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"], strict=True)
    replay = predict(model, data.val, data.inputs, device, c.microbatch)
    from .provenance import read_json

    digest = sha256(path)
    replayed = {}
    files = {}
    for ep in ENDPOINTS:
        p = directory / f"best-val-{ep}.json"
        doc = read_json(p)
        if doc["member"] != {"seed": seed, "checkpoint_sha256": digest}:
            raise ValueError("Invalid saved vector provenance")
        replayed[ep] = max(abs(x - y) for x, y in zip(replay[ep], doc["predictions"], strict=True))
        if replayed[ep] > 1e-5:
            raise ValueError("Selected checkpoint failed replay")
        files[ep] = sha256(p)
    write_json(
        directory / "COMPLETE.json",
        {
            "plan_sha256": plan_sha,
            "seed": seed,
            "arm": arm,
            "selected": ck["selection"],
            "epochs": len(history),
            "steps": steps,
            "checkpoint_sha256": digest,
            "prediction_sha256": files,
            "replay_max_abs": replayed,
            "test_forwards": 0,
        },
        exclusive=True,
    )

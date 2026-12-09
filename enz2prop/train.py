"""Training utilities for the joint enzyme kinetics model."""

import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .joint_data import JointDataset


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


def make_optimizer(model, config, *, fused=False):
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
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, fused=fused, foreach=False)


def loss_sum(prediction, target, config):
    if config.loss == "smooth_l1":
        return F.smooth_l1_loss(prediction, target, beta=config.beta, reduction="sum")
    if config.loss == "mse":
        return F.mse_loss(prediction, target, reduction="sum")
    return F.l1_loss(prediction, target, reduction="sum")


def fit(config, dataset, asset=None, output=None, *, seed, device="cuda", resident_store=None):
    """Train one seed for the endpoints selected by the config in a new directory."""
    from .joint_training import fit_joint

    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    if asset is not None:
        raise ValueError("Enz2Prop training takes frozen cached atom features in the dataset")
    if (config.training.selection_metric, config.training.selection_mode) != ("mae", "min"):
        raise ValueError(
            "Checkpoint selection minimizes mean validation MAE over trained endpoints"
        )
    directory = Path(output)
    data = JointDataset(dataset, model=config.model)
    if config.training.preload_features:
        data.preload(device)
    fit_joint(config, data, seed, directory, device=device)
    return directory / "best.pt"

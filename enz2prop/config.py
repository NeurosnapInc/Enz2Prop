"""Strict, resolved experiment configurations with explicit reference differences."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import tomllib

from .contracts import ATOM_CONTRACTS, PROTEIN_CONTRACTS

ENDPOINTS = ("km", "kcat", "kcat_over_km")


@dataclass(frozen=True)
class ModelConfig:
    name: str = "enz2prop"
    local_layers: int = 2
    interaction_layers: int = 2
    global_skips: bool = True
    freeze_chem: bool = True
    dropout: float = 0.1

    protein_encoder: str = "esm2_t33_650M_UR50D"

    interaction_width: int = 256
    molecule_encoder: str = "chemeleon"
    uniform_attention: bool = False
    tied_exchange: bool = False
    single_task_endpoint: str | None = None

    @property
    def endpoints(self):
        return ENDPOINTS if self.single_task_endpoint is None else (self.single_task_endpoint,)

    def __post_init__(self):
        if self.single_task_endpoint is not None:
            if self.single_task_endpoint not in ENDPOINTS:
                raise ValueError(f"Unknown single-task endpoint: {self.single_task_endpoint}")
            if self.tied_exchange:
                raise ValueError("Tying exchanges requires multiple endpoints")
        if (
            type(self.interaction_width) is not int
            or self.interaction_width < 4
            or self.interaction_width % 4
        ):
            raise ValueError("Interaction width must be a positive multiple of four")
        if self.protein_encoder not in PROTEIN_CONTRACTS:
            raise ValueError(f"Unknown protein encoder: {self.protein_encoder}")
        if self.name != "enz2prop":
            raise ValueError(f"Unknown model: {self.name}")
        if self.molecule_encoder not in ATOM_CONTRACTS:
            raise ValueError("Unknown molecular encoder")
        if any(type(flag) is not bool for flag in (self.uniform_attention, self.tied_exchange)):
            raise ValueError("Attention flags must be booleans")
        if self.freeze_chem is not True or any(
            type(n) is not int or n != 2 for n in (self.local_layers, self.interaction_layers)
        ):
            raise ValueError("Enz2Prop uses frozen encoders, two local layers and two exchanges")
        if type(self.global_skips) is not bool:
            raise ValueError("global_skips must be boolean")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 80
    patience: int = 12
    batch_size: int = 32
    microbatch: int = 32
    warmup_epochs: int = 3
    lr_new: float = 3e-4
    lr_pretrained: float = 1e-5
    weight_decay: float = 1e-4
    clip_norm: float = 1.0
    loss: str = "smooth_l1"
    beta: float = 0.5
    selection_metric: str = "mae"
    selection_mode: str = "min"
    preload_features: bool = True
    metrics: list[str] = field(default_factory=lambda: ["mae", "rmse", "r2", "spearman"])

    def __post_init__(self):
        if type(self.preload_features) is not bool:
            raise ValueError("preload_features must be boolean")
        for n in (self.epochs, self.patience, self.batch_size, self.microbatch):
            if type(n) is not int or n < 1:
                raise ValueError("Epoch, patience and batch counts must be positive integers")
        if type(self.warmup_epochs) is not int or not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError("warmup_epochs must be in [0, epochs)")
        if self.microbatch > self.batch_size:
            raise ValueError("microbatch cannot exceed batch_size")
        for x in (self.lr_new, self.lr_pretrained, self.clip_norm, self.beta):
            if not math.isfinite(x) or x <= 0:
                raise ValueError("Learning rates, clipping norm and beta must be positive finite")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.loss not in ("smooth_l1", "mse", "mae"):
            raise ValueError("Unsupported loss")
        if self.selection_mode not in ("min", "max"):
            raise ValueError("selection_mode must be min or max")
        if (
            not isinstance(self.metrics, list)
            or not self.metrics
            or any(not isinstance(n, str) for n in self.metrics)
            or len(set(self.metrics)) != len(self.metrics)
        ):
            raise ValueError("Metrics must be a nonempty list of unique names")


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        value = asdict(self)
        if self.model.single_task_endpoint is None:
            # Keep the serialized recipe of existing joint checkpoints and plans.
            del value["model"]["single_task_endpoint"]
        return value


def from_dict(value):
    unknown = set(value) - {"model", "training"}
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
    return Config(ModelConfig(**value.get("model", {})), TrainConfig(**value.get("training", {})))


def load_config(path):
    """Resolve one-level explicit inheritance; reject cycles and unknown keys."""

    def read(p, seen):
        p = Path(p).resolve()
        if p in seen:
            raise ValueError("Configuration inheritance cycle")
        value = tomllib.loads(p.read_text())
        parent = value.pop("extends", None)
        base = read(p.parent / parent, seen | {p}) if parent else {}
        for key, entry in value.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Expected table: {key}")
            base[key] = {**base.get(key, {}), **entry}
        return base

    return from_dict(read(path, set()))


def differences(reference, candidate):
    a, b = asdict(reference), asdict(candidate)
    return {
        f"{s}.{k}": {"reference": a[s][k], "candidate": v}
        for s, fields in b.items()
        for k, v in fields.items()
        if a[s][k] != v
    }

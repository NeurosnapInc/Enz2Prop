"""Strict, resolved experiment configurations with explicit reference differences."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import tomllib

from .contracts import ATOM_CONTRACTS, PROTEIN_CONTRACTS

ENDPOINTS = ("km", "kcat", "kcat_over_km")


@dataclass(frozen=True)
class ModelConfig:
    name: str = "d01"
    local_layers: int = 2
    interaction_layers: int = 2
    global_skips: bool = True
    freeze_chem: bool = False
    dropout: float = 0.1

    protein_encoder: str = "esm2_t33_650M_UR50D"

    interaction_width: int = 256
    molecule_encoder: str = "chemeleon"
    uniform_attention: bool = False
    tied_exchange: bool = False

    def __post_init__(self):
        if (
            type(self.interaction_width) is not int
            or self.interaction_width < 4
            or self.interaction_width % 4
        ):
            raise ValueError("Interaction width must be a positive multiple of four")
        if self.protein_encoder not in PROTEIN_CONTRACTS:
            raise ValueError(f"Unknown protein encoder: {self.protein_encoder}")
        if self.name not in ("enz2prop", "d01", "kermt_cached"):
            raise ValueError(f"Unknown model: {self.name}")
        if self.molecule_encoder not in ATOM_CONTRACTS:
            raise ValueError("Unknown molecular encoder")
        if any(type(flag) is not bool for flag in (self.uniform_attention, self.tied_exchange)):
            raise ValueError("Attention flags must be booleans")
        if self.name == "enz2prop":
            if not self.freeze_chem or (self.local_layers, self.interaction_layers) != (2, 2):
                raise ValueError(
                    "Enz2Prop uses frozen encoders, two local layers and two exchanges"
                )
        elif self.uniform_attention or self.tied_exchange or self.molecule_encoder != "chemeleon":
            raise ValueError("Joint model options require enz2prop")
        if self.name == "kermt_cached" and self.freeze_chem:
            raise ValueError("Cached KERMT features already have a frozen encoder")
        for n in (self.local_layers, self.interaction_layers):
            if type(n) is not int or not 0 <= n <= 2:
                raise ValueError("Layer counts must be integers in [0, 2]")
        if type(self.global_skips) is not bool or type(self.freeze_chem) is not bool:
            raise ValueError("Model flags must be booleans")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 80
    patience: int = 12
    batch_size: int = 32
    microbatch: int = 4
    warmup_epochs: int = 3
    lr_new: float = 3e-4
    lr_pretrained: float = 1e-5
    weight_decay: float = 1e-4
    clip_norm: float = 1.0
    loss: str = "smooth_l1"
    beta: float = 0.5
    selection_metric: str = "mae"
    selection_mode: str = "min"
    preload_features: bool = False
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
        return asdict(self)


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
    a, b = reference.to_dict(), candidate.to_dict()
    return {
        f"{s}.{k}": {"reference": a[s][k], "candidate": v}
        for s, fields in b.items()
        for k, v in fields.items()
        if a[s][k] != v
    }

"""A manifest-backed predictor for already verified cached sequence/molecule pairs."""

from pathlib import Path

from .checkpoints import load_bundle
from .ensemble import read_manifest, uniform_mean
from .evaluate import predict_member
from .provenance import bound_path


class Predictor:
    def __init__(self, path, *, device="cpu"):
        self.path = Path(path)
        self.manifest = read_manifest(path)
        self.device = device

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu"):
        """Load the offline Enz2Prop raw-sequence/SMILES ensemble."""
        from .raw_inference import RawPredictor

        return RawPredictor(path, device)

    @classmethod
    def from_manifest(cls, path, *, device="cpu"):
        return cls(path, device=device)

    def predict(self, pairs, *, data, endpoints=None, microbatch=4):
        """Return endpoint -> log10 predictions. `data` supplies the verified caches.

        Models load serially to bound GPU memory; never create optimizer state.
        Raw sequence/SMILES encoding is intentionally outside this cache interface.
        """
        endpoints = list(self.manifest["endpoints"] if endpoints is None else endpoints)
        if (
            not endpoints
            or len(set(endpoints)) != len(endpoints)
            or set(endpoints) - set(self.manifest["endpoints"])
        ):
            raise ValueError("Invalid requested endpoints")
        result = {}
        for ep in endpoints:
            vectors = []
            for member in self.manifest["members"]:
                if member["endpoint"] != ep:
                    continue
                cp = member["checkpoint"]
                path = bound_path(cp, self.path.parent)
                model, value = load_bundle(
                    path, expected_sha256=cp["sha256"], device=self.device, endpoint=ep
                )
                if value["endpoint"] != ep:
                    raise ValueError("Bundle endpoint disagrees with manifest")
                vectors.append(
                    predict_member(
                        model,
                        data,
                        pairs,
                        value["scaler"],
                        device=self.device,
                        microbatch=microbatch,
                        endpoint=ep,
                    )
                )
                del model
            result[ep] = uniform_mean(vectors)
        return result

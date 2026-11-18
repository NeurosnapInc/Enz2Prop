"""Small JSON receipts and content bindings; no campaign or host globals."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    content = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x") as handle:
            handle.write(content)
    else:
        tmp = path.with_name(path.name + ".partial")
        tmp.write_text(content)
        tmp.replace(path)


def bound_path(binding, base):
    path = (Path(base) / binding["path"]).resolve()
    if sha256(path) != binding["sha256"]:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return path


def binding(path, base=None):
    path = Path(path).resolve()
    return {"path": str(path.relative_to(base) if base else path), "sha256": sha256(path)}


def runtime_record(device):
    import torch

    versions = {}
    for name in ("torch", "numpy", "chemprop", "rdkit"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result = {"python": platform.python_version(), "packages": versions, "device": str(device)}
    if torch.device(device).type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this runtime")
        major, minor = torch.cuda.get_device_capability(device)
        arches = torch.cuda.get_arch_list()
        native = [
            int(a.removeprefix("sm_")) for a in arches if a.startswith("sm_") and a[3:].isdigit()
        ]
        if not any(a // 10 == major and a <= major * 10 + minor for a in native):
            raise ValueError(
                f"No compatible compiled CUDA architecture for sm_{major}{minor}: {arches}"
            )
        result.update(
            gpu=torch.cuda.get_device_name(device),
            capability=list(torch.cuda.get_device_capability(device)),
            compiled_arches=torch.cuda.get_arch_list(),
        )
    return result


def source_record():
    root = Path(__file__).parent
    files = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))}

    def git(*args):
        proc = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else None

    return {
        "files": files,
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
    }

"""Paired validation uncertainty and within-enzyme substrate-swap diagnostics from frozen vectors."""

from collections import defaultdict
import itertools
import math

import numpy as np

from enz2prop.config import ENDPOINTS
from enz2prop.data import row_signature
from enz2prop.ensemble import uniform_mean
from enz2prop.provenance import bound_path, read_json


def cluster_interval(groups):
    if not groups:
        return {"enzymes": 0, "n": 0, "difference": None, "ci95": None}
    vals = np.asarray(list(groups.values()), dtype=float)
    total = vals.sum(0)
    rng = np.random.default_rng(20261120)
    draws = []
    for _ in range(40):
        s = vals[rng.integers(len(vals), size=(50, len(vals)))].sum(1)
        draws.extend((s[:, 0] / s[:, 1]).tolist())
    return {
        "enzymes": len(groups),
        "n": int(total[1]),
        "difference": float(total[0] / total[1]),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def study(root, base):
    sources = {
        "paired": (root / "paired", "val"),
        "separate": (root / "separate", "val"),
        "ESMC256": (base, "VAL"),
    }
    preds = {}
    rows_by_ep = {}
    result = {"paired_minus_separate": {}}
    for ep in ENDPOINTS:
        pred = {}
        for label, (p, suffix) in sources.items():
            receipt = read_json(p / f"{ep}-{suffix}.json")
            docs = [read_json(bound_path(f, p)) for f in receipt["inputs"]]
            rows = docs[0]["rows"]
            sig = row_signature(rows)
            assert receipt["members"] == 3 and receipt["decimal_audit"]["status"] == "passed"
            assert sig == receipt["contract"]["row_signature"] and all(
                row_signature(d["rows"]) == sig for d in docs
            )
            if ep in rows_by_ep:
                assert row_signature(rows_by_ep[ep]) == sig
            else:
                rows_by_ep[ep] = rows
            pred[label] = np.asarray(uniform_mean([d["predictions"] for d in docs]))
        preds[ep] = pred
        records = rows_by_ep[ep]
        errors = {}
        for metric in ("mae", "mse"):
            groups = defaultdict(lambda: [0.0, 0])
            for i, r in enumerate(records):
                if not r["observed"]:
                    continue
                truth = float(np.float32(r["target"]))
                a, b = pred["paired"][i] - truth, pred["separate"][i] - truth
                value = (abs(a) - abs(b)) if metric == "mae" else (a * a - b * b)
                v = groups[r["sequence_sha256"]]
                v[0] += value
                v[1] += 1
            errors[metric] = cluster_interval(groups)
        result["paired_minus_separate"][ep] = errors
    km, kc = rows_by_ep["km"], rows_by_ep["kcat"]
    by_seq = defaultdict(list)
    for i, (x, y) in enumerate(zip(km, kc, strict=True)):
        assert (
            x["pair_id"] == y["pair_id"]
            and x["sequence_sha256"] == y["sequence_sha256"]
            and x["graph_key"] == y["graph_key"]
        )
        if x["observed"] and y["observed"]:
            by_seq[y["sequence_sha256"]].append(i)
    scopes = {}
    for significant in (False, True):
        groups = {}
        per_model = defaultdict(list)
        contrasts = 0
        for seq, positions in by_seq.items():
            group = {k: [] for k in sources}
            for i, j in itertools.combinations(positions, 2):
                if km[i]["graph_key"] == km[j]["graph_key"]:
                    continue
                kdiff = float(np.float32(km[i]["target"])) - float(np.float32(km[j]["target"]))
                true = float(np.float32(kc[i]["target"])) - float(np.float32(kc[j]["target"]))
                if abs(kdiff) > math.log10(2) or (significant and abs(true) < 1):
                    continue
                for label, x in preds["kcat"].items():
                    group[label].append(abs(x[i] - x[j] - true))
            if group["paired"]:
                means = {k: float(np.mean(v)) for k, v in group.items()}
                groups[seq] = (means["paired"] - means["separate"], 1)
                contrasts += len(group["paired"])
                for k, v in means.items():
                    per_model[k].append(v)
        scopes["km_within_2x_kcat_at_least_10x" if significant else "km_within_2x"] = {
            "enzymes": len(groups),
            "substrate_pairs": contrasts,
            "enzyme_balanced_turnover_change_mae": {
                k: (float(np.mean(per_model[k])) if per_model[k] else None) for k in sources
            },
            "paired_minus_separate": cluster_interval(groups),
        }
    result["validation_turnover_swaps"] = scopes
    result["bootstrap"] = (
        "2000 paired exact-sequence cluster resamples; fixed trained members; percentile 95% interval"
    )
    return result

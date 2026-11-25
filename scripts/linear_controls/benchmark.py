"""Run the CatLog linear controls on the CPU pod with the pinned JSON inputs."""
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

DATA = Path("data")
OUT = Path("outputs")
ENDPOINTS = ("km", "kcat", "kcat_over_km")
DATASET = "692fb96ed841a0052d112de506db1fdcfb3c64996c3f16cbdf6e74f97e4edd82"
LENGTH = 1023
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
ALPHAS = (1., 10., 100., 1000.)
COUNTS = {
    "train": (28463, 23163, 21004), "val": (3167, 2571, 2347),
    "test": (3502, 2840, 2580), "40": (77, 54, 35), "60": (112, 84, 60),
    "80": (138, 101, 76), "99": (161, 119, 89),
}


def read(name):
    return json.loads((DATA / name).read_bytes())


def load_release():
    pairs, seen, targets = {}, {}, {}
    split_pairs = {key: set() for key in ("train", "val", "test")}
    membership = read("heldout/ood-membership.json")
    tests = read("heldout/rows.json")
    source_hashes = {}
    for i, ep in enumerate(ENDPOINTS):
        manifest = read(f"manifests/{ep}.json")
        assert manifest["dataset_id"] == DATASET and manifest["target_space"] == "log10"
        name = f"splits/{ep}/train-val.json"
        source_hashes[name] = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        assert source_hashes[name] == manifest["splits"]["train"]["sha256"] == manifest["splits"]["val"]["sha256"]
        rows = read(name)
        rows["test"] = tests
        targets[ep] = {}
        for split, records in rows.items():
            ids, y = [], []
            for row in records:
                key = row["pair_id"]
                value = row["targets"][ep] if split == "test" else row["target"]
                observed = row["observed"][ep] if split == "test" else row["observed"]
                assert observed == (value is not None)
                content = row["sequence"], row["smiles"]
                assert pairs.setdefault(key, content) == content
                assert seen.setdefault(content, key) == key
                split_pairs[split].add(key)
                if observed:
                    ids.append(key)
                    y.append(value)
            assert len(set(ids)) == len(ids) == COUNTS[split][i] and np.isfinite(y).all()
            targets[ep][split] = ids, np.array(y)
        ids, y = targets[ep]["test"]
        for cutoff, members in membership.items():
            group = set(members)
            assert len(group) == len(members) and group <= split_pairs["test"]
            keep = [j for j, key in enumerate(ids) if key in group]
            assert len(keep) == COUNTS[cutoff][i]
            targets[ep][cutoff] = [ids[j] for j in keep], y[keep]
    assert [len(ids) for ids in split_pairs.values()] == [30176, 3353, 3726]
    assert len(pairs) == sum(map(len, split_pairs.values())) == 37255
    for name in ("heldout/rows.json", "heldout/ood-membership.json"):
        source_hashes[name] = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
    return pairs, targets, split_pairs, source_hashes


def make_features(pairs):
    seq, smi = zip(*pairs.values())
    seqs, seq_idx = np.unique(seq, return_inverse=True)
    seqs = [s[:LENGTH] for s in seqs]
    code = np.full(256, len(ALPHABET), dtype=np.int32)
    for i, char in enumerate(ALPHABET):
        code[ord(char)] = i
    width = len(ALPHABET) + 1
    offsets = width * np.arange(LENGTH, dtype=np.int32)
    indices = np.concatenate([offsets[:len(s)] + code[np.frombuffer(s.encode("ascii"), dtype="u1")] for s in seqs])
    ptr = np.cumsum([0] + [len(s) for s in seqs], dtype=np.int32)
    protein = sparse.csr_matrix((np.ones(len(indices)), indices, ptr), shape=(len(seqs), LENGTH * width))[seq_idx]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    smiles, mol_idx = np.unique(smi, return_inverse=True)
    bits = []
    for s in smiles:
        molecule = Chem.MolFromSmiles(s)
        if molecule is None:
            raise ValueError("Unparseable released substrate")
        bits.append(np.array(generator.GetFingerprint(molecule).GetOnBits(), dtype=np.int32))
    idx = np.concatenate(bits)
    ptr = np.cumsum([0] + [len(x) for x in bits], dtype=np.int32)
    substrate = sparse.csr_matrix((np.ones(len(idx)), idx, ptr), shape=(len(smiles), 2048))[mol_idx]
    return {"sequence": protein, "sequence_substrate": sparse.hstack([protein, substrate], format="csr")}


def fit(job):
    ep, name = job
    path = OUT / f"{ep}-{name}.npz"
    if path.exists():
        return
    train, y = TASKS[ep]["train"]
    val, truth = TASKS[ep]["val"]
    if name == "median":
        params = {"constant": np.median(y)}
    else:
        source = FEATURES[name]
        train_x, val_x = source[train], source[val]
        errors, iterations, best = [], [], None
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha, solver="lsqr", tol=1e-6, max_iter=4000).fit(train_x, y)
            niter = int(model.n_iter_[0])
            assert niter < model.max_iter
            score = float(mean_absolute_error(truth, model.predict(val_x)))
            if best is None or score < min(errors):
                best = (model.coef_, model.intercept_, alpha)
            errors.append(score)
            iterations.append(niter)
            print(ep, name, alpha, niter, round(score, 5), flush=True)
        params = dict(coef=best[0], intercept=best[1], alpha=best[2], val_mae=errors, iterations=iterations)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **params)
    os.replace(tmp, path)


def evaluate(jobs):
    scores = []
    selected = {}
    for ep, name in jobs:
        with np.load(OUT / f"{ep}-{name}.npz") as model:
            if name != "median":
                selected[f"{ep}-{name}"] = {"alpha": float(model["alpha"]), "validation_mae": model["val_mae"].tolist(),
                                              "iterations": model["iterations"].tolist()}
            for split, (idx, truth) in TASKS[ep].items():
                pred = (np.full(len(idx), model["constant"]) if name == "median"
                        else FEATURES[name][idx] @ model["coef"] + model["intercept"])
                rho = None if np.all(pred == pred[0]) else float(spearmanr(truth, pred).statistic)
                scores.append(dict(endpoint=ep, model=name, cohort=split, n=len(idx),
                                   mae=mean_absolute_error(truth, pred), rmse=root_mean_squared_error(truth, pred),
                                   r2=r2_score(truth, pred), spearman=rho))
                np.save(OUT / f"{ep}-{name}-{split}-pred.npy", pred)
    with (OUT / "metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    return selected


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if (OUT / "complete.json").exists():
        raise SystemExit("Complete")
    pairs, raw, splits, hashes = load_release()
    index = {pair: i for i, pair in enumerate(pairs)}
    TASKS = {ep: {split: (np.array([index[k] for k in keys]), y) for split, (keys, y) in values.items()}
             for ep, values in raw.items()}
    FEATURES = make_features(pairs)
    jobs = [(e, m) for e in ENDPOINTS for m in ("median", *FEATURES)]
    with multiprocessing.get_context("fork").Pool(6) as pool:
        pool.map(fit, jobs, chunksize=1)
    selected = evaluate(jobs)
    proteins, substrates = map(set, zip(*pairs.values()))
    train_seq, train_smi = map(set, zip(*(pairs[k] for k in splits["train"])))
    test_pairs = [pairs[k] for k in splits["test"]]
    overlap = dict(train_seen_protein=sum(p in train_seq for p, s in test_pairs),
                   train_seen_substrate=sum(s in train_smi for p, s in test_pairs),
                   both_seen_separately=sum(p in train_seq and s in train_smi for p, s in test_pairs))
    receipt = dict(dataset=DATASET, pairs=len(pairs), proteins=len(proteins), substrates=len(substrates),
                   test_pairs=len(test_pairs), test_overlap=overlap, input_sha256=hashes,
                   alphas=ALPHAS, selected=selected, program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   metrics_sha256=hashlib.sha256((OUT / "metrics.csv").read_bytes()).hexdigest())
    tmp = OUT / "complete.partial"
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(tmp, OUT / "complete.json")

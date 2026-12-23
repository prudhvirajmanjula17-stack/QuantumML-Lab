"""Training-only nested validation with transactional, resumable trial storage."""
import hashlib
import json
import sqlite3
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

from quantumml_lab.data.data_loader import DATASET_NAMES, load_raw_dataset
from quantumml_lab.data.preprocessing import make_preprocessor
from quantumml_lab.experiments.storage import write_json, dependency_versions
from .search_space import FAMILIES, SEEDS, candidates, canonical, select
from .models import FoldCache, fit_model


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def training_data(source, name):
    ids = np.array(json.loads((source / "datasets" / name / "split_indices.json").read_text())["train"])
    X, y, original = load_raw_dataset(name, 42)
    lookup = {int(i): k for k, i in enumerate(original)}
    pos = [lookup[int(i)] for i in ids]
    return X[pos], y[pos], ids


def folds(y, seed):
    return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def scores(y, pred):
    return dict(accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                f1=float(f1_score(y, pred, zero_division=0)))


def jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v).__name__)


class TrialStore:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS trials (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self.db.commit()

    def get(self, key):
        row = self.db.execute("SELECT payload FROM trials WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO trials VALUES (?, ?)",
                            (key, json.dumps(value, default=jsonable, allow_nan=False)))

    def rows(self):
        return [json.loads(r[0]) for r in self.db.execute("SELECT payload FROM trials ORDER BY rowid")]


def run_search(source, output):
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen_configurations.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    data = {n: training_data(source, n) for n in DATASET_NAMES}
    spaces = {n: {f: candidates(f, data[n][0].shape[1]) for f in FAMILIES} for n in DATASET_NAMES}
    plan = dict(spaces=spaces, seeds=list(SEEDS), outer_seed=42, inner_seed=73,
                folds=3, metric="mean balanced accuracy", finalists=2,
                versions=dependency_versions(),
                code_hash=hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest(),
                data_hash={n: hashlib.sha256(x.tobytes()+y.tobytes()+ids.tobytes()).hexdigest()
                           for n, (x,y,ids) in data.items()})
    plan["fingerprint"] = digest(plan)
    manifest = output / "search_plan.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError("Checkpoint belongs to a different plan, code, environment or dataset")
    write_json(manifest, plan)
    store = TrialStore(output / "trials.sqlite")
    start = perf_counter()
    assignments, outer_results, selected = {}, [], {}
    total = sum((len(spaces[n][f])*3 + (12 if f == "vqc" else 0) + 1)*4
                for n in DATASET_NAMES for f in FAMILIES)
    completed = 0

    def trial(name, context, family, cfg, seed, X, y, ids, tr, va, cache, index, stage):
        nonlocal completed
        identity = dict(plan=plan["fingerprint"], dataset=name, context=context,
                        family=family, config=cfg, seed=seed, train_ids=ids[tr].tolist(),
                        validation_ids=ids[va].tolist(), stage=stage)
        key = digest(identity)
        row = store.get(key)
        if row is None:
            t = perf_counter()
            predict, info, _ = fit_model(family, cfg, cache, y[tr], seed)
            # Validation data are already transformed by the fold-local transformer.
            pred = predict(cache.T)
            row = dict(**identity, key=key, index=index, scores=scores(y[va], pred),
                       info=info, seconds=perf_counter()-t)
            store.put(key, row)
        completed += 1
        print(f"{name} {context} {family} {completed}/{total} "
              f"balanced={row['scores']['balanced_accuracy']:.4f} elapsed={perf_counter()-start:.1f}s", flush=True)
        return row

    for name, (X, y, ids) in data.items():
        outer = folds(y, 42)
        assignments[name] = {"outer": [{"train": ids[t].tolist(), "validation": ids[v].tolist()} for t,v in outer]}
        selected[name] = {}
        for oi, (ot, ov) in enumerate([*outer, (np.arange(len(y)), np.array([], dtype=int))]):
            context = f"outer-{oi}" if oi < 3 else "full-training"
            inner = [(ot[t], ot[v]) for t,v in folds(y[ot], 73)]
            assignments[name][context] = [{"train": ids[t].tolist(), "validation": ids[v].tolist()} for t,v in inner]
            caches = []
            for fi, (tr, va) in enumerate(inner):
                prep = make_preprocessor(name, 42)
                A = prep.fit_transform(X[tr])
                B = prep.transform(X[va])
                caches.append(FoldCache(A, B, (name, context, fi, digest(ids[tr].tolist()), "fold-local", 42)))
            for family in FAMILIES:
                scored = []
                for ci, cfg in enumerate(spaces[name][family]):
                    rr = [trial(name, context, family, cfg, 42, X,y,ids,tr,va,caches[fi],ci,"screen")
                          for fi,(tr,va) in enumerate(inner)]
                    scored.append(dict(config=cfg, index=ci, score=float(np.mean([r["scores"]["balanced_accuracy"] for r in rr]))))
                if family == "vqc":
                    finalists = select(scored, family)[:2]
                    rescored = []
                    for candidate in finalists:
                        vals = [candidate["score"]]
                        # Equal weight for each fixed initialization and each fold.
                        for seed in SEEDS[1:]:
                            rr = [trial(name, context, family, candidate["config"], seed, X,y,ids,tr,va,
                                        caches[fi],candidate["index"],"finalist") for fi,(tr,va) in enumerate(inner)]
                            vals.append(float(np.mean([r["scores"]["balanced_accuracy"] for r in rr])))
                        rescored.append({**candidate, "score": float(np.mean(vals))})
                    winner = select(rescored, family)[0]
                else:
                    winner = select(scored, family)[0]
                if oi == 3:
                    selected[name][family] = winner
                else:
                    prep = make_preprocessor(name, 42)
                    A, B = prep.fit_transform(X[ot]), prep.transform(X[ov])
                    cache = FoldCache(A, B, (name, context, "refit", digest(ids[ot].tolist()), 42))
                    r = trial(name, context, family, winner["config"], 42, X,y,ids,ot,ov,cache,winner["index"],"outer")
                    outer_results.append(dict(dataset=name, fold=oi, family=family,
                        config=winner["config"], inner_score=winner["score"], **r["scores"]))
                    from .search_space import baseline
                    original = trial(name, context, family, baseline(family), 42, X,y,ids,ot,ov,
                                     cache, 0, "outer-baseline")
                    outer_results.append(dict(dataset=name, fold=oi, family=family+"-baseline",
                                              config=baseline(family), **original["scores"]))
            del caches
        write_json(output / "fold_assignments.json", assignments)
        write_json(output / "outer_scores.json", outer_results)
    rows = store.rows()
    with (output / "trial_history.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, default=jsonable, allow_nan=False)+"\n")
    write_json(output / "search_summary.json", dict(trials=len(rows), elapsed_seconds=perf_counter()-start,
                                                   planned_upper_bound=total))
    write_json(frozen, dict(plan_fingerprint=plan["fingerprint"], configurations=selected))

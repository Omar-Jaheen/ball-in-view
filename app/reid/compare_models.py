"""Phase 2, Stage 10: model comparison (XGBoost vs LightGBM, CatBoost and a neural set model).

Simple picture
--------------
Stage 9b ended with one XGBoost ranker per feature set (AI only: R2 rank:ndcg +
reachability + direction/recency + team shape + recent role; Hybrid: R1
rank:pairwise + direction/recency + team shape + recent role). Here three other
learners get exactly the same inputs (the same matrices, checked by hash), the
same 5 nested outer folds and 4 inner folds, a tuning budget like XGBoost's
(6 fitted settings x 3 checkpoints x 3 softmax temperatures = 54 scored
settings per inner fold), the same 3 seeds for the outer refit, and the same
costs and Hungarian step for groups. The setting of each outer fold is chosen
by pooled inner top-1 only (ties: earlier in grid order); the outer test
matches are never used to choose or to stop training.

* LightGBM, lambdarank.
* CatBoost, YetiRank.
* Neural set model: each candidate row -> small MLP; self-attention across the
  candidates of the same entry (no positional encoding, so candidate order
  cannot matter); one score per candidate; softmax cross-entropy over the
  candidates. CPU, deterministic.

No keep/drop rule: Stage 11 takes all four models whatever they score
(CLAUDE.md). Stage 11 setting per model = the setting chosen most often across
the 5 outer folds, ties by pooled inner top-1 (fixed before any results).

    python -m app.reid compare-models --pilot                       (timing only, no accuracy)
    python -m app.reid compare-models --model lgbm|catboost|neural|xgboost --outer K
    python -m app.reid compare-models --combine
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import pickle
import time
from collections import Counter

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid import compare_features as cf
from app.reid.errors import PHASE2_DIR, add_tables, build_caches
from app.reid.kalman import KalmanParams
from app.reid.ranking import (SEEDS, TEMPERATURES, assign, compare, fast_answers, pair_costs, paired, query_ids,
                              stage9a_path, subgroups)

BLOCK = "recent"                 # the final 9b models = the 9b-6 models (9b-7 and 9b-8 not kept)
THREADS = 4                      # the same for every learner (XGBoost uses n_jobs=4)
LEARNING_RATE = 0.05
VERSION = "full"                 # "full" (equal budgets) or "small"; set from the timing pilot before the run
MODELS = ("xgboost", "lgbm", "catboost", "neural")
NAMES = {"xgboost": "XGBoost", "lgbm": "LightGBM", "catboost": "CatBoost", "neural": "Neural set model"}

GRIDS = {
    "full": {
        "lgbm": [{"num_leaves": nl, "min_child_samples": m} for nl in (15, 63, 255) for m in (20, 100)],
        "catboost": [{"depth": d, "l2_leaf_reg": l2} for d in (4, 6, 8) for l2 in (1.0, 10.0)],
        "neural": [{"d": d, "layers": n} for d in (64, 128) for n in (1, 2, 3)],
    },
    "small": {
        "lgbm": [{"num_leaves": nl, "min_child_samples": m} for nl in (15, 63, 255) for m in (20, 100)],
        "catboost": [{"depth": d, "l2_leaf_reg": 3.0} for d in (4, 6, 8)],
        "neural": [{"d": 128, "layers": n} for n in (1, 2, 3)],
    },
}
CHECKPOINTS = {"lgbm": (200, 400, 800), "catboost": (200, 400, 800), "neural": (10, 20, 30)}

# Neural training settings (fixed in advance).
NN_HEADS = 4
NN_DROPOUT = 0.1
NN_BATCH = 256                   # entries per batch
NN_LR = 1e-3
NN_WEIGHT_DECAY = 1e-4
NN_CLIP = 5.0                    # scaled inputs clipped to +-5


def grid(model: str) -> list[dict]:
    return GRIDS[VERSION][model]


def result_path(model: str | None = None, outer: int | None = None):
    if model is None:
        return PHASE2_DIR / "stage10.pkl"
    return PHASE2_DIR / f"stage10_{model}_outer{outer}.pkl"


def pilot_path():
    return PHASE2_DIR / "stage10_pilot.pkl"


# --------------------------------------------------------------------------- #
# Learners: fit once at the largest checkpoint, predict at any checkpoint.
# --------------------------------------------------------------------------- #


def group_sizes(qid: np.ndarray) -> np.ndarray:
    """Rows of one query are contiguous (checked by query_ids): sizes in order."""
    starts = np.r_[0, np.flatnonzero(np.diff(qid)) + 1]
    return np.diff(np.r_[starts, len(qid)])


def fit_lgbm(X, y, qid, s: dict, seed: int):
    from lightgbm import LGBMRanker

    model = LGBMRanker(objective="lambdarank", n_estimators=max(CHECKPOINTS["lgbm"]), learning_rate=LEARNING_RATE,
                       num_leaves=int(s["num_leaves"]), min_child_samples=int(s["min_child_samples"]),
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=int(seed),
                       deterministic=True, force_row_wise=True, n_jobs=THREADS, verbose=-1)
    model.fit(X, y, group=group_sizes(qid), eval_at=[1])
    return model


def fit_catboost(X, y, qid, s: dict, seed: int):
    from catboost import CatBoostRanker, Pool

    model = CatBoostRanker(loss_function="YetiRank", iterations=max(CHECKPOINTS["catboost"]),
                           learning_rate=LEARNING_RATE, depth=int(s["depth"]), l2_leaf_reg=float(s["l2_leaf_reg"]),
                           random_seed=int(seed), thread_count=THREADS, nan_mode="Min", verbose=0,
                           allow_writing_files=False)
    model.fit(Pool(X, label=y, group_id=qid))
    return model


class Scaler:
    """Median / IQR per input from the training rows only; missing indicators for inputs with any NaN there."""

    def __init__(self, X: np.ndarray):
        X = np.where(np.isfinite(X), X, np.nan)
        self.median = np.nan_to_num(np.nanmedian(X, axis=0))
        q75, q25 = np.nanpercentile(X, 75, axis=0), np.nanpercentile(X, 25, axis=0)
        iqr = np.nan_to_num(q75 - q25)
        std = np.nan_to_num(np.nanstd(X, axis=0))
        self.scale = np.where(iqr > 0, iqr, np.where(std > 0, std, 1.0))
        self.flags = np.flatnonzero(np.isnan(X).any(axis=0))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isfinite(X), X, np.nan)
        z = np.clip((X - self.median) / self.scale, -NN_CLIP, NN_CLIP)
        miss = np.isnan(X[:, self.flags]).astype(np.float32)
        return np.hstack([np.nan_to_num(z, nan=0.0), miss]).astype(np.float32)


def pack(Z: np.ndarray, qid: np.ndarray, y: np.ndarray | None = None):
    """Padded (entries, max candidates, inputs) array, pad mask, row positions, target index (-1: no true row)."""
    sizes = group_sizes(qid)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    m = int(sizes.max())
    slot = np.arange(len(qid)) - np.repeat(starts, sizes)
    ent = np.repeat(np.arange(len(sizes)), sizes)
    x = np.zeros((len(sizes), m, Z.shape[1]), np.float32)
    x[ent, slot] = Z
    mask = np.ones((len(sizes), m), bool)
    mask[ent, slot] = False
    target = None
    if y is not None:
        target = np.full(len(sizes), -1, np.int64)
        pos = y == 1
        target[ent[pos]] = slot[pos]
    return x, mask, (ent, slot), target


def set_model(n_inputs: int, d: int, layers: int):
    import torch.nn as nn

    class SetNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_inputs, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
            layer = nn.TransformerEncoderLayer(d, NN_HEADS, 2 * d, dropout=NN_DROPOUT, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.out = nn.Linear(d, 1)

        def forward(self, x, mask):
            h = self.enc(self.inp(x), src_key_padding_mask=mask)
            return self.out(h).squeeze(-1).masked_fill(mask, float("-inf"))

    return SetNet()


class NeuralRanker:
    """The neural set model with state snapshots at each checkpoint epoch."""

    def __init__(self, scaler, states, n_inputs, s):
        self.scaler, self.states, self.n_inputs, self.s = scaler, states, n_inputs, s

    def predict(self, X, qid, epochs: int) -> np.ndarray:
        import torch

        net = set_model(self.n_inputs, self.s["d"], self.s["layers"])
        net.load_state_dict(self.states[int(epochs)])
        net.eval()
        x, mask, (ent, slot), _ = pack(self.scaler(X), qid)
        out = np.empty(x.shape[:2], np.float32)
        with torch.no_grad():
            for i in range(0, len(x), 2048):
                out[i:i + 2048] = net(torch.from_numpy(x[i:i + 2048]), torch.from_numpy(mask[i:i + 2048])).numpy()
        return out[ent, slot].astype(np.float64)


def fit_neural(X, y, qid, s: dict, seed: int, epochs: tuple = None, log=None):
    import torch

    epochs = epochs or CHECKPOINTS["neural"]
    torch.manual_seed(int(seed))
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(THREADS)
    scaler = Scaler(X)
    Z = scaler(X)
    x, mask, _, target = pack(Z, qid, y)
    keep = target >= 0                              # entries whose true player is a candidate
    x, mask, target = torch.from_numpy(x[keep]), torch.from_numpy(mask[keep]), torch.from_numpy(target[keep])
    net = set_model(Z.shape[1], s["d"], s["layers"])
    opt = torch.optim.AdamW(net.parameters(), lr=NN_LR, weight_decay=NN_WEIGHT_DECAY)
    loss_fn = torch.nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(int(seed))
    states = {}
    for epoch in range(1, max(epochs) + 1):
        net.train()
        order = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), NN_BATCH):
            b = order[i:i + NN_BATCH]
            opt.zero_grad()
            loss = loss_fn(net(x[b], mask[b]), target[b])
            loss.backward()
            opt.step()
        if epoch in epochs:
            states[epoch] = copy.deepcopy(net.state_dict())
        if log:
            log(f"    epoch {epoch}: loss {float(loss):.4f}")
    return NeuralRanker(scaler, states, Z.shape[1], s)


FIT = {"lgbm": fit_lgbm, "catboost": fit_catboost, "neural": fit_neural}


def predict(model_kind: str, model, X, qid, checkpoint: int) -> np.ndarray:
    if model_kind == "lgbm":
        return model.predict(X, num_iteration=int(checkpoint))
    if model_kind == "catboost":
        return model.predict(X, ntree_end=int(checkpoint))
    return model.predict(X, qid, int(checkpoint))


# --------------------------------------------------------------------------- #
# Data: exactly the arrays of the final 9b models.
# --------------------------------------------------------------------------- #


def final_arrays(caches, rebuild, ids, key, log=print) -> list:
    base = {fs: cf.base_blocks(fs, BLOCK) for fs in cf.FEATURE_SETS}
    cf.attach_profiles(caches, rebuild, {BLOCK, *(b for bs in base.values() for b in bs)}, log)
    out = []
    for m in ids:
        a = cf.BlockArrays(caches[m], key, BLOCK, base)
        a.qid_local = query_ids(np.full(len(a.y), a.match_id), a.entry_index)
        out.append(a)
    return out


def stack(arrays, fs):
    X = np.concatenate([a.X[fs] for a in arrays])
    y = np.concatenate([a.y for a in arrays])
    qid = query_ids(np.concatenate([np.full(len(a.y), a.match_id) for a in arrays]),
                    np.concatenate([a.entry_index for a in arrays]))
    return X, y, qid


def matrix_hash(arrays, fs) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a.X[fs]).tobytes())
        h.update(np.ascontiguousarray(a.entry_index).tobytes())
        h.update(np.ascontiguousarray(a.candidate).tobytes())
    return h.hexdigest()


def kalman_keys(k: int):
    with open(stage9a_path(k), "rb") as handle:
        stored = pickle.load(handle)
    return KalmanParams(**stored["kalman_outer"]), [KalmanParams(**p) for p in stored["kalman_inner"]]


def ensure_tables(caches, rebuild, ids, keys) -> None:
    for m in ids:
        if any(p not in caches[m].tables for p in keys):
            add_tables(caches[m], rebuild(m), set(keys))


# --------------------------------------------------------------------------- #
# Nested search and outer refit.
# --------------------------------------------------------------------------- #


def inner_search(model_kind: str, fs: str, inner: list, log=print) -> tuple[dict, pd.DataFrame, float]:
    """Pooled inner top-1 for every (fitted setting, checkpoint, T); best = highest, ties: earlier in grid order."""
    hits: dict[tuple, int] = {}
    total, fit_s = 0, 0.0
    settings = grid(model_kind)
    for f, (train, valid) in enumerate(inner):
        X, y, qid = stack(train, fs)
        total += sum(len(a.re_index) for a in valid)
        for i, s in enumerate(settings):
            started = time.perf_counter()
            model = FIT[model_kind](X, y, qid, s, SEED)
            fit_s += time.perf_counter() - started
            for a in valid:
                for c in CHECKPOINTS[model_kind]:
                    scores = predict(model_kind, model, a.X[fs], a.qid_local, c)
                    for t in TEMPERATURES:
                        key = (i, c, t)
                        hits[key] = hits.get(key, 0) + a.top1_hits(pair_costs(scores, a.entry_index, True, t))
            log(f"    inner {f}: {fs} {model_kind} {s} done")
            del model
    table = pd.DataFrame([{**settings[k[0]], "checkpoint": k[1], "temperature": k[2],
                           "inner top-1 %": 100.0 * v / total} for k, v in hits.items()])
    order = list(hits)
    best = max(hits, key=lambda k: (hits[k], -order.index(k)))
    chosen = {**settings[best[0]], "checkpoint": best[1], "temperature": best[2],
              "inner_top1": 100.0 * hits[best] / total}
    return chosen, table, fit_s


def score(model_kind, model, s, test, fs, caches, labels) -> tuple[pd.DataFrame, float, int]:
    """Answers on the outer test matches (Hungarian kept); also inference seconds and entries answered."""
    rows, infer_s, n = [], 0.0, 0
    for a in test:
        started = time.perf_counter()
        if model_kind == "xgboost":
            from app.reid.ranking import predict_scores

            scores = predict_scores(model, a.X[fs], s["trees"])
        else:
            scores = predict(model_kind, model, a.X[fs], a.qid_local, s["checkpoint"])
        cost = pair_costs(scores, a.entry_index, True, s["temperature"])
        fast_answers(a.entry_index, a.group_id, a.candidate, cost)
        infer_s += time.perf_counter() - started
        pairs = pd.DataFrame({"entry_index": a.entry_index, "group_id": a.group_id, "candidate": a.candidate})
        pred = assign(pairs, cost, a.match_id, hungarian=True).set_index("entry_index")
        n += len(pred)
        entries = caches[a.match_id].entries.loc[pred.index]
        truth = entries.true_real_id.astype(int).to_numpy()
        rank = np.array([r.index(t) + 1 if t in r else 0 for r, t in zip(pred.ranking, truth)])
        rows.append(pd.DataFrame({
            **labels, "match_id": a.match_id, "entry_index": pred.index.to_numpy(), "kind": entries.kind.to_numpy(),
            "time_out_s": entries.time_out_s.to_numpy(dtype=float),
            "group_size": entries.group_size.to_numpy(dtype=int),
            "minute": entries.play_time_s.to_numpy(dtype=float) / 60.0,
            "correct": (pred.predicted_real_id.to_numpy() == truth).astype(int),
            "top3": ((rank >= 1) & (rank <= 3)).astype(int), "rank_truth": rank}))
    return pd.concat(rows, ignore_index=True), infer_s, n


def run_outer(model_kind: str, k: int, caches: dict, rebuild, log=print) -> dict:
    started = time.perf_counter()
    train_ids, test_ids = splits.train_and_test(k)
    inner_ids = splits.inner_folds(k)
    outer_key, inner_keys = kalman_keys(k)
    ensure_tables(caches, rebuild, train_ids + test_ids, {outer_key, *inner_keys})
    out = {"model": model_kind, "outer": k, "version": VERSION, "train": train_ids, "test": test_ids,
           "chosen": {}, "inner_table": {}, "entries": [], "hash": {}, "times": {}}
    for fs in cf.FEATURE_SETS:
        key = outer_key if fs == "hybrid" else KalmanParams()
        train = final_arrays(caches, rebuild, train_ids, key, log)
        test = final_arrays(caches, rebuild, test_ids, key, log)
        out["hash"][fs] = matrix_hash(train + test, fs)
        X, y, qid = stack(train, fs)
        times = {"inner_fit_s": 0.0, "refit_s": [], "infer_s": [], "entries": 0}
        if model_kind == "xgboost":
            s = cf.winner_setting(fs, k)
            fit = lambda seed: cf.fit_winner(X, y, qid, s, seed)
            out["chosen"][fs] = s
        else:
            inner = []
            for (it, iv), p in zip(inner_ids, inner_keys):
                ik = p if fs == "hybrid" else KalmanParams()
                inner.append((final_arrays(caches, rebuild, it, ik, log), final_arrays(caches, rebuild, iv, ik, log)))
            s, table, fit_s = inner_search(model_kind, fs, inner, log)
            times["inner_fit_s"] = fit_s
            out["chosen"][fs], out["inner_table"][fs] = s, table
            log(f"outer {k}: {fs} {model_kind} chosen {s}, {time.perf_counter() - started:.0f} s")
            del inner
            fit = lambda seed: FIT[model_kind](X, y, qid, s, seed)
        for seed in SEEDS:
            t0 = time.perf_counter()
            model = fit(seed)
            times["refit_s"].append(time.perf_counter() - t0)
            e, infer_s, n = score(model_kind, model, s, test, fs, caches,
                                  {"feature_set": fs, "variant": NAMES[model_kind], "seed": seed})
            times["infer_s"].append(infer_s)
            times["entries"] = n
            out["entries"].append(e)
            del model
        out["times"][fs] = times
        log(f"outer {k}: {fs} {model_kind} refits done, {time.perf_counter() - started:.0f} s")
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    if model_kind == "xgboost":                         # must reproduce the stored 9b-6 answers (all 3 seeds)
        out["reproduced"] = {}
        for fs in cf.FEATURE_SETS:
            ref = stored_xgboost(fs)
            ref = ref[ref.match_id.isin(test_ids)].sort_values(["seed", "match_id", "entry_index"])
            mine = out["entries"][out["entries"].feature_set == fs].sort_values(["seed", "match_id", "entry_index"])
            out["reproduced"][fs] = bool(np.array_equal(ref.correct.to_numpy(), mine.correct.to_numpy())
                                         and np.array_equal(ref.entry_index.to_numpy(), mine.entry_index.to_numpy()))
            log(f"outer {k}: {fs} XGBoost reproduced={out['reproduced'][fs]}")
    out["runtime_s"] = time.perf_counter() - started
    return out


def stored_xgboost(fs: str) -> pd.DataFrame:
    """The stored answers of the final 9b model (9b-6, carried-over settings)."""
    with open(cf.block_path(block=BLOCK), "rb") as handle:
        e = pickle.load(handle)["entries"]
    return e[(e.feature_set == fs) & (e.variant == cf.LABELS[BLOCK][1])]


# --------------------------------------------------------------------------- #
# Combine, Stage 11 setting rule.
# --------------------------------------------------------------------------- #


def setting_key(s: dict) -> tuple:
    return tuple(sorted((k, v) for k, v in s.items() if k not in ("inner_top1", "source", "objective",
                                                                 "min_child_weight", "learning_rate")))


def stage11_setting(chosen: dict, inner_top1: dict | None = None) -> dict:
    """Setting chosen most often across the 5 outer folds; ties: higher pooled inner top-1 (mean over its folds)."""
    keys = {k: setting_key(s) for k, s in chosen.items()}
    counts = Counter(keys.values())
    top = max(counts.values())
    tied = [key for key, n in counts.items() if n == top]
    if len(tied) > 1 and inner_top1:
        score_of = {key: np.mean([inner_top1[k] for k, kk in keys.items() if kk == key]) for key in tied}
        tied = [max(tied, key=lambda key: score_of[key])]
    best = tied[0]
    fold = min(k for k, kk in keys.items() if kk == best)
    return {"setting": chosen[fold], "count": top, "folds": sorted(k for k, kk in keys.items() if kk == best)}


def combine(outers: list[dict]) -> dict:
    from app.reid.errors import fine_bucket, group_label
    from app.reid.report import holm

    entries = pd.concat([o["entries"] for o in outers], ignore_index=True)
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    by = re.assign(bucket=fine_bucket(re.time_out_s), group=group_label(re.group_size))
    res = {"version": VERSION, "grids": GRIDS[VERSION], "checkpoints": CHECKPOINTS, "temperatures": TEMPERATURES,
           "accuracy": re.groupby(["feature_set", "variant"]).agg(n=("correct", "size"), top1=("correct", "mean"),
                                                                  top3=("top3", "mean")).mul([1, 100, 100]),
           "by_bucket": by.pivot_table(index=["feature_set", "bucket"], columns="variant", values="correct",
                                       aggfunc="mean") * 100,
           "by_group": by.pivot_table(index=["feature_set", "group"], columns="variant", values="correct",
                                      aggfunc="mean") * 100,
           "bucket_n": by[by.variant == NAMES["xgboost"]].groupby(["feature_set", "bucket"]).size(),
           "group_n": by[by.variant == NAMES["xgboost"]].groupby(["feature_set", "group"]).size()}
    hashes = {}
    for o in outers:
        for fs, h in o["hash"].items():
            hashes.setdefault((o["outer"], fs), set()).add(h)
    res["same_inputs"] = all(len(v) == 1 for v in hashes.values())
    res["reproduced"] = {(o["outer"], fs): v for o in outers if o["model"] == "xgboost"
                         for fs, v in o["reproduced"].items()}
    res["chosen"] = {(o["model"], fs, o["outer"]): o["chosen"][fs] for o in outers for fs in o["chosen"]}
    res["times"] = {(o["model"], fs, o["outer"]): o["times"][fs] for o in outers for fs in o["times"]}
    res["runtime_s"] = {(o["model"], o["outer"]): o["runtime_s"] for o in outers}
    comparisons = []
    for fs in cf.FEATURE_SETS:
        for m in MODELS[1:]:
            both = paired(entries, fs, NAMES[m], NAMES["xgboost"])
            row = {"feature_set": fs, "model": m, **compare(both), "subgroups": subgroups(both)}
            row["seeds"] = {seed: 100 * (lambda p: p.new.mean() - p.base.mean())(
                paired(entries, fs, NAMES[m], NAMES["xgboost"], seed)) for seed in SEEDS}
            long = both[both.time_out_s >= 30]
            row["focus"] = {"30 s+": {**compare(long), "n": len(long)}}
            comparisons.append(row)
    for row, adjusted in zip(comparisons, holm([r["p"] for r in comparisons])):
        row["p_holm"] = adjusted
    res["comparisons"] = comparisons
    res["stage11"] = {}
    for m in MODELS:
        for fs in cf.FEATURE_SETS:
            chosen = {o["outer"]: o["chosen"][fs] for o in outers if o["model"] == m}
            top1 = {k: s.get("inner_top1", 0.0) for k, s in chosen.items()}
            res["stage11"][(m, fs)] = stage11_setting(chosen, top1)
    res["entries"] = entries
    return res


# --------------------------------------------------------------------------- #
# Timing pilot (no accuracy is looked at).
# --------------------------------------------------------------------------- #


def pilot(caches, rebuild, part: str, log=print) -> dict:
    """Time one fit per setting of one learner on one inner training set (outer 0, inner 0), Hybrid inputs.
    Each learner runs in its own process (torch and LightGBM/XGBoost OpenMP runtimes must not mix)."""
    k = 0
    outer_key, inner_keys = kalman_keys(k)
    (it, _), = splits.inner_folds(k)[:1]
    ensure_tables(caches, rebuild, it, {inner_keys[0]})
    train = final_arrays(caches, rebuild, it, inner_keys[0], log)
    X, y, qid = stack(train, "hybrid")
    times = {"rows": len(y), "entries": int(qid.max() + 1), "inputs": X.shape[1]}
    for m in [part] if part in ("lgbm", "catboost") else []:
        for s in GRIDS["full"][m]:
            t0 = time.perf_counter()
            FIT[m](X, y, qid, s, SEED)
            times[(m, setting_key(s))] = time.perf_counter() - t0
            log(f"  pilot {m} {s}: {times[(m, setting_key(s))]:.1f} s")
    if part != "neural":
        return times
    import torch

    for s in GRIDS["full"]["neural"]:                    # 2 epochs, scaled to the 30-epoch fit
        t0 = time.perf_counter()
        fit_neural(X, y, qid, s, SEED, epochs=(2,))
        times[("neural", setting_key(s))] = (time.perf_counter() - t0) / 2 * max(CHECKPOINTS["neural"])
        log(f"  pilot neural {s}: {times[('neural', setting_key(s))]:.1f} s (30 epochs, from 2)")
    if torch.backends.mps.is_available():                # information only: the model runs on CPU
        import torch.nn.functional as F

        s = GRIDS["full"]["neural"][-1]
        Z = Scaler(X)(X)
        x, mask, _, target = pack(Z, qid, y)
        keep = target >= 0
        dev = torch.device("mps")
        net = set_model(Z.shape[1], s["d"], s["layers"]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=NN_LR)
        xt, mt, tt = (torch.from_numpy(a[keep]).to(dev) for a in (x, mask, target))
        t0 = time.perf_counter()
        for i in range(0, len(xt), NN_BATCH):
            opt.zero_grad()
            F.cross_entropy(net(xt[i:i + NN_BATCH], mt[i:i + NN_BATCH]), tt[i:i + NN_BATCH]).backward()
            opt.step()
        torch.mps.synchronize()
        times["neural mps 1 epoch (d128 L3)"] = time.perf_counter() - t0
        log(f"  pilot neural MPS one epoch {s}: {times['neural mps 1 epoch (d128 L3)']:.1f} s")
    return times


def estimate(times: dict, version: str, xgb_fit_s: float = 45.0, parallel: int = 3) -> dict:
    """Wall-clock estimate: per model and feature set, 5 outers x (4 inner folds x grid + 3 refits)."""
    out = {}
    for m in ("lgbm", "catboost", "neural"):
        per = [times.get((m, setting_key(s)), times[(m, setting_key(GRIDS["full"][m][-1]))])
               for s in GRIDS[version][m]]                 # untimed setting: the largest timed one (upper bound)
        largest = times[(m, setting_key(GRIDS["full"][m][-1]))]
        cpu = 2 * 5 * (4 * sum(per) + 3 * largest)        # 2 feature sets; refits at the largest (upper bound)
        out[m] = cpu
    out["xgboost"] = 2 * 5 * 3 * xgb_fit_s
    out["wall_h"] = sum(out.values()) / parallel / 3600 * 1.15    # +15%: data loading, scoring
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid compare-models", description="Stage 10 model comparison.")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-part", choices=("lgbm", "catboost", "neural"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--outer", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    splits.check_allowed(splits.DEV_MATCHES)
    if args.pilot_part:
        caches, rebuild = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        times = pilot(caches, rebuild, args.pilot_part)
        with open(PHASE2_DIR / f"stage10_pilot_{args.pilot_part}.pkl", "wb") as handle:
            pickle.dump(times, handle)
        return 0
    if args.pilot:
        import subprocess
        import sys

        times = {}
        for part in ("lgbm", "catboost", "neural"):
            subprocess.run([sys.executable, "-m", "app.reid", "compare-models", "--pilot-part", part], check=True)
            with open(PHASE2_DIR / f"stage10_pilot_{part}.pkl", "rb") as handle:
                times.update(pickle.load(handle))
        times["estimate full"] = estimate(times, "full")
        times["estimate small"] = estimate(times, "small")
        with open(pilot_path(), "wb") as handle:
            pickle.dump(times, handle)
        print("estimate full (h):", round(times["estimate full"]["wall_h"], 2),
              "small (h):", round(times["estimate small"]["wall_h"], 2))
        return 0
    if args.outer is not None:
        caches, rebuild = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        result = run_outer(args.model, args.outer, caches, rebuild)
        with open(result_path(args.model, args.outer), "wb") as handle:
            pickle.dump(result, handle)
        print(f"saved {result_path(args.model, args.outer)} ({result['runtime_s']:.0f} s)")
    if args.combine:
        parts = []
        for m in MODELS:
            for k in range(splits.N_FOLDS):
                with open(result_path(m, k), "rb") as handle:
                    parts.append(pickle.load(handle))
        res = combine(parts)
        with open(result_path(), "wb") as handle:
            pickle.dump(res, handle)
        res["entries"].to_csv(PHASE2_DIR / "stage10_entries.csv", index=False)
        from app.reid.phase2_report import write_report

        print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

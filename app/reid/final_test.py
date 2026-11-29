"""Phase 2, Stage 11: the final test on the 4 locked matches (evaluated once).

Simple picture
--------------
Every model is trained on all 12 development matches with settings fixed in
advance (CLAUDE.md, before any Stage 10 result), frozen (saved, with a hash of
each file in a manifest), and only then answers the 4 locked matches, once.

* Family A (14 comparisons, Holm over 14): XGBoost, LightGBM, CatBoost and the
  neural set model, each for AI only and Hybrid (Stage 10 setting = the one
  chosen most often across the 5 outer folds), each vs the Stage 7 model of the
  same feature set (8); within each feature set LightGBM, CatBoost and neural
  vs XGBoost (6).
* Family B (2 comparisons, Holm over 2): XGBoost trained on the development
  matches with the 10b "moderate" noise (Hybrid: Kalman r = sigma) vs the clean
  XGBoost, both answering the locked matches with the same moderate noise
  (generator of noise_check.py, noise seed 42).
* Reported only: Kalman + Hungarian; clean XGBoost on clean vs noisy matches.

AI only is the primary result (first everywhere); Hybrid is secondary.

Order of runs (nothing reads a locked match before step 4):

    python -m app.reid final-test --rehearse        (1. dress rehearsal: fold 0's matches play the locked ones)
    python -m app.reid final-test --train           (2. train and freeze all models; writes the manifest)
                                                    (3. gate: the manifest goes to the user)
    python -m app.reid final-test --final-test      (4. THE locked run, once; refuses to run twice)
    python -m app.reid final-test --combine         (5. statistics and report section)

The torch / LightGBM OpenMP conflict (Stage 10) is avoided by running the
neural model in its own process ("--part neural").
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pickle
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid import compare_features as cf
from app.reid import compare_models as cm
from app.reid import noise_check as nc
from app.reid.assign import assign
from app.reid.errors import PHASE2_DIR, add_tables, build_caches, cache_from_built, tune_kalman
from app.reid.features import FEATURE_SETS
from app.reid.kalman import KalmanParams, batch_costs
from app.reid.ranking import SEEDS, compare, paired, subgroups

FS = ("ai_only", "hybrid")                         # AI only is the primary result: always first
FS_NAMES = {"ai_only": "AI only", "hybrid": "Hybrid"}
LEARNERS = cm.MODELS                               # xgboost, lgbm, catboost, neural
PART_KINDS = {"trees": ("xgboost", "lgbm", "catboost"), "neural": ("neural",)}
NOISE_INDEX = 0                                    # noise_check.CONDITIONS[0] = "moderate"
NOISE_SEED = 42                                    # fixed before the run (CLAUDE.md); noise_check keys on SEED
STAGE7 = "Stage 7"
KALMAN = "Kalman + Hungarian"
NOISY = "XGBoost (noisy test)"
NOISE_TRAINED = "XGBoost noise-trained (noisy test)"
CLEAN, NOISY_DATA = "clean", "moderate noise"


# --------------------------------------------------------------------------- #
# What is run: the rehearsal (fold 0 plays the locked matches) and the final test.
# --------------------------------------------------------------------------- #


@dataclass
class Spec:
    tag: str                     # "rehearsal" or "final"
    train_ids: list
    test_ids: list
    settings: dict               # (learner, fs) -> setting
    locked: bool                 # the test matches are the locked ones


def final_settings() -> dict:
    """The Stage 11 setting per (learner, feature set), recorded by Stage 10's combine (most often across folds)."""
    with open(cm.result_path(), "rb") as handle:
        stored = pickle.load(handle)["stage11"]
    return {key: dict(v["setting"]) for key, v in stored.items()}


def fold_settings(k: int) -> dict:
    """The settings Stage 10 used in outer fold k (so the rehearsal can reproduce its stored answers)."""
    out = {}
    for m in LEARNERS:
        with open(cm.result_path(m, k), "rb") as handle:
            chosen = pickle.load(handle)["chosen"]
        for fs in FS:
            out[(m, fs)] = dict(chosen[fs])
    return out


def rehearsal_spec() -> Spec:
    train, test = splits.train_and_test(0)
    return Spec("rehearsal", list(train), list(test), fold_settings(0), locked=False)


def final_spec() -> Spec:
    return Spec("final", list(splits.DEV_MATCHES), list(splits.FINAL_TEST_MATCHES), final_settings(), locked=True)


def spec_for(tag: str) -> Spec:
    return rehearsal_spec() if tag == "rehearsal" else final_spec()


def model_path(tag: str, kind: str, fs: str, seed: int) -> Path:
    return PHASE2_DIR / f"stage11_{tag}_model_{kind}_{fs}_{seed}.pkl"


def part_path(tag: str, stage: str, part: str) -> Path:
    return PHASE2_DIR / f"stage11_{tag}_{stage}_{part}.pkl"


def manifest_path(tag: str) -> Path:
    return PHASE2_DIR / ("stage11_manifest.json" if tag == "final" else "stage11_rehearsal_manifest.json")


def started_path() -> Path:
    return PHASE2_DIR / "stage11_final_started.json"


def result_path(tag: str = "final") -> Path:
    return PHASE2_DIR / ("stage11.pkl" if tag == "final" else "stage11_rehearsal.pkl")


def rehearsal_summary_path() -> Path:
    return PHASE2_DIR / "stage11_rehearsal.json"


def check_test_access(spec: Spec, final_test: bool) -> list[int]:
    """The locked matches are read only with --final-test (and the rehearsal never uses them)."""
    if spec.locked and not final_test:
        raise splits.FinalTestLocked("Stage 11 test matches are locked: only `--final-test` may read them.")
    return splits.check_allowed(spec.test_ids, final_test=spec.locked and final_test)


def refuse_second_run(paths) -> None:
    done = [str(p) for p in paths if Path(p).exists()]
    if done:
        raise SystemExit("The locked final test has already been run (found: " + ", ".join(done) + "). It is "
                         "evaluated once; nothing is rerun without the user's explicit approval.")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Training (development matches only).
# --------------------------------------------------------------------------- #


def fit(kind: str, X, y, qid, s: dict, seed: int):
    if kind == "xgboost":
        return cf.fit_winner(X, y, qid, s, seed)
    if kind == "neural":            # only the chosen epoch is kept (training up to it is identical)
        return cm.fit_neural(X, y, qid, s, seed, epochs=(int(s["checkpoint"]),))
    return cm.FIT[kind](X, y, qid, s, seed)


def save_model(model, tag: str, kind: str, fs: str, seed: int, extra: dict) -> dict:
    path = model_path(tag, kind, fs, seed)
    with open(path, "wb") as handle:
        pickle.dump(model, handle)
    return {"file": path.name, "sha256": sha256(path), "kind": kind, "feature_set": fs, "seed": int(seed), **extra}


def train_part(spec: Spec, part: str, log=print) -> dict:
    """Fit and save one part's models on the training (development) matches; no test match is read."""
    splits.check_allowed(spec.train_ids)
    started = time.perf_counter()
    caches, rebuild = build_caches(spec.train_ids, log=log)
    hk = cf.hybrid_kalman()
    info = {"part": part, "models": [], "train_hash": {}}
    keys = {hk}
    if part == "trees":
        k7, acc = tune_kalman(caches, spec.train_ids)
        info["stage7_kalman"], info["stage7_kalman_train_top1"] = asdict(k7), 100.0 * acc
        keys.add(k7)
        log(f"  Stage 7 Kalman tuned on the training matches: {asdict(k7)} (train top-1 {100 * acc:.2f}%)")
    cm.ensure_tables(caches, rebuild, spec.train_ids, keys)
    for fs in FS:
        key = hk if fs == "hybrid" else KalmanParams()
        arr = cm.final_arrays(caches, rebuild, spec.train_ids, key, log)
        info["train_hash"][fs] = cm.matrix_hash(arr, fs)
        X, y, qid = cm.stack(arr, fs)
        for kind in PART_KINDS[part]:
            s = spec.settings[(kind, fs)]
            for seed in SEEDS:
                t0 = time.perf_counter()
                model = fit(kind, X, y, qid, s, seed)
                info["models"].append(save_model(model, spec.tag, kind, fs, seed,
                                                 {"setting": s, "inputs": int(X.shape[1]),
                                                  "kalman": asdict(key) if fs == "hybrid" else None,
                                                  "fit_s": round(time.perf_counter() - t0, 1)}))
                log(f"  {spec.tag}: {kind} {fs} seed {seed} saved ({time.perf_counter() - started:.0f} s)")
                del model
        del X, y, qid, arr
    if part == "trees":
        from app.reid.model import make_classifier

        for fs in FS:                                   # the Stage 7 models (Stage 5 classifier and inputs)
            key = k7 if fs == "hybrid" else KalmanParams()
            table = pd.concat([caches[m].tables[key] for m in spec.train_ids], ignore_index=True)
            model, backend = make_classifier()
            if backend != "xgboost":
                raise SystemExit("XGBoost is required for the Stage 7 models")
            t0 = time.perf_counter()
            model.fit(table[FEATURE_SETS[fs]], table.label)
            info["models"].append(save_model(model, spec.tag, "stage7", fs, SEED,
                                             {"setting": "Stage 5 classifier (XGB_PARAMS)",
                                              "inputs": len(FEATURE_SETS[fs]),
                                              "kalman": asdict(key) if fs == "hybrid" else None,
                                              "fit_s": round(time.perf_counter() - t0, 1)}))
        del caches
        name, noise = nc.CONDITIONS[NOISE_INDEX]
        p = nc.load_prep(NOISE_INDEX)                   # the 10b moderate-noise development matches
        info["noise_train_hash"] = {}
        for fs in FS:
            key = nc.kalman_for(noise, "train") if fs == "hybrid" else KalmanParams()
            arr = nc.arrays(p["caches"], spec.train_ids, key)
            info["noise_train_hash"][fs] = cm.matrix_hash(arr, fs)
            X, y, qid = cm.stack(arr, fs)
            s = spec.settings[("xgboost", fs)]
            for seed in SEEDS:
                t0 = time.perf_counter()
                model = fit("xgboost", X, y, qid, s, seed)
                info["models"].append(save_model(model, spec.tag, "xgboost_noise", fs, seed,
                                                 {"setting": s, "inputs": int(X.shape[1]),
                                                  "kalman": asdict(key) if fs == "hybrid" else None,
                                                  "noise": {"condition": name, **noise},
                                                  "fit_s": round(time.perf_counter() - t0, 1)}))
                log(f"  {spec.tag}: xgboost_noise {fs} seed {seed} saved ({time.perf_counter() - started:.0f} s)")
                del model
        info["noise_dropped_train"] = {int(m): float(v) for m, v in p["dropped"].items() if m in spec.train_ids}
    info["runtime_s"] = time.perf_counter() - started
    return info


def versions() -> dict:
    import catboost
    import lightgbm
    import xgboost

    out = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
           "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__, "catboost": catboost.__version__}
    try:
        out["torch"] = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                                      capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover
        out["torch"] = "unknown"
    return out


def build_manifest(spec: Spec, parts: dict) -> dict:
    trees, neural = parts["trees"], parts["neural"]
    name, noise = nc.CONDITIONS[NOISE_INDEX]
    hk = cf.hybrid_kalman()
    return {
        "stage": "11", "tag": spec.tag, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_matches": [int(m) for m in spec.train_ids],
        "test_matches": [int(m) for m in spec.test_ids],
        "test_matches_read": False,
        "seeds": list(SEEDS),
        "inputs": {fs: nc.input_names(fs) for fs in FS},
        "stage7_inputs": {fs: list(FEATURE_SETS[fs]) for fs in FS},
        "settings": {f"{k} | {fs}": s for (k, fs), s in spec.settings.items()},
        "kalman": {"phase2 hybrid": asdict(hk), "noise-trained hybrid": asdict(nc.kalman_for(noise, "train")),
                   "stage7 (tuned on the training matches)": trees["stage7_kalman"],
                   "stage7 train top-1 %": round(trees["stage7_kalman_train_top1"], 2)},
        "noise": {"condition": name, **noise, "seed": NOISE_SEED,
                  "generator": "app/reid/noise_check.py: rng [42, component, level*100, match id]; "
                               "FOV sign rng [42, 99, match id]",
                  "dropped share (training matches)": trees["noise_dropped_train"]},
        "train_matrix_hash": trees["train_hash"],
        "train_matrix_hash_same_in_both_processes": trees["train_hash"] == neural["train_hash"],
        "noise_train_matrix_hash": trees["noise_train_hash"],
        "models": trees["models"] + neural["models"],
        "train_runtime_s": {"trees": round(trees["runtime_s"]), "neural": round(neural["runtime_s"])},
        "versions": versions(),
    }


def verified_models(tag: str, part: str) -> dict:
    """The part's models, each checked against the manifest hash before use."""
    with open(manifest_path(tag)) as handle:
        manifest = json.load(handle)
    kinds = set(PART_KINDS[part]) | ({"stage7", "xgboost_noise"} if part == "trees" else set())
    out = {}
    for m in manifest["models"]:
        if m["kind"] not in kinds:
            continue
        path = PHASE2_DIR / m["file"]
        if sha256(path) != m["sha256"]:
            raise SystemExit(f"{path.name}: hash differs from the manifest; the frozen model was changed")
        with open(path, "rb") as handle:
            out[(m["kind"], m["feature_set"], m["seed"])] = (pickle.load(handle), m)
    return out, manifest


# --------------------------------------------------------------------------- #
# Answering the test matches.
# --------------------------------------------------------------------------- #


def answer_rows(pred: pd.DataFrame, entries: pd.DataFrame, labels: dict, match_id: int) -> pd.DataFrame:
    """The same per-entry columns as compare_models.score."""
    pred = pred.set_index("entry_index")
    rows = entries.loc[pred.index]
    truth = rows.true_real_id.astype(int).to_numpy()
    rank = np.array([r.index(t) + 1 if t in r else 0 for r, t in zip(pred.ranking, truth)])
    return pd.DataFrame({
        **labels, "match_id": match_id, "entry_index": pred.index.to_numpy(), "kind": rows.kind.to_numpy(),
        "time_out_s": rows.time_out_s.to_numpy(dtype=float), "group_size": rows.group_size.to_numpy(dtype=int),
        "minute": rows.play_time_s.to_numpy(dtype=float) / 60.0,
        "correct": (pred.predicted_real_id.to_numpy() == truth).astype(int),
        "top3": ((rank >= 1) & (rank <= 3)).astype(int), "rank_truth": rank})


def noisy_caches(ids, log=print) -> tuple[dict, dict]:
    """Moderate-noise caches of the test matches, exactly as noise_check.prep builds them (entries checked equal)."""
    name, noise = nc.CONDITIONS[NOISE_INDEX]
    keys = {nc.kalman_for(noise, "test"), nc.kalman_for(noise, "train")}
    blocks = {nc.BLOCK, *(b for fs in FS for b in cf.base_blocks(fs, nc.BLOCK))}
    caches, dropped = {}, {}
    for m in ids:
        started = time.perf_counter()
        built, dropped[int(m)] = nc.noisy_built(m, noise)
        cache = cache_from_built(built)
        add_tables(cache, built, keys)
        cf.attach_profiles({m: cache}, lambda _m, b=built: b, blocks, log=lambda *_: None)
        cache.batch = None
        caches[int(m)] = cache
        log(f"  {name}: match {m} ({time.perf_counter() - started:.0f} s, dropped {100 * dropped[int(m)]:.1f}%)")
    return caches, dropped


def blank_check(m: int, clean_cache, log=print) -> dict:
    """Off-camera x/y blanked -> every input of every model identical (the final inputs and the Stage 5 ones)."""
    from app.reid.data import load_match
    from app.reid.entries import blank_off_camera_positions, build_entries

    hk = cf.hybrid_kalman()
    built = build_entries(blank_off_camera_positions(load_match(m)))
    cache = cache_from_built(built)
    add_tables(cache, built, set(clean_cache.tables))
    blocks = {nc.BLOCK, *(b for fs in FS for b in cf.base_blocks(fs, nc.BLOCK))}
    cf.attach_profiles({m: cache}, lambda _m: built, blocks, log=lambda *_: None)
    base = {fs: cf.base_blocks(fs, nc.BLOCK) for fs in FS}
    out = {"match": int(m)}
    for fs in FS:
        key = hk if fs == "hybrid" else KalmanParams()
        a, b = cf.BlockArrays(cache, key, nc.BLOCK, base), cf.BlockArrays(clean_cache, key, nc.BLOCK, base)
        out[f"{fs} inputs identical"] = bool(np.array_equal(a.X[fs], b.X[fs], equal_nan=True)
                                             and np.array_equal(a.entry_index, b.entry_index)
                                             and np.array_equal(a.candidate, b.candidate))
    out["Stage 5 inputs identical (all Kalman settings)"] = all(
        cache.tables[k].equals(clean_cache.tables[k]) for k in clean_cache.tables)
    log(f"  leak check {m}: {out}")
    return out


def score_part(spec: Spec, part: str, final_test: bool = False, log=print) -> dict:
    """Answer the test matches with the frozen models of one part (clean; and moderate noise for XGBoost)."""
    ids = check_test_access(spec, final_test)
    started = time.perf_counter()
    models, manifest = verified_models(spec.tag, part)
    caches, rebuild = build_caches(ids, log=log)
    hk = cf.hybrid_kalman()
    k7 = KalmanParams(**manifest["kalman"]["stage7 (tuned on the training matches)"])
    cm.ensure_tables(caches, rebuild, ids, {hk, k7} if part == "trees" else {hk})
    out = {"part": part, "tag": spec.tag, "entries": [], "test_hash": {}}
    for fs in FS:
        key = hk if fs == "hybrid" else KalmanParams()
        test = cm.final_arrays(caches, rebuild, ids, key, log)
        out["test_hash"][fs] = cm.matrix_hash(test, fs)
        for kind in PART_KINDS[part]:
            s = spec.settings[(kind, fs)]
            for seed in SEEDS:
                e, _, _ = cm.score(kind, models[(kind, fs, seed)][0], s, test, fs, caches,
                                   {"feature_set": fs, "variant": cm.NAMES[kind], "seed": seed, "test_data": CLEAN})
                out["entries"].append(e)
        log(f"  {spec.tag}: {fs} {part} answered ({time.perf_counter() - started:.0f} s)")
    if part == "trees":
        for fs in FS:                                   # Stage 7 models
            key = k7 if fs == "hybrid" else KalmanParams()
            model = models[("stage7", fs, SEED)][0]
            for m in ids:
                table = caches[m].tables[key]
                probability = model.predict_proba(table[FEATURE_SETS[fs]])[:, 1]
                cost = -np.log(np.clip(probability, 1e-12, 1.0))
                pred = assign(table[["entry_index", "group_id", "candidate"]], cost, m, hungarian=True)
                out["entries"].append(answer_rows(pred, caches[m].entries, {
                    "feature_set": fs, "variant": STAGE7, "seed": SEED, "test_data": CLEAN}, m))
        for m in ids:                                   # Kalman + Hungarian (Stage 7 algorithm)
            batch = caches[m].batch
            pred = assign(batch.pairs, batch_costs(batch, k7), m, hungarian=True)
            out["entries"].append(answer_rows(pred, caches[m].entries, {
                "feature_set": "kalman", "variant": KALMAN, "seed": SEED, "test_data": CLEAN}, m))
        out["leak"] = [blank_check(m, caches[m], log) for m in ids]
        del caches
        name, noise = nc.CONDITIONS[NOISE_INDEX]
        noisy, out["dropped"] = noisy_caches(ids, log)
        out["noise_entries_identical"] = True          # noisy_built asserts it for every match (else it stops)
        out["noisy_test_hash"] = {}
        for fs in FS:
            for kind, variant, mode in (("xgboost", NOISY, "test"), ("xgboost_noise", NOISE_TRAINED, "train")):
                key = nc.kalman_for(noise, mode) if fs == "hybrid" else KalmanParams()
                test = nc.arrays(noisy, ids, key)
                out["noisy_test_hash"][(variant, fs)] = cm.matrix_hash(test, fs)
                s = spec.settings[("xgboost", fs)]
                for seed in SEEDS:
                    e, _, _ = cm.score("xgboost", models[(kind, fs, seed)][0], s, test, fs, noisy,
                                       {"feature_set": fs, "variant": variant, "seed": seed, "test_data": NOISY_DATA})
                    out["entries"].append(e)
            log(f"  {spec.tag}: {fs} noisy test answered ({time.perf_counter() - started:.0f} s)")
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


# --------------------------------------------------------------------------- #
# Statistics.
# --------------------------------------------------------------------------- #


def with_stage7_seeds(entries: pd.DataFrame) -> pd.DataFrame:
    """Stage 7 and Kalman answers have one seed (deterministic given seed 42); copy them to every seed so the
    per-seed comparisons pair each Phase 2 seed with the same Stage 7 answers."""
    one = entries[entries.variant.isin([STAGE7, KALMAN])]
    copies = [one.assign(seed=s) for s in SEEDS if s != SEED]
    return pd.concat([entries, *copies], ignore_index=True)


def family_a() -> list[tuple[str, str, str]]:
    """(feature set, new, base): AI only first; per feature set, the 4 vs Stage 7, then 3 vs XGBoost."""
    rows = []
    for fs in FS:
        rows += [(fs, cm.NAMES[m], STAGE7) for m in LEARNERS]
        rows += [(fs, cm.NAMES[m], cm.NAMES["xgboost"]) for m in LEARNERS[1:]]
    return rows


def family_b() -> list[tuple[str, str, str]]:
    return [(fs, NOISE_TRAINED, NOISY) for fs in FS]


def comparison(entries: pd.DataFrame, fs: str, new: str, base: str) -> dict:
    both = paired(entries, fs, new, base)
    row = {"feature_set": fs, "new": new, "base": base, **compare(both), "subgroups": subgroups(both)}
    row["seeds"] = {s: 100 * (lambda p: p.new.mean() - p.base.mean())(paired(entries, fs, new, base, s))
                    for s in SEEDS}
    row["focus"] = {"30 s+": compare(both[both.time_out_s >= 30]), "3+ together": compare(both[both.group_size >= 3])}
    return row


def combine(parts: list[dict]) -> dict:
    from app.reid.errors import fine_bucket, group_label
    from app.reid.report import holm

    entries = with_stage7_seeds(pd.concat([p["entries"] for p in parts], ignore_index=True))
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    by = re.assign(bucket=fine_bucket(re.time_out_s), group=group_label(re.group_size))
    res = {"accuracy": re.groupby(["feature_set", "variant"]).agg(
               n=("correct", "size"), top1=("correct", "mean"), top3=("top3", "mean")).mul([1, 100, 100]),
           "seed_top1": entries[entries.kind == "re_entry"].groupby(["feature_set", "variant", "seed"])
                        .correct.mean().mul(100),
           "by_bucket": by.pivot_table(index=["feature_set", "bucket"], columns="variant", values="correct",
                                       aggfunc="mean") * 100,
           "by_group": by.pivot_table(index=["feature_set", "group"], columns="variant", values="correct",
                                      aggfunc="mean") * 100,
           "bucket_n": by[by.variant == STAGE7].groupby(["feature_set", "bucket"]).size(),
           "group_n": by[by.variant == STAGE7].groupby(["feature_set", "group"]).size(),
           "sub_first": entries[(entries.kind == "sub_first") & (entries.seed == SEED)].groupby(
               ["feature_set", "variant"]).correct.agg(["size", "mean"])}
    for name, family in (("family_a", family_a()), ("family_b", family_b())):
        rows = [comparison(entries, *c) for c in family]
        for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = adjusted
        res[name] = rows
    res["noise_drop"] = [{"feature_set": fs, **compare(paired(entries, fs, NOISY, cm.NAMES["xgboost"]))}
                         for fs in FS]                  # reported only (no test): clean XGBoost, clean vs noisy
    trees = next(p for p in parts if p["part"] == "trees")
    res["leak"], res["dropped"] = trees["leak"], trees["dropped"]
    res["noise_entries_identical"] = trees["noise_entries_identical"]
    res["test_hash"] = {p["part"]: p["test_hash"] for p in parts}
    res["same_test_inputs"] = len({str(p["test_hash"]) for p in parts}) == 1
    res["runtime_s"] = {p["part"]: p["runtime_s"] for p in parts}
    res["entries"] = entries
    return res


# --------------------------------------------------------------------------- #
# Rehearsal: the stored fold-0 answers must be reproduced exactly.
# --------------------------------------------------------------------------- #


def same_answers(mine: pd.DataFrame, ref: pd.DataFrame, by=("seed", "match_id", "entry_index")) -> bool:
    cols = [c for c in by if c in ref.columns]
    a, b = mine.sort_values(cols), ref.sort_values(cols)
    return bool(len(a) == len(b) and np.array_equal(a[cols].to_numpy(), b[cols].to_numpy())
                and np.array_equal(a.correct.to_numpy(int), b.correct.to_numpy(int)))


def rehearsal_checks(spec: Spec, entries: pd.DataFrame, manifest: dict) -> dict:
    out = {}
    for m in LEARNERS:                                   # Stage 10, outer fold 0, all 3 seeds
        with open(cm.result_path(m, 0), "rb") as handle:
            ref = pickle.load(handle)["entries"]
        for fs in FS:
            mine = entries[(entries.feature_set == fs) & (entries.variant == cm.NAMES[m])]
            out[f"Stage 10 {cm.NAMES[m]} {FS_NAMES[fs]}"] = same_answers(
                mine, ref[(ref.feature_set == fs) & (ref.variant == cm.NAMES[m])])
    with open(PHASE2_DIR / "stage8_cv12.pkl", "rb") as handle:   # Stage 8 cv12 = the Stage 7 models, per fold
        s8 = pickle.load(handle)
    out["Stage 7 Kalman tuned = Stage 8 fold 0"] = manifest["kalman"]["stage7 (tuned on the training matches)"] \
        == s8["folds"][0]["kalman"]
    for fs, name in (("ai_only", "AI only (XGBoost)"), ("hybrid", "Hybrid (XGBoost + Kalman)")):
        ref = s8["methods"][name]["entries"]
        ref = ref[ref.match_id.isin(spec.test_ids)]
        mine = entries[(entries.feature_set == fs) & (entries.variant == STAGE7) & (entries.seed == SEED)]
        out[f"Stage 7 {FS_NAMES[fs]} (Stage 8 fold 0)"] = same_answers(mine, ref, ("match_id", "entry_index"))
    with open(nc.job_path("clean", 0), "rb") as handle:  # 10b: clean model on moderate noise, outer 0
        clean = pickle.load(handle)["entries"]
    with open(nc.job_path("train", 0, NOISE_INDEX), "rb") as handle:
        trained = pickle.load(handle)["entries"]
    for fs in FS:
        out[f"10b test-only moderate {FS_NAMES[fs]}"] = same_answers(
            entries[(entries.feature_set == fs) & (entries.variant == NOISY)],
            clean[(clean.feature_set == fs) & (clean.variant == "test: moderate")])
        out[f"10b trained moderate {FS_NAMES[fs]}"] = same_answers(
            entries[(entries.feature_set == fs) & (entries.variant == NOISE_TRAINED)],
            trained[(trained.feature_set == fs) & (trained.variant == "train: moderate")])
    return out


# --------------------------------------------------------------------------- #
# Command line.
# --------------------------------------------------------------------------- #


def run_parts(args_for_part, parallel: bool) -> None:
    """Run the trees and neural parts in separate processes (OpenMP conflict), in parallel or in turn."""
    procs = []
    for part in ("trees", "neural"):
        cmd = [sys.executable, "-m", "app.reid", "final-test", *args_for_part(part)]
        if parallel:
            procs.append(subprocess.Popen(cmd))
        else:
            subprocess.run(cmd, check=True)
    for p in procs:
        if p.wait() != 0:
            raise SystemExit(f"part failed: {p.args}")


def _dump(obj, path: Path) -> None:
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def _load(path: Path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def write_manifest(spec: Spec) -> dict:
    parts = {p: _load(part_path(spec.tag, "train", p)) for p in ("trees", "neural")}
    manifest = build_manifest(spec, parts)
    with open(manifest_path(spec.tag), "w") as handle:
        json.dump(manifest, handle, indent=1, default=_json_default)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid final-test", description="Stage 11 final test.")
    parser.add_argument("--rehearse", action="store_true", help="steps 1: train + answer fold 0 (development)")
    parser.add_argument("--train", action="store_true", help="step 2: train and freeze on the 12 development matches")
    parser.add_argument("--final-test", action="store_true", help="step 4: the one locked run")
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--tag", choices=("rehearsal", "final"), default="final")
    parser.add_argument("--train-part", choices=("trees", "neural"))
    parser.add_argument("--score-part", choices=("trees", "neural"))
    args = parser.parse_args(argv)

    if args.train_part:                                  # internal: one training process
        spec = spec_for(args.tag)
        _dump(train_part(spec, args.train_part), part_path(spec.tag, "train", args.train_part))
        return 0
    if args.score_part:                                  # internal: one answering process
        spec = spec_for(args.tag)
        path = part_path(spec.tag, "score", args.score_part)
        if spec.locked:
            refuse_second_run([path])
        _dump(score_part(spec, args.score_part, final_test=args.final_test), path)
        return 0
    if args.rehearse:
        spec = rehearsal_spec()
        run_parts(lambda part: ["--tag", "rehearsal", "--train-part", part], parallel=True)
        manifest = write_manifest(spec)
        run_parts(lambda part: ["--tag", "rehearsal", "--score-part", part], parallel=True)
        parts = [_load(part_path("rehearsal", "score", p)) for p in ("trees", "neural")]
        res = combine(parts)
        res["reproduced"] = rehearsal_checks(spec, res["entries"], manifest)
        res["train_hash_same"] = manifest["train_matrix_hash_same_in_both_processes"]
        _dump(res, result_path("rehearsal"))
        summary = {"reproduced": res["reproduced"], "leak": res["leak"], "dropped": res["dropped"],
                   "same test inputs in both processes": res["same_test_inputs"],
                   "same train inputs in both processes": res["train_hash_same"],
                   "runtime_s": res["runtime_s"], "train_runtime_s": manifest["train_runtime_s"]}
        with open(rehearsal_summary_path(), "w") as handle:
            json.dump(summary, handle, indent=1, default=_json_default)
        print(json.dumps(summary, indent=1, default=_json_default))
        return 0 if all(res["reproduced"].values()) and all(
            v for r in res["leak"] for k, v in r.items() if k != "match") else 1
    if args.train:
        if manifest_path("final").exists():
            raise SystemExit("The final models are already frozen (stage11_manifest.json); not retrained.")
        run_parts(lambda part: ["--tag", "final", "--train-part", part], parallel=True)
        manifest = write_manifest(final_spec())
        print(f"wrote {manifest_path('final')} ({len(manifest['models'])} models)")
        return 0
    if args.final_test:
        if not manifest_path("final").exists():
            raise SystemExit("Train and freeze first (--train), then get the user's approval.")
        refuse_second_run([started_path(), *(part_path("final", "score", p) for p in ("trees", "neural"))])
        with open(started_path(), "w") as handle:
            json.dump({"started": time.strftime("%Y-%m-%d %H:%M:%S")}, handle)
        run_parts(lambda part: ["--tag", "final", "--score-part", part, "--final-test"], parallel=False)
        print("final test answered; run --combine")
        return 0
    if args.combine:
        tag = args.tag
        parts = [_load(part_path(tag, "score", p)) for p in ("trees", "neural")]
        res = combine(parts)
        _dump(res, result_path(tag))
        if tag == "final":
            from app.reid.phase2_report import write_report

            print(f"wrote {write_report()}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

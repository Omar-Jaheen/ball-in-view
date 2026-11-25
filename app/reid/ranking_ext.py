"""Phase 2, Stage 9a-ext: a larger grid for the two Stage 9a winners (the 9a tuning hit the grid edge).

Simple picture
--------------
Stage 9a picked the largest model and the sharpest softmax in almost every
fold. Here only the two winners are re-tuned on a larger grid:

* AI only: ``rank:ndcg`` (R2); Hybrid: ``rank:pairwise`` (R1);
* tree depth {8, 10, 12}, min_child_weight {1, 5}, trees {800, 1600, 3200},
  softmax temperature T {0.125, 0.25, 0.5};
* fixed: learning rate 0.05 (more trees cover what a higher rate would do),
  pairs per sample 4 (picked most often in 9a for both models).

One fit of 3200 trees per (depth, min_child_weight) and inner fold; the 800
and 1600 checkpoints are read from it (a test shows this equals a smaller fit).
Early stopping on the inner validation fold (full NDCG, 400 rounds patience)
only ends fits early; a checkpoint after the stop uses the trees up to the stop.
The setting is chosen by pooled top-1 after the Hungarian step, as in 9a. The
final refit on the 4 outer folds uses the chosen checkpoint, capped at the
median stopping point of that setting over the inner folds (no early stopping
there: the outer test fold is never looked at). Kalman settings: those stored
by Stage 9a for the same folds.

    python -m app.reid ranking-ext --outer 0      (one outer fold; 0-4)
    python -m app.reid ranking-ext --combine      (statistics vs the 9a winners, decision, report)
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid.errors import PHASE2_DIR, add_tables, build_caches, fine_bucket, group_label
from app.reid.kalman import KalmanParams
from app.reid.model import XGB_PARAMS
from app.reid.ranking import (CLEAR_P, OBJECTIVE, SEEDS, Arrays, compare, paired, predict_scores, pair_costs,
                              score_entries, stacked, stage9a_path, subgroups)

DEPTHS = (8, 10, 12)
MIN_CHILD_WEIGHTS = (1, 5)
TREES = (800, 1600, 3200)
TEMPERATURES = (0.125, 0.25, 0.5)
LEARNING_RATE = 0.05           # fixed (smaller grid approved)
PAIRS = 4                      # fixed (picked most often in 9a)
PATIENCE = 400
STOP_METRIC = "ndcg"
WINNERS = {"ai_only": "R2", "hybrid": "R1"}
EXT = "E"


def ext_path(outer: int | None = None):
    return PHASE2_DIR / ("stage9a_ext.pkl" if outer is None else f"stage9a_ext_outer{outer}.pkl")


def fit_ext(X, y, qid, objective: str, depth: int, mcw: float, trees: int, seed: int = SEED, eval_set=None):
    """A ranker with the extended settings; with ``eval_set`` (X, y, qid) it stops early on it."""
    from xgboost import XGBRanker

    params = {**XGB_PARAMS, "max_depth": int(depth), "min_child_weight": float(mcw), "learning_rate": LEARNING_RATE,
              "n_estimators": int(trees), "random_state": int(seed), "objective": f"rank:{objective}",
              "eval_metric": STOP_METRIC, "lambdarank_pair_method": "mean" if objective == "pairwise" else "topk",
              "lambdarank_num_pair_per_sample": PAIRS}
    if eval_set is not None:
        params["early_stopping_rounds"] = PATIENCE
    model = XGBRanker(**params)
    if eval_set is None:
        model.fit(X, y, qid=qid)
    else:
        Xv, yv, qv = eval_set
        model.fit(X, y, qid=qid, eval_set=[(Xv, yv)], eval_qid=[qv], verbose=False)
    return model


def stop_point(built: int, best_iteration: int, trees_max: int) -> int:
    """Trees up to the early stop (best round), or all trees if the fit did not stop early."""
    return int(best_iteration) + 1 if built < trees_max else int(trees_max)


def refit_trees(checkpoint: int, stops: list[int]) -> tuple[int, bool]:
    """Final refit size: the chosen checkpoint, capped at the median inner stopping point."""
    cap = int(np.median(stops))
    return (min(int(checkpoint), cap), cap < int(checkpoint))


def inner_search(fs: str, objective: str, inner) -> tuple[dict, pd.DataFrame, dict]:
    hits: dict[tuple, int] = {}
    stops: dict[tuple, list[int]] = {}
    total = 0
    for train, valid in inner:
        X, y, qid = stacked(train, fs)
        eval_set = stacked(valid, fs)
        total += sum(len(a.re_index) for a in valid)
        for depth in DEPTHS:
            for mcw in MIN_CHILD_WEIGHTS:
                model = fit_ext(X, y, qid, objective, depth, mcw, max(TREES), eval_set=eval_set)
                stop = stop_point(model.get_booster().num_boosted_rounds(), model.best_iteration, max(TREES))
                stops.setdefault((depth, mcw), []).append(stop)
                for a in valid:
                    for trees in TREES:
                        scores = predict_scores(model, a.X[fs], min(trees, stop))
                        for t in TEMPERATURES:
                            key = (depth, mcw, trees, t)
                            hits[key] = hits.get(key, 0) + a.top1_hits(pair_costs(scores, a.entry_index, True, t))
    table = pd.DataFrame([{"depth": k[0], "min_child_weight": k[1], "trees": k[2], "temperature": k[3],
                           "inner top-1 %": 100.0 * v / total} for k, v in hits.items()])
    order = list(hits)
    best_key = max(hits, key=lambda k: (hits[k], -order.index(k)))
    best = dict(zip(("depth", "min_child_weight", "trees", "temperature"), best_key))
    return best, table, stops


def run_outer(k: int, caches: dict, rebuild, log=print) -> dict:
    started = time.perf_counter()
    with open(stage9a_path(k), "rb") as handle:
        base = pickle.load(handle)
    train_ids, test_ids = splits.train_and_test(k)
    assert base["train"] == train_ids and base["test"] == test_ids
    outer_params = KalmanParams(**base["kalman_outer"])
    inner_params = [KalmanParams(**p) for p in base["kalman_inner"]]
    needed = {outer_params, *inner_params}
    for m in train_ids + test_ids:
        if any(p not in caches[m].tables for p in needed):
            add_tables(caches[m], rebuild(m), needed)
    arrays = {}

    def get(m, key):
        if (m, key) not in arrays:
            arrays[(m, key)] = Arrays(caches[m], key)
        return arrays[(m, key)]

    out = {"outer": k, "train": train_ids, "test": test_ids, "chosen": {}, "inner_tables": {}, "stops": {},
           "entries": []}
    for fs, variant in WINNERS.items():
        objective = OBJECTIVE[variant]
        outer_key = outer_params if fs == "hybrid" else KalmanParams()
        inner = []
        for (it, iv), p in zip(splits.inner_folds(k), inner_params):
            key = p if fs == "hybrid" else KalmanParams()
            inner.append(([get(m, key) for m in it], [get(m, key) for m in iv]))
        best, table, stops = inner_search(fs, objective, inner)
        trees, capped = refit_trees(best["trees"], stops[(best["depth"], best["min_child_weight"])])
        setting = {**best, "refit_trees": trees, "capped": capped,
                   "stops": stops[(best["depth"], best["min_child_weight"])]}
        out["chosen"][fs], out["inner_tables"][fs], out["stops"][fs] = setting, table, stops
        X, y, qid = stacked([get(m, outer_key) for m in train_ids], fs)
        test = [get(m, outer_key) for m in test_ids]
        for seed in SEEDS:
            model = fit_ext(X, y, qid, objective, best["depth"], best["min_child_weight"], trees, seed)
            out["entries"].append(score_entries(model, True, trees, best["temperature"], test, fs, caches,
                                                {"feature_set": fs, "variant": EXT, "seed": seed}))
        log(f"outer {k}: {fs} {setting}, {time.perf_counter() - started:.0f} s")
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


def combine(outers: list[dict], base: dict) -> dict:
    from app.reid.report import holm

    e = base["entries"]
    mask = np.zeros(len(e), dtype=bool)
    for fs, variant in WINNERS.items():
        mask |= (e.feature_set == fs).to_numpy() & (e.variant == variant).to_numpy()
    winners = e[mask]
    entries = pd.concat([winners] + [o["entries"] for o in outers], ignore_index=True)
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    by = re.assign(bucket=fine_bucket(re.time_out_s), group=group_label(re.group_size))
    results = {
        "folds": [{"outer": o["outer"], "test": o["test"], "chosen": o["chosen"]} for o in outers],
        "inner_tables": {(o["outer"], fs): t for o in outers for fs, t in o["inner_tables"].items()},
        "runtime_s": sum(o["runtime_s"] for o in outers),
        "accuracy": re.groupby(["feature_set", "variant"]).agg(n=("correct", "size"), top1=("correct", "mean"),
                                                               top3=("top3", "mean")).mul([1, 100, 100]),
        "by_bucket": by.pivot_table(index=["feature_set", "bucket"], columns="variant", values="correct",
                                    aggfunc="mean") * 100,
        "by_group": by.pivot_table(index=["feature_set", "group"], columns="variant", values="correct",
                                   aggfunc="mean") * 100,
        "bucket_n": by[by.variant == EXT].groupby(["feature_set", "bucket"]).size(),
        "group_n": by[by.variant == EXT].groupby(["feature_set", "group"]).size(),
    }
    comparisons = []
    for fs, winner in WINNERS.items():
        both = paired(entries, fs, EXT, winner)
        row = {"feature_set": fs, "new": EXT, "base": winner, **compare(both), "subgroups": subgroups(both)}
        rank2 = both[(both.base == 0) & (both.base_rank == 2)]
        row.update(rank2_errors=len(rank2), rank2_fixed=int(rank2.new.sum()))
        row["seeds"] = {seed: 100 * (lambda s: s.new.mean() - s.base.mean())(paired(entries, fs, EXT, winner, seed))
                        for seed in SEEDS}
        comparisons.append(row)
    for row, adjusted in zip(comparisons, holm([r["p"] for r in comparisons])):
        row["p_holm"] = adjusted
        row["clear_gain"] = row["ci"][0] > 0 and adjusted < CLEAR_P
        row["clear_losses"] = [s["subgroup"] for s in row["subgroups"] if s["ci"][1] < 0 and s["p"] < CLEAR_P]
        row["all_seeds_up"] = all(v > 0 for v in row["seeds"].values())
        row["qualifies"] = row["clear_gain"] and not row["clear_losses"] and row["all_seeds_up"]
    results["comparisons"] = comparisons
    results["decision"] = {}
    for row in comparisons:
        fs = row["feature_set"]
        if row["qualifies"]:
            why = (f"the larger grid clearly beats the 9a winner ({row['diff']:+.2f} points), no clear loss in any "
                   "time bucket or group, gain in all 3 seeds")
            results["decision"][fs] = {"keep": EXT, "why": why}
        else:
            why = []
            if not row["clear_gain"]:
                why.append(f"gain {row['diff']:+.2f} points not clear (95% CI {row['ci'][0]:+.2f} to "
                           f"{row['ci'][1]:+.2f}, Holm p {row['p_holm']:.3g})")
            if row["clear_losses"]:
                why.append("clear loss in " + ", ".join(row["clear_losses"]))
            if not row["all_seeds_up"]:
                why.append("not better in all 3 seeds")
            results["decision"][fs] = {"keep": row["base"], "why": "; ".join(why)}
    results["entries"] = entries
    return results


def winner_setting(fs: str, outer: int) -> dict:
    """The setting Stage 9b builds on for one outer fold: 9a-ext if kept, else the 9a winner."""
    with open(ext_path(), "rb") as handle:
        ext = pickle.load(handle)
    if ext["decision"][fs]["keep"] == EXT:
        s = next(f for f in ext["folds"] if f["outer"] == outer)["chosen"][fs]
        return {"source": "9a-ext", "objective": OBJECTIVE[WINNERS[fs]], "depth": s["depth"],
                "min_child_weight": s["min_child_weight"], "learning_rate": LEARNING_RATE, "pairs": PAIRS,
                "trees": s["refit_trees"], "temperature": s["temperature"]}
    with open(stage9a_path(), "rb") as handle:
        base = pickle.load(handle)
    s = next(f for f in base["folds"] if f["outer"] == outer)["chosen"][(fs, WINNERS[fs])]
    return {"source": "9a", "objective": OBJECTIVE[WINNERS[fs]], "depth": s["depth"],
            "min_child_weight": XGB_PARAMS["min_child_weight"], "learning_rate": XGB_PARAMS["learning_rate"],
            "pairs": s["pairs"], "trees": s["trees"], "temperature": s["temperature"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid ranking-ext", description="Stage 9a-ext: larger grid.")
    parser.add_argument("--outer", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    if args.outer is not None:
        splits.check_allowed(splits.DEV_MATCHES)
        caches, rebuild = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        result = run_outer(args.outer, caches, rebuild)
        with open(ext_path(args.outer), "wb") as handle:
            pickle.dump(result, handle)
        print(f"saved {ext_path(args.outer)} ({result['runtime_s']:.0f} s)")
    if args.combine:
        parts = []
        for k in range(splits.N_FOLDS):
            with open(ext_path(k), "rb") as handle:
                parts.append(pickle.load(handle))
        with open(stage9a_path(), "rb") as handle:
            base = pickle.load(handle)
        results = combine(parts, base)
        with open(ext_path(), "wb") as handle:
            pickle.dump(results, handle)
        results["entries"].to_csv(PHASE2_DIR / "stage9a_ext_entries.csv", index=False)
        for fs, d in results["decision"].items():
            print(f"{fs}: keep {d['keep']} - {d['why']}")
        from app.reid.phase2_report import write_report

        print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

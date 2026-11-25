"""Phase 2, Stage 9b-1 confirming retune: AI only + reachability, re-tuned on the 9a grid.

Stage 9b-1 kept the reachability block for AI only with the Stage 9a settings
carried over (not re-tuned). Here the same model (rank:ndcg, the 9a winner) is
re-tuned with the block present, by exactly the Stage 9a nested search
(``ranking.inner_search``: depth, pairs per sample, tree checkpoint and T on the
9a grid, pooled inner top-1 after the Hungarian step), on the same 5 outer folds
and their inner folds, then refit with the same 3 seeds.

Compared against AI only + reachability with carried-over settings (stored in
stage9b_reach.pkl). Same statistics and decision rule as Stage 9a (one
comparison, so Holm changes nothing): the retuned settings are kept only with a
clear gain, no clear loss in any time bucket or group, and a gain in all 3
seeds; otherwise the carried-over settings stay.

    python -m app.reid retune-reach --outer 0        (one outer fold; 0-4)
    python -m app.reid retune-reach --combine
"""

from __future__ import annotations

import argparse
import pickle
import time

import pandas as pd

from app.reid import SEED, splits
from app.reid.compare_features import WITH, BlockArrays, block_path
from app.reid.errors import PHASE2_DIR, build_caches
from app.reid.kalman import KalmanParams
from app.reid.ranking import (CLEAR_P, DEPTHS, OBJECTIVE, PAIRS, SEEDS, TEMPERATURES, TREES, compare, fit_model,
                              inner_search, paired, score_entries, stacked, subgroups)

FS = "ai_only"
VARIANT = "R2"                  # the AI only winner (rank:ndcg)
RETUNED = "W+reach retuned"


def retune_path(outer: int | None = None):
    return PHASE2_DIR / ("stage9b_reach_retune.pkl" if outer is None else f"stage9b_reach_retune_outer{outer}.pkl")


def run_outer(k: int, caches: dict, log=print) -> dict:
    started = time.perf_counter()
    train_ids, test_ids = splits.train_and_test(k)
    key = KalmanParams()        # AI only has no Kalman inputs
    arrays = {m: BlockArrays(caches[m], key) for m in train_ids + test_ids}
    inner = [([arrays[m] for m in it], [arrays[m] for m in iv]) for it, iv in splits.inner_folds(k)]
    setting, table = inner_search(VARIANT, FS, inner)
    log(f"outer {k}: chosen {setting}, {time.perf_counter() - started:.0f} s")
    X, y, qid = stacked([arrays[m] for m in train_ids], FS)
    test = [arrays[m] for m in test_ids]
    entries = []
    for seed in SEEDS:
        model = fit_model(X, y, qid, OBJECTIVE[VARIANT], setting["depth"], setting["trees"], setting["pairs"], seed)
        entries.append(score_entries(model, True, setting["trees"], setting["temperature"], test, FS, caches,
                                     {"feature_set": FS, "variant": RETUNED, "seed": seed}))
    return {"outer": k, "test": test_ids, "chosen": setting, "inner_table": table,
            "entries": pd.concat(entries, ignore_index=True), "runtime_s": time.perf_counter() - started}


def combine(outers: list[dict]) -> dict:
    with open(block_path(), "rb") as handle:
        reach = pickle.load(handle)
    carried = reach["entries"]
    carried = carried[(carried.feature_set == FS) & (carried.variant == WITH)]
    entries = pd.concat([carried] + [o["entries"] for o in outers], ignore_index=True)
    both = paired(entries, FS, RETUNED, WITH)
    row = {**compare(both), "subgroups": subgroups(both)}
    rank2 = both[(both.base == 0) & (both.base_rank == 2)]
    row.update(rank2_errors=len(rank2), rank2_fixed=int(rank2.new.sum()))
    row["seeds"] = {s: 100 * (lambda p: p.new.mean() - p.base.mean())(paired(entries, FS, RETUNED, WITH, s))
                    for s in SEEDS}
    row["p_holm"] = row["p"]                                   # one comparison
    row["clear_gain"] = row["ci"][0] > 0 and row["p_holm"] < CLEAR_P
    row["clear_losses"] = [s["subgroup"] for s in row["subgroups"] if s["ci"][1] < 0 and s["p"] < CLEAR_P]
    row["all_seeds_up"] = all(v > 0 for v in row["seeds"].values())
    if row["clear_gain"] and not row["clear_losses"] and row["all_seeds_up"]:
        decision = {"keep": RETUNED, "why": f"clear gain ({row['diff']:+.2f} points), no clear loss in any time "
                                            "bucket or group, gain in all 3 seeds"}
    else:
        why = []
        if not row["clear_gain"]:
            why.append(f"gain {row['diff']:+.2f} points not clear (95% CI {row['ci'][0]:+.2f} to "
                       f"{row['ci'][1]:+.2f}, p {row['p_holm']:.3g})")
        if row["clear_losses"]:
            why.append("clear loss in " + ", ".join(row["clear_losses"]))
        if not row["all_seeds_up"]:
            why.append("not better in all 3 seeds")
        decision = {"keep": WITH, "why": "; ".join(why)}
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    return {"comparison": row, "decision": decision,
            "accuracy": re.groupby("variant").agg(n=("correct", "size"), top1=("correct", "mean"),
                                                  top3=("top3", "mean")).mul([1, 100, 100]),
            "chosen": {o["outer"]: o["chosen"] for o in outers},
            "carried": {k: s for (k, fs), s in reach["settings"].items() if fs == FS},
            "tests": {o["outer"]: o["test"] for o in outers},
            "grid": {"depth": DEPTHS, "pairs": PAIRS, "trees": TREES, "temperature": TEMPERATURES},
            "runtime_s": sum(o["runtime_s"] for o in outers), "entries": entries}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid retune-reach",
                                     description="Stage 9b-1 confirming retune (AI only + reachability).")
    parser.add_argument("--outer", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    splits.check_allowed(splits.DEV_MATCHES)
    if args.outer is not None:
        caches, _ = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        result = run_outer(args.outer, caches)
        with open(retune_path(args.outer), "wb") as handle:
            pickle.dump(result, handle)
        print(f"saved {retune_path(args.outer)} ({result['runtime_s']:.0f} s)")
    if args.combine:
        parts = []
        for k in range(splits.N_FOLDS):
            with open(retune_path(k), "rb") as handle:
                parts.append(pickle.load(handle))
        results = combine(parts)
        with open(retune_path(), "wb") as handle:
            pickle.dump(results, handle)
        results["entries"].to_csv(PHASE2_DIR / "stage9b_reach_retune_entries.csv", index=False)
        print(f"ai_only: keep {results['decision']['keep']} - {results['decision']['why']}")
        from app.reid.phase2_report import write_report

        print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

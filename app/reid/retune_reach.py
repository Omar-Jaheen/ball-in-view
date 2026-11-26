"""Phase 2, Stage 9b confirming retunes: a kept block, re-tuned on the 9a grid.

When a Stage 9b block is kept, it was evaluated with the Stage 9a settings of
each fold carried over (chosen without the block). Here the same model (the 9a
winner of the feature set: AI only rank:ndcg, Hybrid rank:pairwise) is re-tuned
with the block present, by exactly the Stage 9a nested search
(``ranking.inner_search``: depth, pairs per sample, tree checkpoint and T on the
9a grid, pooled inner top-1 after the Hungarian step), on the same 5 outer
folds and inner folds (Hybrid: the Kalman settings 9a stored for each of them),
then refit with the same 3 seeds.

Compared against the same inputs with carried-over settings. Same statistics
and decision rule as Stage 9a (Holm over the feature sets re-tuned): the
retuned settings are kept only with a clear gain, no clear loss in any time
bucket or group, and a gain in all 3 seeds; otherwise the carried-over
settings stay.

* 9b-1 (``--block reach``, the default): AI only + reachability.
* 9b-2 (``--block dirrec``): AI only + reachability + direction/recency;
  Hybrid + direction/recency.

    python -m app.reid retune-reach [--block dirrec] --outer 0        (one outer fold; 0-4)
    python -m app.reid retune-reach [--block dirrec] --combine
"""

from __future__ import annotations

import argparse
import pickle
import time

import pandas as pd

from app.reid import SEED, splits
from app.reid import compare_features as cf
from app.reid.compare_features import WITH, BlockArrays, block_path
from app.reid.errors import PHASE2_DIR, add_tables, build_caches
from app.reid.kalman import KalmanParams
from app.reid.ranking import (CLEAR_P, DEPTHS, OBJECTIVE, PAIRS, SEEDS, TEMPERATURES, TREES, compare, fit_model,
                              inner_search, paired, score_entries, stacked, stage9a_path, subgroups)

FS = "ai_only"
VARIANT = "R2"                  # the AI only winner (rank:ndcg)
RETUNED = "W+reach retuned"
WINNER_VARIANT = {"ai_only": "R2", "hybrid": "R1"}
RETUNE_FS = {"reach": ("ai_only",), "dirrec": ("ai_only", "hybrid"),
             "speed": ("ai_only", "hybrid"), "shape": ("ai_only", "hybrid"),
             "zone": ("ai_only", "hybrid"), "recent": ("ai_only", "hybrid"),
             "blend": ("ai_only", "hybrid"), "group": ("ai_only", "hybrid")}   # feature sets that kept the block


def labels(block: str) -> tuple[str, str]:
    """(carried-over label, retuned label)."""
    carried = cf.LABELS[block][1]
    return carried, f"{carried} retuned"


def retune_path(outer: int | None = None, block: str = "reach"):
    stem = "stage9b_reach_retune" if block == "reach" else f"stage9b_{block}_retune"
    return PHASE2_DIR / (f"{stem}.pkl" if outer is None else f"{stem}_outer{outer}.pkl")


def run_outer(k: int, caches: dict, rebuild=None, log=print, block: str = "reach") -> dict:
    started = time.perf_counter()
    train_ids, test_ids = splits.train_and_test(k)
    inner_ids = splits.inner_folds(k)
    _, retuned_label = labels(block)
    with open(stage9a_path(k), "rb") as handle:
        stored = pickle.load(handle)
    outer_params = KalmanParams(**stored["kalman_outer"])
    inner_params = [KalmanParams(**p) for p in stored["kalman_inner"]]
    if block == "blend" and {outer_params, *inner_params} != {cf.hybrid_kalman()}:
        raise ValueError("Hybrid Kalman settings differ from the ones behind the blend precompute")
    out = {"outer": k, "test": test_ids, "chosen": {}, "inner_table": {}, "entries": []}
    for fs in RETUNE_FS[block]:
        base = {f: cf.base_blocks(f, block) for f in cf.FEATURE_SETS}
        cf.attach_profiles(caches, rebuild, {block, *(b for bs in base.values() for b in bs)}, log)
        if fs == "hybrid":
            needed = {outer_params, *inner_params}
            for m in train_ids + test_ids:
                if any(p not in caches[m].tables for p in needed):
                    add_tables(caches[m], rebuild(m), needed)
        arrays: dict = {}

        def get(m, key):
            if (m, key) not in arrays:
                arrays[(m, key)] = BlockArrays(caches[m], key, block, base)
            return arrays[(m, key)]

        outer_key = outer_params if fs == "hybrid" else KalmanParams()
        inner = []
        for (it, iv), p in zip(inner_ids, inner_params):
            key = p if fs == "hybrid" else KalmanParams()
            inner.append(([get(m, key) for m in it], [get(m, key) for m in iv]))
        variant = WINNER_VARIANT[fs]
        setting, table = inner_search(variant, fs, inner)
        log(f"outer {k}: {fs} chosen {setting}, {time.perf_counter() - started:.0f} s")
        X, y, qid = stacked([get(m, outer_key) for m in train_ids], fs)
        test = [get(m, outer_key) for m in test_ids]
        for seed in SEEDS:
            model = fit_model(X, y, qid, OBJECTIVE[variant], setting["depth"], setting["trees"], setting["pairs"], seed)
            out["entries"].append(score_entries(model, True, setting["trees"], setting["temperature"], test, fs, caches,
                                                {"feature_set": fs, "variant": retuned_label, "seed": seed}))
        out["chosen"][fs], out["inner_table"][fs] = setting, table
        del arrays
    if block == "reach":                                   # 9b-1 layout, as stored before
        out["chosen"], out["inner_table"] = out["chosen"][FS], out["inner_table"][FS]
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


def _compare(entries: pd.DataFrame, fs: str, new: str, base: str) -> dict:
    both = paired(entries, fs, new, base)
    row = {**compare(both), "subgroups": subgroups(both)}
    rank2 = both[(both.base == 0) & (both.base_rank == 2)]
    row.update(rank2_errors=len(rank2), rank2_fixed=int(rank2.new.sum()))
    row["seeds"] = {s: 100 * (lambda p: p.new.mean() - p.base.mean())(paired(entries, fs, new, base, s))
                    for s in SEEDS}
    return row


def _decide(row: dict, carried: str, retuned: str, p_label: str) -> dict:
    row["clear_gain"] = row["ci"][0] > 0 and row["p_holm"] < CLEAR_P
    row["clear_losses"] = [s["subgroup"] for s in row["subgroups"] if s["ci"][1] < 0 and s["p"] < CLEAR_P]
    row["all_seeds_up"] = all(v > 0 for v in row["seeds"].values())
    if "group_entries" in row:                             # 9b-8 rule: gain and seeds on group entries
        g = row["group_entries"]
        row["clear_gain"] = g["ci"][0] > 0 and g["p_holm"] < CLEAR_P
        row["all_seeds_up"] = all(v > 0 for v in row["group_seeds"].values())
        if row["clear_gain"] and not row["clear_losses"] and row["all_seeds_up"]:
            return {"keep": retuned, "why": f"clear gain on group entries ({g['diff']:+.2f} points), no clear loss "
                                            "alone, in any time bucket or group size, gain in all 3 seeds"}
        why = [] if row["clear_gain"] else [
            f"gain on group entries {g['diff']:+.2f} points not clear (95% CI {g['ci'][0]:+.2f} to "
            f"{g['ci'][1]:+.2f}, {p_label} {g['p_holm']:.3g})"]
        if row["clear_losses"]:
            why.append("clear loss in " + ", ".join(row["clear_losses"]))
        if not row["all_seeds_up"]:
            why.append("not better on group entries in all 3 seeds")
        return {"keep": carried, "why": "; ".join(why)}
    if row["clear_gain"] and not row["clear_losses"] and row["all_seeds_up"]:
        return {"keep": retuned, "why": f"clear gain ({row['diff']:+.2f} points), no clear loss in any time "
                                        "bucket or group, gain in all 3 seeds"}
    why = []
    if not row["clear_gain"]:
        why.append(f"gain {row['diff']:+.2f} points not clear (95% CI {row['ci'][0]:+.2f} to "
                   f"{row['ci'][1]:+.2f}, {p_label} {row['p_holm']:.3g})")
    if row["clear_losses"]:
        why.append("clear loss in " + ", ".join(row["clear_losses"]))
    if not row["all_seeds_up"]:
        why.append("not better in all 3 seeds")
    return {"keep": carried, "why": "; ".join(why)}


def combine(outers: list[dict], block: str = "reach") -> dict:
    from app.reid.report import holm

    carried_label, retuned_label = labels(block)
    with open(block_path(block=block), "rb") as handle:
        stored = pickle.load(handle)
    carried = stored["entries"]
    fss = RETUNE_FS[block]
    carried = carried[carried.feature_set.isin(fss) & (carried.variant == carried_label)]
    entries = pd.concat([carried] + [o["entries"] for o in outers], ignore_index=True)
    rows = {fs: _compare(entries, fs, retuned_label, carried_label) for fs in fss}
    for fs, adjusted in zip(fss, holm([rows[fs]["p"] for fs in fss]) if len(fss) > 1 else [rows[fss[0]]["p"]]):
        rows[fs]["p_holm"] = adjusted
    if block == "group":                                   # 9b-8 rule: the test is on group entries
        for fs in fss:
            cf.group_rule(rows[fs], paired(entries, fs, retuned_label, carried_label), entries, fs, retuned_label,
                          carried_label)
        for fs, adjusted in zip(fss, holm([rows[fs]["group_entries"]["p"] for fs in fss])):
            rows[fs]["group_entries"]["p_holm"] = adjusted
    p_label = "p" if len(fss) == 1 else "Holm p"
    decisions = {fs: _decide(rows[fs], carried_label, retuned_label, p_label) for fs in fss}
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    grid = {"depth": DEPTHS, "pairs": PAIRS, "trees": TREES, "temperature": TEMPERATURES}
    tests = {o["outer"]: o["test"] for o in outers}
    runtime = sum(o["runtime_s"] for o in outers)

    def carried_settings(fs):
        return {k: s for (k, f), s in stored["settings"].items() if f == fs}

    if block == "reach":                                   # 9b-1 layout, as stored before
        return {"comparison": rows[FS], "decision": decisions[FS],
                "accuracy": re.groupby("variant").agg(n=("correct", "size"), top1=("correct", "mean"),
                                                      top3=("top3", "mean")).mul([1, 100, 100]),
                "chosen": {o["outer"]: o["chosen"] for o in outers}, "carried": carried_settings(FS),
                "tests": tests, "grid": grid, "runtime_s": runtime, "entries": entries}
    return {"block": block, "labels": (carried_label, retuned_label), "feature_sets": fss,
            "comparisons": rows, "decision": decisions,
            "accuracy": re.groupby(["feature_set", "variant"]).agg(n=("correct", "size"), top1=("correct", "mean"),
                                                                   top3=("top3", "mean")).mul([1, 100, 100]),
            "chosen": {fs: {o["outer"]: o["chosen"][fs] for o in outers} for fs in fss},
            "carried": {fs: carried_settings(fs) for fs in fss},
            "tests": tests, "grid": grid, "runtime_s": runtime, "entries": entries}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid retune-reach",
                                     description="Stage 9b confirming retunes of kept blocks.")
    parser.add_argument("--block", choices=tuple(RETUNE_FS), default="reach")
    parser.add_argument("--outer", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    block = args.block
    splits.check_allowed(splits.DEV_MATCHES)
    if args.outer is not None:
        caches, rebuild = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        result = run_outer(args.outer, caches, rebuild, block=block)
        with open(retune_path(args.outer, block), "wb") as handle:
            pickle.dump(result, handle)
        print(f"saved {retune_path(args.outer, block)} ({result['runtime_s']:.0f} s)")
    if args.combine:
        parts = []
        for k in range(splits.N_FOLDS):
            with open(retune_path(k, block), "rb") as handle:
                parts.append(pickle.load(handle))
        results = combine(parts, block)
        with open(retune_path(block=block), "wb") as handle:
            pickle.dump(results, handle)
        stem = "stage9b_reach_retune" if block == "reach" else f"stage9b_{block}_retune"
        results["entries"].to_csv(PHASE2_DIR / f"{stem}_entries.csv", index=False)
        decisions = results["decision"] if block != "reach" else {FS: results["decision"]}
        for fs, d in decisions.items():
            print(f"{fs}: keep {d['keep']} - {d['why']}")
        from app.reid.phase2_report import write_report

        print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

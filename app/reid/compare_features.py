"""Phase 2, Stage 9b: comparison features on top of the Stage 9a/9a-ext winners.

Stage 9b-1, the reachability block
----------------------------------
Could the candidate have got from where the camera last saw him to the entry
point in the time he was out of view? All new inputs are computed from two
existing inputs of the same entry's candidates (``d_last``, ``time_out_s``),
so they use nothing the model could not already see:

* ``req_speed``: d_last / time out (time floored at one frame): the average
  speed needed to get from the last-seen position to the entry point;
* ``rank_req_speed``: its rank among this entry's candidates (1 = easiest to reach);
* ``gap_req_speed``: required speed minus the lowest one of this entry;
* ``reachable``: required speed <= 9 m/s (a sprint limit fixed in advance, not tuned);
* ``n_reachable``: number of reachable candidates of this entry.

Substitutes entering for the first time have no last-seen position: their
inputs are missing (XGBoost handles missing values).

Check before evaluating: the share of re-entries whose TRUE player is marked
"not reachable" (should be close to 0%; above 1% the run stops).

Evaluation: the winner of each feature set (9a-ext if kept, else 9a), with the
settings chosen in each outer fold, refit with and without the block on the
same 5 folds and 3 seeds (settings carried over, not re-tuned, to isolate the
effect of the inputs); same statistics and decision rule as Stage 9a.

    python -m app.reid compare-features --check          (not-reachable share and leak tests)
    python -m app.reid compare-features --outer 0        (one outer fold; 0-4)
    python -m app.reid compare-features --combine
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid.errors import (ERROR_TYPES, PHASE2_DIR, add_tables, build_caches, classify_errors, entry_table,
                             fine_bucket, group_label)
from app.reid.features import FEATURE_SETS, FEATURES
from app.reid.kalman import KalmanParams
from app.reid.ranking import (CLEAR_P, SEEDS, Arrays, compare, fit_model, paired, pair_costs, predict_scores,
                              score_entries, stacked, stage9a_path, subgroups)

SPRINT_LIMIT = 9.0             # m/s, fixed in advance
MIN_TIME_S = 1 / 29.97         # one frame
MAX_NOT_REACHABLE_PCT = 1.0
BLOCKS = {"reach": ["req_speed", "rank_req_speed", "gap_req_speed", "reachable", "n_reachable"]}
BLOCK = "reach"
WITH = "W+reach"
WINNER = "W"


def block_path(outer: int | None = None, block: str = BLOCK):
    return PHASE2_DIR / (f"stage9b_{block}.pkl" if outer is None else f"stage9b_{block}_outer{outer}.pkl")


# --------------------------------------------------------------------------- #
# The new inputs (pure function of an existing feature table).
# --------------------------------------------------------------------------- #


def reach_block(table: pd.DataFrame) -> pd.DataFrame:
    """Reachability inputs per (entry, candidate) from ``d_last`` and ``time_out_s`` only."""
    entry = table.entry_index.to_numpy()
    seconds = np.maximum(table.time_out_s.to_numpy(dtype=float), MIN_TIME_S)
    req = pd.Series(table.d_last.to_numpy(dtype=float) / seconds, index=table.index)
    by = req.groupby(entry)
    reachable = pd.Series(np.where(req.isna(), np.nan, (req <= SPRINT_LIMIT).astype(float)), index=table.index)
    return pd.DataFrame({
        "req_speed": req,
        "rank_req_speed": by.rank(method="min"),
        "gap_req_speed": req - by.transform("min"),
        "reachable": reachable,
        "n_reachable": reachable.groupby(entry).transform("sum"),
    }, index=table.index)


def not_reachable_share(caches: dict, key=KalmanParams()) -> pd.DataFrame:
    """Per match: re-entries whose true player is marked not reachable (and their time out)."""
    rows = []
    for m, cache in caches.items():
        table = cache.tables[key]
        block = reach_block(table)
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = table[(table.label == 1) & table.entry_index.isin(re_index)]
        flags = block.loc[true.index, "reachable"]
        rows.append({"match_id": m, "re-entries": len(true), "not reachable": int((flags == 0).sum()),
                     "missing": int(flags.isna().sum()),
                     "median time out of those (s)": float(true.time_out_s[flags == 0].median())
                     if (flags == 0).any() else np.nan,
                     "median required speed of those (m/s)": float(block.loc[true.index].req_speed[flags == 0].median())
                     if (flags == 0).any() else np.nan})
    out = pd.DataFrame(rows)
    out["not reachable %"] = 100 * out["not reachable"] / out["re-entries"]
    return out


def leak_tests(match_ids, n_frames: int = 8, export_dir=None, data_dir=None, log=print) -> list[dict]:
    """(1) off-camera x/y blanked -> new inputs identical; (2) every row after the entry window removed ->
    the new inputs of the entries at that frame identical."""
    from app.reid.data import MatchData, load_match
    from app.reid.entries import ENTRY_WINDOW, blank_off_camera_positions, build_entries
    from app.reid.features import build_features

    results = []
    rng = np.random.default_rng(SEED)
    key_cols = ["frame_index", "app_player_id", "candidate"]

    def keyed(built, table):
        meta = built.entries.loc[table.entry_index, ["frame_index", "app_player_id"]].reset_index(drop=True)
        block = reach_block(table).reset_index(drop=True)
        return pd.concat([meta, table[["candidate"]].reset_index(drop=True), block], axis=1).set_index(key_cols)

    for m in match_ids:
        match = load_match(m, export_dir, data_dir)
        built = build_entries(match)
        full = keyed(built, build_features(built, KalmanParams()))
        blanked_built = build_entries(blank_off_camera_positions(match))
        blanked = keyed(blanked_built, build_features(blanked_built, KalmanParams()))
        blank_ok = bool(full.equals(blanked))
        frames = np.sort(match.frames.frame_index.unique())
        predicted = built.entries[built.entries.predicted & (built.entries.kind == "re_entry")]
        picks = rng.choice(predicted.frame_index.unique(), size=n_frames, replace=False)
        trunc_ok, compared = True, 0
        for f in picks:
            pos = np.searchsorted(frames, f)
            cut = frames[min(pos + ENTRY_WINDOW, len(frames) - 1)]
            short = MatchData(match.match_id, match.players[match.players.frame_index <= cut],
                              match.frames[match.frames.frame_index <= cut], match.slots, match.substitutions,
                              match.pitch, match.warnings)
            short_built = build_entries(short)
            part = keyed(short_built, build_features(short_built, KalmanParams()))
            part = part[part.index.get_level_values("frame_index") == f]
            ref = full[full.index.get_level_values("frame_index") == f].reindex(part.index)
            compared += len(part)
            trunc_ok &= bool(np.allclose(part.to_numpy(float), ref.to_numpy(float), equal_nan=True)) and len(part) > 0
        results.append({"match": m, "pairs": len(full), "blanked identical": blank_ok,
                        "truncation frames": n_frames, "truncation pairs compared": compared,
                        "truncation identical": trunc_ok})
        log(f"  leak test {m}: {results[-1]}")
        del match, built, blanked_built
    return results


# --------------------------------------------------------------------------- #
# Winner settings and fitting.
# --------------------------------------------------------------------------- #


def winner_setting(fs: str, outer: int) -> dict:
    from app.reid import ranking_ext

    return ranking_ext.winner_setting(fs, outer)


def fit_winner(X, y, qid, s: dict, seed: int):
    """Exactly the winner's fitting code (9a's fit_model or 9a-ext's fit_ext)."""
    if s["source"] == "9a":
        return fit_model(X, y, qid, s["objective"], s["depth"], s["trees"], s["pairs"], seed)
    from app.reid.ranking_ext import fit_ext

    return fit_ext(X, y, qid, s["objective"], s["depth"], s["min_child_weight"], s["trees"], seed)


def stored_winner_entries(fs: str) -> pd.DataFrame:
    from app.reid import ranking_ext

    with open(ranking_ext.ext_path(), "rb") as handle:
        ext = pickle.load(handle)
    if ext["decision"][fs]["keep"] == ranking_ext.EXT:
        e = ext["entries"]
        e = e[(e.feature_set == fs) & (e.variant == ranking_ext.EXT)]
    else:
        with open(stage9a_path(), "rb") as handle:
            base = pickle.load(handle)
        e = base["entries"]
        e = e[(e.feature_set == fs) & (e.variant == ranking_ext.WINNERS[fs])]
    return e.assign(variant=WINNER)


class BlockArrays(Arrays):
    """Arrays with the block's inputs appended to both feature sets."""

    def __init__(self, cache, key: KalmanParams, block: str = BLOCK):
        super().__init__(cache, key)
        table = cache.tables[key]
        extra = reach_block(table)[BLOCKS[block]].to_numpy(np.float32)
        self.X_base = dict(self.X)
        self.X = {fs: np.hstack([x, extra]) for fs, x in self.X.items()}
        self.table = table


def error_types(model, s: dict, test: list[BlockArrays], fs: str, caches: dict, use_block: bool) -> pd.Series:
    """Stage 8 error types (re-entries) for one fitted model; softmax shares play the role of probabilities."""
    counts = pd.Series(0, index=list(ERROR_TYPES))
    from app.reid.assign import assign

    for a in test:
        X = a.X[fs] if use_block else a.X_base[fs]
        scores = predict_scores(model, X, s["trees"])
        cost = pair_costs(scores, a.entry_index, True, s["temperature"])
        pairs = a.table[["entry_index", "group_id", "candidate", "label", *FEATURES]].copy()
        pairs["probability"] = np.exp(-cost)
        pairs["match_id"] = a.match_id
        pred = assign(pairs[["entry_index", "group_id", "candidate"]], cost, a.match_id, hungarian=True)
        table = entry_table(a.match_id, caches[a.match_id].entries, pairs, pred)
        table = table[table.kind == "re_entry"]
        wrong = table[~table.correct]
        counts = counts.add(classify_errors(wrong, pairs).value_counts(), fill_value=0)
    return counts.astype(int)


def importance_share(model, n_base: int, names: list[str]) -> dict:
    """Share of total gain importance taken by each new input."""
    gain = model.get_booster().get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    return {name: 100 * gain.get(f"f{n_base + j}", 0.0) / total for j, name in enumerate(names)}


def run_outer(k: int, caches: dict, rebuild, log=print) -> dict:
    started = time.perf_counter()
    with open(stage9a_path(k), "rb") as handle:
        base = pickle.load(handle)
    train_ids, test_ids = splits.train_and_test(k)
    outer_params = KalmanParams(**base["kalman_outer"])
    for m in train_ids + test_ids:
        if outer_params not in caches[m].tables:
            add_tables(caches[m], rebuild(m), [outer_params])
    stored = {fs: stored_winner_entries(fs) for fs in FEATURE_SETS}
    out = {"outer": k, "train": train_ids, "test": test_ids, "settings": {}, "entries": [], "reproduced": {},
           "error_types": {}, "importance": {}}
    for fs in FEATURE_SETS:
        s = winner_setting(fs, k)
        out["settings"][fs] = s
        key = outer_params if fs == "hybrid" else KalmanParams()
        train = [BlockArrays(caches[m], key) for m in train_ids]
        test = [BlockArrays(caches[m], key) for m in test_ids]
        X, y, qid = stacked(train, fs)
        X_base = np.concatenate([a.X_base[fs] for a in train])
        # 1) the winner without the block, refit: must equal the stored answers (same code, same seed).
        model = fit_winner(X_base, y, qid, s, SEED)
        for a in test:
            a.X, a.X_full = a.X_base, a.X
        again = score_entries(model, True, s["trees"], s["temperature"], test, fs, caches,
                              {"feature_set": fs, "variant": WINNER, "seed": SEED})
        for a in test:
            a.X = a.X_full
        ref = stored[fs]
        ref = ref[(ref.seed == SEED) & ref.match_id.isin(test_ids)].reset_index(drop=True)
        out["reproduced"][fs] = bool(again.correct.reset_index(drop=True).equals(ref.correct)
                                     and again.entry_index.reset_index(drop=True).equals(ref.entry_index))
        before = error_types(model, s, test, fs, caches, use_block=False)
        # 2) the winner with the block, 3 seeds.
        for seed in SEEDS:
            model = fit_winner(X, y, qid, s, seed)
            out["entries"].append(score_entries(model, True, s["trees"], s["temperature"], test, fs, caches,
                                                {"feature_set": fs, "variant": WITH, "seed": seed}))
            if seed == SEED:
                after = error_types(model, s, test, fs, caches, use_block=True)
                out["importance"][fs] = importance_share(model, X_base.shape[1], BLOCKS[BLOCK])
        out["error_types"][fs] = {"before": before, "after": after}
        log(f"outer {k}: {fs} reproduced={out['reproduced'][fs]}, {time.perf_counter() - started:.0f} s")
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


def combine(outers: list[dict], check: dict) -> dict:
    from app.reid.report import holm

    winners = pd.concat([stored_winner_entries(fs) for fs in FEATURE_SETS], ignore_index=True)
    entries = pd.concat([winners] + [o["entries"] for o in outers], ignore_index=True)
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    by = re.assign(bucket=fine_bucket(re.time_out_s), group=group_label(re.group_size))
    results = {
        "check": check,
        "settings": {(o["outer"], fs): s for o in outers for fs, s in o["settings"].items()},
        "reproduced": {(o["outer"], fs): v for o in outers for fs, v in o["reproduced"].items()},
        "runtime_s": sum(o["runtime_s"] for o in outers),
        "accuracy": re.groupby(["feature_set", "variant"]).agg(n=("correct", "size"), top1=("correct", "mean"),
                                                               top3=("top3", "mean")).mul([1, 100, 100]),
        "by_bucket": by.pivot_table(index=["feature_set", "bucket"], columns="variant", values="correct",
                                    aggfunc="mean") * 100,
        "by_group": by.pivot_table(index=["feature_set", "group"], columns="variant", values="correct",
                                   aggfunc="mean") * 100,
        "bucket_n": by[by.variant == WITH].groupby(["feature_set", "bucket"]).size(),
        "group_n": by[by.variant == WITH].groupby(["feature_set", "group"]).size(),
        "error_types": {fs: {when: sum(o["error_types"][fs][when] for o in outers) for when in ("before", "after")}
                        for fs in FEATURE_SETS},
        "importance": {fs: pd.DataFrame([o["importance"][fs] for o in outers]).mean() for fs in FEATURE_SETS},
    }
    comparisons = []
    for fs in FEATURE_SETS:
        both = paired(entries, fs, WITH, WINNER)
        row = {"feature_set": fs, "new": WITH, "base": WINNER, **compare(both), "subgroups": subgroups(both)}
        rank2 = both[(both.base == 0) & (both.base_rank == 2)]
        row.update(rank2_errors=len(rank2), rank2_fixed=int(rank2.new.sum()))
        row["seeds"] = {seed: 100 * (lambda p: p.new.mean() - p.base.mean())(paired(entries, fs, WITH, WINNER, seed))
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
        if row["qualifies"]:
            results["decision"][row["feature_set"]] = {
                "keep": WITH, "why": f"clear gain ({row['diff']:+.2f} points), no clear loss in any time bucket or "
                                     "group, gain in all 3 seeds"}
        else:
            why = []
            if not row["clear_gain"]:
                why.append(f"gain {row['diff']:+.2f} points not clear (95% CI {row['ci'][0]:+.2f} to "
                           f"{row['ci'][1]:+.2f}, Holm p {row['p_holm']:.3g})")
            if row["clear_losses"]:
                why.append("clear loss in " + ", ".join(row["clear_losses"]))
            if not row["all_seeds_up"]:
                why.append("not better in all 3 seeds")
            results["decision"][row["feature_set"]] = {"keep": WINNER, "why": "; ".join(why)}
    results["entries"] = entries
    return results


def check_path():
    return PHASE2_DIR / "stage9b_reach_check.pkl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid compare-features", description="Stage 9b-1: reachability.")
    parser.add_argument("--check", action="store_true", help="not-reachable share and leak tests (run first)")
    parser.add_argument("--outer", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    splits.check_allowed(splits.DEV_MATCHES)
    if args.check:
        caches, _ = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        share = not_reachable_share(caches)
        del caches
        total = 100 * share["not reachable"].sum() / share["re-entries"].sum()
        print(share.to_string(index=False))
        print(f"TRUE player marked not reachable: {total:.3f}% of {int(share['re-entries'].sum()):,} re-entries")
        leaks = leak_tests((3812, 3813, 3814), export_dir=args.export_dir, data_dir=args.data_dir)
        with open(check_path(), "wb") as handle:
            pickle.dump({"share": share, "total_pct": total, "leak_tests": leaks}, handle)
        ok = total <= MAX_NOT_REACHABLE_PCT and all(r["blanked identical"] and r["truncation identical"] for r in leaks)
        print("CHECK PASSED" if ok else "CHECK FAILED - stop before evaluating")
        return 0 if ok else 2
    if args.outer is not None:
        with open(check_path(), "rb") as handle:
            check = pickle.load(handle)
        if check["total_pct"] > MAX_NOT_REACHABLE_PCT:
            raise SystemExit(f"not-reachable share {check['total_pct']:.2f}% > {MAX_NOT_REACHABLE_PCT}%: stopped")
        caches, rebuild = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        result = run_outer(args.outer, caches, rebuild)
        with open(block_path(args.outer), "wb") as handle:
            pickle.dump(result, handle)
        print(f"saved {block_path(args.outer)} ({result['runtime_s']:.0f} s)")
    if args.combine:
        with open(check_path(), "rb") as handle:
            check = pickle.load(handle)
        parts = []
        for k in range(splits.N_FOLDS):
            with open(block_path(k), "rb") as handle:
                parts.append(pickle.load(handle))
        results = combine(parts, check)
        with open(block_path(), "wb") as handle:
            pickle.dump(results, handle)
        results["entries"].to_csv(PHASE2_DIR / "stage9b_reach_entries.csv", index=False)
        for fs, d in results["decision"].items():
            print(f"{fs}: keep {d['keep']} - {d['why']}")
        from app.reid.phase2_report import write_report

        print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

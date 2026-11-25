"""Phase 2, Stage 8: where do the AI models go wrong? (true history, no change to any model)

Simple picture
--------------
We re-run the two AI models exactly as in Stage 5 (same features, same XGBoost
settings, same seed; the Hybrid's Kalman settings tuned on the training matches
of each fold) and keep, for every re-entry, the model's own ranking and
probabilities. Then, for the wrong answers only:

* **rank of the true answer** in the model's own ranking (before the Hungarian
  step), and whether the model's first choice was right but the group
  assignment changed it;
* **error type**, one per error, checked in this order:
  1. *group swap*: entered together with team-mates and took the ID of one of them;
  2. *Hungarian override*: the model ranked the truth first, the group assignment changed it;
  3. *nearest-position trap*: the chosen player was last seen closest to the entry, the truth was not;
  4. *long-gap role mix-up*: 30 s+ out of view and the chosen player's usual area was closer to the entry;
  5. *other*.
  A *near tie* (the model's top two probabilities less than 0.1 apart) is an extra flag;
* **confused pairs**: roster positions of the true and the chosen player (from
  the match metadata; used only to describe errors, never as a model input);
* **which signals pointed to the truth but were outvoted**, and which features
  pushed the wrong player above the truth (XGBoost's own per-feature
  contributions);
* **where errors concentrate**: finer time buckets x group size.

Two plans:

* ``lomo3``: 3812-3814, leave one match out, training matches in the report's
  order. Reproduces Stage 5 exactly (checked against ``reports/scores_true_history.csv``).
* ``cv12``: the 12 development matches, the 5 fixed folds of ``splits.py``.
  Final-test matches are refused (locked).

Matches are built one at a time; only the small per-pair tables and Kalman
inputs are kept in memory.

    python -m app.reid errors --plan lomo3
    python -m app.reid errors --plan cv12
"""

from __future__ import annotations

import argparse
import math
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.reid.assign import assign
from app.reid.features import FEATURE_SETS, FEATURES, build_features
from app.reid.kalman import HISTORY, KalmanMethod, KalmanParams, build_batch
from app.reid.model import make_classifier

PHASE2_DIR = Path(__file__).resolve().parents[2] / "reports" / "phase2"
METHODS = {"AI only (XGBoost)": "ai_only", "Hybrid (XGBoost + Kalman)": "hybrid"}
LOMO3_MATCHES = (3812, 3813, 3814)
NEAR_TIE = 0.1
LONG_GAP_S = 30.0
FINE_BUCKETS = ((0.0, 1.0, "<1 s"), (1.0, 5.0, "1-5 s"), (5.0, 10.0, "5-10 s"), (10.0, 30.0, "10-30 s"),
                (30.0, 60.0, "30-60 s"), (60.0, math.inf, "60 s+"))
GROUP_LABELS = ("alone", "2 together", "3+ together")
ERROR_TYPES = ("group swap", "Hungarian override", "nearest-position trap", "long-gap role mix-up", "other")

# Roster position -> group and line (only to describe errors).
POSITION_GROUP = {
    "GK": "GK", "LCB": "CB", "MCB": "CB", "RCB": "CB", "CB": "CB",
    "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
    "DM": "CM", "CM": "CM", "LCM": "CM", "RCM": "CM",
    "AM": "AM", "LM": "WM", "RM": "WM",
    "LW": "W", "RW": "W", "CF": "CF", "ST": "CF", "LF": "CF", "RF": "CF",
}
LINE = {"GK": "goal", "CB": "defence", "FB": "defence", "CM": "midfield", "AM": "midfield", "WM": "midfield",
        "W": "attack", "CF": "attack"}

LOWER_IS_BETTER = ["d_last", "d_kalman", "mahalanobis", "kalman_cost", "d_role", "time_out_s",
                   "rank_d_last", "rank_kalman_cost", "rank_d_role", "gap_d_last", "gap_kalman_cost", "gap_d_role"]
HIGHER_IS_BETTER = ["cos_last_velocity_to_entry", "same_edge"]


# --------------------------------------------------------------------------- #
# Per-match cache (built one match at a time).
# --------------------------------------------------------------------------- #


@dataclass
class MatchCache:
    match_id: int
    pitch: dict
    entries: pd.DataFrame
    batch: object                                      # PairBatch for Kalman tuning
    tables: dict = field(default_factory=dict)          # KalmanParams -> feature table
    positions: dict = field(default_factory=dict)       # real_id -> roster position (starter's)


def roster_positions(match, dataset=None) -> dict[int, str]:
    """real_id -> roster position of the starter who holds it (substitutes inherit it). Metadata only."""
    from app.data_source import Dataset

    dataset = dataset or Dataset(None)
    detail = dataset.match_detail(str(match.match_id))
    by_side = {team["side"]: {p["jersey"]: p["position"] for p in team["players"] if p["started"]}
               for team in detail["teams"]}
    out = {}
    for row in match.slots[match.slots.starter].itertuples():
        position = by_side.get(str(row.team), {}).get(str(row.jersey))
        if position and not pd.isna(row.real_id):
            out[int(row.real_id)] = str(position)
    return out


def cache_from_built(built, positions: dict | None = None) -> MatchCache:
    cache = MatchCache(int(built.match_id), built.pitch, built.entries.copy(),
                       build_batch(built, built.pitch, HISTORY), positions=dict(positions or {}))
    cache.tables[KalmanParams()] = build_features(built, KalmanParams())
    return cache


def add_tables(cache: MatchCache, built, params_list) -> None:
    for params in params_list:
        if params not in cache.tables:
            cache.tables[params] = build_features(built, params)


# --------------------------------------------------------------------------- #
# Running the folds.
# --------------------------------------------------------------------------- #


def tune_kalman(caches: dict[int, MatchCache], train_ids, grid=None) -> tuple[KalmanParams, float]:
    """Exactly ``KalmanMethod.tune`` on the training matches, from the cached Kalman inputs."""
    method = KalmanMethod({m: caches[m].pitch for m in train_ids}, grid=grid,
                          shared_cache={m: caches[m].batch for m in train_ids})
    return method.tune([SimpleNamespace(match_id=m, entries=caches[m].entries) for m in train_ids])


def fit_and_predict(caches: dict[int, MatchCache], train_ids, test_ids, feature_set: str,
                    params: KalmanParams) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Train on ``train_ids`` (in that order), predict each test match: [(match, pairs, predictions)]."""
    columns = FEATURE_SETS[feature_set]
    key = params if feature_set == "hybrid" else KalmanParams()
    train_table = pd.concat([caches[m].tables[key] for m in train_ids], ignore_index=True)
    model, backend = make_classifier()
    model.fit(train_table[columns], train_table.label)
    out = []
    for m in test_ids:
        table = caches[m].tables[key]
        probability = model.predict_proba(table[columns])[:, 1]
        cost = -np.log(np.clip(probability, 1e-12, 1.0))
        predictions = assign(table[["entry_index", "group_id", "candidate"]], cost, m, hungarian=True)
        pairs = table[["entry_index", "group_id", "candidate", "label", *FEATURES]].copy()
        pairs["probability"] = probability
        if backend == "xgboost":
            import xgboost

            contrib = model.get_booster().predict(xgboost.DMatrix(table[columns]), pred_contribs=True)
            for j, name in enumerate(columns):
                pairs[f"push_{name}"] = contrib[:, j]
        out.append((m, pairs, predictions))
    return out


# --------------------------------------------------------------------------- #
# Analysis (pure functions on one method's results).
# --------------------------------------------------------------------------- #


def fine_bucket(seconds) -> np.ndarray:
    s = np.asarray(seconds, dtype=float)
    out = np.full(len(s), FINE_BUCKETS[-1][2], dtype=object)
    for lo, hi, label in FINE_BUCKETS[::-1]:
        out[(s >= lo) & (s < hi)] = label
    return out


def group_label(size) -> np.ndarray:
    size = np.asarray(size, dtype=int)
    return np.where(size <= 1, GROUP_LABELS[0], np.where(size == 2, GROUP_LABELS[1], GROUP_LABELS[2]))


def entry_table(match_id: int, entries: pd.DataFrame, pairs: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per predicted entry: truth, answer, own ranking, probabilities, rank of the truth, flags."""
    pred = predictions.set_index("entry_index")
    rows = entries.loc[pred.index]
    prob = {(int(e), int(c)): float(p) for e, c, p in zip(pairs.entry_index, pairs.candidate, pairs.probability)}
    truth = rows.true_real_id.astype(int).to_numpy()
    answer = pred.predicted_real_id.astype(int).to_numpy()
    rankings = list(pred.ranking)
    own_top = np.array([r[0] for r in rankings])
    rank_truth = np.array([r.index(t) + 1 if t in r else 0 for r, t in zip(rankings, truth)])
    p_sorted = [sorted((prob[(int(e), c)] for c in r), reverse=True) for e, r in zip(pred.index, rankings)]
    p_top = np.array([p[0] for p in p_sorted])
    p_second = np.array([p[1] if len(p) > 1 else 0.0 for p in p_sorted])
    table = pd.DataFrame({
        "match_id": match_id,
        "entry_index": pred.index.to_numpy(),
        "kind": rows.kind.to_numpy(),
        "group_id": rows.group_id.to_numpy(),
        "group_size": rows.group_size.to_numpy(dtype=int),
        "n_candidates": rows.n_candidates.to_numpy(dtype=int),
        "time_out_s": rows.time_out_s.to_numpy(dtype=float),
        "truth": truth,
        "answer": answer,
        "own_top": own_top,
        "rank_truth": rank_truth,
        "correct": answer == truth,
        "top3": rank_truth.clip(min=0) <= 3,
        "p_answer": [prob[(int(e), int(a))] for e, a in zip(pred.index, answer)],
        "p_truth": [prob.get((int(e), int(t)), np.nan) for e, t in zip(pred.index, truth)],
        "margin": p_top - p_second,
    })
    table["top3"] = (table.rank_truth >= 1) & (table.rank_truth <= 3)
    table["hungarian_changed"] = table.answer != table.own_top
    table["fine_bucket"] = fine_bucket(table.time_out_s)
    table["group"] = group_label(table.group_size)
    table["near_tie"] = table.margin < NEAR_TIE
    # Truths of the team-mates who entered in the same frame (for group swaps).
    others = table.groupby("group_id").truth.agg(list)
    table["teammate_truths"] = [tuple(t for t in others[g] if t != own) for g, own in zip(table.group_id, table.truth)]
    return table


def pair_lookup(pairs: pd.DataFrame, keys: pd.DataFrame, candidate_column: str) -> pd.DataFrame:
    """Pair rows for (match_id, entry_index, <candidate_column>), aligned with ``keys``."""
    index = pd.MultiIndex.from_arrays([pairs.match_id, pairs.entry_index, pairs.candidate])
    wanted = pd.MultiIndex.from_arrays([keys.match_id, keys.entry_index, keys[candidate_column]])
    return pairs.set_index(index).reindex(wanted)


def classify_errors(errors: pd.DataFrame, pairs: pd.DataFrame) -> pd.Series:
    """One error type per wrong entry (see module docstring for the order)."""
    chosen = pair_lookup(pairs, errors, "answer")
    true = pair_lookup(pairs, errors, "truth")
    kinds = []
    for k, row in enumerate(errors.itertuples()):
        c, t = chosen.iloc[k], true.iloc[k]
        if row.group_size > 1 and row.answer in row.teammate_truths:
            kinds.append(ERROR_TYPES[0])
        elif row.own_top == row.truth:
            kinds.append(ERROR_TYPES[1])
        elif c.rank_d_last == 1 and t.rank_d_last > 1:
            kinds.append(ERROR_TYPES[2])
        elif row.time_out_s >= LONG_GAP_S and c.d_role < t.d_role:
            kinds.append(ERROR_TYPES[3])
        else:
            kinds.append(ERROR_TYPES[4])
    return pd.Series(kinds, index=errors.index, name="error_type")


def side(position: str) -> str:
    return "left" if position.startswith("L") else "right" if position.startswith("R") else "centre"


def confused_pairs(errors: pd.DataFrame, positions: dict[int, dict[int, str]]) -> pd.DataFrame:
    """Per wrong entry: roster positions of the truth and the answer, their groups, same line / side."""
    def pos(match_id, real_id):
        return positions.get(int(match_id), {}).get(int(real_id), "?")

    truth_pos = [pos(m, t) for m, t in zip(errors.match_id, errors.truth)]
    answer_pos = [pos(m, a) for m, a in zip(errors.match_id, errors.answer)]
    tg = [POSITION_GROUP.get(p, "?") for p in truth_pos]
    ag = [POSITION_GROUP.get(p, "?") for p in answer_pos]
    return pd.DataFrame({
        "truth_position": truth_pos, "answer_position": answer_pos,
        "position_pair": [" <-> ".join(sorted((a, b))) for a, b in zip(truth_pos, answer_pos)],
        "group_pair": [" <-> ".join(sorted((a, b))) for a, b in zip(tg, ag)],
        "same_line": [LINE.get(a, "?") == LINE.get(b, "?") != "?" for a, b in zip(tg, ag)],
        "same_side": [side(a) == side(b) for a, b in zip(truth_pos, answer_pos)],
    }, index=errors.index)


def feature_votes(errors: pd.DataFrame, pairs: pd.DataFrame, columns) -> pd.DataFrame:
    """For each feature: share of errors where the TRUE player looked better than the chosen one."""
    chosen = pair_lookup(pairs, errors, "answer")
    true = pair_lookup(pairs, errors, "truth")
    rows = []
    for name in [c for c in LOWER_IS_BETTER + HIGHER_IS_BETTER if c in columns]:
        a, b = chosen[name].to_numpy(dtype=float), true[name].to_numpy(dtype=float)
        ok = ~np.isnan(a) & ~np.isnan(b)
        better = (b < a) if name in LOWER_IS_BETTER else (b > a)
        rows.append({"feature": name, "errors with a value": int(ok.sum()),
                     "truth better %": 100.0 * float(better[ok].mean()) if ok.any() else np.nan,
                     "tie %": 100.0 * float((a[ok] == b[ok]).mean()) if ok.any() else np.nan})
    return pd.DataFrame(rows).sort_values("truth better %", ascending=False).reset_index(drop=True)


def push_table(errors: pd.DataFrame, pairs: pd.DataFrame, columns, top: int = 10) -> pd.DataFrame:
    """Which features lifted the chosen (wrong) player above the truth (XGBoost contributions, log-odds)."""
    names = [c for c in columns if f"push_{c}" in pairs.columns]
    if not names:
        return pd.DataFrame()
    chosen = pair_lookup(pairs, errors, "answer")
    true = pair_lookup(pairs, errors, "truth")
    diff = np.column_stack([chosen[f"push_{c}"].to_numpy(float) - true[f"push_{c}"].to_numpy(float) for c in names])
    biggest = np.nanargmax(diff, axis=1)
    table = pd.DataFrame({
        "feature": names,
        "mean push (log-odds)": np.nanmean(diff, axis=0),
        "pushed wrong player up %": 100.0 * np.nanmean(diff > 0, axis=0),
        "biggest push %": [100.0 * float((biggest == j).mean()) for j in range(len(names))],
    })
    return table.sort_values("mean push (log-odds)", ascending=False).head(top).reset_index(drop=True)


def auc(score, wrong) -> float:
    """P(score of a wrong entry > score of a right one), ties count half (Mann-Whitney)."""
    s = pd.Series(np.asarray(score, dtype=float))
    w = np.asarray(wrong, dtype=bool)
    ok = ~s.isna().to_numpy()
    s, w = s[ok], w[ok]
    n1, n0 = int(w.sum()), int((~w).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = s.rank().to_numpy()
    return float((ranks[w].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def difficulty_table(table: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """How well each entry-level quantity flags a wrong answer (AUC; 0.5 = no signal)."""
    by_entry = pairs.groupby(["match_id", "entry_index"]).d_last
    nearest = by_entry.min()
    second = by_entry.apply(lambda s: np.sort(s.dropna().to_numpy())[1] if s.notna().sum() > 1 else np.nan)
    key = pd.MultiIndex.from_arrays([table.match_id, table.entry_index])
    quantities = {
        "model's top-two probability gap": table.margin.to_numpy(),
        "time out of view (s)": table.time_out_s.to_numpy(),
        "number of candidates": table.n_candidates.to_numpy(),
        "team-mates entering together": table.group_size.to_numpy(),
        "gap between the two nearest last-seen (m)": (second - nearest).reindex(key).to_numpy(),
    }
    wrong = ~table.correct.to_numpy()
    rows = []
    for name, values in quantities.items():
        a = auc(values, wrong)
        rows.append({"quantity": name, "AUC": a, "errors more likely when": "higher" if a >= 0.5 else "lower",
                     "separation": abs(a - 0.5) * 2})
    return pd.DataFrame(rows).sort_values("separation", ascending=False).reset_index(drop=True)


def grid_table(table: pd.DataFrame) -> pd.DataFrame:
    """Re-entries by finer time bucket x group: n, top-1, top-3, errors, share of all errors."""
    n_errors = int((~table.correct).sum())
    rows = []
    for bucket in [b[2] for b in FINE_BUCKETS] + ["all"]:
        for group in list(GROUP_LABELS) + ["all"]:
            part = table if bucket == "all" else table[table.fine_bucket == bucket]
            part = part if group == "all" else part[part.group == group]
            errors = int((~part.correct).sum())
            rows.append({"time out": bucket, "group": group, "n": len(part),
                         "top-1 %": 100.0 * part.correct.mean() if len(part) else np.nan,
                         "top-3 %": 100.0 * part.top3.mean() if len(part) else np.nan,
                         "errors": errors, "share of errors %": 100.0 * errors / n_errors if n_errors else np.nan})
    return pd.DataFrame(rows)


def analyse(table: pd.DataFrame, pairs: pd.DataFrame, positions: dict, columns) -> dict:
    """All Stage 8 tables for one method (re-entries only)."""
    table = table[table.kind == "re_entry"].copy()
    errors = table[~table.correct].copy()
    errors["error_type"] = classify_errors(errors, pairs)
    errors = errors.join(confused_pairs(errors, positions))
    n = len(table)
    ranks = errors.rank_truth.map(lambda r: "1 (group changed it)" if r == 1 else "2" if r == 2 else "3"
                                  if r == 3 else "4+" if r >= 4 else "not a candidate")
    rank_counts = ranks.value_counts().reindex(["1 (group changed it)", "2", "3", "4+", "not a candidate"],
                                               fill_value=0)
    types = errors.error_type.value_counts().reindex(list(ERROR_TYPES), fill_value=0)
    return {
        "n": n, "errors": len(errors), "top1": 100.0 * table.correct.mean(), "top3": 100.0 * table.top3.mean(),
        "per_match": table.groupby("match_id").agg(n=("correct", "size"), top1=("correct", "mean"),
                                                   top3=("top3", "mean")),
        "rank_of_truth": rank_counts,
        "error_types": types,
        "near_tie_share": 100.0 * float(errors.near_tie.mean()) if len(errors) else np.nan,
        "near_tie_by_type": errors.groupby("error_type").near_tie.mean().mul(100).reindex(list(ERROR_TYPES)),
        "positions_pairs": errors.position_pair.value_counts(),
        "group_pairs": errors.group_pair.value_counts(),
        "same_line_pct": 100.0 * float(errors.same_line.mean()) if len(errors) else np.nan,
        "same_side_pct": 100.0 * float(errors.same_side.mean()) if len(errors) else np.nan,
        "votes": feature_votes(errors, pairs, columns),
        "push": push_table(errors, pairs, columns),
        "difficulty": difficulty_table(table, pairs),
        "grid": grid_table(table),
        "wrong_confidence": errors.p_answer.describe(percentiles=[0.25, 0.5, 0.75]),
        "right_confidence": table[table.correct].p_answer.describe(percentiles=[0.25, 0.5, 0.75]),
        "errors_table": errors.drop(columns=["teammate_truths"]),
    }


# --------------------------------------------------------------------------- #
# Plans.
# --------------------------------------------------------------------------- #


def plan_folds(plan: str) -> tuple[list[int], list[tuple[list[int], list[int]]]]:
    from app.reid import splits

    if plan == "lomo3":
        matches = list(LOMO3_MATCHES)
        return matches, [([m for m in matches if m != test], [test]) for test in matches]
    if plan == "cv12":
        return list(splits.DEV_MATCHES), [splits.train_and_test(k) for k in range(splits.N_FOLDS)]
    raise ValueError(plan)


def run_plan(plan: str, folds, caches: dict[int, MatchCache], grid=None, rebuild=None, log=print) -> dict:
    """Tune the Kalman filter per fold, then fit / predict both models and analyse the errors.

    ``rebuild(match_id)`` returns a fresh ``MatchEntries`` for the second feature pass (fold Kalman settings).
    """
    started = time.perf_counter()
    fold_info = []
    for train, test in folds:
        params, acc = tune_kalman(caches, train, grid)
        fold_info.append({"train": list(train), "test": list(test), "kalman": asdict(params),
                          "kalman_train_top1": round(100 * acc, 2)})
        log(f"  fold test={test}: Kalman {asdict(params)} (train top-1 {100 * acc:.2f}%), "
            f"{time.perf_counter() - started:.0f} s")
    needed = {KalmanParams(**f["kalman"]) for f in fold_info}
    for m, cache in caches.items():
        if any(p not in cache.tables for p in needed):
            built = rebuild(m)
            add_tables(cache, built, needed)
            del built
    log(f"  hybrid features for {len(needed)} Kalman setting(s), {time.perf_counter() - started:.0f} s")

    results = {"plan": plan, "matches": sorted(caches), "folds": fold_info, "methods": {}}
    positions = {m: c.positions for m, c in caches.items()}
    for name, feature_set in METHODS.items():
        tables, all_pairs = [], []
        for (train, test), info in zip(folds, fold_info):
            for m, pairs, predictions in fit_and_predict(caches, train, test, feature_set,
                                                         KalmanParams(**info["kalman"])):
                tables.append(entry_table(m, caches[m].entries, pairs, predictions))
                all_pairs.append(pairs.assign(match_id=m))
        table = pd.concat(tables, ignore_index=True)
        pairs = pd.concat(all_pairs, ignore_index=True)
        results["methods"][name] = {"entries": table.drop(columns=["teammate_truths"]),
                                    **analyse(table, pairs, positions, FEATURE_SETS[feature_set])}
        r = results["methods"][name]
        log(f"  {name}: re-entry top-1 {r['top1']:.2f}% ({r['errors']:,} errors of {r['n']:,}), "
            f"{time.perf_counter() - started:.0f} s")
    return results


def reproduction_check(results: dict, csv_path: Path) -> dict:
    """Per-entry top-1 of lomo3 vs the saved Stage 5 results (must be identical)."""
    saved = pd.read_csv(csv_path, index_col=0)
    out = {}
    for name, r in results["methods"].items():
        ours = r["entries"].set_index(["match_id", "entry_index"]).correct.astype(float)
        theirs = saved[saved.method == name].set_index("match_id", append=True).swaplevel().top1
        theirs.index.names = ["match_id", "entry_index"]
        theirs = theirs.reindex(ours.index)
        out[name] = {"entries": int(len(ours)), "missing": int(theirs.isna().sum()),
                     "different": int((theirs.dropna() != ours[theirs.notna()]).sum())}
    return out


def build_caches(match_ids, export_dir=None, data_dir=None, log=print) -> tuple[dict, callable]:
    from app.data_source import Dataset
    from app.reid.data import load_match
    from app.reid.entries import build_entries

    dataset = Dataset(data_dir)
    caches = {}
    started = time.perf_counter()
    for m in match_ids:
        match = load_match(m, export_dir, data_dir)
        built = build_entries(match)
        caches[int(m)] = cache_from_built(built, roster_positions(match, dataset))
        del built, match
        log(f"  cached match {m} ({time.perf_counter() - started:.0f} s)")

    def rebuild(m):
        return build_entries(load_match(m, export_dir, data_dir))

    return caches, rebuild


def main(argv: list[str] | None = None) -> int:
    from app.reid import splits

    parser = argparse.ArgumentParser(prog="python -m app.reid errors", description="Stage 8: error analysis.")
    parser.add_argument("--plan", choices=["lomo3", "cv12"], required=True)
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    matches, folds = plan_folds(args.plan)
    splits.check_allowed(matches)                              # final-test matches are locked
    started = time.perf_counter()
    print(f"Stage 8, plan {args.plan}: {len(matches)} matches, {len(folds)} folds")
    caches, rebuild = build_caches(matches, args.export_dir, args.data_dir)
    results = run_plan(args.plan, folds, caches, rebuild=rebuild)
    if args.plan == "lomo3":
        from app.reid.report import REPORT_DIR

        results["reproduction"] = reproduction_check(results, REPORT_DIR / "scores_true_history.csv")
        print(f"reproduction vs reports/scores_true_history.csv: {results['reproduction']}")
    results["runtime_s"] = time.perf_counter() - started
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    with open(PHASE2_DIR / f"stage8_{args.plan}.pkl", "wb") as handle:
        pickle.dump(results, handle)
    for name, r in results["methods"].items():
        slug = "ai_only" if "AI" in name else "hybrid"
        r["errors_table"].to_csv(PHASE2_DIR / f"stage8_{args.plan}_errors_{slug}.csv", index=False)
    from app.reid.phase2_report import write_report

    print(f"wrote {write_report()} ({results['runtime_s']:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 2, Stage 9a: train XGBoost to *rank* the candidates of one entry (no new inputs).

Simple picture
--------------
Stage 5's model looks at one (entry, candidate) pair at a time and asks "is this
the right player?". Stage 8 showed that when it is wrong, the true player is
usually its 2nd choice. A *ranker* sees all candidates of one entry together
(one XGBoost "query group" per entry) and learns to put the true player above
the others. Inputs, training rows and test rows are exactly those of Stage 5.

Methods, for both feature sets (AI only, Hybrid):

* **B0** binary model with the Stage 5 settings (the current best);
* **B1** binary model, settings tuned like the rankers (separates "tuning" from "objective");
* **R1** ``rank:pairwise``, tuned;
* **R2** ``rank:ndcg``, tuned.

Ranker scores are not probabilities, but the Hungarian step adds costs over a
group, so within each entry the scores become shares with a softmax
(temperature T, tuned) and the cost is ``-log(share)``. Binary models keep ``-log p``.

Nested tuning on the 5 fixed folds (``splits.py``): for each outer fold the
setting is chosen by top-1 (after Hungarian) on the 4 inner folds made of the
other folds only (Kalman settings re-tuned on each inner training set), then
refit on the 4 folds and scored once on the outer fold.

    python -m app.reid ranking --outer 0      (one outer fold; 0-4)
    python -m app.reid ranking --combine      (statistics, decision, report)
"""

from __future__ import annotations

import argparse
import pickle
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.reid import SEED, splits
from app.reid.assign import NOT_ALLOWED, assign
from app.reid.errors import (FINE_BUCKETS, GROUP_LABELS, PHASE2_DIR, add_tables, build_caches, fine_bucket,
                             group_label, tune_kalman)
from app.reid.features import FEATURE_SETS
from app.reid.kalman import KalmanParams
from app.reid.model import XGB_PARAMS

DEPTHS = (4, 6, 8)
TREES = (200, 400, 800)
PAIRS = (1, 4)
TEMPERATURES = (0.5, 1.0, 2.0)
SEEDS = (SEED, SEED + 1, SEED + 2)
FEATURE_SET_NAMES = {"ai_only": "AI only", "hybrid": "Hybrid"}
VARIANTS = {"B0": "binary, Stage 5 settings", "B1": "binary, tuned", "R1": "rank:pairwise, tuned",
            "R2": "rank:ndcg, tuned"}
OBJECTIVE = {"B0": None, "B1": None, "R1": "pairwise", "R2": "ndcg"}
B0_SETTING = {"depth": XGB_PARAMS["max_depth"], "pairs": None, "trees": XGB_PARAMS["n_estimators"],
              "temperature": None}
# Comparisons (new, base); Holm over all of them, both feature sets together.
COMPARISONS = (("R1", "B0"), ("R2", "B0"), ("R1", "B1"), ("R2", "B1"), ("B1", "B0"))
CLEAR_P = 0.05


def stage9a_path(outer: int | None = None):
    return PHASE2_DIR / ("stage9a.pkl" if outer is None else f"stage9a_outer{outer}.pkl")


# --------------------------------------------------------------------------- #
# Models, scores and costs.
# --------------------------------------------------------------------------- #


def query_ids(match_ids: np.ndarray, entry_index: np.ndarray) -> np.ndarray:
    """One query group per (match, entry); rows of one entry must be contiguous (XGBoost needs sorted qid)."""
    key = match_ids.astype(np.int64) * 10_000_000 + entry_index.astype(np.int64)
    qid, uniques = pd.factorize(key, sort=False)
    if np.any(np.diff(qid) < 0):
        raise ValueError("rows of one entry are not contiguous")
    return qid.astype(np.int64)


def fit_model(X, y, qid, objective: str | None, depth: int, trees: int, pairs: int | None, seed: int = SEED):
    """Binary classifier (objective None) or ranker, otherwise the Stage 5 XGBoost settings."""
    from xgboost import XGBClassifier, XGBRanker

    params = {**XGB_PARAMS, "max_depth": int(depth), "n_estimators": int(trees), "random_state": int(seed)}
    if objective is None:
        model = XGBClassifier(**params)
        model.fit(X, y)
        return model
    params.update(objective=f"rank:{objective}", eval_metric="ndcg@1",
                  lambdarank_pair_method="mean" if objective == "pairwise" else "topk",
                  lambdarank_num_pair_per_sample=int(pairs))
    model = XGBRanker(**params)
    model.fit(X, y, qid=qid)
    return model


def predict_scores(model, X, trees: int) -> np.ndarray:
    """Probability (binary) or ranking score, using the first ``trees`` trees."""
    from xgboost import XGBClassifier

    if isinstance(model, XGBClassifier):
        return model.predict_proba(X, iteration_range=(0, int(trees)))[:, 1]
    return model.predict(X, iteration_range=(0, int(trees)))


def pair_costs(scores: np.ndarray, entry_index: np.ndarray, ranker: bool, temperature: float | None = None) -> np.ndarray:
    """Binary: -log p. Ranker: -log softmax(score / T) within each entry."""
    scores = np.asarray(scores, dtype=np.float64)
    if not ranker:
        return -np.log(np.clip(scores, 1e-12, 1.0))
    z = scores / float(temperature)
    groups = pd.Series(np.asarray(entry_index))
    top = pd.Series(z).groupby(groups.to_numpy()).transform("max").to_numpy()
    total = pd.Series(np.exp(z - top)).groupby(groups.to_numpy()).transform("sum").to_numpy()
    return top + np.log(total) - z


def fast_answers(entry_index, group_id, candidate, cost) -> dict[int, int]:
    """Same answers as ``assign`` (cheapest candidate; Hungarian within multi-entry groups), faster."""
    entry_index, group_id = np.asarray(entry_index), np.asarray(group_id)
    candidate, cost = np.asarray(candidate), np.asarray(cost, dtype=np.float64)
    order = np.lexsort((candidate, cost, entry_index))
    e, g, c, k = entry_index[order], group_id[order], candidate[order], cost[order]
    first = np.r_[True, e[1:] != e[:-1]]
    answer = dict(zip(e[first].tolist(), c[first].tolist()))
    sizes = pd.Series(e[first]).groupby(g[first]).size()
    multi = sizes.index[sizes.to_numpy() > 1].to_numpy()
    if len(multi):
        mask = np.isin(g, multi)
        part = pd.DataFrame({"g": g[mask], "e": e[mask], "c": c[mask], "k": k[mask]})
        for _, grp in part.groupby("g", sort=True):
            rows = np.unique(grp.e.to_numpy())
            cols = np.unique(grp.c.to_numpy())
            matrix = np.full((len(rows), len(cols)), NOT_ALLOWED)
            matrix[np.searchsorted(rows, grp.e.to_numpy()), np.searchsorted(cols, grp.c.to_numpy())] = grp.k.to_numpy()
            for r, col in zip(*linear_sum_assignment(matrix)):
                if matrix[r, col] < NOT_ALLOWED:
                    answer[int(rows[r])] = int(cols[col])
    return answer


# --------------------------------------------------------------------------- #
# Data per (match, Kalman setting): arrays, built once.
# --------------------------------------------------------------------------- #


class Arrays:
    def __init__(self, cache, key: KalmanParams):
        table = cache.tables[key]
        self.match_id = cache.match_id
        self.X = {fs: table[cols].to_numpy(np.float32) for fs, cols in FEATURE_SETS.items()}
        self.y = table.label.to_numpy()
        self.entry_index = table.entry_index.to_numpy()
        self.group_id = table.group_id.to_numpy()
        self.candidate = table.candidate.to_numpy()
        self.qid = query_ids(np.full(len(table), cache.match_id), self.entry_index)
        entries = cache.entries
        re = entries[entries.predicted & (entries.kind == "re_entry")]
        self.re_index = re.index.to_numpy()
        self.re_truth = re.true_real_id.astype(int).to_numpy()

    def top1_hits(self, cost) -> int:
        answer = fast_answers(self.entry_index, self.group_id, self.candidate, cost)
        return int(sum(answer[i] == t for i, t in zip(self.re_index.tolist(), self.re_truth.tolist())))


def stacked(arrays: list[Arrays], fs: str):
    X = np.concatenate([a.X[fs] for a in arrays])
    y = np.concatenate([a.y for a in arrays])
    qid = query_ids(np.concatenate([np.full(len(a.y), a.match_id) for a in arrays]),
                    np.concatenate([a.entry_index for a in arrays]))
    return X, y, qid


def settings_for(variant: str) -> list[tuple]:
    """Fitted settings (depth, pairs); trees and temperature are evaluated after fitting."""
    if OBJECTIVE[variant] is None:
        return [(d, None) for d in DEPTHS]
    return [(d, k) for d in DEPTHS for k in PAIRS]


def inner_search(variant: str, fs: str, inner: list[tuple[list[Arrays], list[Arrays]]]) -> tuple[dict, pd.DataFrame]:
    """Nested tuning: pooled inner top-1 for every setting; best = highest (ties: earlier in grid order)."""
    objective = OBJECTIVE[variant]
    temperatures = [None] if objective is None else list(TEMPERATURES)
    hits: dict[tuple, int] = {}
    total = 0
    for train, valid in inner:
        X, y, qid = stacked(train, fs)
        total += sum(len(a.re_index) for a in valid)
        for depth, pairs in settings_for(variant):
            model = fit_model(X, y, qid, objective, depth, max(TREES), pairs)
            for a in valid:
                for trees in TREES:
                    scores = predict_scores(model, a.X[fs], trees)
                    for t in temperatures:
                        key = (depth, pairs, trees, t)
                        hits[key] = hits.get(key, 0) + a.top1_hits(pair_costs(scores, a.entry_index, objective is not None, t))
    table = pd.DataFrame([{"depth": k[0], "pairs": k[1], "trees": k[2], "temperature": k[3],
                           "inner top-1 %": 100.0 * v / total} for k, v in hits.items()])
    best_key = max(hits, key=lambda k: (hits[k], -list(hits).index(k)))
    best = dict(zip(("depth", "pairs", "trees", "temperature"), best_key))
    return best, table


def final_predictions(variant: str, fs: str, setting: dict, train: list[Arrays], test: list[Arrays],
                      caches: dict, seed: int) -> pd.DataFrame:
    """Refit on the outer training folds, answer the outer test matches; one row per predicted entry."""
    objective = OBJECTIVE[variant]
    X, y, qid = stacked(train, fs)
    model = fit_model(X, y, qid, objective, setting["depth"], setting["trees"], setting["pairs"], seed)
    return score_entries(model, objective is not None, setting["trees"], setting["temperature"], test, fs, caches,
                         {"feature_set": fs, "variant": variant, "seed": seed})


def score_entries(model, ranker: bool, trees: int, temperature, test: list[Arrays], fs: str, caches: dict,
                  labels: dict) -> pd.DataFrame:
    """Answers of a fitted model on the test matches (Hungarian kept); one row per predicted entry."""
    rows = []
    for a in test:
        scores = predict_scores(model, a.X[fs], trees)
        cost = pair_costs(scores, a.entry_index, ranker, temperature)
        pairs = pd.DataFrame({"entry_index": a.entry_index, "group_id": a.group_id, "candidate": a.candidate})
        pred = assign(pairs, cost, a.match_id, hungarian=True).set_index("entry_index")
        entries = caches[a.match_id].entries.loc[pred.index]
        truth = entries.true_real_id.astype(int).to_numpy()
        rank = np.array([r.index(t) + 1 if t in r else 0 for r, t in zip(pred.ranking, truth)])
        rows.append(pd.DataFrame({
            **labels, "match_id": a.match_id,
            "entry_index": pred.index.to_numpy(), "kind": entries.kind.to_numpy(),
            "time_out_s": entries.time_out_s.to_numpy(dtype=float), "group_size": entries.group_size.to_numpy(dtype=int),
            "minute": entries.play_time_s.to_numpy(dtype=float) / 60.0,
            "correct": (pred.predicted_real_id.to_numpy() == truth).astype(int),
            "top3": ((rank >= 1) & (rank <= 3)).astype(int), "rank_truth": rank,
        }))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# One outer fold.
# --------------------------------------------------------------------------- #


def run_outer(k: int, caches: dict, rebuild, log=print) -> dict:
    started = time.perf_counter()
    train_ids, test_ids = splits.train_and_test(k)
    inner_ids = splits.inner_folds(k)
    outer_params, _ = tune_kalman(caches, train_ids)
    inner_params = [tune_kalman(caches, it)[0] for it, _ in inner_ids]
    log(f"outer {k}: Kalman tuned (outer {asdict(outer_params)['tau']}, inner "
        f"{[asdict(p)['tau'] for p in inner_params]}), {time.perf_counter() - started:.0f} s")
    needed = {outer_params, *inner_params}
    for m in train_ids + test_ids:
        if any(p not in caches[m].tables for p in needed):
            add_tables(caches[m], rebuild(m), needed)
    arrays: dict[tuple[int, KalmanParams], Arrays] = {}

    def get(m, key):
        if (m, key) not in arrays:
            arrays[(m, key)] = Arrays(caches[m], key)
        return arrays[(m, key)]

    out = {"outer": k, "train": train_ids, "test": test_ids, "kalman_outer": asdict(outer_params),
           "kalman_inner": [asdict(p) for p in inner_params], "chosen": {}, "inner_tables": {}, "entries": []}
    for fs in FEATURE_SETS:
        outer_key = outer_params if fs == "hybrid" else KalmanParams()
        outer_train = [get(m, outer_key) for m in train_ids]
        outer_test = [get(m, outer_key) for m in test_ids]
        inner = []
        for (it, iv), p in zip(inner_ids, inner_params):
            key = p if fs == "hybrid" else KalmanParams()
            inner.append(([get(m, key) for m in it], [get(m, key) for m in iv]))
        for variant in VARIANTS:
            if variant == "B0":
                setting = dict(B0_SETTING)
            else:
                setting, table = inner_search(variant, fs, inner)
                out["inner_tables"][(fs, variant)] = table
            out["chosen"][(fs, variant)] = setting
            for seed in SEEDS:
                out["entries"].append(final_predictions(variant, fs, setting, outer_train, outer_test, caches, seed))
            log(f"outer {k}: {FEATURE_SET_NAMES[fs]} {variant} {setting}, {time.perf_counter() - started:.0f} s")
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


# --------------------------------------------------------------------------- #
# Combining the 5 outer folds: statistics and the decision.
# --------------------------------------------------------------------------- #


def paired(entries: pd.DataFrame, fs: str, new: str, base: str, seed: int = SEED) -> pd.DataFrame:
    """Re-entries with both methods' answers side by side."""
    part = entries[(entries.feature_set == fs) & (entries.seed == seed) & (entries.kind == "re_entry")]
    a = part[part.variant == new].set_index(["match_id", "entry_index"])
    b = part[part.variant == base].set_index(["match_id", "entry_index"])
    both = b[["time_out_s", "group_size", "minute", "correct", "rank_truth"]].rename(
        columns={"correct": "base", "rank_truth": "base_rank"})
    both["new"] = a.correct.reindex(both.index)
    return both.reset_index()


def compare(both: pd.DataFrame) -> dict:
    from app.reid.report import BLOCK_SECONDS, _block_ids, bootstrap_mean, mcnemar

    diff = (both.new - both.base).to_numpy(dtype=float)
    match_ids = both.match_id.to_numpy()
    blocks = _block_ids(both.minute, match_ids, BLOCK_SECONDS)
    low, high = bootstrap_mean(diff, match_ids, blocks) if len(both) else (np.nan, np.nan)
    base_only, new_only, p = mcnemar(both.base.to_numpy(), both.new.to_numpy())
    return {"n": len(both), "base %": 100 * both.base.mean(), "new %": 100 * both.new.mean(),
            "diff": 100 * diff.mean(), "ci": (100 * low, 100 * high), "fixed": new_only, "broken": base_only, "p": p}


def subgroups(both: pd.DataFrame) -> list[dict]:
    both = both.assign(bucket=fine_bucket(both.time_out_s), group=group_label(both.group_size))
    rows = []
    for col, labels in (("bucket", [b[2] for b in FINE_BUCKETS]), ("group", list(GROUP_LABELS))):
        for label in labels:
            r = compare(both[both[col] == label])
            r.update(subgroup=label)
            rows.append(r)
    return rows


def combine(outers: list[dict]) -> dict:
    from app.reid.report import holm

    entries = pd.concat([o["entries"] for o in outers], ignore_index=True)
    results = {"folds": [{k: o[k] for k in ("outer", "train", "test", "kalman_outer", "kalman_inner", "chosen")}
                         for o in outers],
               "inner_tables": {(o["outer"], *key): t for o in outers for key, t in o["inner_tables"].items()},
               "runtime_s": sum(o["runtime_s"] for o in outers)}
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    results["accuracy"] = re.groupby(["feature_set", "variant"]).agg(
        n=("correct", "size"), top1=("correct", "mean"), top3=("top3", "mean")).mul([1, 100, 100])
    by = re.assign(bucket=fine_bucket(re.time_out_s), group=group_label(re.group_size))
    results["by_bucket"] = by.pivot_table(index=["feature_set", "bucket"], columns="variant", values="correct",
                                          aggfunc="mean") * 100
    results["by_group"] = by.pivot_table(index=["feature_set", "group"], columns="variant", values="correct",
                                         aggfunc="mean") * 100
    results["bucket_n"] = by[by.variant == "B0"].groupby(["feature_set", "bucket"]).size()
    results["group_n"] = by[by.variant == "B0"].groupby(["feature_set", "group"]).size()

    comparisons = []
    for fs in FEATURE_SETS:
        for new, base in COMPARISONS:
            both = paired(entries, fs, new, base)
            row = {"feature_set": fs, "new": new, "base": base, **compare(both), "subgroups": subgroups(both)}
            rank2 = both[(both.base == 0) & (both.base_rank == 2)]
            row["rank2_errors"] = len(rank2)
            row["rank2_fixed"] = int(rank2.new.sum())
            row["seeds"] = {}
            for seed in SEEDS:
                s = paired(entries, fs, new, base, seed)
                row["seeds"][seed] = 100 * (s.new.mean() - s.base.mean())
            comparisons.append(row)
    for row, adjusted in zip(comparisons, holm([r["p"] for r in comparisons])):
        row["p_holm"] = adjusted
        row["clear_gain"] = row["ci"][0] > 0 and adjusted < CLEAR_P
        row["clear_losses"] = [s["subgroup"] for s in row["subgroups"] if s["ci"][1] < 0 and s["p"] < CLEAR_P]
        row["all_seeds_up"] = all(v > 0 for v in row["seeds"].values())
        row["qualifies"] = row["clear_gain"] and not row["clear_losses"] and row["all_seeds_up"]
    results["comparisons"] = comparisons
    results["decision"] = {fs: decide([r for r in comparisons if r["feature_set"] == fs]) for fs in FEATURE_SETS}
    results["entries"] = entries
    return results


def decide(rows: list[dict]) -> dict:
    """The rule fixed in the plan: a ranker replaces B0 only if it clearly beats it everywhere it should."""
    vs_b0 = {r["new"]: r for r in rows if r["base"] == "B0"}
    rankers = [v for v in ("R1", "R2") if vs_b0[v]["qualifies"]]
    if rankers:
        winner = max(rankers, key=lambda v: vs_b0[v]["diff"])
        return {"keep": winner, "why": f"{VARIANTS[winner]} clearly beats B0 ({vs_b0[winner]['diff']:+.2f} points), "
                                       "no clear loss in any time bucket or group, gain in all 3 seeds"}
    if vs_b0["B1"]["qualifies"]:
        return {"keep": "B1", "why": "no ranker qualifies; tuning the binary model alone clearly helps"}
    reasons = []
    for v in ("R1", "R2"):
        r = vs_b0[v]
        why = []
        if not r["clear_gain"]:
            why.append(f"gain {r['diff']:+.2f} points not clear (95% CI {r['ci'][0]:+.2f} to {r['ci'][1]:+.2f}, "
                       f"Holm p {r['p_holm']:.3g})")
        if r["clear_losses"]:
            why.append("clear loss in " + ", ".join(r["clear_losses"]))
        if not r["all_seeds_up"]:
            why.append("not better in all 3 seeds")
        reasons.append(f"{v}: " + "; ".join(why))
    return {"keep": "B0", "why": "no method qualifies. " + " | ".join(reasons)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid ranking", description="Stage 9a: ranking objective.")
    parser.add_argument("--outer", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    outers = [args.outer] if args.outer is not None else ([] if args.combine else list(range(splits.N_FOLDS)))
    if outers:
        splits.check_allowed(splits.DEV_MATCHES)                  # final-test matches are locked
        caches, rebuild = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        for k in outers:
            result = run_outer(k, caches, rebuild)
            with open(stage9a_path(k), "wb") as handle:
                pickle.dump(result, handle)
            print(f"saved {stage9a_path(k)} ({result['runtime_s']:.0f} s)")
    if args.combine or args.outer is None:
        parts = []
        for k in range(splits.N_FOLDS):
            with open(stage9a_path(k), "rb") as handle:
                parts.append(pickle.load(handle))
        results = combine(parts)
        with open(stage9a_path(), "wb") as handle:
            pickle.dump(results, handle)
        results["entries"].to_csv(PHASE2_DIR / "stage9a_entries.csv", index=False)
        for fs, d in results["decision"].items():
            print(f"{FEATURE_SET_NAMES[fs]}: keep {d['keep']} - {d['why']}")
        from app.reid.phase2_report import write_report

        print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

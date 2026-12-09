"""Phase 3, Stage 14b: confirmation test of the C1 gate vs re-anchoring on 12 NEW matches. See CLAUDE.md.

``python -m app.reid confirm14b --data J | --fit | --match M | --combine``

Simple picture
--------------
* Models are trained on the 12 development matches only. The ranker: the final AI only model, seeds
  42/43/44. The checker: the Stage 14 checker, trained on rows from the development matches, each replayed
  by a ranker that never saw it (its Stage 13 outer-fold ranker, seed 42, with that fold's margin).
* Fixed settings, read from Stage 13/14 (value chosen most often across the 5 folds): re-anchoring margin
  100 m^2, C1 tau 0.5. Nothing is tuned on the new matches.
* Each new match (regulation time only: periods 1 and 2) is replayed with re-anchoring and with C1, seeds
  42/43/44. One comparison: C1 vs re-anchoring, chained top-1 on re-entries, whole-match bootstrap.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter
from dataclasses import replace as dc_replace

import numpy as np
import pandas as pd

from app.reid import chained_final as F
from app.reid import checker as K
from app.reid import inject, new14b, splits
from app.reid.stage13 import caches_all, log

PHASE3_DIR = F.PHASE3_DIR
MARGIN = 100.0          # fixed 2026-12-09 in CLAUDE.md (Stage 13: 50, 25, 100, 100, 100)
TAU = 0.5               # fixed 2026-12-09 in CLAUDE.md (Stage 14 C1: 0.5 in all 5 folds)
INJECT_EVERY_S = 60.0   # as Stage 14 (no cut was applied)


def new_matches() -> tuple[int, ...]:
    m = json.loads(new14b.MANIFEST.read_text())
    return tuple(m["old_locked"]) + tuple(m["picked"])


def path(name):
    return PHASE3_DIR / f"stage14b_{name}.pkl"


def dump(obj, name):
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    with open(path(name), "wb") as handle:
        pickle.dump(obj, handle)


def load(name):
    with open(path(name), "rb") as handle:
        return pickle.load(handle)


# --------------------------------------------------------------------------- #
# Rules.
# --------------------------------------------------------------------------- #


def regulation(match):
    """Periods 1 and 2 only (extra time and penalties dropped before the replay)."""
    keep = match.players.period <= 2
    subs = match.substitutions
    sub_keep = subs.period.isna() | (pd.to_numeric(subs.period, errors="coerce") <= 2)
    return dc_replace(match, players=match.players[keep].reset_index(drop=True),
                      frames=match.frames[match.frames.period <= 2].reset_index(drop=True),
                      substitutions=subs[sub_keep].reset_index(drop=True))


def most_often(chosen: list, pooled_hits: dict, cautious) -> float:
    """The value chosen most often; tie -> higher pooled inner chained top-1; tie -> the more cautious value."""
    count = Counter(chosen)
    return max(count, key=lambda v: (count[v], pooled_hits.get(v, 0.0), cautious(v)))


def fixed_settings() -> dict:
    """Recompute the fixed margin and tau from the committed Stage 13/14 results (no new-match data)."""
    margins, m_hits, taus, t_hits = [], Counter(), [], Counter()
    for k in range(splits.N_FOLDS):
        with open(PHASE3_DIR / f"stage13_fold{k}.pkl", "rb") as handle:
            f13 = pickle.load(handle)
        margins.append(float(f13["margin"]))
        pm = pd.DataFrame(f13["tuning"]["per_match"])
        for mg, h in pm.groupby("margin").hits.sum().items():
            m_hits[float(mg)] += int(h)
        with open(PHASE3_DIR / f"stage14_fold{k}.pkl", "rb") as handle:
            f14 = pickle.load(handle)
        taus.append(float(f14["chosen_specs"]["C1"].tau))
        for name, (h, _) in f14["tune_hits"].items():
            if name.startswith("C1 tau="):
                t_hits[float(name.split("=")[1])] += int(h)
    margin = most_often(margins, m_hits, cautious=lambda v: v)
    tau = most_often(taus, t_hits, cautious=lambda v: v)
    return {"margin": margin, "tau": tau, "margins": margins, "taus": taus}


def check_fixed() -> dict:
    s = fixed_settings()
    if (s["margin"], s["tau"]) != (MARGIN, TAU):
        raise SystemExit(f"fixed settings {s} differ from the committed decisions ({MARGIN}, {TAU})")
    return s


def check_not_new(matches) -> None:
    bad = sorted(set(int(m) for m in matches) & set(new_matches()))
    if bad:
        raise ValueError(f"new matches {bad} must never be used for training or tuning")


def build(m: int):
    from app.reid.data import load_match
    from app.reid.entries import build_entries

    match = regulation(load_match(m))
    return match, build_entries(match)


# --------------------------------------------------------------------------- #
# Steps.
# --------------------------------------------------------------------------- #


def data(j: int) -> None:
    """Checker training rows for the development matches of fold j (cross-fitted, as Stage 14)."""
    from app.reid.stage14 import gk_ids, harness_for, hits, margin_outer  # noqa: F401  (same helpers)

    check_fixed()
    caches, rebuild = caches_all()
    blocks = F.final_blocks()
    train_j = [m for i in range(splits.N_FOLDS) if i != j for m in splits.FOLDS[i]]
    check_not_new(train_j)
    tr = F.train_models(train_j, (42,), caches, rebuild, log=lambda *_: None)
    mj = margin_outer(j)
    out = {}
    for m in splits.FOLDS[j]:
        K.check_cross_fitted(m, train_j)
        t0 = time.perf_counter()
        match, built = build(m)
        obs = F.observe(built)
        chain, result = K.run(obs, tr["models"][42], tr["setting"], blocks, K.Spec("anchored", mj), record=True)
        real = K.real_rows(obs, chain)
        h = harness_for(obs, built, match, tr["models"][42], tr["setting"], blocks)
        inj = K.injected_rows(h, tr["models"][42], tr["setting"], blocks, mj, every_s=INJECT_EVERY_S)
        out[m] = {"Xr": real["X"], "yr": real["y"], "Xi": inj["X"], "yi": inj["y"]}
        log(f"  14b data: fold {j} match {m}: {len(real['y'])} real rows ({100 * real['y'].mean():.0f}% wrong), "
            f"{len(inj['y'])} injected rows ({time.perf_counter() - t0:.0f} s)")
    dump(out, f"data{j}")


def fit() -> None:
    check_fixed()
    caches, rebuild = caches_all()
    check_not_new(splits.DEV_MATCHES)
    parts = {}
    for j in range(splits.N_FOLDS):
        parts.update(load(f"data{j}"))
    if sorted(parts) != sorted(splits.DEV_MATCHES):
        raise SystemExit(f"checker rows missing for {sorted(set(splits.DEV_MATCHES) - set(parts))}")
    ms = sorted(parts)
    Xr = np.vstack([parts[m]["Xr"] for m in ms]); yr = np.concatenate([parts[m]["yr"] for m in ms])
    Xi = np.vstack([parts[m]["Xi"] for m in ms]); yi = np.concatenate([parts[m]["yi"] for m in ms])
    t0 = time.perf_counter()
    rankers = F.train_models(list(splits.DEV_MATCHES), F.SEEDS, caches, rebuild, log=lambda *_: None)
    checkers = {s: K.fit_checker(Xr, yr, Xi, yi, seed=s) for s in F.SEEDS}
    dump({"rankers": rankers, "checkers": checkers, "margin": MARGIN, "tau": TAU, "fixed": fixed_settings(),
          "train_rows": {"real": int(len(yr)), "real_wrong": int(yr.sum()), "injected": int(len(yi)),
                         "injected_wrong": int(yi.sum())}}, "models")
    log(f"  14b fit: rankers and checkers on {len(ms)} development matches ({time.perf_counter() - t0:.0f} s)")


def true_history(m: int, match, built, rankers) -> dict:
    from app.reid import compare_models as cm
    from app.reid.errors import cache_from_built, roster_positions
    from app.reid.kalman import KalmanParams

    caches = {m: cache_from_built(built, roster_positions(match))}
    arr = cm.final_arrays(caches, lambda _: built, [m], KalmanParams(), lambda *_: None)
    out = {}
    for seed, model in rankers["models"].items():
        e, _, _ = cm.score("xgboost", model, rankers["setting"], arr, F.FS, caches,
                           {"feature_set": F.FS, "variant": "final", "seed": seed, "test_data": "clean"})
        re = e[e.kind == "re_entry"]
        out[seed] = {"hits": int(re.correct.sum()), "n": int(len(re))}
    return out


def run_match(m: int) -> None:
    from app.reid.stage14 import gk_ids

    if m not in new_matches():
        raise SystemExit(f"{m} is not a Stage 14b match")
    started = time.perf_counter()
    md = load("models")
    rankers, checkers = md["rankers"], md["checkers"]
    blocks = F.final_blocks()
    match, built = build(m)
    obs = F.observe(built)
    runs, held = [], None
    for seed in F.SEEDS:
        for variant, spec in (("anchored", K.Spec("anchored", MARGIN)), ("C1", K.Spec("C1", MARGIN, tau=TAU))):
            t0 = time.perf_counter()
            rec = variant == "anchored" and seed == 42
            chain, result = K.run(obs, rankers["models"][seed], rankers["setting"], blocks, spec,
                                  checker=None if variant == "anchored" else checkers[seed], record=rec)
            summ = F.summary_of_run(obs, chain, result)
            lr = F.label_rows(obs, chain)
            wrong = lr[(lr.label >= 0) & (lr.label != lr.truth)]
            summ["wrong_rows"] = int(len(wrong))
            summ["wrong_rows_not_on_screen_at_kickoff"] = int((~wrong.truth.isin(set(obs.free.values()))).sum())
            runs.append({"match": m, "seed": seed, "variant": variant, "spec": spec.name(), **summ})
            r = summ["metrics"]["by_kind"]["re_entry"]
            log(f"  14b match {m} seed {seed} {variant}: {100 * r['correct'] / r['n']:.1f}% "
                f"({time.perf_counter() - t0:.0f} s)")
            if rec:
                rows = K.real_rows(obs, chain)
                held = {"y": rows["y"], "p": K.predict(checkers[42], rows["X"]),
                        "meta": K.real_row_meta(obs, chain, rows, gk_ids(match))}
    th = true_history(m, match, built, rankers)
    periods = sorted(int(p) for p in load_match_periods(m))
    dump({"match": m, "runs": runs, "held_real": held, "true_history": th, "periods_in_export": periods,
          "runtime_s": time.perf_counter() - started}, f"match{m}")
    log(f"14b match {m} done ({(time.perf_counter() - started) / 60:.0f} min)")


def load_match_periods(m: int) -> np.ndarray:
    from app.reid.data import DEFAULT_EXPORT_ROOT, PLAYERS_PARQUET

    return pd.read_parquet(DEFAULT_EXPORT_ROOT / str(m) / PLAYERS_PARQUET, columns=["period"]).period.dropna().unique()


def combine() -> int:
    from app.reid import stage13_report

    return stage13_report.main()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.reid confirm14b")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", type=int)
    g.add_argument("--fit", action="store_true")
    g.add_argument("--match", type=int)
    g.add_argument("--combine", action="store_true")
    g.add_argument("--settings", action="store_true")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    K.LEGACY_RECENT = False         # Stage 14b: the corrected checker (CLAUDE.md, decided before any result)
    if a.data is not None:
        data(a.data)
    elif a.fit:
        fit()
    elif a.match is not None:
        run_match(a.match)
    elif a.settings:
        print(check_fixed())
    else:
        return combine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

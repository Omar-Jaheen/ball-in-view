"""Phase 3, Stage 14: learned wrong-name checker (runs and timing). See ``checker.py`` and CLAUDE.md.

``python -m app.reid checker --timing | --fold K | --harness | --combine``

Per outer fold k (test = fold k; everything else = training folds only):
1. For each inner fold j != k: the ranker trained on the folds other than j and k (seed 42) replays every
   match of fold j with re-anchoring (the margin Stage 13's tuning would choose without fold j) and the
   check recording: (b) real rows; the same ranker runs the injected windows: (a) rows.
2. Inner checkers (one per j, trained on the rows of the folds other than j and k); tuning replays of fold
   j with C1 (3 tau) and C2 (tau x g), then C3 on the inner-best C1 and C2 (chained top-1 on re-entries).
3. Outer: final rankers (seeds 42/43/44, folds other than k), outer checkers (same seeds, all training rows),
   the fold-k matches replayed with re-anchoring (rows recorded: held-out real rows), C1, C2, C3; held-out
   injected rows on the fold-k matches; checker quality.
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from app.reid import chained_final as F
from app.reid import checker as K
from app.reid import inject, splits
from app.reid.stage13 import caches_all, log

PHASE3_DIR = F.PHASE3_DIR
STOP_HOURS = 20.0
TAUS = (0.5, 0.7, 0.9)
GAINS = (0.5, 1.0, 2.0)
GAINS_CUT = (0.5, 2.0)
INJECT_EVERY_S = 60.0
INJECT_EVERY_CUT_S = 120.0
HARNESS_EVERY_S = 60.0
HARNESS_EVERY_CUT_S = 120.0
PROCS = 4
GROUPS = {
    "role over time (whole match, last 5 min)": ["d_whole", "rank_whole", "gap_whole", "d_recent", "rank_recent",
                                                 "gap_recent"],
    "clean anchor": ["d_clean", "rank_clean", "gap_clean"],
    "re-anchoring view (gain, swap, off-screen)": ["anchor_gain", "anchor_moves", "swap_gain", "offscreen_gain"],
    "goalkeeper check": ["player_goal_dist", "label_goal_dist", "player_deepest", "label_deepest"],
    "movement style": ["speed_mean", "speed_max", "sprint_share", "label_speed", "label_sprint", "d_speed",
                       "d_sprint"],
    "how the name was given": [f"given_{p}" for p in K.PROVENANCE] + ["given_margin", "given_share",
                                                                     "given_group", "since_given_s"],
    "empty lists": ["empty_since", "since_empty_s"],
    "context": ["n_named_visible", "n_offscreen_names", "minute", "period"],
}


def path(name):
    return PHASE3_DIR / f"stage14_{name}.pkl"


def dump(obj, name):
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    with open(path(name), "wb") as handle:
        pickle.dump(obj, handle)


def load(name):
    with open(path(name), "rb") as handle:
        return pickle.load(handle)


def load13(name):
    with open(PHASE3_DIR / f"stage13_{name}.pkl", "rb") as handle:
        return pickle.load(handle)


def plan() -> dict:
    try:
        return load("timing")["plan"]
    except FileNotFoundError:
        raise SystemExit("run --timing first (the stop rule decides the plan)")


def margin_outer(k: int) -> float:
    return float(load13(f"fold{k}")["margin"])


def margin_inner(k: int, j: int) -> float:
    """The margin Stage 13's tuning for outer fold k would choose without inner fold j (no new runs)."""
    t = load13(f"fold{k}")["tuning"]
    pm = pd.DataFrame(t["per_match"])
    hits = pm[pm.inner_fold != j].groupby("margin").hits.sum()
    grid = list(t["grid"])
    return float(max(grid, key=lambda m: (int(hits.get(m, 0)), -grid.index(m))))


def grid(p: dict) -> list:
    out = [K.Spec("C1", tau=t) for t in TAUS]
    out += [K.Spec("C2", tau=t, gain=g) for t in TAUS for g in p["gains"]]
    return out


def with_margin(spec: K.Spec, margin: float) -> K.Spec:
    return K.Spec(spec.mode, margin, spec.tau, spec.gain, spec.patience)


def harness_for(obs, built, match, ranker, setting, blocks):
    from app.reid.errors import roster_positions

    return inject.Harness(obs, built.players, roster_positions(match), ranker, setting, blocks)


def gk_ids(match) -> set:
    from app.reid.errors import roster_positions

    return {rid for rid, pos in roster_positions(match).items() if str(pos).upper() in ("GK", "G", "GOALKEEPER")}


# --------------------------------------------------------------------------- #
# Timing and the stop rule.
# --------------------------------------------------------------------------- #


def projection(t: dict, p: dict) -> dict:
    n_train = np.mean([len(splits.train_and_test(k)[0]) for k in range(splits.N_FOLDS)])
    n_test = np.mean([len(splits.train_and_test(k)[1]) for k in range(splits.N_FOLDS)])
    windows = t["starts_per_match_60"] * (60.0 / p["inject_every"]) * 4
    data = n_train * (t["b_s"] + windows * t["window_s"])
    fits = 7 * t["fit_rank_s"] + 8 * t["fit_checker_s"]
    c2 = 3 * len(p["gains"])
    tuning = n_train * (3 * t["c1_s"] + c2 * t["c2_s"] + 2 * t["c2_s"])
    outer = n_test * (3 * (t["b_s"] + t["c1_s"] + 2 * t["c2_s"]) + windows * t["window_s"])
    per_fold_h = (data + fits + tuning + outer) / 3600
    folds_h = 2 * per_fold_h                                   # 3 folds, then 2, in parallel
    trial = t["window_s"] * 63.0 / 30.0
    starts_all = t["starts_per_match_60"] * (60.0 / p["harness_every"])
    all_h = 12 * starts_all * 5 * (trial + 3 * trial * t["c2_s"] / t["b_s"]) / PROCS / 3600
    zeyad_h = 160 * 21 * 3 * trial * t["c2_s"] / t["b_s"] / PROCS / 3600
    return {"per_fold_h": per_fold_h, "folds_h": folds_h, "harness_all_h": all_h, "harness_3812_h": zeyad_h,
            "total_h": folds_h + all_h + zeyad_h}


def timing() -> None:
    from app.reid.data import load_match
    from app.reid.entries import build_entries

    caches, rebuild = caches_all()
    blocks = F.final_blocks()
    k, j = 0, 1
    train_j = [m for i in range(splits.N_FOLDS) if i not in (j, k) for m in splits.FOLDS[i]]
    m = splits.FOLDS[j][0]
    t0 = time.perf_counter()
    tr = F.train_models(train_j, (42,), caches, rebuild, log=lambda *_: None)
    fit_rank = time.perf_counter() - t0
    match = load_match(m)
    built = build_entries(match)
    obs = F.observe(built)
    t0 = time.perf_counter()
    chain, _ = K.run(obs, tr["models"][42], tr["setting"], blocks, K.Spec("anchored", margin_inner(k, j)),
                     record=True)
    rows = K.real_rows(obs, chain)
    b_s = time.perf_counter() - t0
    h = harness_for(obs, built, match, tr["models"][42], tr["setting"], blocks)
    starts = K.injection_starts(obs, 60.0, 30.0)
    t0 = time.perf_counter()
    inj = K.injected_rows(h, tr["models"][42], tr["setting"], blocks, margin_inner(k, j), every_s=600.0)
    n_win = len(K.injection_starts(obs, 600.0, 30.0)) * 4
    window_s = (time.perf_counter() - t0) / max(n_win, 1)
    t0 = time.perf_counter()
    model = K.fit_checker(rows["X"], rows["y"], inj["X"], inj["y"], 42)
    fit_small = time.perf_counter() - t0
    scale = (800_000 + 400_000) / max(len(rows["y"]) + len(inj["y"]), 1)
    fit_checker_s = fit_small * scale
    times = {}
    for name, spec in (("c1", K.Spec("C1", margin_inner(k, j), tau=0.5)), ("c2", K.Spec("C2", tau=0.5, gain=1.0))):
        t0 = time.perf_counter()
        K.run(obs, tr["models"][42], tr["setting"], blocks, spec, checker=model)
        times[name] = time.perf_counter() - t0
    t = {"match": m, "fit_rank_s": fit_rank, "b_s": b_s, "window_s": window_s, "fit_checker_s": fit_checker_s,
         "c1_s": times["c1"], "c2_s": times["c2"], "starts_per_match_60": len(starts),
         "rows_real": len(rows["y"]), "rows_injected_10min": len(inj["y"])}
    p = {"inject_every": INJECT_EVERY_S, "gains": GAINS, "harness_every": HARNESS_EVERY_S, "cuts": []}
    proj = projection(t, p)
    log(f"  timing: {t}")
    log(f"  projection (no cuts): {proj}")
    for cut in ("inject_every", "gains", "harness_every"):
        if proj["total_h"] <= STOP_HOURS:
            break
        p = dict(p, **{"inject_every": INJECT_EVERY_CUT_S} if cut == "inject_every" else
                 {"gains": GAINS_CUT} if cut == "gains" else {"harness_every": HARNESS_EVERY_CUT_S})
        p["cuts"] = p["cuts"] + [cut]
        proj = projection(t, p)
        log(f"  projection after cut {cut}: {proj}")
    decision = "run" if proj["total_h"] <= STOP_HOURS else "stop"
    dump({"times": t, "plan": p, "projection": proj, "decision": decision}, "timing")
    log(f"  decision: {decision} (projected {proj['total_h']:.1f} h, cuts {p['cuts']})")
    if decision == "stop":
        raise SystemExit("projected run time above 20 h after all cuts: stop and ask")


# --------------------------------------------------------------------------- #
# One outer fold.
# --------------------------------------------------------------------------- #


def hits(obs, chain, result) -> tuple[int, int]:
    s = F.score_label_run(obs, chain, result.predictions)
    re = s[s.kind == "re_entry"]
    return int(re.correct.sum()), int(len(re))


def auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def calibration(y, p, bins=10) -> list:
    q = np.clip((np.asarray(p) * bins).astype(int), 0, bins - 1)
    return [(b / bins, float(np.mean(p[q == b])) if (q == b).any() else np.nan,
             float(np.mean(y[q == b])) if (q == b).any() else np.nan, int((q == b).sum())) for b in range(bins)]


def permutation_groups(model, X, y, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    base = auc(y, K.predict(model, X))
    out = {}
    for name, cols in GROUPS.items():
        Xp = X.copy()
        idx = [K.COL[c] for c in cols]
        perm = rng.permutation(len(X))
        Xp[:, idx] = X[perm][:, idx]
        out[name] = base - auc(y, K.predict(model, Xp))
    return out


def fold(k: int) -> None:
    from app.reid.data import load_match
    from app.reid.entries import build_entries

    p = plan()
    started = time.perf_counter()
    caches, rebuild = caches_all()
    blocks = F.final_blocks()
    train, test = splits.train_and_test(k)
    others = [j for j in range(splits.N_FOLDS) if j != k]
    real, injd, inner_rankers = {}, {}, {}
    # 1. data: cross-fitted replays of the training matches
    for j in others:
        train_j = [m for i in range(splits.N_FOLDS) if i not in (j, k) for m in splits.FOLDS[i]]
        tr = F.train_models(train_j, (42,), caches, rebuild, log=lambda *_: None)
        inner_rankers[j] = tr
        mj = margin_inner(k, j)
        for m in splits.FOLDS[j]:
            K.check_cross_fitted(m, train_j)
            t0 = time.perf_counter()
            match = load_match(m)
            built = build_entries(match)
            obs = F.observe(built)
            chain, result = K.run(obs, tr["models"][42], tr["setting"], blocks, K.Spec("anchored", mj), record=True)
            real[m] = K.real_rows(obs, chain)
            real[m]["hits"] = hits(obs, chain, result)
            h = harness_for(obs, built, match, tr["models"][42], tr["setting"], blocks)
            injd[m] = K.injected_rows(h, tr["models"][42], tr["setting"], blocks, mj, every_s=p["inject_every"])
            log(f"  fold {k} data: inner {j} match {m}: {len(real[m]['y'])} real rows "
                f"({100 * real[m]['y'].mean():.0f}% wrong), {len(injd[m]['y'])} injected rows "
                f"({time.perf_counter() - t0:.0f} s)")
            del built, obs, chain, h

    def stack(ms):
        K.check_training_matches(k, ms)
        Xr = np.vstack([real[m]["X"] for m in ms]); yr = np.concatenate([real[m]["y"] for m in ms])
        Xi = np.vstack([injd[m]["X"] for m in ms]); yi = np.concatenate([injd[m]["y"] for m in ms])
        return Xr, yr, Xi, yi
    # 2. nested tuning
    specs = grid(p)
    tune_hits = {s.name(): [0, 0] for s in specs}
    per_match = []
    inner_checkers = {}
    for j in others:
        ms = [m for i in others if i != j for m in splits.FOLDS[i]]
        inner_checkers[j] = K.fit_checker(*stack(ms), seed=42)
    for j in others:
        tr, mj = inner_rankers[j], margin_inner(k, j)
        for m in splits.FOLDS[j]:
            obs = F.observe(build_entries(load_match(m)))
            for s in specs:
                t0 = time.perf_counter()
                chain, result = K.run(obs, tr["models"][42], tr["setting"], blocks, with_margin(s, mj),
                                      checker=inner_checkers[j])
                h_, n_ = hits(obs, chain, result)
                tune_hits[s.name()][0] += h_
                tune_hits[s.name()][1] += n_
                per_match.append({"inner_fold": j, "match": m, "spec": s.name(), "hits": h_, "n": n_,
                                  "relabels": result.counters.get("checker_relabels", 0)
                                  + result.counters.get("anchor_relabels", 0)})
                log(f"  fold {k} tune: inner {j} match {m} {s.name()}: {100 * h_ / n_:.1f}% "
                    f"({time.perf_counter() - t0:.0f} s)")

    def best(mode):
        cands = [s for s in specs if s.mode == mode]
        return max(cands, key=lambda s: (tune_hits[s.name()][0], -cands.index(s)))
    best_c1, best_c2 = best("C1"), best("C2")
    c3_specs = [K.Spec(b.mode, b.margin, b.tau, b.gain, True) for b in (best_c1, best_c2)]
    for s in c3_specs:
        tune_hits[s.name()] = [0, 0]
    for j in others:
        tr, mj = inner_rankers[j], margin_inner(k, j)
        for m in splits.FOLDS[j]:
            obs = F.observe(build_entries(load_match(m)))
            for s in c3_specs:
                chain, result = K.run(obs, tr["models"][42], tr["setting"], blocks, with_margin(s, mj),
                                      checker=inner_checkers[j])
                h_, n_ = hits(obs, chain, result)
                tune_hits[s.name()][0] += h_
                tune_hits[s.name()][1] += n_
                per_match.append({"inner_fold": j, "match": m, "spec": s.name(), "hits": h_, "n": n_})
                log(f"  fold {k} tune: inner {j} match {m} {s.name()}: {100 * h_ / n_:.1f}%")
    best_c3 = max(c3_specs, key=lambda s: (tune_hits[s.name()][0], -c3_specs.index(s)))
    chosen = {"C1": best_c1, "C2": best_c2, "C3": best_c3}
    log(f"  fold {k}: chosen {[(v, s.name()) for v, s in chosen.items()]}")
    del inner_checkers, inner_rankers
    # 3. outer
    mk = margin_outer(k)
    Xr, yr, Xi, yi = stack([m for m in train])
    rankers = F.train_models(train, F.SEEDS, caches, rebuild, log=lambda *_: None)
    checkers = {s: K.fit_checker(Xr, yr, Xi, yi, seed=s) for s in F.SEEDS}
    real_only = K.fit_checker(Xr, yr, Xi[:0], yi[:0], seed=42)
    train_rows = {"real": int(len(yr)), "real_wrong": int(yr.sum()), "injected": int(len(yi)),
                  "injected_wrong": int(yi.sum())}
    del Xr, yr, Xi, yi
    runs, held_real, held_inj = [], [], []
    for m in test:
        match = load_match(m)
        built = build_entries(match)
        obs = F.observe(built)
        gks = gk_ids(match)
        for seed in F.SEEDS:
            ranker = rankers["models"][seed]
            for variant, spec in (("anchored", K.Spec("anchored", mk)),
                                  *[(v, with_margin(s, mk)) for v, s in chosen.items()]):
                t0 = time.perf_counter()
                rec = variant == "anchored"
                chain, result = K.run(obs, ranker, rankers["setting"], blocks, spec,
                                      checker=None if rec else checkers[seed], record=rec)
                summ = F.summary_of_run(obs, chain, result)
                lr = F.label_rows(obs, chain)
                wrong = lr[(lr.label >= 0) & (lr.label != lr.truth)]
                summ["wrong_rows"] = int(len(wrong))
                summ["wrong_rows_not_on_screen_at_kickoff"] = int((~wrong.truth.isin(set(obs.free.values()))).sum())
                runs.append({"match": m, "seed": seed, "variant": variant, "spec": spec.name(), **summ})
                log(f"  fold {k} match {m} seed {seed} {variant}: "
                    f"{100 * summ['metrics']['by_kind']['re_entry']['correct'] / summ['metrics']['by_kind']['re_entry']['n']:.1f}% "
                    f"({time.perf_counter() - t0:.0f} s)")
                if rec:
                    rows = K.real_rows(obs, chain)
                    pr = {s: K.predict(checkers[s], rows["X"]) for s in F.SEEDS} if seed == 42 else {
                        seed: K.predict(checkers[seed], rows["X"])}
                    entry = {"match": m, "seed": seed, "y": rows["y"], "p": pr}
                    if seed == 42:
                        entry.update({"X": rows["X"], "p_real_only": K.predict(real_only, rows["X"]),
                                      "meta": K.real_row_meta(obs, chain, rows, gks)})
                    held_real.append(entry)
        h = harness_for(obs, built, match, rankers["models"][42], rankers["setting"], blocks)
        inj = K.injected_rows(h, rankers["models"][42], rankers["setting"], blocks, mk, every_s=p["inject_every"])
        held_inj.append({"match": m, "y": inj["y"], "p": K.predict(checkers[42], inj["X"]),
                         "p_real_only": K.predict(real_only, inj["X"]), "meta": inj["meta"]})
        del built, obs
    # checker quality (seed 42 unless stated)
    y42 = np.concatenate([e["y"] for e in held_real if e["seed"] == 42])
    X42 = np.vstack([e["X"] for e in held_real if e["seed"] == 42])
    quality = {
        "auc_real_by_seed": {s: auc(np.concatenate([e["y"] for e in held_real if e["seed"] == s]),
                                    np.concatenate([e["p"][s] for e in held_real if e["seed"] == s]))
                             for s in F.SEEDS},
        "importance_gain": dict(zip(K.INPUTS, checkers[42].feature_importances_.tolist())),
        "importance_groups": permutation_groups(checkers[42], X42, y42),
    }
    out = {"fold": k, "plan": p, "margin": mk, "chosen": {v: s.name() for v, s in chosen.items()},
           "chosen_specs": chosen, "tune_hits": tune_hits, "tune_per_match": per_match, "runs": runs,
           "train_rows": train_rows,
           "held_real": [{kk: v for kk, v in e.items() if kk != "X"} for e in held_real],
           "held_inj": held_inj, "quality": quality,
           "harness_models": {"ranker": rankers["models"][42], "setting": rankers["setting"],
                              "checker": checkers[42]},
           "runtime_s": time.perf_counter() - started}
    dump(out, f"fold{k}")
    log(f"fold {k} done ({out['runtime_s'] / 60:.0f} min)")


# --------------------------------------------------------------------------- #
# Harness: 3812 (Zeyad's protocol) and all development matches.
# --------------------------------------------------------------------------- #

_CACHE: dict = {}


def _harness_of(m: int):
    if _CACHE.get("match") != m:
        from app.reid.data import load_match
        from app.reid.entries import build_entries

        _CACHE.clear()
        k = splits.fold_of(m)
        fk = load(f"fold{k}")
        hm = fk["harness_models"]
        match = load_match(m)
        built = build_entries(match)
        obs = F.observe(built)
        _CACHE.update({"match": m, "h": harness_for(obs, built, match, hm["ranker"], hm["setting"],
                                                     F.final_blocks()),
                       "checker": hm["checker"], "specs": fk["chosen_specs"], "margin": fk["margin"]})
    return _CACHE


def _job(args):
    m, system, cond, starts, seeds = args
    K.LEGACY_RECENT = True          # worker processes re-import the module: reproduce Stage 14 here too
    c = _harness_of(m)
    h = c["h"]
    if system == "anchored":
        spec = K.Spec("anchored", c["margin"])
    else:
        spec = with_margin(c["specs"][system], c["margin"])
    out = []
    for i, t in starts:
        for seed in (seeds if cond is not None else (0,)):
            r = h.run(t, i, cond, seed, c["margin"], spec=spec, checker=c["checker"])
            if r is not None:
                r.update({"system": system, "match": m})
                out.append(r)
    return out


def harness() -> None:
    from app.reid.data import load_match
    from app.reid.entries import build_entries

    p = plan()
    started = time.perf_counter()
    jobs = []
    # 3812, Zeyad's protocol (plain and re-anchoring: Stage 13's harness, same models and code path)
    obs = F.observe(build_entries(load_match(inject.MATCH)))
    h0 = inject.Harness(obs, build_entries(load_match(inject.MATCH)).players, {}, None, None, None)
    z_starts = list(enumerate(h0.starts()))
    for system in ("C1", "C2", "C3"):
        for cond in (*inject.CONDS, None):
            jobs += [("zeyad", inject.MATCH, system, cond, z_starts[i::PROCS], inject.SEEDS) for i in range(PROCS)]
    # all development matches: own outer-fold models, a start every 60 s (or 120 s), 1 seed
    for m in splits.DEV_MATCHES:
        o = F.observe(build_entries(load_match(m)))
        st = list(enumerate(K.injection_starts(o, p["harness_every"], inject.LEN_S + inject.HOLD_S)))
        for system in ("anchored", "C1", "C2", "C3"):
            for cond in (*inject.CONDS, None):
                jobs.append(("all", m, system, cond, st, (0,)))
    log(f"  harness: {len(jobs)} jobs")
    rows = {"zeyad": [], "all": []}
    with ProcessPoolExecutor(max_workers=PROCS) as pool:
        futures = [(kind, pool.submit(_job, (m, system, cond, st, seeds)))
                   for kind, m, system, cond, st, seeds in jobs]
        for n, (kind, fut) in enumerate(futures):
            rows[kind] += fut.result()
            if (n + 1) % 20 == 0:
                log(f"  harness job {n + 1}/{len(futures)} ({time.perf_counter() - started:.0f} s)")
    dump({"zeyad": pd.DataFrame(rows["zeyad"]), "all": pd.DataFrame(rows["all"]),
          "runtime_s": time.perf_counter() - started}, "harness")
    log(f"harness done ({(time.perf_counter() - started) / 60:.0f} min)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid checker", description=__doc__.split("\n")[0])
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--timing", action="store_true")
    g.add_argument("--fold", type=int, choices=range(splits.N_FOLDS))
    g.add_argument("--harness", action="store_true")
    g.add_argument("--combine", action="store_true")
    args = parser.parse_args(argv)
    K.LEGACY_RECENT = True          # reproduce the committed Stage 14 results (see checker.LEGACY_RECENT)
    if args.timing:
        timing()
    elif args.fold is not None:
        fold(args.fold)
    elif args.harness:
        harness()
    else:
        from app.reid.stage14_report import main as report_main

        report_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())

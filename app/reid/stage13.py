"""Phase 3, Stage 13: chained baseline of the final artificial intelligence only model (5 development folds).

Simple picture
--------------
For each outer fold k (the 5 Phase 2 folds):

1. **Margin tuning (nested, seed 42).** For each of the other 4 folds j, a model is
   trained on the remaining 3 folds and every match of fold j is replayed chained,
   plain and with Stage 7 team re-anchoring at margins 200, 100, 50, 25 m^2. The
   margin with the most correct re-entries over those replays is chosen ("off" =
   plain chained; ties go to the earlier grid value). The test fold is never used.
2. **Outer run.** The final model (Stage 11 setting) is trained on the 4 other folds
   with seeds 42, 43, 44. Each test match is replayed chained with own labels only,
   plain and with re-anchoring at the chosen margin. Also the true-history check
   (each decision judged with the true history), R1 (the Phase 1 artificial
   intelligence only model, plain) and R2 (report only: the same final model, seed
   42, in Phase 1's replay with true-identity inputs).

Statistics (fixed before any result, CLAUDE.md): paired bootstrap over whole matches
(primary; its p-values feed Holm), 5-minute blocks (secondary), McNemar (reported only).

    python -m app.reid chained-final --check          (12 matches: equivalence, free labels, leak shuffles)
    python -m app.reid chained-final --timing         (one 3812 replay, plain and re-anchored; the stop rule)
    python -m app.reid chained-final --fold K         (tuning + outer run of fold K)
    python -m app.reid chained-final --harness        (wrong-name harness on 3812, inject.py)
    python -m app.reid chained-final --combine        (statistics + reports/phase3.md)
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from dataclasses import replace as dc_replace

import numpy as np
import pandas as pd

from app.reid import chained_final as F
from app.reid import splits
from app.reid.chain_plus import ChainOptions, ChainPlus, OFF
from app.reid.kalman import KalmanParams

PHASE3_DIR = F.PHASE3_DIR
STAGE = "stage13"
STOP_HOURS = 12.0


def path(name: str):
    return PHASE3_DIR / f"{STAGE}_{name}.pkl"


def log(msg: str) -> None:
    print(msg, flush=True)


def dump(obj, name: str) -> None:
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    with open(path(name), "wb") as handle:
        pickle.dump(obj, handle)


def load(name: str):
    with open(path(name), "rb") as handle:
        return pickle.load(handle)


def margins() -> tuple:
    """The tuning grid: the full grid unless the timing run triggered the fixed fallback."""
    try:
        t = load("timing")
    except FileNotFoundError:
        raise SystemExit("run --timing first (the stop rule decides the grid)")
    return tuple(t["grid"])


def opts_for(margin: float) -> ChainOptions:
    return OFF if not math.isfinite(margin) else ChainOptions(anchor_margin=float(margin))


def caches_all():
    from app.reid.errors import build_caches

    splits.check_allowed(splits.DEV_MATCHES)
    splits.check_phase3_locked(splits.DEV_MATCHES)
    return build_caches(splits.DEV_MATCHES, log=lambda *_: None)


def replay(obs, model, setting, blocks, margin):
    chain = F.LabelChain(obs)
    result = chain.run_plus(F.label_cost_fn(model, setting, chain, blocks), opts_for(margin))
    return chain, result


def re_hits(obs, chain, result) -> tuple[int, int]:
    s = F.score_label_run(obs, chain, result.predictions)
    re = s[s.kind == "re_entry"]
    return int(re.correct.sum()), int(len(re))


# --------------------------------------------------------------------------- #
# Timing (stop rule).
# --------------------------------------------------------------------------- #


def timing() -> dict:
    caches, rebuild = caches_all()
    train, _ = splits.train_and_test(0)
    t0 = time.perf_counter()
    trained = F.train_models(train, (42,), caches, rebuild, log=lambda *_: None)
    fit_s = time.perf_counter() - t0
    obs = F.observe(rebuild(3812))
    blocks = F.final_blocks()
    out = {"fit_s": fit_s}
    for name, margin in (("plain", math.inf), ("anchored", 50.0)):
        t0 = time.perf_counter()
        replay(obs, trained["models"][42], trained["setting"], blocks, margin)
        out[f"{name}_s"] = time.perf_counter() - t0
        log(f"  3812 {name}: {out[f'{name}_s']:.0f} s")
    per = (out["plain_s"] + out["anchored_s"]) / 2
    entries_ratio = 1.0                       # 3812 is a typical match (about 4,500 decisions)

    def projection(grid):
        n_tune = sum(len(splits.DEV_MATCHES) - len(splits.FOLDS[k]) for k in range(splits.N_FOLDS)) * len(grid)
        n_outer = len(splits.DEV_MATCHES) * (len(F.SEEDS) * 2 + 1 + 2)
        replays = n_tune + n_outer
        cpu_h = replays * per * entries_ratio / 3600 + 5 * 6 * fit_s / 3600
        return {"replays": replays, "cpu_hours": cpu_h, "wall_hours_3_parallel_slowdown_2x": cpu_h * 2 / 3}

    full, fallback = projection(F.MARGINS), projection(F.FALLBACK_MARGINS)
    out.update(full=full, fallback=fallback)
    if full["wall_hours_3_parallel_slowdown_2x"] <= STOP_HOURS:
        out["grid"], out["decision"] = list(F.MARGINS), "full grid"
    elif fallback["wall_hours_3_parallel_slowdown_2x"] <= STOP_HOURS:
        out["grid"], out["decision"] = list(F.FALLBACK_MARGINS), "fallback grid (stop rule)"
    else:
        out["grid"], out["decision"] = None, "STOP: over 12 h even with the fallback grid"
    dump(out, "timing")
    log(json.dumps({k: v for k, v in out.items()}, indent=1, default=str))
    return out


# --------------------------------------------------------------------------- #
# One fold: tuning, then the outer run.
# --------------------------------------------------------------------------- #


def tune(k: int, caches, rebuild, blocks, grid) -> dict:
    hits = {m: 0 for m in grid}
    total = {m: 0 for m in grid}
    per_match = []
    others = [j for j in range(splits.N_FOLDS) if j != k]
    for j in others:
        train = [m for i in others if i != j for m in splits.FOLDS[i]]
        trained = F.train_models(train, (F.TUNE_SEED,), caches, rebuild, log=lambda *_: None)
        for m in splits.FOLDS[j]:
            obs = F.observe(rebuild(m))
            for margin in grid:
                t0 = time.perf_counter()
                chain, result = replay(obs, trained["models"][F.TUNE_SEED], trained["setting"], blocks, margin)
                h, n = re_hits(obs, chain, result)
                hits[margin] += h
                total[margin] += n
                per_match.append({"inner_fold": j, "match": m, "margin": margin, "hits": h, "n": n,
                                  "relabels": result.counters["anchor_relabels"]})
                log(f"  fold {k} tune: inner {j} match {m} margin {margin:g}: {100 * h / n:.1f}% "
                    f"({time.perf_counter() - t0:.0f} s)")
    best = max(grid, key=lambda m: (hits[m], -grid.index(m)))
    return {"grid": list(grid), "hits": hits, "total": total, "chosen": best, "per_match": per_match}


def true_history_check(k: int, trained: dict, caches, rebuild) -> dict:
    from app.reid import compare_models as cm

    _, test = splits.train_and_test(k)
    arr = cm.final_arrays(caches, rebuild, list(test), KalmanParams(), lambda *_: None)
    out = {}
    for seed, model in trained["models"].items():
        e, _, _ = cm.score("xgboost", model, trained["setting"], arr, F.FS, caches,
                           {"feature_set": F.FS, "variant": "final", "seed": seed, "test_data": "clean"})
        re = e[e.kind == "re_entry"]
        out[seed] = {"hits": int(re.correct.sum()), "n": int(len(re)), "entries": e}
    return out


def outer(k: int, chosen: float, caches, rebuild, blocks) -> dict:
    train, test = splits.train_and_test(k)
    trained = F.train_models(train, F.SEEDS, caches, rebuild, log=lambda *_: None)
    phase1 = F.train_phase1(train, caches)
    out = {"fold": k, "train": train, "test": test, "margin": chosen, "setting": trained["setting"],
           "inputs": trained["inputs"], "runs": [], "true_history": true_history_check(k, trained, caches, rebuild)}
    log(f"  fold {k}: true-history top-1 " + ", ".join(
        f"seed {s} {100 * v['hits'] / v['n']:.2f}%" for s, v in out["true_history"].items()))
    for m in test:
        built = rebuild(m)
        obs = F.observe(built)
        out.setdefault("observed", {})[m] = {"free_labels": len(obs.free), "continuations": len(obs.continuation_keys),
                                             "kinds": obs.score.kind.value_counts().to_dict(),
                                             "kickoff_app_equals_truth": bool(
                                                 (obs.score[obs.score.kind == "kickoff"].true_real_id.to_numpy()
                                                  == np.array([obs.free[kk] for kk in obs.score[
                                                      obs.score.kind == "kickoff"].key])).all())}
        settings = [(seed, "plain", math.inf) for seed in F.SEEDS] + [(seed, "anchored", chosen) for seed in F.SEEDS]
        for seed, name, margin in settings:
            t0 = time.perf_counter()
            chain, result = replay(obs, trained["models"][seed], trained["setting"], blocks, margin)
            summ = F.summary_of_run(obs, chain, result)
            out["runs"].append({"match": m, "model": "final", "seed": seed, "setting": name, "margin": margin, **summ})
            log(f"  fold {k} match {m} final seed {seed} {name}: {_top1(summ):.1f}% ({time.perf_counter() - t0:.0f} s)")
        t0 = time.perf_counter()
        chain = F.LabelChain(obs)
        result = chain.run_plus(F.phase1_cost_fn(phase1), OFF)
        summ = F.summary_of_run(obs, chain, result)
        out["runs"].append({"match": m, "model": "phase1", "seed": 42, "setting": "plain", "margin": math.inf, **summ})
        log(f"  fold {k} match {m} R1 phase1 plain: {_top1(summ):.1f}% ({time.perf_counter() - t0:.0f} s)")
        for name, margin in (("plain", math.inf), ("anchored", chosen)):
            t0 = time.perf_counter()
            chain = F.TruthChain(built, strict=True)
            result = chain.run_plus(F.truth_cost_fn(trained["models"][42], trained["setting"], built, blocks),
                                    opts_for(margin))
            summ = F.summary_of_truth_run(built, chain, result)
            out["runs"].append({"match": m, "model": "true_identity", "seed": 42, "setting": name,
                                "margin": margin, **summ})
            log(f"  fold {k} match {m} R2 true-identity {name}: {_top1(summ):.1f}% "
                f"({time.perf_counter() - t0:.0f} s)")
        del built, obs
    return out


def _top1(summ: dict) -> float:
    r = summ["metrics"]["by_kind"]["re_entry"]
    return 100.0 * r["correct"] / r["n"] if r["n"] else float("nan")


def fold(k: int) -> None:
    grid = margins()
    if grid is None:
        raise SystemExit("the timing run decided to stop; nothing is run")
    started = time.perf_counter()
    caches, rebuild = caches_all()
    blocks = F.final_blocks()
    t = tune(k, caches, rebuild, blocks, grid)
    log(f"  fold {k}: chosen margin {t['chosen']:g} (hits {t['hits']})")
    o = outer(k, t["chosen"], caches, rebuild, blocks)
    o["tuning"] = t
    o["runtime_s"] = time.perf_counter() - started
    dump(o, f"fold{k}")
    log(f"fold {k} done ({o['runtime_s'] / 60:.0f} min)")


# --------------------------------------------------------------------------- #
# Checks: equivalence on 12 matches, free labels, the two shuffle leak tests.
# --------------------------------------------------------------------------- #


def shuffle_identities(built, seed: int = 7):
    """Every row's true identity column replaced by a random permutation (players and entries)."""
    rng = np.random.default_rng(seed)
    p = built.players.copy()
    p["real_id"] = rng.permutation(p.real_id.to_numpy())
    e = built.entries.copy()
    e["true_real_id"] = rng.permutation(e.true_real_id.to_numpy())
    e["candidates"] = [tuple(rng.permutation(list(c))) for c in e.candidates]
    return dc_replace(built, players=p, entries=e)


def shuffle_person_links(built, seed: int = 11):
    """``player_slot`` replaced by a fresh random ID for every continuous in-view run (and every off-view run)."""
    p = built.players.sort_values(["player_slot", "frame_index"]).reset_index(drop=True)
    s = p.player_slot.to_numpy()
    f = p.frame_index.to_numpy()
    cam = p.in_synthetic_cam.to_numpy()
    new = np.r_[True, (s[1:] != s[:-1]) | (f[1:] != f[:-1] + 1) | (cam[1:] != cam[:-1])
                | (p.period.to_numpy()[1:] != p.period.to_numpy()[:-1])]
    run = np.cumsum(new) - 1
    ids = np.random.default_rng(seed).permutation(run.max() + 1) + 500
    p["player_slot"] = ids[run].astype(np.int64)
    return dc_replace(built, players=p)


def decisions_and_inputs(obs, model, setting, blocks, margin, last_frame=None):
    """Every decision (entry frame, display ID -> answer) and every input row, keyed without any internal key."""
    if last_frame is not None:
        obs = truncate(obs, last_frame)
    record: list = []
    chain = F.LabelChain(obs)
    result = chain.run_plus(F.label_cost_fn(model, setting, chain, blocks, record), opts_for(margin))
    e = obs.built.entries
    pred = result.predictions
    dec = pd.DataFrame({"frame": e.frame_index.reindex(pred.entry_index).to_numpy(),
                        "app": e.app_player_id.reindex(pred.entry_index).to_numpy(),
                        "answer": pred.predicted_real_id.to_numpy()}).sort_values(["frame", "app"])
    tab = pd.concat(record, ignore_index=True)
    tab["frame"] = e.frame_index.reindex(tab.entry_index).to_numpy()
    tab["app"] = e.app_player_id.reindex(tab.entry_index).to_numpy()
    X = np.vstack(tab._X.to_numpy())
    key = tab[["frame", "app", "candidate"]].reset_index(drop=True)
    order = np.lexsort((key.candidate, key.app, key.frame))
    app_of_key = obs.built.players.groupby("player_slot").app_player_id.first()
    events = sorted((int(f), int(app_of_key[int(chain.s_slot[i])]), int(chain.s_start[i]), int(lab))
                    for i, steps in enumerate(chain.timelines) for f, lab in steps)
    return dec.reset_index(drop=True), key.iloc[order].reset_index(drop=True), X[order], events


def truncate(obs, last_frame: int):
    """The observed view up to ``last_frame`` (tests: a short replay)."""
    b = obs.built
    p = b.players[b.players.frame_index <= last_frame].reset_index(drop=True)
    from app.reid.entries import InCameraHistory

    hist = InCameraHistory(p, b.clock)
    e = b.entries[b.entries.frame_index <= last_frame]
    nb = dc_replace(b, players=p, entries=e, history=hist)
    order = np.argsort(p.frame_index.to_numpy(), kind="stable")
    return dc_replace(obs, built=nb, frame_rows={"order": order, "frames": p.frame_index.to_numpy()[order]})


def leak_shuffles(built, model, setting, blocks, margin, last_frame=None) -> dict:
    base = decisions_and_inputs(F.observe(built), model, setting, blocks, margin, last_frame)
    out = {}
    for name, b2 in (("identities shuffled", shuffle_identities(built)),
                     ("person links shuffled", shuffle_person_links(built)),
                     ("display keys shuffled", None)):
        obs2 = F.observe(built, key_seed=3) if b2 is None else F.observe(b2)
        other = decisions_and_inputs(obs2, model, setting, blocks, margin, last_frame)
        out[name] = {
            "decisions_identical": bool(base[0].equals(other[0])),
            "input_keys_identical": bool(base[1].equals(other[1])),
            "inputs_identical": bool(base[2].shape == other[2].shape and np.array_equal(base[2], other[2],
                                                                                         equal_nan=True)),
            "label_timelines_identical": base[3] == other[3],
            "n_decisions": int(len(base[0])), "n_input_rows": int(len(base[1]))}
    return out


def r2_detects_leak(built, model, setting, blocks, last_frame) -> dict:
    """The true-identity version must CHANGE when identities are shuffled (the test can catch a leak)."""
    def run(b):
        b = dc_replace(b, entries=b.entries[b.entries.frame_index <= last_frame])     # decisions up to last_frame
        record = []
        fn = F.truth_cost_fn(model, setting, b, blocks)

        def rec(view):
            pairs, cost = fn(view)
            record.append(np.asarray(cost))
            return pairs, cost
        chain = F.TruthChain(b, strict=True)
        chain.run_plus(rec, OFF)
        return np.concatenate(record)
    a, b2 = run(built), run(shuffle_identities(built))
    return {"inputs_changed": bool(a.shape != b2.shape or not np.allclose(a, b2, equal_nan=True))}


def check() -> dict:
    from app.reid import compare_models as cm

    caches, rebuild = caches_all()
    blocks = F.final_blocks()
    out = {"equivalence": {}, "observed": {}}
    for m in splits.DEV_MATCHES:
        t0 = time.perf_counter()
        b = rebuild(m)
        obs = F.observe(b)
        a = cm.final_arrays(caches, rebuild, [m], KalmanParams(), lambda *_: None)[0]
        pairs = pd.DataFrame({"entry_index": a.entry_index, "candidate": a.candidate})
        out["equivalence"][m] = F.equivalence(obs, b, a.X[F.FS], pairs, blocks)
        kick = obs.score[obs.score.kind == "kickoff"]
        out["observed"][m] = {
            "free_labels": len(obs.free), "continuations": len(obs.continuation_keys),
            "kinds": obs.score.kind.value_counts().to_dict(),
            "kickoff_app_equals_truth": bool((kick.true_real_id.to_numpy()
                                              == np.array([obs.free[k] for k in kick.key])).all()),
            "phase1_free_labels": int((ChainPlus(b, strict=True).history.labels >= 0).sum())}
        log(f"  check {m}: unexplained {out['equivalence'][m]['unexplained_pairs']}, "
            f"free labels {len(obs.free)} (Phase 1 gave {out['observed'][m]['phase1_free_labels']}), "
            f"{time.perf_counter() - t0:.0f} s")
    train, _ = splits.train_and_test(0)
    trained = F.train_models(train, (42,), caches, rebuild, log=lambda *_: None)
    b = rebuild(3812)
    last = int(b.players.frame_index.min()) + 30 * 60 * 15          # first 15 minutes (a short replay)
    for name, margin in (("plain", math.inf), ("anchored", 50.0)):
        out[f"leak_{name}"] = leak_shuffles(b, trained["models"][42], trained["setting"], blocks, margin, last)
        log(f"  leak shuffles ({name}): {out[f'leak_{name}']}")
    out["r2_detects_leak"] = r2_detects_leak(b, trained["models"][42], trained["setting"], blocks, last)
    log(f"  true-identity version under the shuffle: {out['r2_detects_leak']}")
    dump(out, "check")
    return out


ORACLE_MISS_CAUSES = ("substitution overlap: number held correctly by the replaced player",
                      "number held by a wrongly labelled player", "number not held on screen", "empty list")


def oracle_miss_causes(obs) -> list[dict]:
    """Own-label oracle replay: why the true number was not a candidate (scoring only; after-the-fact truth)."""
    chain = F.LabelChain(obs)
    truth_stay = F.truth_of_stays(obs, chain.stays)
    sc = obs.score.set_index(["key", "start_frame"])
    base = F.oracle_cost_fn(obs, chain, F.final_blocks())
    out = []

    def cost_fn(view):
        e = view.entries
        for i, k, f, cands in zip(e.index, e.player_slot, e.frame_index, e.candidates):
            r = sc.loc[(int(k), int(f))]
            t = int(r.true_real_id)
            if t in cands:
                continue
            holders = [int(s) for s in chain.covering[i] if int(chain.history.labels[s]) == t]
            if not holders:
                cause = ORACLE_MISS_CAUSES[2]
            elif all(truth_stay[s] == t for s in holders):
                cause = ORACLE_MISS_CAUSES[0]
            else:
                cause = ORACLE_MISS_CAUSES[1]
            out.append({"kind": r.kind, "cause": cause, "frame": int(f)})
        return base(view)
    chain.run_plus(cost_fn, OFF)
    kind = dict(zip(obs.built.entries.index, [sc.loc[(int(k), int(f))].kind for k, f in zip(
        obs.built.entries.player_slot, obs.built.entries.frame_index)]))
    out += [{"kind": kind[r["entry_index"]], "cause": ORACLE_MISS_CAUSES[3], "frame": r["frame"]}
            for r in getattr(chain, "empty_log", [])]
    return out


def oracle_misses() -> None:
    _, rebuild = caches_all()
    out = {}
    for m in splits.DEV_MATCHES:
        out[m] = oracle_miss_causes(F.observe(rebuild(m)))
        log(f"  oracle misses {m}: {len(out[m])}")
    dump(out, "oracle_misses")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid chained-final", description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--timing", action="store_true")
    group.add_argument("--fold", type=int, choices=range(splits.N_FOLDS))
    group.add_argument("--harness", action="store_true")
    group.add_argument("--combine", action="store_true")
    group.add_argument("--oracle-misses", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        check()
    elif args.oracle_misses:
        oracle_misses()
    elif args.timing:
        timing()
    elif args.fold is not None:
        fold(args.fold)
    elif args.harness:
        from app.reid.inject import main as harness_main

        harness_main()
    else:
        from app.reid.stage13_report import main as report_main

        report_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())

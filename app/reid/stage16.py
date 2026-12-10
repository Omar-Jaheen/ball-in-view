"""Phase 3, Stage 16: deferred decisions on top of (b) re-anchoring to roster zones. See CLAUDE.md.

``python -m app.reid defer16 --timing | --tune K J | --outer K | --combine``

Simple picture
--------------
* 36 development matches (24 + the 12 Stage 15b matches), regulation time, folds by the existing rule.
* Baseline: (b) re-anchoring to roster zones, margin 100 and w = 1 fixed (Stage 15 / 15b).
* Deferred decisions (``defer.py``): when the ranker's lead is below tau, keep the top K names, look again every
  0.5 s with the new frames, decide within D seconds. Grid: off + K {2, 3} x tau {0.2, 0.4} x D {3, 10} s,
  tuned nested on chained top-1 (seed 42) with a guard: a setting may be chosen only if its pooled frame
  accuracy on the inner validation matches is not lower than off's.
* Zones and rankers from each fold's training matches only.

Jobs: ``--timing`` (stop rule), ``--tune K J`` (inner fold J of outer fold K: zones, ranker seed 42, every grid
setting on fold J), ``--outer K`` (chosen setting vs off, seeds 42/43/44; entry-frame inputs report-only check),
``--combine`` (report).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd

from app.reid import chained_final as F
from app.reid import defer as DF
from app.reid import new15b, splits, stage14b
from app.reid import stage15 as S
from app.reid.stage13 import log

PHASE3_DIR = F.PHASE3_DIR
DEV36: tuple[int, ...] = tuple(sorted(set(S.DEV24) | set(new15b.picked())))
FOLDS36 = splits.folds_by_rule(DEV36)
N = len(FOLDS36)
MARGIN = 100.0                       # fixed (Stage 15: 5 of 5 folds; confirmed in Stage 15b)
W = 1.0                              # fixed (Stage 15: 5 of 5 folds; confirmed in Stage 15b)
OFF = ("off",)
FULL_GRID = {"K": (2, 3), "tau": (0.2, 0.4), "D": (3.0, 10.0)}
STEP1_GRID = {"K": (2, 3), "tau": (0.3,), "D": (3.0, 10.0)}
STEP2_GRID = {"K": (2, 3), "tau": (0.3,), "D": (5.0,)}
STOP_HOURS = 20.0
WORKERS = 4


def path(name):
    return PHASE3_DIR / f"stage16_{name}.pkl"


def dump(obj, name):
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    with open(path(name), "wb") as handle:
        pickle.dump(obj, handle)


def load(name):
    with open(path(name), "rb") as handle:
        return pickle.load(handle)


def outer_split(k: int):
    return [m for i in range(N) if i != k for m in FOLDS36[i]], list(FOLDS36[k])


def inner_split(k: int, j: int):
    return [m for i in range(N) if i not in (k, j) for m in FOLDS36[i]], list(FOLDS36[j])


def check_ids(ids) -> None:
    splits.check_phase3_locked(ids)
    bad = sorted(set(int(m) for m in ids) - set(DEV36))
    if bad:
        raise ValueError(f"{bad} are not Stage 16 development matches")


# --------------------------------------------------------------------------- #
# Settings.
# --------------------------------------------------------------------------- #


def settings(g: dict) -> list[tuple]:
    """("off",) first, then (K, tau, D) in 'less waiting' order: shorter D, smaller tau, smaller K."""
    grid = [(k, t, d) for d in g["D"] for t in g["tau"] for k in g["K"]]
    return [OFF] + sorted(grid, key=lambda s: (s[2], s[1], s[0]))


def name_of(s: tuple) -> str:
    return "off" if s == OFF else f"K={s[0]}, tau={s[1]:g}, D={s[2]:g} s"


def grid() -> dict:
    try:
        t = load("timing")
    except FileNotFoundError:
        raise SystemExit("run --timing first (the stop rule decides the grid)")
    if t["decision"].startswith("STOP"):
        raise SystemExit("the timing run decided to stop; nothing is run")
    return t["grid"]


def choose(rows: pd.DataFrame, order: list[tuple]) -> dict:
    """Guarded choice: settings whose pooled frame accuracy is not lower than off's on the same matches; among
    those the most chained top-1 hits; ties -> the earlier setting in ``order`` (less waiting)."""
    names = [name_of(s) for s in order]
    key = rows.setting.map(name_of)
    pooled = rows.groupby(key)[["hits", "n", "right_rows", "rows"]].sum().reindex(names)
    fa = pooled.right_rows / pooled.rows
    off = fa["off"]
    allowed = [s for s in order if s == OFF or fa[name_of(s)] >= off]
    excluded = [s for s in order if s not in allowed]
    best = max(allowed, key=lambda s: (int(pooled.hits[name_of(s)]), -order.index(s)))
    return {"chosen": best, "allowed": allowed, "excluded": excluded,
            "table": pooled.assign(frame_accuracy=100 * fa, top1=100 * pooled.hits / pooled.n)}


# --------------------------------------------------------------------------- #
# Data (36 matches) and models.
# --------------------------------------------------------------------------- #


class Data(S.Data):
    def rebuild(self, m):
        check_ids([m])
        return stage14b.build(int(m))[1]

    def zones(self, ids):
        check_ids(ids)
        from app.reid import lineup as L

        return L.fit_zones(pd.concat([self.samples(m) for m in ids], ignore_index=True))


def train(D: Data, ids, seeds) -> dict:
    from app.reid import compare_models as cm
    from app.reid.final_test import final_settings, fit

    check_ids(ids)
    s = final_settings()[("xgboost", F.FS)]
    X, y, qid = cm.stack(S.arrays(D, ids, None), F.FS)
    return {"setting": s, "models": {seed: fit("xgboost", X, y, qid, s, seed) for seed in seeds},
            "inputs": int(X.shape[1]), "zones": None}


def fit_fold(D: Data, ids, seeds) -> dict:
    zones = D.zones(ids)
    tr = train(D, ids, seeds)
    tr["anchor_zones"] = zones
    return tr


# --------------------------------------------------------------------------- #
# One replay.
# --------------------------------------------------------------------------- #


def replay(obs, lineup, trained, seed, blocks, setting: tuple, updated: bool = True, record=None):
    if setting == OFF:
        chain = DF.DeferChain(obs, lineup, trained["anchor_zones"], W)
    else:
        k, tau, d = setting
        chain = DF.DeferChain(obs, lineup, trained["anchor_zones"], W, k=k, tau=tau, d_s=d, updated=updated)
    cost = F.label_cost_fn(trained["models"][seed], trained["setting"], chain, blocks, record)
    return chain, chain.run_plus(cost, chain.options(MARGIN))


def hits_rows(obs, chain, result) -> dict:
    s = F.score_label_run(obs, chain, result.predictions)
    re = s[s.kind == "re_entry"]
    lr = F.label_rows(obs, chain)
    return {"hits": int(re.correct.sum()), "n": int(len(re)), "right_rows": int((lr.label == lr.truth).sum()),
            "rows": int(len(lr))}


def summarise(obs, chain, result, arm, seed, m, setting, updated=True) -> dict:
    out = S.summarise(obs, chain, result, arm, seed, m,
                      {"setting": setting, "updated": updated, "margin": MARGIN, "w": W})
    out["decisions"] = DF.decisions(result)
    out["crossed"] = len(chain.crossed)
    return out


# --------------------------------------------------------------------------- #
# Timing and the stop rule.
# --------------------------------------------------------------------------- #


def timing() -> dict:
    D = Data()
    blocks = F.final_blocks()
    train_ids, val = inner_split(0, 1)
    t0 = time.perf_counter()
    tr = fit_fold(D, train_ids, (F.TUNE_SEED,))
    fit_s = time.perf_counter() - t0
    m = val[0]
    built = D.rebuild(m)
    obs = F.observe(built)
    lu = D.lineup(m, built)
    out = {"fit_s": fit_s, "match": m}
    for label, s in (("off", OFF), ("light", (2, 0.2, 3.0)), ("heavy", (3, 0.4, 10.0))):
        t1 = time.perf_counter()
        chain, result = replay(obs, lu, tr, F.TUNE_SEED, blocks, s)
        r = hits_rows(obs, chain, result)
        out[f"{label}_s"] = time.perf_counter() - t1
        log(f"  16 timing {m} {name_of(s)}: {100 * r['hits'] / r['n']:.1f}%, frame accuracy "
            f"{100 * r['right_rows'] / r['rows']:.1f}% ({out[f'{label}_s']:.0f} s)")
    import resource

    out["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    per_defer = (out["light_s"] + out["heavy_s"]) / 2

    def projection(g):
        n_set = len(settings(g)) - 1
        inner = len(DEV36) * (N - 1)                                   # each match validates in N-1 outer folds
        replay_s = inner * (out["off_s"] + n_set * per_defer) \
            + len(DEV36) * 3 * (out["off_s"] + per_defer) + len(DEV36) * per_defer   # outer + report-only check
        fits = N * (N - 1) * fit_s + N * fit_s * 2                    # inner 1 seed; outer 3 seeds (~2x one fit)
        cpu_h = (replay_s + fits) / 3600
        return {"replays": inner * (n_set + 1) + len(DEV36) * 7, "cpu_hours": cpu_h,
                "wall_hours": cpu_h * 1.5 / WORKERS}

    out["projections"], out["decision"], out["grid"] = {}, "STOP: over 20 h even with all stop-rule steps", None
    for label, g in (("full", FULL_GRID), ("1: tau grid {0.3}", STEP1_GRID), ("2: + D grid {5}", STEP2_GRID)):
        p = projection(g)
        out["projections"][label] = p
        if p["wall_hours"] <= STOP_HOURS:
            out["decision"], out["grid"] = label, {k: list(v) for k, v in g.items()}
            break
    dump(out, "timing")
    log(json.dumps(out, indent=1, default=str))
    return out


# --------------------------------------------------------------------------- #
# Inner tuning and the outer run.
# --------------------------------------------------------------------------- #


def tune(k: int, j: int) -> None:
    g = grid()
    D = Data()
    blocks = F.final_blocks()
    train_ids, val = inner_split(k, j)
    started = time.perf_counter()
    tr = fit_fold(D, train_ids, (F.TUNE_SEED,))
    rows = []
    for m in val:
        built = D.rebuild(m)
        obs = F.observe(built)
        lu = D.lineup(m, built)
        for s in settings(g):
            t0 = time.perf_counter()
            chain, result = replay(obs, lu, tr, F.TUNE_SEED, blocks, s)
            r = hits_rows(obs, chain, result)
            rows.append({"outer": k, "inner": j, "match": m, "setting": s, **r})
            log(f"  16 tune {k}/{j} {m} {name_of(s)}: {100 * r['hits'] / r['n']:.1f}%, frame accuracy "
                f"{100 * r['right_rows'] / r['rows']:.1f}% ({time.perf_counter() - t0:.0f} s)")
    dump({"rows": rows, "train": train_ids, "val": val, "runtime_s": time.perf_counter() - started}, f"tune_{k}_{j}")


def chosen(k: int) -> dict:
    g = grid()
    rows = pd.concat([pd.DataFrame(load(f"tune_{k}_{j}")["rows"]) for j in range(N) if j != k], ignore_index=True)
    return choose(rows, settings(g))


def outer(k: int) -> None:
    ch = chosen(k)
    s = ch["chosen"]
    D = Data()
    blocks = F.final_blocks()
    train_ids, test = outer_split(k)
    started = time.perf_counter()
    tr = fit_fold(D, train_ids, F.SEEDS)
    th = S.true_history(D, tr, test)
    log(f"  16 outer {k}: chosen {name_of(s)}; excluded by the guard: {[name_of(x) for x in ch['excluded']]}")
    runs, lineups = [], {}
    for m in test:
        built = D.rebuild(m)
        obs = F.observe(built)
        lu = D.lineup(m, built)
        lineups[m] = {"attack_how": lu.attack_how}
        for seed in F.SEEDS:
            arms = [("off", OFF, True)] + ([("defer", s, True)] if s != OFF else [])
            if seed == F.TUNE_SEED and s != OFF:
                arms.append(("entry_inputs", s, False))               # report only: no new frames
            for arm, setting, upd in arms:
                t0 = time.perf_counter()
                chain, result = replay(obs, lu, tr, seed, blocks, setting, upd)
                runs.append(summarise(obs, chain, result, arm, seed, m, setting, upd))
                r = runs[-1]["metrics"]["by_kind"]["re_entry"]
                log(f"  16 outer {k} {m} seed {seed} {arm}: {100 * r['correct'] / r['n']:.1f}% "
                    f"({time.perf_counter() - t0:.0f} s)")
            if s == OFF:                                               # the fold chose off: Stage 16 = (b)
                runs.append(dict(runs[-1], variant="defer"))
        del built, obs
    dump({"fold": k, "train": train_ids, "test": test, "chosen": s, "choice": ch, "true_history": th,
          "runs": runs, "lineups": lineups, "runtime_s": time.perf_counter() - started}, f"outer{k}")
    log(f"16 outer {k} done ({(time.perf_counter() - started) / 60:.0f} min)")


def combine() -> int:
    from app.reid import stage13_report

    return stage13_report.main()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.reid defer16")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--timing", action="store_true")
    g.add_argument("--tune", nargs=2, type=int)
    g.add_argument("--outer", type=int)
    g.add_argument("--combine", action="store_true")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if a.timing:
        timing()
    elif a.tune:
        tune(*a.tune)
    elif a.outer is not None:
        outer(a.outer)
    else:
        return combine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 3, Stage 17: steadier re-anchoring on top of (b) re-anchoring to roster zones. See CLAUDE.md.

``python -m app.reid steady17 --timing | --tune K J | --outer K | --combine``

Simple picture
--------------
* 36 development matches, Stage 16 folds, zones and rankers from each fold's training matches only.
* Baseline: (b) re-anchoring to roster zones, margin 100 and w = 1 fixed.
* Steadier re-anchoring (``steady.py``): position window W {3, 15} s x patience P {1, 3} checks x protect confident
  names L {off, 0.5}; (3 s, 1, off) = (b). Tuned nested on chained top-1 (seed 42) with the Stage 16 guard (pooled
  frame accuracy on the inner validation matches not lower than (b)'s).
* Outer: chosen setting vs (b), seeds 42/43/44; seed 42 also stores the error breakdown of both arms.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time

import pandas as pd

from app.reid import chained_final as F
from app.reid import errors16 as E
from app.reid import stage15 as S
from app.reid import stage16 as G
from app.reid import steady as SD
from app.reid.stage13 import log

PHASE3_DIR = F.PHASE3_DIR
N = G.N
MARGIN, W = G.MARGIN, G.W
BASE = SD.BASE
FULL_GRID = {"W": (3.0, 15.0), "P": (1, 3), "L": (None, 0.5)}
STEP1_GRID = {"W": (3.0,), "P": (1, 3), "L": (None, 0.5)}
STEP2_GRID = {"W": (3.0,), "P": (1, 3), "L": (None,)}
STOP_HOURS = 20.0
WORKERS = 3                          # memory: ~4.2 GB per job, 17 GB machine
KNOB_RANK = {"L": 0, "P": 1, "W": 2}


def path(name):
    return PHASE3_DIR / f"stage17_{name}.pkl"


def dump(obj, name):
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    with open(path(name), "wb") as handle:
        pickle.dump(obj, handle)


def load(name):
    with open(path(name), "rb") as handle:
        return pickle.load(handle)


# --------------------------------------------------------------------------- #
# Settings.
# --------------------------------------------------------------------------- #


def changed(s: tuple) -> list[str]:
    return [k for k, a, b in zip("WPL", s, BASE) if a != b]


def settings(g: dict) -> list[tuple]:
    """(b) first, then closest to (b): fewer changed knobs, then L before P before W."""
    grid = [(w, p, l) for w in g["W"] for p in g["P"] for l in g["L"]]
    return sorted(grid, key=lambda s: (len(changed(s)), sorted(KNOB_RANK[k] for k in changed(s))))


def name_of(s: tuple) -> str:
    if tuple(s) == BASE:
        return "(b)"
    return f"W={s[0]:g} s, P={s[1]}, L=" + ("off" if s[2] is None else f"{s[2]:g}")


def grid() -> dict:
    try:
        t = load("timing")
    except FileNotFoundError:
        raise SystemExit("run --timing first (the stop rule decides the grid)")
    if t["decision"].startswith("STOP"):
        raise SystemExit("the timing run decided to stop; nothing is run")
    return {k: tuple(v) for k, v in t["grid"].items()}


def choose(rows: pd.DataFrame, order: list[tuple]) -> dict:
    """Stage 16 guard: settings whose pooled frame accuracy is not lower than (b)'s on the same matches; among those
    the most chained top-1 hits; ties -> the earlier setting in ``order`` (closest to (b))."""
    names = [name_of(s) for s in order]
    key = rows.setting.map(name_of)
    pooled = rows.groupby(key)[["hits", "n", "right_rows", "rows"]].sum().reindex(names)
    fa = pooled.right_rows / pooled.rows
    base = fa[name_of(BASE)]
    allowed = [s for s in order if s == BASE or fa[name_of(s)] >= base]
    excluded = [s for s in order if s not in allowed]
    best = max(allowed, key=lambda s: (int(pooled.hits[name_of(s)]), -order.index(s)))
    return {"chosen": best, "allowed": allowed, "excluded": excluded,
            "table": pooled.assign(frame_accuracy=100 * fa, top1=100 * pooled.hits / pooled.n)}


# --------------------------------------------------------------------------- #
# One replay.
# --------------------------------------------------------------------------- #


def replay(obs, lineup, trained, seed, blocks, setting: tuple, record=None):
    w_s, p, l = setting
    chain = SD.SteadyChain(obs, lineup, trained["anchor_zones"], W, window_s=w_s, patience=p, protect=l)
    cost = F.label_cost_fn(trained["models"][seed], trained["setting"], chain, blocks, record)
    return chain, chain.run_plus(cost, chain.options(MARGIN))


def summarise(obs, chain, result, arm, seed, m, setting, breakdown=False) -> dict:
    out = S.summarise(obs, chain, result, arm, seed, m, {"setting": setting, "margin": MARGIN, "w": W})
    pr = chain.proposals
    out["steady"] = {"proposals": len(pr), "applied": sum(x["applied"] for x in pr),
                     "protected": len(chain.protected), "guarded_checks": chain.guarded_checks}
    if breakdown:
        out["breakdown"] = E.compact(m, E.rows_of(obs, chain), chain.anchor_log)
    return out


# --------------------------------------------------------------------------- #
# Timing and the stop rule.
# --------------------------------------------------------------------------- #


def timing() -> dict:
    D = G.Data()
    blocks = F.final_blocks()
    train_ids, val = G.inner_split(0, 1)
    t0 = time.perf_counter()
    tr = G.fit_fold(D, train_ids, (F.TUNE_SEED,))
    fit_s = time.perf_counter() - t0
    m = val[0]
    built = D.rebuild(m)
    obs = F.observe(built)
    lu = D.lineup(m, built)
    out = {"fit_s": fit_s, "match": m}
    for label, s in (("base", BASE), ("light", (3.0, 1, 0.5)), ("heavy", (15.0, 3, 0.5))):
        t1 = time.perf_counter()
        chain, result = replay(obs, lu, tr, F.TUNE_SEED, blocks, s)
        r = G.hits_rows(obs, chain, result)
        out[f"{label}_s"] = time.perf_counter() - t1
        log(f"  17 timing {m} {name_of(s)}: {100 * r['hits'] / r['n']:.1f}%, frame accuracy "
            f"{100 * r['right_rows'] / r['rows']:.1f}% ({out[f'{label}_s']:.0f} s)")
    t1 = time.perf_counter()
    chain, result = replay(obs, lu, tr, F.TUNE_SEED, blocks, BASE)
    E.compact(m, E.rows_of(obs, chain), chain.anchor_log)
    out["breakdown_s"] = time.perf_counter() - t1 - out["base_s"]
    import resource

    out["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    per = (out["base_s"] + out["light_s"] + out["heavy_s"]) / 3

    def projection(g):
        n_set = len(settings(g))
        inner = len(G.DEV36) * (N - 1)                                 # each match validates in N-1 outer folds
        replay_s = inner * n_set * per + len(G.DEV36) * (6 * per + 2 * max(out["breakdown_s"], 0))
        fits = N * (N - 1) * fit_s + N * fit_s * 2                    # inner 1 seed; outer 3 seeds (~2x one fit)
        cpu_h = (replay_s + fits) / 3600
        return {"replays": inner * n_set + len(G.DEV36) * 6, "cpu_hours": cpu_h, "wall_hours": cpu_h * 1.5 / WORKERS}

    out["projections"], out["decision"], out["grid"] = {}, "STOP: over 20 h even with all stop-rule steps", None
    for label, g in (("full", FULL_GRID), ("1: W grid {3}", STEP1_GRID), ("2: + L grid {off}", STEP2_GRID)):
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
    D = G.Data()
    blocks = F.final_blocks()
    train_ids, val = G.inner_split(k, j)
    started = time.perf_counter()
    tr = G.fit_fold(D, train_ids, (F.TUNE_SEED,))
    rows = []
    for m in val:
        built = D.rebuild(m)
        obs = F.observe(built)
        lu = D.lineup(m, built)
        for s in settings(g):
            t0 = time.perf_counter()
            chain, result = replay(obs, lu, tr, F.TUNE_SEED, blocks, s)
            r = G.hits_rows(obs, chain, result)
            rows.append({"outer": k, "inner": j, "match": m, "setting": s, **r})
            log(f"  17 tune {k}/{j} {m} {name_of(s)}: {100 * r['hits'] / r['n']:.1f}%, frame accuracy "
                f"{100 * r['right_rows'] / r['rows']:.1f}% ({time.perf_counter() - t0:.0f} s)")
        del built, obs
    dump({"rows": rows, "train": train_ids, "val": val, "runtime_s": time.perf_counter() - started}, f"tune_{k}_{j}")


def chosen(k: int) -> dict:
    g = grid()
    rows = pd.concat([pd.DataFrame(load(f"tune_{k}_{j}")["rows"]) for j in range(N) if j != k], ignore_index=True)
    return choose(rows, settings(g))


def outer(k: int) -> None:
    ch = chosen(k)
    s = ch["chosen"]
    D = G.Data()
    blocks = F.final_blocks()
    train_ids, test = G.outer_split(k)
    started = time.perf_counter()
    tr = G.fit_fold(D, train_ids, F.SEEDS)
    th = S.true_history(D, tr, test)
    log(f"  17 outer {k}: chosen {name_of(s)}; excluded by the guard: {[name_of(x) for x in ch['excluded']]}")
    runs = []
    for m in test:
        built = D.rebuild(m)
        obs = F.observe(built)
        lu = D.lineup(m, built)
        for seed in F.SEEDS:
            arms = [("b", BASE)] + ([("steady", s)] if s != BASE else [])
            for arm, setting in arms:
                t0 = time.perf_counter()
                chain, result = replay(obs, lu, tr, seed, blocks, setting)
                runs.append(summarise(obs, chain, result, arm, seed, m, setting, breakdown=seed == F.TUNE_SEED))
                r = runs[-1]["metrics"]["by_kind"]["re_entry"]
                log(f"  17 outer {k} {m} seed {seed} {arm}: {100 * r['correct'] / r['n']:.1f}% "
                    f"({time.perf_counter() - t0:.0f} s)")
                del chain, result
            if s == BASE:                                              # the fold chose (b): Stage 17 = (b)
                runs.append(dict(runs[-1], variant="steady"))
        del built, obs
    dump({"fold": k, "train": train_ids, "test": test, "chosen": s, "choice": ch, "true_history": th,
          "runs": runs, "runtime_s": time.perf_counter() - started}, f"outer{k}")
    log(f"17 outer {k} done ({(time.perf_counter() - started) / 60:.0f} min)")


def combine() -> int:
    from app.reid import stage13_report

    return stage13_report.main()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.reid steady17")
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

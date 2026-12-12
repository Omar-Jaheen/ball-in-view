"""Phase 3, Stage 15: line-up roles (roster position groups) in the ranker and in re-anchoring. See CLAUDE.md.

``python -m app.reid lineup15 --timing | --tune-a K J | --tune-b K J | --outer K | --combine``

Simple picture
--------------
* 24 development matches (the 12 Phase 3 development matches + the 12 Stage 14b matches), regulation time
  only, folds by the existing rule (sorted IDs, position mod 5).
* Baseline: Stage 13 team re-anchoring, margin tuned nested (grid plain, 200, 100, 50, 25 m^2; seed 42).
* (a) ranker + line-up inputs (retrained with the final AI only settings, not re-tuned); (b) re-anchoring with
  zone targets, weight w tuned nested in {0.25, 0.5, 1}; (c) both, w tuned again with the (a) ranker. Every
  variant uses the fold's baseline margin.
* Zones are fitted on the training matches of each (outer or inner) fold only.

Jobs: ``--tune-a K J`` (inner fold J of outer fold K: zones, both rankers, baseline margin grid);
``--tune-b K J`` (same models: w grid for b and c at fold K's chosen margin); ``--outer K`` (3 seeds, 4 arms,
true-history); ``--combine`` (report).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time

import numpy as np
import pandas as pd

from app.reid import chained_final as F
from app.reid import lineup as L
from app.reid import splits, stage14b
from app.reid.kalman import KalmanParams
from app.reid.stage13 import log, opts_for

PHASE3_DIR = F.PHASE3_DIR
DEV24: tuple[int, ...] = tuple(sorted(set(splits.DEV_MATCHES) | set(stage14b.new_matches())))
FOLDS24 = splits.folds_by_rule(DEV24)
N = len(FOLDS24)
MARGINS = tuple(F.MARGINS)                 # inf (plain), 200, 100, 50, 25 (as Stage 13)
FALLBACK_MARGINS = tuple(F.FALLBACK_MARGINS)
STOP_HOURS = 20.0
WORKERS = 4
ARMS = ("anchored", "a", "b", "c")


def path(name):
    return PHASE3_DIR / f"stage15_{name}.pkl"


def dump(obj, name):
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    with open(path(name), "wb") as handle:
        pickle.dump(obj, handle)


def load(name):
    with open(path(name), "rb") as handle:
        return pickle.load(handle)


def outer_split(k: int):
    return [m for i in range(N) if i != k for m in FOLDS24[i]], list(FOLDS24[k])


def inner_split(k: int, j: int):
    return [m for i in range(N) if i not in (k, j) for m in FOLDS24[i]], list(FOLDS24[j])


def check_ids(ids) -> None:
    splits.check_phase3_locked(ids)
    bad = sorted(set(int(m) for m in ids) - set(DEV24))
    if bad:
        raise ValueError(f"{bad} are not Stage 15 development matches")


def grid() -> dict:
    try:
        t = load("timing")
    except FileNotFoundError:
        raise SystemExit("run --timing first (the stop rule decides the grids)")
    if t["decision"].startswith("STOP"):
        raise SystemExit("the timing run decided to stop; nothing is run")
    return t["grids"]


# --------------------------------------------------------------------------- #
# Per-process data (regulation time; nothing from Event Data reaches an input).
# --------------------------------------------------------------------------- #


class Data:
    def __init__(self):
        self._cache, self._lineup, self._roster, self._samples, self._tm = {}, {}, {}, {}, {}

    def rebuild(self, m):
        check_ids([m])
        return stage14b.build(int(m))[1]

    def cache(self, m):
        from app.reid.errors import cache_from_built

        if m not in self._cache:
            self._cache[m] = cache_from_built(self.rebuild(m))
        return self._cache[m]

    def roster(self, m):
        if m not in self._roster:
            self._roster[m] = L.read_roster(m)
        return self._roster[m]

    def lineup(self, m, built=None):
        if m not in self._lineup:
            self._lineup[m] = L.lineup_for(m, built if built is not None else self.rebuild(m), self.roster(m))
        return self._lineup[m]

    def samples(self, m):
        if m not in self._samples:
            built = self.rebuild(m)
            self._samples[m] = L.zone_samples(m, built, self.lineup(m, built), L.own_tags(m, self.roster(m)))
        return self._samples[m]

    def zones(self, ids) -> L.Zones:
        check_ids(ids)
        return L.fit_zones(pd.concat([self.samples(m) for m in ids], ignore_index=True))

    def teammates(self, m, table):
        """Truth view (training / true-history): visible team-mates with their TRUE labels."""
        if m not in self._tm:
            built = self.rebuild(m)
            self._tm[m] = L.teammates(built, table, self.lineup(m, built))
        return self._tm[m]


def arrays(D: Data, ids, zones: L.Zones | None):
    from app.reid import compare_models as cm

    arr = cm.final_arrays({m: D.cache(m) for m in ids}, D.rebuild, list(ids), KalmanParams(), lambda *_: None)
    if zones is None:
        return arr
    out = []
    for a in arr:
        b = copy.copy(a)
        b.X = dict(a.X)
        extra = L.lineup_inputs(a.table, D.teammates(a.match_id, a.table), D.lineup(a.match_id), zones)
        b.X[F.FS] = np.hstack([a.X[F.FS], extra[L.LINEUP_INPUTS].to_numpy(np.float32)])
        out.append(b)
    return out


def train(D: Data, ids, seeds, zones: L.Zones | None) -> dict:
    from app.reid import compare_models as cm
    from app.reid.final_test import final_settings, fit

    check_ids(ids)
    s = final_settings()[("xgboost", F.FS)]
    X, y, qid = cm.stack(arrays(D, ids, zones), F.FS)
    return {"setting": s, "models": {seed: fit("xgboost", X, y, qid, s, seed) for seed in seeds},
            "inputs": int(X.shape[1]), "zones": zones}


def true_history(D: Data, trained: dict, ids) -> dict:
    from app.reid import compare_models as cm

    arr = arrays(D, ids, trained["zones"])
    out = {}
    for seed, model in trained["models"].items():
        e, _, _ = cm.score("xgboost", model, trained["setting"], arr, F.FS, {m: D.cache(m) for m in ids},
                           {"feature_set": F.FS, "variant": "s15", "seed": seed, "test_data": "clean"})
        out[seed] = {k: {"hits": int(e[e.kind == k].correct.sum()), "n": int((e.kind == k).sum())}
                     for k in ("re_entry", "sub_first", "first_entry")}
    return out


# --------------------------------------------------------------------------- #
# One replay.
# --------------------------------------------------------------------------- #


def replay(obs, lineup, trained, seed, blocks, margin, w=None, record=None):
    """Arm by ingredients: ``trained['zones']`` set -> (a) ranker; ``w`` set -> (b) zone re-anchoring."""
    if w is None or not math.isfinite(margin):
        chain = F.LabelChain(obs)
    else:
        chain = L.ZoneAnchorChain(obs, lineup, trained_zones(trained, w), w)
    model, setting = trained["models"][seed], trained["setting"]
    if trained.get("zones") is not None:
        cost = L.lineup_cost_fn(model, setting, chain, blocks, lineup, trained["zones"], record)
    else:
        cost = F.label_cost_fn(model, setting, chain, blocks, record)
    return chain, chain.run_plus(cost, opts_for(margin))


def trained_zones(trained, w):
    z = trained.get("zones") or trained.get("anchor_zones")
    if z is None:
        raise ValueError("zone re-anchoring needs zones")
    return z


def re_hits(obs, chain, result):
    s = F.score_label_run(obs, chain, result.predictions)
    re = s[s.kind == "re_entry"]
    return int(re.correct.sum()), int(len(re))


def first_minute(obs, chain) -> dict:
    """Labelled in-view rows in the first 60 s of each half: share with the right name (unknown = wrong)."""
    lr = F.label_rows(obs, chain)
    fr = obs.built.frames.set_index("frame_index").period
    per = fr.reindex(lr.frame.to_numpy()).to_numpy()
    out = {}
    for h in (1, 2):
        r = lr[per == h]
        if not len(r):
            continue
        t0 = float(r.play_time_s.min())
        r = r[r.play_time_s < t0 + 60.0]
        out[h] = {"rows": int(len(r)), "right": int((r.label == r.truth).sum())}
    return out


def summarise(obs, chain, result, arm, seed, m, extra=None) -> dict:
    summ = F.summary_of_run(obs, chain, result)
    lr = F.label_rows(obs, chain)
    wrong = lr[(lr.label >= 0) & (lr.label != lr.truth)]
    summ["wrong_rows"] = int(len(wrong))
    summ["wrong_rows_not_on_screen_at_kickoff"] = int((~wrong.truth.isin(set(obs.free.values()))).sum())
    summ["first_minute"] = first_minute(obs, chain)
    summ["zone_used"] = int(getattr(chain, "zone_used", 0))
    return {"match": m, "seed": seed, "variant": arm, **summ, **(extra or {})}


# --------------------------------------------------------------------------- #
# Timing and the stop rule.
# --------------------------------------------------------------------------- #


def timing() -> dict:
    D = Data()
    blocks = F.final_blocks()
    train_ids, val = inner_split(0, 1)
    t0 = time.perf_counter()
    zones = D.zones(train_ids)
    base = train(D, train_ids, (42,), None)
    a = train(D, train_ids, (42,), zones)
    base["anchor_zones"] = zones
    fit_s = time.perf_counter() - t0
    m = val[0]
    built = D.rebuild(m)
    obs = F.observe(built)
    lu = D.lineup(m, built)
    out = {"fit_s": fit_s, "match": m}
    for name, tr, w in (("anchored", base, None), ("a", a, None), ("b", base, 0.5), ("c", a, 0.5)):
        t1 = time.perf_counter()
        chain, result = replay(obs, lu, tr, 42, blocks, 50.0, w)
        h, n = re_hits(obs, chain, result)
        out[f"{name}_s"] = time.perf_counter() - t1
        log(f"  timing {m} {name}: {100 * h / n:.1f}% ({out[f'{name}_s']:.0f} s)")
    import resource

    out["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    per = float(np.mean([out[f"{x}_s"] for x in ARMS]))
    out["per_replay_s"] = per

    def projection(margins, wgrid, c_tuned=True):
        inner_matches = sum(len(DEV24) - len(FOLDS24[k]) for k in range(N))          # 96
        n_a = inner_matches * len(margins)
        n_b = inner_matches * len(wgrid) * (2 if c_tuned else 1)
        n_outer = len(DEV24) * 3 * len(ARMS)
        fits = N * (N - 1) * 2 * fit_s / 2 + N * fit_s * 3                            # inner 1 seed x 2, outer 3 seeds
        cpu_h = (n_a + n_b + n_outer) * per / 3600 + fits / 3600
        return {"replays": n_a + n_b + n_outer, "cpu_hours": cpu_h,
                "wall_hours": cpu_h * 1.5 / WORKERS}           # 1.5: slow-down with 4 jobs at once (Stage 14b)

    steps = [("full", MARGINS, L.W_GRID, True), ("1: w grid {0.5, 1}", MARGINS, (0.5, 1.0), True),
             ("2: + margin fallback grid", FALLBACK_MARGINS, (0.5, 1.0), True),
             ("3: + (c) reuses (b)'s w", FALLBACK_MARGINS, (0.5, 1.0), False)]
    out["projections"] = {}
    out["decision"] = "STOP: over 20 h even with all stop-rule steps"
    out["grids"] = None
    for name, mg, wg, ct in steps:
        p = projection(mg, wg, ct)
        out["projections"][name] = p
        if p["wall_hours"] <= STOP_HOURS:
            out["decision"] = name
            out["grids"] = {"margins": list(mg), "w": list(wg), "c_tuned": ct}
            break
    dump(out, "timing")
    log(json.dumps(out, indent=1, default=str))
    return out


# --------------------------------------------------------------------------- #
# Inner tuning.
# --------------------------------------------------------------------------- #


def tune_a(k: int, j: int) -> None:
    g = grid()
    D = Data()
    blocks = F.final_blocks()
    train_ids, val = inner_split(k, j)
    started = time.perf_counter()
    zones = D.zones(train_ids)
    base = train(D, train_ids, (F.TUNE_SEED,), None)
    a = train(D, train_ids, (F.TUNE_SEED,), zones)
    rows = []
    for m in val:
        built = D.rebuild(m)
        obs = F.observe(built)
        lu = D.lineup(m, built)
        for margin in g["margins"]:
            t0 = time.perf_counter()
            chain, result = replay(obs, lu, base, F.TUNE_SEED, blocks, margin)
            h, n = re_hits(obs, chain, result)
            rows.append({"outer": k, "inner": j, "match": m, "margin": margin, "hits": h, "n": n})
            log(f"  15 tune-a {k}/{j} {m} margin {margin:g}: {100 * h / n:.1f}% ({time.perf_counter() - t0:.0f} s)")
    dump({"rows": rows, "base": base, "a": a, "zones": zones, "train": train_ids, "val": val,
          "runtime_s": time.perf_counter() - started}, f"tunea_{k}_{j}")


def chosen_margin(k: int) -> tuple[float, pd.DataFrame]:
    g = grid()
    rows = pd.concat([pd.DataFrame(load(f"tunea_{k}_{j}")["rows"]) for j in range(N) if j != k], ignore_index=True)
    hits = rows.groupby("margin").hits.sum()
    order = list(g["margins"])
    best = max(order, key=lambda mg: (int(hits.get(mg, 0)), -order.index(mg)))
    return float(best), rows


def tune_b(k: int, j: int) -> None:
    g = grid()
    margin, _ = chosen_margin(k)
    t = load(f"tunea_{k}_{j}")
    D = Data()
    blocks = F.final_blocks()
    base, a = t["base"], t["a"]
    base["anchor_zones"] = t["zones"]
    started = time.perf_counter()
    rows = []
    arms = [("b", base)] + ([("c", a)] if g["c_tuned"] else [])
    for m in t["val"]:
        built = D.rebuild(m)
        obs = F.observe(built)
        lu = D.lineup(m, built)
        for arm, tr in arms:
            for w in g["w"]:
                t0 = time.perf_counter()
                chain, result = replay(obs, lu, tr, F.TUNE_SEED, blocks, margin, w)
                h, n = re_hits(obs, chain, result)
                rows.append({"outer": k, "inner": j, "match": m, "arm": arm, "w": w, "margin": margin, "hits": h,
                             "n": n, "zone_used": int(chain.zone_used) if hasattr(chain, "zone_used") else 0})
                log(f"  15 tune-b {k}/{j} {m} {arm} w {w:g}: {100 * h / n:.1f}% ({time.perf_counter() - t0:.0f} s)")
    dump({"rows": rows, "margin": margin, "runtime_s": time.perf_counter() - started}, f"tuneb_{k}_{j}")


def chosen_w(k: int) -> dict:
    g = grid()
    rows = pd.concat([pd.DataFrame(load(f"tuneb_{k}_{j}")["rows"]) for j in range(N) if j != k], ignore_index=True)
    out = {}
    for arm in ("b", "c"):
        r = rows[rows.arm == arm]
        if not len(r):
            continue
        hits = r.groupby("w").hits.sum()
        order = list(g["w"])
        out[arm] = float(max(order, key=lambda w: (int(hits.get(w, 0)), -order.index(w))))   # tie: smaller w
    if "c" not in out:
        out["c"] = out["b"]
    return out


# --------------------------------------------------------------------------- #
# Outer run.
# --------------------------------------------------------------------------- #


def outer(k: int) -> None:
    margin, margin_rows = chosen_margin(k)
    ws = chosen_w(k)
    D = Data()
    blocks = F.final_blocks()
    train_ids, test = outer_split(k)
    started = time.perf_counter()
    zones = D.zones(train_ids)
    base = train(D, train_ids, F.SEEDS, None)
    a = train(D, train_ids, F.SEEDS, zones)
    base["anchor_zones"] = zones
    th = {"anchored": true_history(D, base, test), "a": true_history(D, a, test)}
    log(f"  15 outer {k}: margin {margin:g}, w {ws}; true-history re-entries "
        + ", ".join(f"{arm} seed {s} {100 * v['re_entry']['hits'] / v['re_entry']['n']:.2f}%"
                    for arm, d in th.items() for s, v in d.items()))
    runs, lineups = [], {}
    for m in test:
        built = D.rebuild(m)
        obs = F.observe(built)
        lu = D.lineup(m, built)
        lineups[m] = {"attack_how": lu.attack_how, "groups": lu.groups}
        for seed in F.SEEDS:
            for arm, tr, w in (("anchored", base, None), ("a", a, None), ("b", base, ws["b"]), ("c", a, ws["c"])):
                t0 = time.perf_counter()
                chain, result = replay(obs, lu, tr, seed, blocks, margin, w)
                runs.append(summarise(obs, chain, result, arm, seed, m, {"margin": margin, "w": w}))
                r = runs[-1]["metrics"]["by_kind"]["re_entry"]
                log(f"  15 outer {k} {m} seed {seed} {arm}: {100 * r['correct'] / r['n']:.1f}% "
                    f"({time.perf_counter() - t0:.0f} s)")
        del built, obs
    dump({"fold": k, "train": train_ids, "test": test, "margin": margin, "margin_rows": margin_rows, "w": ws,
          "zones": zones, "inputs": {"anchored": base["inputs"], "a": a["inputs"]}, "true_history": th,
          "runs": runs, "lineups": lineups, "runtime_s": time.perf_counter() - started}, f"outer{k}")
    log(f"15 outer {k} done ({(time.perf_counter() - started) / 60:.0f} min)")


def combine() -> int:
    from app.reid import stage13_report

    return stage13_report.main()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.reid lineup15")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--timing", action="store_true")
    g.add_argument("--tune-a", nargs=2, type=int)
    g.add_argument("--tune-b", nargs=2, type=int)
    g.add_argument("--outer", type=int)
    g.add_argument("--combine", action="store_true")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    from app.reid import checker as K

    K.LEGACY_RECENT = False
    if a.timing:
        timing()
    elif a.tune_a:
        tune_a(*a.tune_a)
    elif a.tune_b:
        tune_b(*a.tune_b)
    elif a.outer is not None:
        outer(a.outer)
    else:
        return combine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

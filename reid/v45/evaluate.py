"""V4.5 = V4.4 + four additions: tuning (validation), the test run (once), chained baselines.

    python -m reid.v45.evaluate        # several minutes; writes reid/results/v4_5_* and reid/plots/v4_5/
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..data import build_view, load_export, split_frame
from ..evaluate import topk_hit
from ..v2.evaluate import acc, chained_stats, pct
from ..v2.replay import METHODS as V2_METHODS
from ..v2.replay import Context, replay_v2
from ..v2.tune import validation_frames
from ..v3.evaluate import PAIRS, mcnemar, mixups, slot_by_shirt
from ..v3.model import distance_v3
from ..v41.core import GateParams, replay_clue
from ..v41.evaluate import BUCKETS, build_part, saved_params, truth_away
from ..v43.clue import Clue43Cfg, crowd_count, in_box
from ..v43.evaluate import v42_settings
from ..v43.structure import learn_structure
from ..v44.evaluate import fmt_p
from ..v44.failures import tags_for
from ..v44.model import Score44, make_clue_fn, train_slots
from ..v44.tune import arrays, event_facts
from .model import Add45, Ctx45, replay45, train_gk_areas
from .tune import build_set45, tune_clue, tune_group, v44_scores

EXPORT = Path("D:/ball-in-view/exports/3812") if not (Path("exports") / "3812").exists() else Path("exports") / "3812"
RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "v4_5"
ADDS = ("group", "mem", "tslot", "gk")
ROWS = ("random", "last_seen", "v3", "v44", "a_group", "a_mem", "a_tslot", "a_gk", "v45")
NEW = ("v44", "a_group", "a_mem", "a_tslot", "a_gk", "v45")
LABEL = {"random": "Random", "last_seen": "Last seen", "v3": "V3", "v44": "V4.4", "a_group": "V4.4 + left together",
         "a_mem": "V4.4 + departure memory", "a_tslot": "V4.4 + tighter empty slot", "a_gk": "V4.4 + goalkeeper rule", "v45": "V4.5 (all four)", "v1": "V1"}
N_BOOT = 2000


def v44_settings():
    s = json.loads((RESULTS / "v4_4_summary.json").read_text(encoding="utf-8"))
    ch = s["chosen"]["v44"]
    c42, _ = v42_settings()
    cfg = Clue43Cfg("structural", ch["dist"], ch["a"], ch["b"], ch["crowd_factor"], float(ch["crowd_n"]), True, c42)
    sp = Score44(ch["u_max"], ch["u_half"], True, True, float(ch["margin"]), 0.0)
    return cfg, sp, ch, s


def run(log=print):
    t0 = time.time()
    m = load_export(EXPORT)
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}  # only for V3's team picture, as in V3
    split = split_frame(m.n_frames)
    build_end, valid_end = validation_frames(m.n_frames)
    v2, p3, _ = saved_params()
    c42, _ = v42_settings()
    cfg44, sp44, ch44, s44 = v44_settings()
    val, val_abs = build_part("validation", view, key, teams, gk, m.n_slots, build_end, build_end, valid_end, v2, p3)
    test, test_abs = build_part("test", view, key, teams, gk, m.n_slots, split, split, m.n_frames, v2, p3)
    for part, end in ((val, build_end), (test, split)):
        part.st = learn_structure(view, key, teams, gk, end)
        part.sm = train_slots(view, key, teams, gk, end, part.st)
        part.cm = part.cms[(c42.grid, c42.radius)]
        part.gka = train_gk_areas(view, key, teams, gk, end, part.st)
        part.ctx = Ctx45(part.st, part.sm, part.gka, teams)
        part.fn = make_clue_fn(part.st, part.cm, cfg44, True)
    log(f"parts built ({time.time() - t0:.0f} s)")

    # ---------------- tuning on validation (V4.4 fixed, one addition at a time)
    vlog = replay45(view, key, teams, gk, build_end, val.models, p3, None, Score44(), val.ctx, Add45(), end=valid_end, group=False)
    vs = build_set45(vlog, val.models, p3)
    facts = event_facts(vs)
    s44v = v44_scores(vs, arrays(vs, val.fn), facts, ch44)
    chosen, rows = {}, []
    for name in ("mem", "tslot", "gk"):
        b, r = tune_clue(name, vs, s44v, facts, val.ctx)
        chosen[name], rows = b, rows + r
    log44 = replay45(view, key, teams, gk, build_end, val.models, p3, val.fn, sp44, val.ctx, Add45(), end=valid_end)
    b, r = tune_group(log44, log44.results)
    chosen["group"], rows = b, rows + r
    log(f"tuned ({time.time() - t0:.0f} s): " + ", ".join(f"{k} {v['top1']:.3f}" for k, v in chosen.items()))
    add = Add45(**{k: v for c in chosen.values() for k, v in c.items() if k in Add45.__dataclass_fields__})
    configs = {"v44": Add45(), "a_group": add.only("group"), "a_mem": add.only("mem"), "a_tslot": add.only("tslot"), "a_gk": add.only("gk"), "v45": add}

    # ---------------- every row on validation and test (the test is run once, here)
    for part, absm in ((val, val_abs), (test, test_abs)):
        ctx2 = Context(absm, v2)
        R = part.results
        for k in ("random", "last_seen", "v1"):
            R[k] = replay_v2(view, key, teams, part.start, V2_METHODS[k], ctx2, end=part.end).results
        R["v3"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, None, GateParams(0.0), end=part.end).results
        part.logs = {}
        for k, a in configs.items():
            lg = replay45(view, key, teams, gk, part.start, part.models, p3, part.fn, sp44, part.ctx, a, end=part.end)
            R[k], part.logs[k] = lg.results, lg
        log(f"{part.name}: rows done ({time.time() - t0:.0f} s)")
    v44_test = pct(acc(test.results["v44"], 1))
    assert v44_test == s44["test"]["all"]["v44"]["top1"], f"V4.4 row {v44_test} does not reproduce V4.4"

    # ---------------- chained mode (the system keeps its own names), test part
    chained = {k: replay45(view, key, teams, gk, split, test.models, p3, test.fn, sp44, test.ctx, configs[k], mode="chained")
               for k in ("v44", "v45")}
    log(f"chained done ({time.time() - t0:.0f} s)")
    return {"m": m, "view": view, "key": key, "teams": teams, "gk": gk, "p3": p3, "val": val, "test": test, "chosen": chosen,
            "rows": rows, "configs": configs, "chained": chained, "ch44": ch44, "vs": vs}


# --------------------------------------------------------------------------- summary


def correctness(R, keys, tracks):
    out = {}
    for k in keys:
        by = {r.event.track: topk_hit(r.ranking, r.truth, 1) for r in R[k]}  # tie-aware (random = expected value)
        out[k] = np.array([by[t] for t in tracks], dtype=float)
    return out


def bootstrap(C: dict, bases=("v3", "v44"), n_boot=N_BOOT, seed=0) -> dict:
    """Same resampling as reid/v44/evaluate.py (2,000 resamples of the events, seed 0)."""
    rng = np.random.default_rng(seed)
    E = len(next(iter(C.values())))
    idx = rng.integers(0, E, size=(n_boot, E))
    out = {}
    for k, v in C.items():
        means = v[idx].mean(axis=1)
        out[k] = [pct(np.percentile(means, 2.5)), pct(np.percentile(means, 97.5))]
    for base in bases:
        for k in C:
            if k != base:
                d = (C[k] - C[base])[idx].mean(axis=1)
                out[f"{k}-{base}"] = [round(100 * float(np.percentile(d, 2.5)), 1), round(100 * float(np.percentile(d, 97.5)), 1)]
    return out


def close_exits(R, p3):
    close = set()
    for r in R["v3"]:
        tc = next((c for c in r.event.candidates if c.slot == r.truth), None)
        if tc is not None and not r.decided and distance_v3(tc, r.event.entry_xy, r.event.t, p3) <= 5:
            close.add(r.event.track)
    return close


def summarise_part(part, m, p3) -> dict:
    R = part.results
    tracks = sorted(r.event.track for r in R["v1"])
    tset = set(tracks)
    hard = {r.event.track for r in R["v1"] if not r.decided}
    grp = {r.event.track for r in R["v1"] if r.group_size >= 2}
    held = {r.event.track for r in R["v1"] if r.event.camera_held}
    crowd = {r.event.track for r in R["v3"] if in_box(*r.event.entry_xy) or crowd_count(r.event) >= 6}
    away = {r.event.track: truth_away(r) for r in R["v1"]}
    sub = lambda res, tr: [r for r in res if r.event.track in tr]  # noqa: E731
    C = correctness(R, ROWS, tracks)
    ci = bootstrap(C)
    s = {"events": len(tracks), "hard_n": len(hard), "group_n": len(grp), "held_n": len(held), "crowded_n": len(crowd),
         "all": {k: {"top1": pct(acc(R[k], 1)), "ci": ci[k], "top3": pct(acc(R[k], 3))} for k in ROWS},
         "diff_ci": {k: v for k, v in ci.items() if "-" in k},
         "hard": {k: pct(acc(sub(R[k], hard), 1)) for k in ROWS}, "group": {k: pct(acc(sub(R[k], grp), 1)) for k in ROWS},
         "held": {k: pct(acc(sub(R[k], held), 1)) for k in ROWS}, "moving": {k: pct(acc(sub(R[k], tset - held), 1)) for k in ROWS},
         "crowded": {k: pct(acc(sub(R[k], crowd), 1)) for k in ROWS}, "not_crowded": {k: pct(acc(sub(R[k], tset - crowd), 1)) for k in ROWS},
         "by_time_away": {}, "pairs": [],
         "significance": {f"{k}_vs_{b}": mcnemar(R[k], R[b]) for b in ("v3", "v44") for k in NEW if k != b}}
    for n, lo, hi in BUCKETS:
        tr = {t for t, a in away.items() if lo <= a < hi}
        s["by_time_away"][n] = {"n": len(tr), **{k: pct(acc(sub(R[k], tr), 1)) for k in ROWS}}
    for (ta, ja), (tb, jb), name in PAIRS:
        a, b = slot_by_shirt(m, ta, ja), slot_by_shirt(m, tb, jb)
        s["pairs"].append({"pair": name, **{k: mixups(R[k], a, b) for k in ("v3",) + NEW}})
    close = close_exits(R, p3)
    by3 = {r.event.track: r for r in R["v3"]}
    s["close_exit"] = {"n": len(close), "v3_right": sum(by3[t].correct for t in close)}
    for k in NEW:
        byk = {r.event.track: r for r in R[k]}
        s["close_exit"][k] = {"broke": sum(by3[t].correct and not byk[t].correct for t in close),
                              "fixed": sum((not by3[t].correct) and byk[t].correct for t in close)}
    return s


def scenario_table(out) -> dict:
    """V4.4's failure scenarios (reid/v44/failures.py tags), re-run with V4.5 and each addition."""
    part = out["test"]
    R = part.results
    by = {k: {r.event.track: r for r in R[k]} for k in ("v3",) + NEW}
    tags = {r.event.track: tags_for(r, out, part) for r in R["v3"]}
    rows = []
    for sc in sorted({x for v in tags.values() for x in v}):
        tr = [t for t, v in tags.items() if sc in v]
        row = {"scenario": sc, "n": len(tr)}
        for k in ("v3",) + NEW:
            right = sum(by[k][t].correct for t in tr)
            row[k] = {"right": right, "acc": round(100 * right / len(tr), 1),
                      "fixed": sum(by[k][t].correct and not by["v44"][t].correct for t in tr),
                      "broke": sum(by["v44"][t].correct and not by[k][t].correct for t in tr)}
        rows.append(row)
    rows.sort(key=lambda r: -(r["n"] - r["v44"]["right"]))
    return {"table": rows, "tags": {int(t): sorted(v) for t, v in tags.items()}}


def chained_part(out) -> dict:
    c = {}
    for k, lg in out["chained"].items():
        st = chained_stats(lg)
        res = sorted(lg.results, key=lambda r: (r.event.frame, r.event.track))
        ok = np.array([r.correct for r in res], dtype=float)
        idx = np.random.default_rng(0).integers(0, len(ok), size=(N_BOOT, len(ok)))
        means = ok[idx].mean(axis=1)
        st["ci"] = [float(pct(np.percentile(means, 2.5))), float(pct(np.percentile(means, 97.5)))]
        st["events"] = len(res)
        c[k] = st
    return c


def build_summary(out) -> dict:
    ch = {k: {kk: (None if isinstance(vv, float) and math.isinf(vv) else vv) for kk, vv in v.items()} for k, v in out["chosen"].items()}
    return {"chosen": ch, "v45_settings": {k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in asdict(out["configs"]["v45"]).items()},
            "v44_settings": out["ch44"], "gk_areas": {str(k): [round(x, 1) for x in v] for k, v in out["test"].gka.box.items()},
            "validation": summarise_part(out["val"], out["m"], out["p3"]), "test": summarise_part(out["test"], out["m"], out["p3"]),
            "scenarios": scenario_table(out), "chained": chained_part(out),
            "honesty": "The four additions were designed after studying V4.4's test failures (REPORT_V4_4.md). Settings chosen on validation only; "
                       "the test was run once. Confirm on another match."}


def tables(S) -> str:
    L = ["# V4.5 (V4.4 + four additions), fixed camera", "", "## Chosen settings (validation only)", "", "| addition | settings | validation top-1 |", "| --- | --- | ---: |"]
    for k, c in S["chosen"].items():
        L.append(f"| {k} | " + ", ".join(f"{kk} {vv}" for kk, vv in c.items() if kk not in ("addition", "top1", "loglik")) + f" | {pct(c['top1'])} |")
    for part in ("test", "validation"):
        x = S[part]
        L += ["", f"## {part.upper()} ({x['events']} re-entries; hard {x['hard_n']}; group {x['group_n']}; held {x['held_n']}; crowded {x['crowded_n']})", "",
              "| method | top-1 | 95 % CI | top-3 | hard | group | held | moving | crowded | not crowded |", "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k in ROWS:
            a = x["all"][k]
            L.append(f"| {LABEL[k]} | {a['top1']} | {a['ci'][0]}–{a['ci'][1]} | {a['top3']} | {x['hard'][k]} | {x['group'][k]} | {x['held'][k]} | {x['moving'][k]} | {x['crowded'][k]} | {x['not_crowded'][k]} |")
        L += ["", "| time away | n | " + " | ".join(LABEL[k] for k in ROWS) + " |", "| --- | ---: | " + " | ".join("---:" for _ in ROWS) + " |"]
        for n, v in x["by_time_away"].items():
            L.append(f"| {n} | {v['n']} | " + " | ".join(str(v[k]) for k in ROWS) + " |")
        L += ["", "| comparison | only first right | only second right | p | 95 % CI of the difference (points) |", "| --- | ---: | ---: | ---: | --- |"]
        for k, v in x["significance"].items():
            a, b = k.split("_vs_")
            ci = x["diff_ci"].get(f"{a}-{b}")
            L.append(f"| {LABEL[a]} vs {LABEL[b]} | {v['only_first_right']} | {v['only_second_right']} | {fmt_p(v['p_value'])} | {'' if ci is None else f'{ci[0]} to {ci[1]}'} |")
        ce = x["close_exit"]
        L += ["", f"Close exit point (truth's predicted spot within 5 m, not the quick match): {ce['n']}, V3 right {ce['v3_right']}.", "",
              "| version | overruled (broke) | fixed |", "| --- | ---: | ---: |"]
        for k in NEW:
            L.append(f"| {LABEL[k]} | {ce[k]['broke']} | {ce[k]['fixed']} |")
    L += ["", "## Failure scenarios (test): accuracy, and fixed / broke vs V4.4", "",
          "| scenario | n | V3 | V4.4 | + left together | + memory | + tight slot | + goalkeeper | V4.5 |", "| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |"]
    for r in S["scenarios"]["table"]:
        cell = lambda k: f"{r[k]['acc']} (+{r[k]['fixed']}/−{r[k]['broke']})"  # noqa: E731
        L.append(f"| {r['scenario']} | {r['n']} | {r['v3']['acc']} | {r['v44']['acc']} | " + " | ".join(cell(k) for k in ("a_group", "a_mem", "a_tslot", "a_gk", "v45")) + " |")
    L += ["", "## Chained mode (test; the system keeps its own names)", "", "| measure | V4.4 | V4.5 |", "| --- | ---: | ---: |"]
    c = S["chained"]
    for k in ("top1", "ci", "top3", "truth_not_in_candidates_pct", "misnamed_on_screen_mean_pct", "misnamed_on_screen_last_5min_pct",
              "wrong_runs", "mean_wrong_run", "longest_wrong_run", "recovery_pct"):
        L.append(f"| {k} | {c['v44'][k]} | {c['v45'][k]} |")
    return "\n".join(L) + "\n"


def main() -> int:
    out = run()
    S = build_summary(out)
    RESULTS.mkdir(parents=True, exist_ok=True)
    from .plots import make_all

    for p in make_all(out, S, PLOTS):  # also adds the worked-example numbers to S
        print(f"wrote {p}")
    (RESULTS / "v4_5_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "v4_5_tables.md").write_text(tables(S), encoding="utf-8")
    with open(RESULTS / "v4_5_tuning_grid.csv", "w", newline="", encoding="utf-8") as fh:
        fields = sorted({k for r in out["rows"] for k in r})
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out["rows"])
    print("wrote reid/results/v4_5_summary.json, v4_5_tables.md, v4_5_tuning_grid.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

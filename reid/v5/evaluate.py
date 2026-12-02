"""V5 = V4.4 + goalkeeper filter + zone partners: tuning (validation only), the test run (once), the stable chained metric.

    python -m reid.v5.evaluate        # a few minutes; writes reid/results/v5_* and reid/plots/v5/
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from ..data import build_view, load_export, split_frame
from ..v2.evaluate import acc, chained_stats, pct
from ..v2.replay import METHODS as V2_METHODS
from ..v2.replay import Context, replay_v2
from ..v2.tune import validation_frames
from ..v3.evaluate import PAIRS, mcnemar, mixups, slot_by_shirt
from ..v41.core import GateParams, replay_clue
from ..v41.evaluate import BUCKETS, build_part, saved_params, truth_away
from ..v43.clue import crowd_count, in_box
from ..v43.evaluate import v42_settings
from ..v43.structure import learn_structure
from ..v44.evaluate import fmt_p
from ..v44.failures import tags_for
from ..v45.evaluate import bootstrap, close_exits, correctness, v44_settings
from ..v45.model import train_gk_areas
from .model import SEGMENT_S, make_clue_fn5, pick_partners, replay5, segment_scores, train_zones

EXPORT = Path("D:/ball-in-view/exports/3812") if not (Path("exports") / "3812").exists() else Path("exports") / "3812"
RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "v5"
ROWS = ("random", "last_seen", "v3", "v44", "gk", "zone", "v5")
NEW = ("v44", "gk", "zone", "v5")
LABEL = {"random": "Random", "last_seen": "Last seen", "v3": "V3", "v44": "V4.4", "gk": "V4.4 + GK filter",
         "zone": "V4.4 + zone partners", "v5": "V5 (both)", "v1": "V1"}
GK_MARGINS = (5.0, 10.0, 15.0)
GRIDS = ((9, 4), (6, 3))
KS = (3, 4, 5)
MIN_NS = (30.0, 100.0)
N_BOOT = 2000


def loglik(results) -> float:
    return float(np.mean([np.log(max(dict(r.ranking).get(r.truth, 0.0), 1e-9)) for r in results]))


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
        part.cm = part.cms[(c42.grid, c42.radius)]
        part.gka = train_gk_areas(view, key, teams, gk, end, part.st)
        part.zraw = {g: train_zones(view, key, m.n_slots, end, grid=g, k=99, min_n=0.0) for g in GRIDS}
        part.fn44 = make_clue_fn5(part.st, part.cm, cfg44, None)
    log(f"parts built ({time.time() - t0:.0f} s)")

    # ---------------- tuning on validation only
    rows = []
    run_val = lambda fn, g=None, mg=10.0: replay5(view, key, teams, gk, val.start, val.models, p3, fn, sp44, g, mg, end=val.end).results  # noqa: E731
    gk_best = None
    for mg in GK_MARGINS:
        res = run_val(val.fn44, val.gka, mg)
        r = {"part": "gk", "gk_margin": mg, "top1": acc(res, 1), "loglik": loglik(res)}
        rows.append(r)
        if gk_best is None or (r["top1"], r["loglik"], mg) > (gk_best["top1"], gk_best["loglik"], gk_best["gk_margin"]):
            gk_best = r  # ties: the larger margin (removes fewer keepers)
    zone_best = None
    for g in GRIDS:
        for k in KS:
            for mn in MIN_NS:
                zm = pick_partners(val.zraw[g], k, mn)
                res = run_val(make_clue_fn5(val.st, val.cm, cfg44, zm))
                r = {"part": "zone", "grid": f"{g[0]}x{g[1]}", "k": k, "min_n": mn, "top1": acc(res, 1), "loglik": loglik(res)}
                rows.append(r)
                simple = (-(g[0] * g[1]), -k, mn)  # ties: coarser grid, fewer partners, more data needed
                if zone_best is None or (r["top1"], r["loglik"], simple) > (zone_best["top1"], zone_best["loglik"], zone_best["_simple"]):
                    zone_best = {**r, "_g": g, "_simple": simple}
    log(f"tuned ({time.time() - t0:.0f} s): gk margin {gk_best['gk_margin']}, zone {zone_best['grid']} k {zone_best['k']} min_n {zone_best['min_n']}")
    chosen = {"gk": {k: v for k, v in gk_best.items() if k != "part"},
              "zone": {k: v for k, v in zone_best.items() if not k.startswith("_") and k != "part"}}

    # ---------------- every row on validation and test (the test is run once, here)
    for part, absm in ((val, val_abs), (test, test_abs)):
        part.zm = pick_partners(part.zraw[zone_best["_g"]], zone_best["k"], zone_best["min_n"])
        part.fnz = make_clue_fn5(part.st, part.cm, cfg44, part.zm)
        ctx2 = Context(absm, v2)
        R = part.results
        for k in ("random", "last_seen", "v1"):
            R[k] = replay_v2(view, key, teams, part.start, V2_METHODS[k], ctx2, end=part.end).results
        R["v3"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, None, GateParams(0.0), end=part.end).results
        part.logs = {}
        for k, fn, g in (("v44", part.fn44, None), ("gk", part.fn44, part.gka), ("zone", part.fnz, None), ("v5", part.fnz, part.gka)):
            lg = replay5(view, key, teams, gk, part.start, part.models, p3, fn, sp44, g, gk_best["gk_margin"], end=part.end)
            R[k], part.logs[k] = lg.results, lg
        log(f"{part.name}: rows done ({time.time() - t0:.0f} s)")
    v44_test = pct(acc(test.results["v44"], 1))
    assert v44_test == s44["test"]["all"]["v44"]["top1"] == 89.0, f"V4.4 row {v44_test} does not reproduce V4.4"

    # ---------------- stable chained metric: chained inside 2-minute segments of the test part, names reset to the truth
    chained = {}
    for k, fn, g in (("v44", test.fn44, None), ("v5", test.fnz, test.gka)):
        chained[k] = {"segments": replay5(view, key, teams, gk, split, test.models, p3, fn, sp44, g, gk_best["gk_margin"], mode="segments"),
                      "one_chain": replay5(view, key, teams, gk, split, test.models, p3, fn, sp44, g, gk_best["gk_margin"], mode="chained")}
    log(f"chained done ({time.time() - t0:.0f} s)")
    return {"m": m, "view": view, "key": key, "teams": teams, "gk": gk, "p3": p3, "val": val, "test": test, "chosen": chosen,
            "rows": rows, "chained": chained, "ch44": ch44, "cfg44": cfg44}


# --------------------------------------------------------------------------- summary


def summarise_part(part, m, p3) -> dict:
    R = part.results
    tracks = sorted(r.event.track for r in R["v1"])
    tset = set(tracks)
    hard = {r.event.track for r in R["v1"] if not r.decided}
    grp = {r.event.track for r in R["v1"] if r.group_size >= 2}
    crowd = {r.event.track for r in R["v3"] if in_box(*r.event.entry_xy) or crowd_count(r.event) >= 6}
    away = {r.event.track: truth_away(r) for r in R["v1"]}
    sub = lambda res, tr: [r for r in res if r.event.track in tr]  # noqa: E731
    C = correctness(R, ROWS, tracks)
    ci = bootstrap(C)
    s = {"events": len(tracks), "hard_n": len(hard), "group_n": len(grp), "crowded_n": len(crowd),
         "all": {k: {"top1": pct(acc(R[k], 1)), "ci": ci[k], "top3": pct(acc(R[k], 3))} for k in ROWS},
         "diff_ci": {k: v for k, v in ci.items() if "-" in k},
         "hard": {k: pct(acc(sub(R[k], hard), 1)) for k in ROWS}, "group": {k: pct(acc(sub(R[k], grp), 1)) for k in ROWS},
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
    by44 = {r.event.track: r for r in R["v44"]}
    for k in NEW:
        byk = {r.event.track: r for r in R[k]}
        s["close_exit"][k] = {"broke": sum(by3[t].correct and not byk[t].correct for t in close),
                              "fixed": sum((not by3[t].correct) and byk[t].correct for t in close),
                              "broke_vs_v44": sum(by44[t].correct and not byk[t].correct for t in close)}
    # what the goalkeeper filter did
    lg = part.logs["gk"]
    rem = dict(lg.removed)
    byg = {r.event.track: r for r in R["gk"]}
    changed = [t for t in tset if byg[t].ranking[0][0] != by44[t].ranking[0][0]]
    s["gk_filter"] = {"events_with_a_keeper_removed": len(rem), "keepers_removed": sum(len(v) for v in rem.values()),
                      "truth_removed": sum(1 for t, v in rem.items() if byg[t].truth in v), "top1_changed": len(changed),
                      "fixed": sum(byg[t].correct and not by44[t].correct for t in changed),
                      "broke": sum(by44[t].correct and not byg[t].correct for t in changed)}
    zl = part.logs["zone"]
    used = [r for r in zl.results if getattr(r.event, "info", None) is not None]
    src = [v["source"] for r in used for v in r.event.info.voters]
    s["zone_use"] = {"events_with_a_clue": sum(1 for r in used if r.event.info.has), "votes": len(src),
                     "votes_from_zone_partners_pct": pct(np.mean([x == "zone" for x in src])) if src else None}
    return s


def scenario_table(out) -> dict:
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
    return {"table": rows}


def seg_ci(vals, n_boot=N_BOOT, seed=0):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return None, [None, None]
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return pct(v.mean()), [pct(np.percentile(means, 2.5)), pct(np.percentile(means, 97.5))]


def chained_part(out) -> dict:
    c = {"segment_s": SEGMENT_S}
    for k, d in out["chained"].items():
        seg = segment_scores(d["segments"])
        t1, t1ci = seg_ci([s["top1"] for s in seg])
        idm, idci = seg_ci([s["identity"] for s in seg])
        diff = None
        c[k] = {"segments": [{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in s.items()} for s in seg],
                "top1_mean": t1, "top1_ci": t1ci, "identity_mean": idm, "identity_ci": idci,
                "events": len(d["segments"].results), "one_chain": chained_stats(d["one_chain"])}
        del diff
    # paired difference over segments (V5 - V4.4)
    a, b = c["v44"]["segments"], c["v5"]["segments"]
    for name in ("top1", "identity"):
        dv = [y[name] - x[name] for x, y in zip(a, b) if x[name] is not None and y[name] is not None]
        if dv:
            v = np.array(dv)
            idx = np.random.default_rng(0).integers(0, len(v), size=(N_BOOT, len(v)))
            means = v[idx].mean(axis=1)
            c[f"diff_{name}"] = {"mean": round(100 * float(v.mean()), 1), "ci": [round(100 * float(np.percentile(means, 2.5)), 1), round(100 * float(np.percentile(means, 97.5)), 1)],
                                 "segments_v5_better": int((v > 0).sum()), "segments_v44_better": int((v < 0).sum())}
    return c


def build_summary(out) -> dict:
    return {"chosen": out["chosen"], "v44_settings": out["ch44"],
            "gk_areas": {str(k): [round(x, 1) for x in v] for k, v in out["test"].gka.box.items()},
            "validation": summarise_part(out["val"], out["m"], out["p3"]), "test": summarise_part(out["test"], out["m"], out["p3"]),
            "scenarios": scenario_table(out), "chained": chained_part(out),
            "honesty": "The two parts were designed after studying V4.4's and V4.5's test failures. Settings chosen on validation only; "
                       "the test was run once. Confirm on another match."}


def tables(S) -> str:
    L = ["# V5 (V4.4 + goalkeeper filter + zone partners), fixed camera", "", "## Chosen settings (validation only)", "",
         f"- goalkeeper filter: margin {S['chosen']['gk']['gk_margin']:g} m (validation top-1 {pct(S['chosen']['gk']['top1'])})",
         f"- zone partners: grid {S['chosen']['zone']['grid']}, k {S['chosen']['zone']['k']}, min frames {S['chosen']['zone']['min_n']:g} "
         f"(validation top-1 {pct(S['chosen']['zone']['top1'])})"]
    for part in ("test", "validation"):
        x = S[part]
        L += ["", f"## {part.upper()} ({x['events']} re-entries; hard {x['hard_n']}; group {x['group_n']}; crowded {x['crowded_n']})", "",
              "| method | top-1 | 95 % CI | top-3 | hard | group | crowded | not crowded |", "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
        for k in ROWS:
            a = x["all"][k]
            L.append(f"| {LABEL[k]} | {a['top1']} | {a['ci'][0]}–{a['ci'][1]} | {a['top3']} | {x['hard'][k]} | {x['group'][k]} | {x['crowded'][k]} | {x['not_crowded'][k]} |")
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
              "| version | overruled vs V3 | fixed vs V3 | broke vs V4.4 |", "| --- | ---: | ---: | ---: |"]
        for k in NEW:
            L.append(f"| {LABEL[k]} | {ce[k]['broke']} | {ce[k]['fixed']} | {ce[k]['broke_vs_v44']} |")
        L += ["", "| neighbour pair (mix-ups) | " + " | ".join(LABEL[k] for k in ("v3",) + NEW) + " |", "| --- | " + " | ".join("---:" for _ in ("v3",) + NEW) + " |"]
        for p in x["pairs"]:
            L.append(f"| {p['pair']} | " + " | ".join(str(p[k]) for k in ("v3",) + NEW) + " |")
        g = x["gk_filter"]
        L += ["", f"Goalkeeper filter: a keeper removed at {g['events_with_a_keeper_removed']} re-entries ({g['keepers_removed']} removals, "
              f"truth removed {g['truth_removed']}); top-1 changed at {g['top1_changed']} (fixed {g['fixed']}, broke {g['broke']}).",
              f"Zone partners: a clue at {x['zone_use']['events_with_a_clue']} re-entries; {x['zone_use']['votes']} votes, "
              f"{x['zone_use']['votes_from_zone_partners_pct']} % from zone partners (the rest from the structural fallback)."]
    L += ["", "## Failure scenarios (test): accuracy, and fixed / broke vs V4.4", "",
          "| scenario | n | V3 | V4.4 | + GK filter | + zone partners | V5 |", "| --- | ---: | ---: | ---: | --- | --- | --- |"]
    for r in S["scenarios"]["table"]:
        cell = lambda k: f"{r[k]['acc']} (+{r[k]['fixed']}/−{r[k]['broke']})"  # noqa: E731
        L.append(f"| {r['scenario']} | {r['n']} | {r['v3']['acc']} | {r['v44']['acc']} | " + " | ".join(cell(k) for k in ("gk", "zone", "v5")) + " |")
    c = S["chained"]
    L += ["", f"## Stable chained metric (test; names reset to the truth every {c['segment_s']:.0f} s; mean over segments, 95 % CI over segments)", "",
          "| measure | V4.4 | V5 |", "| --- | --- | --- |",
          f"| segments | {len(c['v44']['segments'])} | {len(c['v5']['segments'])} |",
          f"| chained top-1 | {c['v44']['top1_mean']} ({c['v44']['top1_ci'][0]}–{c['v44']['top1_ci'][1]}) | {c['v5']['top1_mean']} ({c['v5']['top1_ci'][0]}–{c['v5']['top1_ci'][1]}) |",
          f"| identity accuracy (on-screen player-time named right) | {c['v44']['identity_mean']} ({c['v44']['identity_ci'][0]}–{c['v44']['identity_ci'][1]}) | {c['v5']['identity_mean']} ({c['v5']['identity_ci'][0]}–{c['v5']['identity_ci'][1]}) |",
          f"| one long chain, top-1 (luck-driven, for reference) | {c['v44']['one_chain']['top1']} | {c['v5']['one_chain']['top1']} |"]
    for name in ("top1", "identity"):
        d = c.get(f"diff_{name}")
        if d:
            L.append(f"| V5 − V4.4, {name} (points, CI over segments) | {d['mean']} ({d['ci'][0]} to {d['ci'][1]}); V5 better in {d['segments_v5_better']}, V4.4 in {d['segments_v44_better']} | |")
    L += ["", "| segment | events | V4.4 top-1 | V5 top-1 | V4.4 identity | V5 identity |", "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a, b in zip(c["v44"]["segments"], c["v5"]["segments"]):
        f = lambda v: "–" if v is None else f"{100 * v:.1f}"  # noqa: E731
        L.append(f"| {a['segment'] + 1} | {a['events']} | {f(a['top1'])} | {f(b['top1'])} | {f(a['identity'])} | {f(b['identity'])} |")
    return "\n".join(L) + "\n"


def main() -> int:
    out = run()
    S = build_summary(out)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "v5_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")  # saved before the plots
    (RESULTS / "v5_tables.md").write_text(tables(S), encoding="utf-8")
    from .plots import make_all

    for p in make_all(out, S, PLOTS):  # also adds the worked examples and Blind's zone partners to S
        print(f"wrote {p}")
    (RESULTS / "v5_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "v5_tables.md").write_text(tables(S), encoding="utf-8")
    with open(RESULTS / "v5_tuning_grid.csv", "w", newline="", encoding="utf-8") as fh:
        fields = sorted({k for r in out["rows"] for k in r})
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out["rows"])
    print("wrote reid/results/v5_summary.json, v5_tables.md, v5_tuning_grid.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

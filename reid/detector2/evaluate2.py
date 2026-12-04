"""Detector v2: tune on validation, run the test part once.

    python -m reid.detector2.evaluate2 [val cache] [test cache] [raw results]

Methods: D3-old (the detector's D3 exactly: E2 + E6 + E7, L 5 s, margin 32, not re-tuned), D3-clean (E2 + E7),
D3 + E10, D2 + E10, and E10 alone inside D3 and inside D2. Tuned on validation: the window L, the margin, the E10
weight (1 / 2) and the stability threshold (0.7 / 0.8 / 0.9): the most catches with <= 1 false alarm a minute
(mean % detected within 10 s over the four tests); on a tie the setting with fewer clues / the smaller E10 weight wins.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..detector.detect import CONDS, choose, objective, starts, summarise
from ..detector.evaluate import breakdown, stayed_rate
from .cache2 import build2
from .detect2 import Config2, control2, evaluate2, run_trial2, set_formation
from .formation import THRESHOLDS, learn_formation

RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "detector2"
MARGINS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
WINDOWS = (3.0, 5.0, 10.0)
FA_MAX = 1.0
E2E7 = (("e2", 1.0), ("e3", 0.0), ("e4", 0.0), ("e6", 0.0), ("e7", 1.0), ("e8", 0.0), ("e9", 0.0))
NONE = tuple((k, 0.0) for k, _ in E2E7)
D3_OLD = Config2("D3", 5.0, 32.0, 1, (("e2", 1.0), ("e3", 0.0), ("e4", 0.0), ("e6", 2.0), ("e7", 1.0), ("e8", 0.0), ("e9", 0.0)), 0.0, 0.8, "D3-old")
FAMILIES = {  # name -> (method, clue weights, E10 weights to try)
    "D3-clean": ("D3", E2E7, (0.0,)),
    "D3 + E10": ("D3", E2E7, (1.0, 2.0)),
    "D2 + E10": ("D2", E2E7, (1.0, 2.0)),
    "E10 alone (D3)": ("D3", NONE, (1.0, 2.0)),
    "E10 alone (D2)": ("D2", NONE, (1.0, 2.0)),
}
ORDER = ("D3-old", "D3-clean", "D3 + E10", "D2 + E10", "E10 alone (D3)", "E10 alone (D2)")
PAIRS = (("Aké", "van Dijk"), ("van Dijk", "De Ligt"), ("Blind", "Aké"), ("de Jong", "Berghuis"), ("Gakpo", "Janssen"))


def best_margin(checks, cfg):
    best, curve = None, []
    for mg in sorted(MARGINS, reverse=True):
        c = replace(cfg, margin=mg)
        S, _, _ = evaluate2(checks, c)
        fa = S["false_alarms"]["per_min"]
        curve.append({"margin": mg, "fa_per_min": fa, "target": objective(S), **{f"{k}_10s": S[k]["detected_10s"] for k in CONDS}})
        if fa <= FA_MAX:
            best = (objective(S), c, S)
        else:
            break
    return best, curve


def tune(vchecks, log=print):
    t0 = time.time()
    chosen, val, curves = {"D3-old": D3_OLD}, {}, {}
    S, _, _ = evaluate2(vchecks, D3_OLD)
    val["D3-old"] = S
    for fam, (meth, w, w10s) in FAMILIES.items():
        best = None
        curves[fam] = []
        for L in WINDOWS:
            for w10 in w10s:
                for thr in (THRESHOLDS if w10 else (0.8,)):
                    b, cur = best_margin(vchecks, Config2(meth, L, 32.0, 1, w, w10, thr, fam))
                    curves[fam] += [{"L": L, "w10": w10, "thr": thr, **x} for x in cur]
                    # ties: keep the earlier (smaller E10 weight, shorter window, lower threshold)
                    if b and (best is None or b[0] > best[0] + 1e-9):
                        best = b
        chosen[fam], val[fam] = best[1], best[2]
        log(f"  {fam}: {best[1].label()} -> target {best[0]:.2f} ({time.time() - t0:.0f} s)")
    return chosen, val, curves


def clue_alone(checks, base: Config2, thr: float):
    """Inside D3 (the D3-clean window and margin): each clue alone, on all four tests."""
    out = {}
    for k in ("e2", "e3", "e4", "e6", "e7", "e8", "e9", "e10"):
        w = {kk: 0.0 for kk, _ in E2E7}
        if k != "e10":
            w[k] = 1.0
        cfg = replace(base, w=tuple(w.items()), w10=1.0 if k == "e10" else 0.0, thr=thr, name=f"{k} alone")
        S, _, _ = evaluate2(checks, cfg)
        out[k] = {**{c: {"detected_10s": S[c]["detected_10s"], "ci": S[c]["detected_10s_ci"], "n": S[c]["n"]} for c in CONDS},
                  "fa_per_min": S["false_alarms"]["per_min"], "fa_ci": S["false_alarms"]["ci"]}
    return out


def stability(F, m):
    sl = lambda part: next(s.slot for s in m.slots if part in s.name)  # noqa: E731
    rows = []
    for a, b in PAIRS:
        x, y = sl(a), sl(b)
        rows.append({"pair": f"{a} – {b}", "frames_together": int(F.together[x, y]),
                     "a_left_of_b_pct": round(100 * float(F.p_left[x, y]), 1), "a_ahead_of_b_pct": round(100 * float(F.p_ahead[x, y]), 1),
                     "stable_at": {f"{t:g}": {"left": bool(F.expected(t)[0][x, y] != 0), "ahead": bool(F.expected(t)[1][x, y] != 0)} for t in THRESHOLDS}})
    return {"pairs": rows, "share": {f"{t:g}": F.stable_share(t) for t in THRESHOLDS}}


def examples(checks, cfg, m, F, cfg_fa=None):
    sl = lambda part: next(s.slot for s in m.slots if part in s.name)  # noqa: E731
    _, raw = control2(checks, cfg)
    out = []
    force = ("A", sl("Aké"), sl("van Dijk"))
    got = None
    for si in starts(checks):
        err = choose(checks[si], "forced", 0, si, force=force)
        if err is None:
            continue
        r = run_trial2(checks, raw, cfg, si, err, detail=True)
        if not r["trace"]:
            continue
        if got is None or (r["detected"] is not None and got["detected"] is None) or (len(r["trace"]) > len(got["trace"]) and got["detected"] is None):
            got = r
        if r["detected"] is not None:
            break
    out.append({"title": "Aké and van Dijk swapped", "res": got})
    # a case E10 got wrong: a false alarm (all names true) on two Netherlands centre-backs / defenders
    # a case E10 got wrong: a false alarm with all names true, from E10 alone (so it is E10's own mistake);
    # two Netherlands defenders if there is one, else any Netherlands false alarm
    on, _ = control2(checks, cfg_fa or cfg, detail=True)
    wrong = None
    defenders = {s for s in range(len(F.line)) if F.team[s] == "away" and F.line[s] == 0}
    for want_def in (True, False):
        for ci, tr, team, p in on:
            if team != "away":
                continue
            tc = checks[ci].teams[team]
            t_ = tc.names[tc.truth[tc.trs.index(tr)]]
            if not want_def or (t_ in defenders and tc.names[p] in defenders):
                wrong = {"check": ci, "track": tr, "proposed": int(tc.names[p]), "truth": int(t_), "defenders": want_def}
                break
        if wrong:
            break
    out.append({"title": "A false alarm by E10 (all names true)", "res": wrong})
    return out


def run(val_cache=None, test_cache=None, log=print):
    from ..recheck.setup import load, make_ctx
    from ..v2.tune import validation_frames

    t0 = time.time()
    m, view, key = load()
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}
    build_end, _ = validation_frames(m.n_frames)
    F = learn_formation(view, key, teams, gk, build_end)  # E10 from the first 60 % only, for validation AND test
    set_formation(F, THRESHOLDS)
    log(f"formation learned from frames [0, {build_end}) ({time.time() - t0:.0f} s)")
    vctx = make_ctx(m, view, key, "validation", log=log)
    if val_cache and Path(val_cache).exists():
        vchecks = pickle.loads(Path(val_cache).read_bytes())
    else:
        vchecks = build2(vctx, F, log=log)
        if val_cache:
            Path(val_cache).write_bytes(pickle.dumps(vchecks))
    chosen, val, curves = tune(vchecks, log=log)
    log(f"tuned ({time.time() - t0:.0f} s)")
    # ---- the test part, once
    tctx = make_ctx(m, view, key, "test", log=log)
    if test_cache and Path(test_cache).exists():
        checks = pickle.loads(Path(test_cache).read_bytes())
    else:
        checks = build2(tctx, F, log=log)
        if test_cache:
            Path(test_cache).write_bytes(pickle.dumps(checks))
    res = {}
    for name in ORDER:
        S, tr, on = evaluate2(checks, chosen[name])
        res[name] = {"summary": S, "trials": tr}
    sweep = {}
    for name in ORDER:
        sweep[name] = []
        for mg in MARGINS:
            S, _, _ = evaluate2(checks, replace(chosen[name], margin=mg))
            sweep[name].append({"margin": mg, "fa_per_min": S["false_alarms"]["per_min"], "target": objective(S),
                                "A_near_10s": S["A_near"]["detected_10s"], "B_near_10s": S["B_near"]["detected_10s"], "chosen": mg == chosen[name].margin})
    best_val = max(ORDER, key=lambda n: (objective(val[n]), -ORDER.index(n)))
    alone = clue_alone(checks, chosen["D3-clean"], chosen["D3 + E10"].thr)
    br = breakdown(res[best_val]["trials"], tctx.st.roles, {"away": "Netherlands", "home": "Senegal"})
    ex = examples(checks, chosen["D3 + E10"], m, F, chosen["E10 alone (D3)"])
    log(f"test done ({time.time() - t0:.0f} s)")
    return {"m": m, "F": F, "chosen": chosen, "val": val, "curves": curves, "res": res, "sweep": sweep, "best_val": best_val,
            "alone": alone, "breakdown": br, "examples": ex, "stability": stability(F, m), "checks": checks}


def cdict(c: Config2):
    d = asdict(c)
    d["w"] = dict(c.w)
    return d


def main() -> int:
    val_cache = sys.argv[1] if len(sys.argv) > 1 else None
    test_cache = sys.argv[2] if len(sys.argv) > 2 else None
    raw = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    if raw is not None and raw.exists():
        out = pickle.loads(raw.read_bytes())
        from ..recheck.setup import load

        out["m"], _, _ = load()
        out["checks"] = pickle.loads(Path(test_cache).read_bytes())
        set_formation(out["F"], THRESHOLDS)
        out["examples"] = examples(out["checks"], out["chosen"]["D3 + E10"], out["m"], out["F"], out["chosen"]["E10 alone (D3)"])  # illustrations only
        print("loaded the raw test results (the test part is not run again)")
    else:
        out = run(val_cache, test_cache)
        if raw is not None:
            raw.write_bytes(pickle.dumps({k: v for k, v in out.items() if k not in ("m", "checks")}))
    res = out["res"]
    S = {"best_on_validation": out["best_val"], "chosen": {k: cdict(v) for k, v in out["chosen"].items()},
         "validation": {k: {c: (v[c]["detected_10s"] if isinstance(v.get(c), dict) and "detected_10s" in v[c] else None) for c in CONDS} | {"fa_per_min": v["false_alarms"]["per_min"], "target": objective(v)}
                        for k, v in out["val"].items()},
         "test": {k: v["summary"] for k, v in res.items()},
         "stayed_10s": {k: {c: stayed_rate(v["trials"], c) for c in CONDS} for k, v in res.items()},
         "clue_alone_d3": out["alone"], "stability": out["stability"], "breakdown_best": out["breakdown"], "test_margin_sweep": out["sweep"],
         "validation_curves": out["curves"],
         "honesty": "Tuned on the validation part (60-70 %); the test part (70-100 %) run once with the chosen settings. E10 learned from "
                    "0-60 % for both parts; E2-E9 for the test part learned from 0-70 % (as in the first detector and V4.4/V5). "
                    "One half of one match."}
    from .plots2 import make_all

    S["worked_examples"] = make_all(out, S, PLOTS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "detector2_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("wrote reid/results/detector2_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

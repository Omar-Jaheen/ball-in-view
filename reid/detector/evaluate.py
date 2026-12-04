"""Wrong-name detector: tune on validation, run the test part once.

    python -m reid.detector.evaluate      # ~5-10 minutes; writes reid/results/detector_*.json and reid/plots/detector/

Tuning (validation only):
  1. clue weights (0 / 1 / 2 each, E7 on/off) with D1, the simplest method, by coordinate ascent; a change is kept only
     if it raises the target by more than 0.5 points, and on a tie the setting with fewer clues wins;
  2. per method: the window L (3, 5, 10 s), the margin and, for D4, N (2-5).
  Target: the mean % detected within 10 s over the four error kinds, among settings with <= 1 false alarm a minute
  (whole screen, all names true).
"""

from __future__ import annotations

import itertools
import json
import pickle
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .cache import EVIDENCE, WINDOWS, build
from .detect import CONDS, Config, choose, control, objective, run_all, run_trial, starts, summarise, with_w

RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "detector"
METHODS = ("D1", "D2", "D3", "D4")
MARGINS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
NS = (2, 3, 4, 5)
FA_MAX = 1.0
TIE = 0.5  # points: a weight change must beat the current target by more than this


def evaluate(checks, cfg):
    tr, on = run_all(checks, cfg)
    return summarise(tr, on, checks), tr, on


def best_margin(checks, cfg, margins=MARGINS):
    """The smallest margin (most catches) with <= 1 false alarm a minute. Returns (target, cfg, summary, curve)."""
    curve, best = [], None
    for mg in sorted(margins, reverse=True):
        c = replace(cfg, margin=mg)
        S, _, _ = evaluate(checks, c)
        fa = S["false_alarms"]["per_min"]
        curve.append({"margin": mg, "fa_per_min": fa, "target": objective(S), **{f"{k}_10s": S[k]["detected_10s"] for k in CONDS}})
        if fa <= FA_MAX:
            best = (objective(S), c, S)
        else:
            break  # smaller margins only raise the false alarms further
    return best, curve


def tune(checks, log=print) -> dict:
    t0 = time.time()
    rows = []
    # 1. clue weights with D1 (one L at a time; the best L carries on)
    keys = list(EVIDENCE)
    wbest = None
    for L in WINDOWS:
        w = {k: 1.0 for k in keys}
        b, cur = best_margin(checks, with_w(Config("D1", L), w))
        score = b[0] if b else -1
        for _ in range(2):
            moved = False
            for k in keys:
                for v in ((0.0, 1.0) if k == "e7" else (0.0, 1.0, 2.0)):
                    if v == w[k]:
                        continue
                    w2 = {**w, k: v}
                    b2, _ = best_margin(checks, with_w(Config("D1", L), w2))
                    s2 = b2[0] if b2 else -1
                    fewer = sum(x > 0 for x in w2.values()) < sum(x > 0 for x in w.values())
                    if s2 > score + TIE or (fewer and s2 >= score - 1e-9):
                        w, score, b, moved = w2, s2, b2, True
            if not moved:
                break
        rows.append({"stage": "weights", "L": L, "w": dict(w), "target": score})
        log(f"  weights at L={L:g}: {w} -> target {score:.1f} ({time.time() - t0:.0f} s)")
        if wbest is None or score > wbest[1]:
            wbest = (w, score)
    W = wbest[0]
    log(f"clue weights (validation, with D1): {W}")
    # 2. per method: L, margin, N
    chosen, curves = {}, {}
    for meth in METHODS:
        best = None
        curves[meth] = []
        for L in WINDOWS:
            for N in (NS if meth == "D4" else (1,)):
                b, cur = best_margin(checks, with_w(Config(meth, L, N=N), W))
                curves[meth] += [{"L": L, "N": N, **x} for x in cur]
                if b and (best is None or b[0] > best[0] + 1e-9):
                    best = b
        chosen[meth] = best
        log(f"  {meth}: {best[1].label() if best else 'none under 1 false alarm/min'} target {best[0] if best else None} ({time.time() - t0:.0f} s)")
    order = [m for m in METHODS if chosen[m]]
    best_m = max(order, key=lambda m: (chosen[m][0], -METHODS.index(m)))
    return {"weights": W, "weight_rows": rows, "chosen": {m: chosen[m][1] for m in order}, "validation": {m: chosen[m][2] for m in order},
            "curves": curves, "best": best_m}


# --------------------------------------------------------------------------- breakdowns and the clue study (test)


def role_pair(roles, a, b):
    ra, rb = roles[a], roles[b]
    if ra.gk or rb.gk:
        return "goalkeeper involved"
    wide = lambda r: r.lane in (0, 4)  # noqa: E731
    if ra.line == rb.line and wide(ra) == wide(rb):
        return "same role"
    if ra.line == rb.line:
        return "same line"
    return "different lines"


def breakdown(trials, roles, team_name):
    def rate(T):
        if not T:
            return {"n": 0}
        hit = [t["detected"] is not None and t["detected"] <= 10 for t in T]
        return {"n": len(T), "detected_10s": round(100 * float(np.mean(hit)), 1), "left_pct": round(100 * float(np.mean([t["left"] for t in T])), 1)}

    out = {}
    for kind in ("A", "B"):
        T = [t for t in trials if t["kind"] == kind]
        d = {}
        for lo, hi, nm in ((0, 5, "0-5 m"), (5, 10, "5-10 m"), (10, 20, "10-20 m"), (20, np.inf, "> 20 m")):
            d[nm] = rate([t for t in T if lo <= t["dist"] < hi])
        if kind == "B":
            d["last position unknown"] = rate([t for t in T if not np.isfinite(t["dist"])])
        rp = {}
        for nm in ("same role", "same line", "different lines", "goalkeeper involved"):
            rp[nm] = rate([t for t in T if role_pair(roles, *t["slots"]) == nm])
        out[kind] = {"distance": d, "role_pair": rp,
                     "crowded": {"crowded": rate([t for t in T if t["crowded"]]), "open play": rate([t for t in T if not t["crowded"]])},
                     "team": {team_name[tm]: rate([t for t in T if t["team"] == tm]) for tm in ("away", "home")}}
    return out


def clue_study(checks, cfg):
    W = dict(cfg.w)
    rows = {}
    full, _, _ = evaluate(checks, cfg)
    for k in EVIDENCE:
        r = {"weight": W.get(k, 0.0)}
        alone = {kk: 0.0 for kk in EVIDENCE}
        alone[k] = W[k] if W.get(k) else 1.0
        if k != "e7":
            alone["e7"] = 0.0
        for kind, w in (("alone", alone), ("minus", {**W, k: 0.0})):
            S, _, _ = evaluate(checks, with_w(cfg, w))
            r[kind] = {"A_near_10s": S["A_near"]["detected_10s"], "A_near_ci": S["A_near"]["detected_10s_ci"],
                       "B_near_10s": S["B_near"]["detected_10s"], "B_near_ci": S["B_near"]["detected_10s_ci"],
                       "fa_per_min": S["false_alarms"]["per_min"], "fa_ci": S["false_alarms"]["ci"]}
        r["drop_A_near"] = round(full["A_near"]["detected_10s"] - r["minus"]["A_near_10s"], 1)
        r["drop_B_near"] = round(full["B_near"]["detected_10s"] - r["minus"]["B_near_10s"], 1)
        r["fa_change"] = round(r["minus"]["fa_per_min"] - full["false_alarms"]["per_min"], 3)
        rows[k] = r
    return {"full": {"A_near_10s": full["A_near"]["detected_10s"], "B_near_10s": full["B_near"]["detected_10s"],
                     "fa_per_min": full["false_alarms"]["per_min"]}, "rows": rows,
            "not_used": {"e1": "exit point: works only at a re-entry", "e5": "left together: works only at a re-entry"},
            "note": "ALONE = only that clue (its tuned weight, or 1 if tuned to 0; E7 only as itself); MINUS = all tuned clues but that one. "
                    "Same window, margin and N as tuned; no re-tuning per row."}


def examples(checks, cfg, m):
    """Aké <-> van Dijk swapped, Blind shown as "Bergwijn", and one the detector missed (Netherlands)."""
    sl = lambda part: next(s.slot for s in m.slots if part in s.name)  # noqa: E731
    _, raw_cache = control(checks, cfg)
    out = []
    for title, force in (("Aké and van Dijk swapped", ("A", sl("Aké"), sl("van Dijk"))), ('Blind shown as "Bergwijn"', ("B", sl("Blind"), sl("Bergwijn")))):
        got = None
        for si in starts(checks):
            err = choose(checks[si], "forced", 0, si, force=force)
            if err is None:
                continue
            r = run_trial(checks, raw_cache, cfg, si, err, detail=True)
            if not r["trace"]:
                continue  # left the picture at once: nothing to show
            if got is None or (r["detected"] is not None and got["detected"] is None):
                got = r
            if r["detected"] is not None:
                break
        out.append({"title": title, "res": got})
    miss, title = None, "A swap it missed"
    for cond in ("A_near", "A_rand"):
        for si in starts(checks):
            err = choose(checks[si], cond, 0, si)
            if err is None or err["team"] != "away":
                continue
            r = run_trial(checks, raw_cache, cfg, si, err, detail=True)
            if r["detected"] is None and len(r["trace"]) >= 10:  # both on screen at least 10 s, never flagged
                miss, title = r, ("A nearby swap it missed" if cond == "A_near" else "A swap it missed")
                break
        if miss is not None:
            break
    out.append({"title": title, "res": miss})
    return out


def run(log=print, val_cache=None, test_cache=None):
    from ..recheck.setup import load, make_ctx

    t0 = time.time()
    m, view, key = load()
    if val_cache and Path(val_cache).exists():
        vchecks = pickle.loads(Path(val_cache).read_bytes())
    else:
        vchecks = build(make_ctx(m, view, key, "validation", log=log), log=log)
    T = tune(vchecks, log=log)
    log(f"tuned ({time.time() - t0:.0f} s); best on validation: {T['best']}")
    # ---- the test part, once
    tctx = make_ctx(m, view, key, "test", log=log)
    if test_cache and Path(test_cache).exists():
        checks = pickle.loads(Path(test_cache).read_bytes())
    else:
        checks = build(tctx, log=log)
        if test_cache:
            Path(test_cache).write_bytes(pickle.dumps(checks))
    res = {}
    for meth, cfg in T["chosen"].items():
        S, tr, on = evaluate(checks, cfg)
        res[meth] = {"summary": S, "trials": tr}
    best = T["best"]
    bcfg = T["chosen"][best]
    sweep = {}
    for meth, cfg in T["chosen"].items():
        sweep[meth] = []
        for mg in MARGINS:
            S, _, _ = evaluate(checks, replace(cfg, margin=mg))
            sweep[meth].append({"margin": mg, "fa_per_min": S["false_alarms"]["per_min"], "A_near_10s": S["A_near"]["detected_10s"],
                                "B_near_10s": S["B_near"]["detected_10s"], "target": objective(S), "chosen": mg == cfg.margin})
    team_name = {"away": "Netherlands", "home": "Senegal"}
    br = breakdown(res[best]["trials"], tctx.st.roles, team_name)
    clues = clue_study(checks, bcfg)
    ex = examples(checks, bcfg, m)
    log(f"test done ({time.time() - t0:.0f} s)")
    return {"m": m, "T": T, "res": res, "sweep": sweep, "breakdown": br, "clues": clues, "examples": ex, "best": best, "checks": checks}


def stayed_rate(trials, cond):
    """% detected within 10 s among trials where the affected players stayed on screen at least 10 s (or were caught before)."""
    T = [t for t in trials if t["cond"] == cond and (t["checks"] >= 10 or (t["detected"] is not None and t["detected"] <= 10))]
    if not T:
        return {"n": 0}
    hit = [t["detected"] is not None and t["detected"] <= 10 for t in T]
    idx = np.random.default_rng(0).integers(0, len(hit), size=(2000, len(hit)))
    h = np.array(hit, float)
    return {"n": len(T), "detected_10s": round(100 * float(h.mean()), 1),
            "ci": [round(100 * float(np.percentile(h[idx].mean(axis=1), q)), 1) for q in (2.5, 97.5)]}


def cfg_dict(c: Config):
    d = asdict(c)
    d["w"] = dict(c.w)
    return d


def main() -> int:
    import sys

    val_cache = sys.argv[1] if len(sys.argv) > 1 else None
    test_cache = sys.argv[2] if len(sys.argv) > 2 else None
    raw = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    if raw is not None and raw.exists():
        out = pickle.loads(raw.read_bytes())
        from ..recheck.setup import load

        out["m"], _, _ = load()
        out["checks"] = pickle.loads(Path(test_cache).read_bytes())
        out["examples"] = examples(out["checks"], out["T"]["chosen"][out["best"]], out["m"])  # illustrations only: no number changes
        print("loaded the raw test results (the test part is not run again)")
    else:
        out = run(val_cache=val_cache, test_cache=test_cache)
        if raw is not None:
            raw.write_bytes(pickle.dumps({k: v for k, v in out.items() if k not in ("m", "checks")}))
    T = out["T"]
    S = {"best_on_validation": out["best"], "weights": T["weights"], "weight_rows": T["weight_rows"],
         "chosen": {k: cfg_dict(v) for k, v in T["chosen"].items()},
         "validation": {k: {c: {kk: vv for kk, vv in v[c].items() if kk != "curve"} if isinstance(v[c], dict) else v[c] for c in v} for k, v in T["validation"].items()},
         "test": {k: v["summary"] for k, v in out["res"].items()}, "validation_curves": T["curves"], "test_margin_sweep": out["sweep"],
         "breakdown_best": out["breakdown"],
         "stayed_10s": {meth: {c: stayed_rate(v["trials"], c) for c in CONDS} for meth, v in out["res"].items()},
         "rules": {"check_every_s": 1, "confirm_checks": 2, "trial_every_s": 5, "trial_len_s": 60, "seeds": 5, "near_m": 10, "fa_max_per_min": FA_MAX},
         "honesty": "All settings tuned on the validation part (60-70 % of the half); the test part (70-100 %) was run once with them. "
                    "The margin sweep on the test part is shown only as a trade-off curve, not used to choose anything. One half of one match: "
                    "confirm on another match."}
    from .plots import make_all

    S["worked_examples"] = make_all(out, S, PLOTS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "detector_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "detector_evidence.json").write_text(json.dumps(out["clues"], indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("wrote reid/results/detector_summary.json, detector_evidence.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

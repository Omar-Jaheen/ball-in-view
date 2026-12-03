"""Run B: tune on validation, then run the test part ONCE for everything (chained re-checks, injected errors, evidence study).

    python -m reid.recheck.evaluate      # ~30-45 minutes on 16 cores; writes reid/results/recheck_*.json and reid/plots/recheck/
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..v2.evaluate import acc, pct
from ..v5.model import replay5
from .engine import EVIDENCE, GK_MARGIN, R2_EVIDENCE, Method
from .setup import load, make_ctx
from .trials import CONDS, _count_starts, _forced, pool, run_chained, run_trials, summarise
from .tune import OFFSETS, tune_all

RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "recheck"
ORDER = ("R0", "R1", "R2", "R3", "R4")
N_BOOT = 2000
SCEN = ("neighbour pair", "crowded box", "long absence, many in reach", "group entry", "same spot")
ENTRY_ONLY = ("e1", "e5")
SENS_M2 = (4.0, 8.0, 16.0)  # R2's margin sweep for the paper test (NOT tuned: shows the catch / false-alarm trade-off)  # evidence that only acts at a re-entry: "not applicable" for mid-play errors


def method_dict(m: Method) -> dict:
    d = asdict(m)
    d["w"] = dict(m.w)
    return d


# --------------------------------------------------------------------------- chained summaries


def chained_summary(runs: list, base_runs: list | None = None) -> dict:
    segs = [(r["offset"], s["segment"], s) for r in runs for s in r["segments"] if s["identity"] is not None]
    v = np.array([s["identity"] for _, _, s in segs])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    out = {"identity": pct(v.mean()), "ci": [pct(np.percentile(v[idx].mean(axis=1), 2.5)), pct(np.percentile(v[idx].mean(axis=1), 97.5))], "segments": len(v)}
    if base_runs is not None:
        b = {(r["offset"], s["segment"]): s["identity"] for r in base_runs for s in r["segments"] if s["identity"] is not None}
        d = np.array([s["identity"] - b[(o, i)] for o, i, s in segs if (o, i) in b])
        out["better_segments"], out["worse_segments"] = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        di = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
        out["diff_vs_R0"] = round(100 * float(d.mean()), 1)
        out["diff_ci"] = [round(100 * float(np.percentile(di, 2.5)), 1), round(100 * float(np.percentile(di, 97.5)), 1)]
    E = [e for r in runs for e in r["entries"]]
    n = len(E)
    out["entries_per_run"] = round(n / len(runs), 1)
    out["right_at_entry"] = pct(np.mean([e["entry"] == e["truth"] for e in E])) if n else None
    for sec in (5, 10):
        on = [e for e in E if e["at"].get(sec) is not None]
        out[f"right_at_{sec}s"] = pct(np.mean([e["at"][sec] == e["truth"] for e in on])) if on else None
        out[f"on_screen_at_{sec}s"] = len(on)
    out["curve"] = []
    for sec in range(0, 11):
        on = [e for e in E if (sec == 0 or e["at"].get(sec) is not None)]
        out["curve"].append(pct(np.mean([(e["entry"] if sec == 0 else e["at"][sec]) == e["truth"] for e in on])) if on else None)
    ch = [c for r in runs for c in r["changes"]]
    out["changes_per_run"] = round(len(ch) / len(runs), 1)
    out["changes_right_per_run"] = round(sum(c[3] == c[4] for c in ch) / len(runs), 1)
    out["changes_wrong_per_run"] = round(sum(c[3] != c[4] for c in ch) / len(runs), 1)
    out["changes_by"] = {k: round(sum(1 for c in ch if c[5] == k) / len(runs), 1) for k in ("R1", "R2", "R3")}
    out["scenarios"] = {}
    for sc in SCEN:
        es = [e for e in E if sc in e["tags"]]
        on = [e for e in es if e["at"].get(10) is not None]
        out["scenarios"][sc] = {"n": len(es), "right_at_entry": pct(np.mean([e["entry"] == e["truth"] for e in es])) if es else None,
                                "right_at_10s": pct(np.mean([e["at"][10] == e["truth"] for e in on])) if on else None, "n_at_10s": len(on)}
    return out


def caught_ci(trials, cond, within=10.0):
    T = [x for x in trials if x["cond"] == cond and x["eligible"]]
    if not T:
        return None
    hit = np.array([x["caught"] is not None and x["caught"] <= within for x in T], float)
    idx = np.random.default_rng(0).integers(0, len(T), size=(N_BOOT, len(T)))
    return {"pct": pct(hit.mean()), "ci": [pct(np.percentile(hit[idx].mean(axis=1), 2.5)), pct(np.percentile(hit[idx].mean(axis=1), 97.5))], "n": len(T)}


# --------------------------------------------------------------------------- main run


def run(log=print, tuned_cache: Path | None = None):
    t0 = time.time()
    m, view, key = load()
    if tuned_cache is not None and tuned_cache.exists():
        T = pickle.loads(tuned_cache.read_bytes())
        log("tuning: loaded the validation-only tuning result")
    else:
        val = make_ctx(m, view, key, "validation", log=log)
        T = tune_all(val, log=log)
        if tuned_cache is not None:
            tuned_cache.write_bytes(pickle.dumps(T))
    methods = T["methods"]
    best = T["best"]
    log(f"tuned ({time.time() - t0:.0f} s); best method on validation: {best}")

    test = make_ctx(m, view, key, "test", log=log)
    # BASE check: independent top-1 of V4.4 + goalkeeper filter (must be V5's 89.4 %)
    lg = replay5(view, key, test.slot_teams, test.gk_slots, test.start, test.models, test.p3, test.clue_fn, test.sp, test.L.gk, GK_MARGIN)
    base_top1 = pct(acc(lg.results, 1))
    log(f"BASE independent top-1 on the test part: {base_top1} %")
    assert base_top1 == 89.4, base_top1

    bm = methods[best]
    ev_alone, ev_minus = {}, {}
    wb = dict(bm.w)
    for k in EVIDENCE:
        if k == "e6" and not wb.get("e6"):
            continue
        ev_alone[k] = replace(bm.with_w(**{k: wb[k] if wb[k] else 1.0}), only=(k,), name=f"{best} only {k}")
        ev_minus[k] = replace(bm, drop=(k,), name=f"{best} minus {k}")
    r2 = methods["R2"]
    sens = {f"R2_m2_{v:g}": replace(r2, m2=v, name=f"R2 m2={v:g}") for v in SENS_M2 if v != r2.m2}
    with pool("test") as p:
        n_starts = p.map(_count_starts, [0])[0]
        log(f"pool ready ({time.time() - t0:.0f} s); {n_starts} trial starts")
        chained = run_chained(p, {k: methods[k] for k in ORDER}, OFFSETS, detail_for=best)
        log(f"chained done ({time.time() - t0:.0f} s)")
        injection = run_trials(p, {k: methods[k] for k in ORDER}, n_starts)
        log(f"injection done ({time.time() - t0:.0f} s)")
        sens_ch = run_chained(p, sens, OFFSETS)
        sens_tr = run_trials(p, sens, n_starts)
        log(f"R2 margin sweep done ({time.time() - t0:.0f} s)")
        abl_ch = run_chained(p, {**{f"alone_{k}": v for k, v in ev_alone.items()}, **{f"minus_{k}": v for k, v in ev_minus.items()}}, OFFSETS)
        log(f"evidence (chained) done ({time.time() - t0:.0f} s)")
        abl_tr = run_trials(p, {**{f"alone_{k}": v for k, v in ev_alone.items()}, **{f"minus_{k}": v for k, v in ev_minus.items()}}, n_starts)
        log(f"evidence (injection) done ({time.time() - t0:.0f} s)")
        slot = {s.name: s.slot for s in m.slots}
        nm = lambda part: next(s.slot for s in m.slots if part in s.name)  # noqa: E731
        forced = {}
        for label, force in (("ake_vandijk", ("A", nm("Aké"), nm("van Dijk"))), ("blind_as_bergwijn", ("B", nm("Blind"), nm("Bergwijn")))):
            forced[label] = {k: p.map(_forced, [(methods[k], force, None)])[0] for k in ("R0", best)}
        log(f"worked examples done ({time.time() - t0:.0f} s)")
    del slot
    return {"m": m, "test": test, "T": T, "best": best, "methods": methods, "base_top1": base_top1, "chained": chained, "injection": injection,
            "abl_ch": abl_ch, "abl_tr": abl_tr, "ev_alone": ev_alone, "ev_minus": ev_minus, "forced": forced,
            "sens": sens, "sens_ch": sens_ch, "sens_tr": sens_tr}


def build_summary(out) -> dict:
    T, ch = out["T"], out["chained"]
    S = {"base_check": {"independent_top1": out["base_top1"], "expected": 89.4},
         "tuned": {k: method_dict(v) for k, v in out["methods"].items()}, "best_on_validation": out["best"],
         "validation_identity": {k: {"identity": pct(v[0]), "changes": v[1], "changes_right": v[2]} for k, v in T["validation"].items()},
         "test": {k: chained_summary(ch[k], None if k == "R0" else ch["R0"]) for k in ORDER},
         "offsets": list(OFFSETS), "segment_s": 120, "evidence_power_validation": T.get("power"),
         "honesty": "Every setting was tuned on the validation part (60-70 % of the half); the test part (70-100 %) was run once with "
                    "those settings for every table here. Ideas came from studying earlier test failures; confirm on another match."}
    return S


def injection_summary(out) -> dict:
    sens = {k: {"m2": out["sens"][k].m2, "identity": chained_summary(out["sens_ch"][k], out["chained"]["R0"]), "trials": summarise(out["sens_tr"][k])}
            for k in out["sens"]}
    return {"methods": {k: summarise(out["injection"][k]) for k in ORDER}, "best": out["best"], "r2_margin_sweep_not_tuned": sens,
            "note": "R1 acts only at a re-entry (and R3's own addition too), so a mid-play error can be caught only by R2's periodic re-check "
                    "(included in R2, R3, R4) or when the affected player leaves and comes back (re-named at his entry)."}


def evidence_summary(out) -> dict:
    rows = {}
    base_ch = chained_summary(out["chained"][out["best"]])
    base_tr = out["injection"][out["best"]]
    full = {"identity": base_ch["identity"], **{c: caught_ci(base_tr, c) for c in ("A_near", "B_near")},
            "false_alarms": summarise(base_tr)["control"]}
    w = dict(out["methods"][out["best"]].w)
    for k in EVIDENCE:
        if f"alone_{k}" not in out["abl_ch"]:
            rows[k] = {"status": "not in the best method (weight 0 on validation)"}
            continue
        r = {"weight": w.get(k)}
        for kind in ("alone", "minus"):
            chs = chained_summary(out["abl_ch"][f"{kind}_{k}"])
            tr = out["abl_tr"][f"{kind}_{k}"]
            cell = {"identity": chs["identity"], "identity_ci": chs["ci"]}
            for c in ("A_near", "B_near"):
                cell[c] = "not applicable (acts only at a re-entry)" if (k in ENTRY_ONLY and kind == "alone") else caught_ci(tr, c)
            cell["false_alarms"] = summarise(tr)["control"]
            r[kind] = cell
        r["drop_identity"] = round(full["identity"] - r["minus"]["identity"], 1)
        for c in ("A_near", "B_near"):
            a = r["minus"][c]
            r[f"drop_{c}"] = None if (k in ENTRY_ONLY or not isinstance(a, dict) or not full[c]) else round(full[c]["pct"] - a["pct"], 1)
        rows[k] = r
    return {"best": out["best"], "full": full, "rows": rows,
            "note": "EACH ALONE = only that evidence decides the re-check (its tuned weight; weight 1 if tuned to 0); ALL MINUS ONE = everything "
                    "except it. Settings as tuned on validation, no re-tuning per row. E1 and E5 act only at a re-entry: not applicable to mid-play errors."}


def main() -> int:
    """python -m reid.recheck.evaluate [tuning cache] [raw-results pickle]
    The raw test results are pickled right after the run, so summaries and plots can be rebuilt without running the test again."""
    import sys

    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    raw = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if raw is not None and raw.exists():
        out = pickle.loads(raw.read_bytes())
        m, view, key = load()
        out["m"], out["test"] = m, make_ctx(m, view, key, "test")  # the learned pieces only; no replay is run
        print("loaded the raw test results (the test part is not run again)")
    else:
        out = run(tuned_cache=cache)
        if raw is not None:
            raw.write_bytes(pickle.dumps({k: v for k, v in out.items() if k not in ("m", "test")}))
    RESULTS.mkdir(parents=True, exist_ok=True)
    S = build_summary(out)
    I = injection_summary(out)
    E = evidence_summary(out)
    from .plots import make_all

    S["worked_examples"], S["fingerprint"], S["e9_choice"] = make_all(out, S, I, E, PLOTS)
    (RESULTS / "recheck_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "recheck_injection.json").write_text(json.dumps(I, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "recheck_evidence.json").write_text(json.dumps(E, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "recheck_tuning_rows.json").write_text(json.dumps(out["T"]["rows"], indent=1, default=str), encoding="utf-8")
    print("wrote reid/results/recheck_summary.json, recheck_injection.json, recheck_evidence.json, recheck_tuning_rows.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""V4.4 (V4.3 with fixed scoring), V4.4 + empty slot, and "V4.3 + one fix" ablations; bootstrap CIs.

    python -m reid.v44.evaluate        # about 3 minutes; writes reid/results/v4_4_* and reid/plots/v4_4/
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from ..data import build_view, load_export, split_frame
from ..evaluate import topk_hit
from ..v2.evaluate import acc, pct
from ..v2.replay import METHODS as V2_METHODS
from ..v2.replay import Context, replay_v2
from ..v2.tune import validation_frames
from ..v3.evaluate import PAIRS, mcnemar, mixups, slot_by_shirt
from ..v3.model import distance_v3
from ..v41.core import GateParams, replay_clue
from ..v41.evaluate import BUCKETS, EXPORT, build_part, saved_params, truth_away
from ..v41.tune import build_set
from ..v42.company import clue42
from ..v43.clue import Clue43Cfg, crowd_count, in_box
from ..v43.evaluate import v42_settings
from ..v43.structure import learn_structure
from .model import Score44, make_clue_fn, replay44, train_slots
from .tune import BIG_U, C_SLOT, MARGINS, SMALL_U, arrays, event_facts, search

RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "v4_4"
ROWS = ("random", "last_seen", "v3", "v42", "v43", "v44", "v44_slot", "fix1", "fix2", "fix3", "fix4")
LABEL = {"random": "Random", "last_seen": "Last seen", "v3": "V3", "v42": "V4.2", "v43": "V4.3", "v44": "V4.4", "v44_slot": "V4.4 + empty slot",
         "fix1": "V4.3 + fix 1 (compare)", "fix2": "V4.3 + fix 2 (one gate)", "fix3": "V4.3 + fix 3 (small weight)", "fix4": "V4.3 + fix 4 (better order)", "v1": "V1"}
N_BOOT = 2000


def v43_settings():
    s = json.loads((RESULTS / "v4_3_summary.json").read_text(encoding="utf-8"))
    c = s["chosen"]["v43"]
    c42, _ = v42_settings()
    cfg = Clue43Cfg("structural", c["dist"], c["a"], c["b"], c["crowd_factor"], float(c["crowd_n"]), True, c42)
    return cfg, c["u_max"], c["u_half"], s


def run(log=print):
    t0 = time.time()
    m = load_export(EXPORT)
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}  # only for V3's team picture, as in V3
    split = split_frame(m.n_frames)
    build_end, valid_end = validation_frames(m.n_frames)
    v2, p3, _ = saved_params()
    c42, g42 = v42_settings()
    cfg43, u43, h43, s43 = v43_settings()
    val, val_abs = build_part("validation", view, key, teams, gk, m.n_slots, build_end, build_end, valid_end, v2, p3)
    test, test_abs = build_part("test", view, key, teams, gk, m.n_slots, split, split, m.n_frames, v2, p3)
    for part, end in ((val, build_end), (test, split)):
        part.st = learn_structure(view, key, teams, gk, end)
        part.sm = train_slots(view, key, teams, gk, end, part.st)
        part.cm = part.cms[(c42.grid, c42.radius)]
    log(f"parts built ({time.time() - t0:.0f} s)")

    # ---------------- tuning on validation
    vs = build_set(view, key, teams, gk, val.models, p3, build_end, valid_end)
    facts = event_facts(vs)
    off = {"center": False, "event_gate": False}
    base_old = arrays(vs, make_clue_fn(val.st, val.cm, cfg43, False))
    base_new = arrays(vs, make_clue_fn(val.st, val.cm, cfg43, True))
    desc43 = {"dist": cfg43.dist, "a": cfg43.a, "b": cfg43.b, "crowd_factor": cfg43.crowd_factor, "crowd_n": cfg43.crowd_n}
    chosen, rows = {}, []
    for k, A, flags, ugrid, margins in (("fix1", base_old, {"center": True, "event_gate": False}, BIG_U, (math.inf,)),
                                         ("fix2", base_old, {"center": False, "event_gate": True}, BIG_U, (math.inf,)),
                                         ("fix3", base_old, off, SMALL_U, MARGINS),
                                         ("fix4", base_new, off, BIG_U, (math.inf,))):
        b, r = search(vs, [(desc43, A)], facts, k, ugrid, flags, margins)
        chosen[k], rows = {**b, "flags": flags, "better_order": k == "fix4", "cfg": cfg43}, rows + r
    cfgs = []
    for dist, (a, b), (cf, cn) in itertools.product((20.0, 30.0, 40.0), ((1, 0), (0, 1), (1, 1), (1, 0.5), (0.5, 1)),
                                                    ((1.0, math.inf), (0.0, 4), (0.5, 4), (0.0, 6), (0.5, 6))):
        cfg = Clue43Cfg("structural", dist, a, b, cf, cn, True, c42)
        cfgs.append(({"dist": dist, "a": a, "b": b, "crowd_factor": cf, "crowd_n": cn}, arrays(vs, make_clue_fn(val.st, val.cm, cfg, True)), cfg))
    b44, r = search(vs, [(d, A) for d, A, _ in cfgs], facts, "v44", SMALL_U, {"center": True, "event_gate": True}, MARGINS)
    cfg44 = next(c for d, _, c in cfgs if all(d[k] == b44[k] for k in d))
    chosen["v44"] = {**b44, "flags": {"center": True, "event_gate": True}, "better_order": True, "cfg": cfg44}
    rows += r
    A_slot = arrays(vs, make_clue_fn(val.st, val.cm, cfg44, True, val.sm))
    bs, r = search(vs, [({k: b44[k] for k in ("dist", "a", "b", "crowd_factor", "crowd_n")}, A_slot)], facts, "v44_slot", SMALL_U,
                   {"center": True, "event_gate": True}, MARGINS, C_SLOT)
    chosen["v44_slot"] = {**bs, "flags": {"center": True, "event_gate": True}, "better_order": True, "cfg": cfg44, "slot": True}
    rows += r
    log(f"tuned ({time.time() - t0:.0f} s): " + ", ".join(f"{k} {v['top1']:.3f}" for k, v in chosen.items()))

    # ---------------- every row on validation and test
    for part, absm in ((val, val_abs), (test, test_abs)):
        ctx = Context(absm, v2)
        R = part.results
        for k in ("random", "last_seen", "v1"):
            R[k] = replay_v2(view, key, teams, part.start, V2_METHODS[k], ctx, end=part.end).results
        R["v3"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, None, GateParams(0.0), end=part.end).results
        R["v42"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, lambda ev, cm=part.cm: clue42(ev, cm, c42), g42, end=part.end).results
        R["v43"] = replay44(view, key, teams, gk, part.start, part.models, p3, make_clue_fn(part.st, part.cm, cfg43, False),
                            Score44(u43, h43, False, False), end=part.end).results
        for k, c in chosen.items():
            fn = make_clue_fn(part.st, part.cm, c["cfg"], c["better_order"], part.sm if c.get("slot") else None)
            sp = Score44(c["u_max"], c["u_half"], c["flags"]["center"], c["flags"]["event_gate"], c["margin"], c.get("c_slot", 0.0))
            R[k] = replay44(view, key, teams, gk, part.start, part.models, p3, fn, sp, end=part.end).results
        log(f"{part.name}: rows done ({time.time() - t0:.0f} s)")
    assert pct(acc(test.results["v43"], 1)) == s43["test"]["all"]["v43"]["top1"], "V4.3 row does not reproduce V4.3"
    return {"m": m, "view": view, "key": key, "teams": teams, "gk": gk, "p3": p3, "c42": c42, "val": val, "test": test,
            "chosen": chosen, "rows": rows, "cfg43": cfg43}


# --------------------------------------------------------------------------- summary


def correctness(R, keys, tracks):
    out = {}
    for k in keys:
        by = {r.event.track: topk_hit(r.ranking, r.truth, 1) for r in R[k]}  # tie-aware, as in the tables (random = expected value)
        out[k] = np.array([by[t] for t in tracks], dtype=float)
    return out


def bootstrap(C: dict, n_boot=N_BOOT, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    E = len(next(iter(C.values())))
    idx = rng.integers(0, E, size=(n_boot, E))
    out = {}
    for k, v in C.items():
        means = v[idx].mean(axis=1)
        out[k] = [pct(np.percentile(means, 2.5)), pct(np.percentile(means, 97.5))]
    for base in ("v3", "v42"):
        for k in C:
            if k == base:
                continue
            d = (C[k] - C[base])[idx].mean(axis=1)
            out[f"{k}-{base}"] = [round(100 * float(np.percentile(d, 2.5)), 1), round(100 * float(np.percentile(d, 97.5)), 1)]
    return out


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
    E = len(tracks)
    s = {"events": E, "hard_n": len(hard), "group_n": len(grp), "held_n": len(held), "crowded_n": len(crowd),
         "all": {k: {"top1": pct(acc(R[k], 1)), "ci": ci[k], "top3": pct(acc(R[k], 3))} for k in ROWS},
         "diff_ci": {k: v for k, v in ci.items() if "-" in k},
         "hard": {k: pct(acc(sub(R[k], hard), 1)) for k in ROWS}, "group": {k: pct(acc(sub(R[k], grp), 1)) for k in ROWS},
         "held": {k: pct(acc(sub(R[k], held), 1)) for k in ROWS}, "moving": {k: pct(acc(sub(R[k], tset - held), 1)) for k in ROWS},
         "crowded": {k: pct(acc(sub(R[k], crowd), 1)) for k in ROWS}, "not_crowded": {k: pct(acc(sub(R[k], tset - crowd), 1)) for k in ROWS},
         "by_time_away": {}, "pairs": [],
         "significance": {f"{k}_vs_{b}": mcnemar(R[k], R[b]) for b in ("v3", "v42") for k in ("v43", "v44", "v44_slot", "fix1", "fix2", "fix3", "fix4") + (("v42",) if b == "v3" else ())}}
    half = [abs(ci["v44-v3"][1] - ci["v44-v3"][0]) / 2, abs(ci["v44-v42"][1] - ci["v44-v42"][0]) / 2]
    s["meaningful"] = {"one_event_points": round(100 / E, 2), "ci_half_width_points_single": round((ci["v3"][1] - ci["v3"][0]) / 2, 1),
                       "ci_half_width_points_paired_v44_v3": round(half[0], 1), "ci_half_width_points_paired_v44_v42": round(half[1], 1),
                       "events_needed_paired_v44_v3": int(round(half[0] / 100 * E)), "events_needed_paired_v44_v42": int(round(half[1] / 100 * E))}
    for n, lo, hi in BUCKETS:
        tr = {t for t, a in away.items() if lo <= a < hi}
        s["by_time_away"][n] = {"n": len(tr), **{k: pct(acc(sub(R[k], tr), 1)) for k in ROWS}}
    for (ta, ja), (tb, jb), name in PAIRS:
        a, b = slot_by_shirt(m, ta, ja), slot_by_shirt(m, tb, jb)
        s["pairs"].append({"pair": name, **{k: mixups(R[k], a, b) for k in ("v3", "v42", "v43", "v44", "v44_slot")}})
    by3 = {r.event.track: r for r in R["v3"]}
    close = set()
    for r in R["v3"]:
        tc = next((c for c in r.event.candidates if c.slot == r.truth), None)
        if tc is not None and not r.decided and distance_v3(tc, r.event.entry_xy, r.event.t, p3) <= 5:
            close.add(r.event.track)
    s["close_exit"] = {"n": len(close), "v3_right": sum(by3[t].correct for t in close)}
    for k in ("v42", "v43", "v44", "v44_slot", "fix1", "fix2", "fix3", "fix4"):
        byk = {r.event.track: r for r in R[k]}
        s["close_exit"][k] = {"broke": sum(by3[t].correct and not byk[t].correct for t in close), "fixed": sum((not by3[t].correct) and byk[t].correct for t in close)}
    return s


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}".rstrip("0").rstrip(".")


def tables(S) -> str:
    L = ["# V4.4 vs V3, V4.2, V4.3 (fixed camera, independent scoring)", "", "## Chosen settings (validation only)", "",
         "| version | dist | a | b | crowd | u_max | u_half | near-tie margin | slot weight | validation top-1 |", "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for k, c in S["chosen"].items():
        L.append(f"| {LABEL[k]} | {c['dist']} | {c['a']} | {c['b']} | ×{c['crowd_factor']} if ≥{c['crowd_n']} | {c['u_max']} | {c['u_half']} | {c['margin']} | {c.get('c_slot', 0)} | {pct(c['top1'])} |")
    for part in ("test", "validation"):
        x = S[part]
        mm = x["meaningful"]
        L += ["", f"## {part.upper()} ({x['events']} re-entries; hard {x['hard_n']}; group {x['group_n']}; held {x['held_n']}; crowded {x['crowded_n']})", "",
              f"One event = {mm['one_event_points']} points. A single top-1 has a 95 % CI of about ±{mm['ci_half_width_points_single']} points; "
              f"a paired difference V4.4 − V3 needs about ±{mm['ci_half_width_points_paired_v44_v3']} points ({mm['events_needed_paired_v44_v3']} events) to be meaningful, "
              f"V4.4 − V4.2 about ±{mm['ci_half_width_points_paired_v44_v42']} points ({mm['events_needed_paired_v44_v42']} events).", "",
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
        L += ["", f"Close exit point (truth's predicted spot within 5 m, not the quick match): {ce['n']}, V3 right {ce['v3_right']}.", "", "| version | broke | fixed |", "| --- | ---: | ---: |"]
        for k in ("v42", "v43", "v44", "v44_slot", "fix1", "fix2", "fix3", "fix4"):
            L.append(f"| {LABEL[k]} | {ce[k]['broke']} | {ce[k]['fixed']} |")
        L += ["", "| pair | V3 | V4.2 | V4.3 | V4.4 | V4.4 + slot |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for p in x["pairs"]:
            L.append(f"| {p['pair']} | {p['v3']} | {p['v42']} | {p['v43']} | {p['v44']} | {p['v44_slot']} |")
    if "failures" in S:
        f = S["failures"]
        L += ["", f"## Failure report (test; best version = {LABEL[f['best']]})", "",
              "| scenario | n | best's errors | share of best's errors | winnable (another version right) | V3 | V4.2 | V4.3 | V4.4 |", "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |"]
        for row in f["table"]:
            L.append(f"| {row['scenario']} | {row['n']} | {row['best_errors']} | {row['share_of_errors']} % | {row['winnable']} | " +
                     " | ".join(f"{row[k]['acc']} % ({row[k]['right']}/{row['n']})" for k in ("v3", "v42", "v43", "v44")) + " |")
    return "\n".join(L) + "\n"


def build_summary(out) -> dict:
    chosen = {k: {kk: vv for kk, vv in v.items() if kk not in ("cfg",)} for k, v in out["chosen"].items()}
    return {"chosen": chosen, "validation": summarise_part(out["val"], out["m"], out["p3"]), "test": summarise_part(out["test"], out["m"], out["p3"]),
            "honesty": "Designed after studying the test part (DIAG_PARTNER.md, REPORT_V4_1_2.md, REPORT_V4_3.md). Settings chosen on validation only; confirm on new data."}


def main() -> int:
    out = run()
    S = build_summary(out)
    from .failures import failure_report

    S["failures"] = failure_report(out, S)
    (RESULTS / "v4_4_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "v4_4_tables.md").write_text(tables(S), encoding="utf-8")
    with open(RESULTS / "v4_4_tuning_grid.csv", "w", newline="", encoding="utf-8") as fh:
        fields = sorted({k for r in out["rows"] for k in r})
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out["rows"])
    from .plots import make_all

    for p in make_all(out, S, PLOTS):
        print(f"wrote {p}")
    print("wrote reid/results/v4_4_summary.json, v4_4_tables.md, v4_4_tuning_grid.csv (failure report inside v4_4_tables.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

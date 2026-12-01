"""V4.1 and V4.2 vs V3 and V4 on the fixed-camera export (independent scoring).

    python -m reid.v41.evaluate        # about 3 minutes; writes reid/results/v4_1_2_* and reid/plots/v4_1_2/

1. Tune V4.1 and V4.2 on validation only (maps/tables from frames [0, 60%), re-entries [60%, 70%)).
2. Run every row once on validation (same maps) and once on the test (maps from [0, 70%),
   re-entries [70%, 100%)): random, last seen, V3, V4, V4.1, V4.2 (+ V1 for the hard-event set).
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import build_view, load_export, split_frame
from ..model import Grid, train_heatmaps
from ..v2.evaluate import acc, pct
from ..v2.model import V2Params
from ..v2.replay import METHODS as V2_METHODS
from ..v2.replay import Context, replay_v2
from ..v2.tune import validation_frames
from ..v3.evaluate import PAIRS, mcnemar, mixups, slot_by_shirt
from ..v3.model import V3Params, distance_v3
from ..v3.replay import train_models
from ..v4.partner import PartnerCfg, train_partners
from ..v4.replay import V4Params, replay_v4
from ..v42.company import GRIDS, RADII, Clue42Cfg, clue42, train_company
from .clue import Clue41Cfg, clue41
from .core import GATE_S, GateParams, replay_clue
from .tune import build_set, search

EXPORT = Path("exports") / "3812"
RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "v4_1_2"
ROWS = ("random", "last_seen", "v3", "v4", "v41", "v42")
LABEL = {"random": "Random", "last_seen": "Last seen", "v3": "V3", "v4": "V4", "v41": "V4.1 (fixed partner clue)", "v42": "V4.2 (zone company)", "v1": "V1"}
BUCKETS = (("< 1 s", 0, 1), ("1-2 s", 1, 2), ("2-5 s", 2, 5), ("5-10 s", 5, 10), ("10-20 s", 10, 20), ("20-30 s", 20, 30), ("> 30 s", 30, math.inf))
ALPHAS = (10.0, 50.0, 200.0)
MIN_NS = (30.0, 100.0)


def saved_params():
    s = json.loads((RESULTS / "v4_summary.json").read_text(encoding="utf-8"))
    v2 = V2Params(**s["settings_kept"]["v2"])
    p3 = V3Params(**s["settings_kept"]["v3"])
    c = s["tuning"]["chosen"]["v4"]
    p4 = V4Params(p3, c["u_max"], c["u_half"], PartnerCfg(c["partner_cell"], float(c["partner_dist"]), c["partner_who"], c["partner_mix"]))
    return v2, p3, p4


@dataclass
class Part:
    name: str
    train_end: int
    start: int
    end: int
    models: dict
    pm: object
    cms: dict
    results: dict  # row -> list[V2Result]


def build_part(name, view, key, teams, gk, n_slots, train_end, start, end, v2: V2Params, p3: V3Params):
    abs_models = {c: train_heatmaps(view, key, n_slots, train_end, Grid(c)) for c in {5.0, v2.cell, p3.cell}}
    models = train_models(view, key, teams, gk, train_end, {(p3.variant, p3.cell)} | {("abs", c) for c in abs_models}, abs_models)
    pm = train_partners(view, key, teams, train_end, 5.0)
    cms = train_company(view, key, n_slots, train_end)
    return Part(name, train_end, start, end, models, pm, cms, {}), abs_models


def truth_away(r) -> float:
    c = next((c for c in r.event.candidates if c.slot == r.truth), None)
    return math.inf if c is None else c.time_away(r.event.t)


def bucket(a):
    for n, lo, hi in BUCKETS:
        if lo <= a < hi:
            return n
    return BUCKETS[-1][0]


def summarise_part(part: Part, m, p3: V3Params) -> dict:
    R = part.results
    tracks = {r.event.track for r in R["v1"]}
    hard = {r.event.track for r in R["v1"] if not r.decided}
    grp = {r.event.track for r in R["v1"] if r.group_size >= 2}
    held = {r.event.track for r in R["v1"] if r.event.camera_held}
    away = {r.event.track: truth_away(r) for r in R["v1"]}
    sub = lambda res, tr: [r for r in res if r.event.track in tr]  # noqa: E731
    keys = ROWS
    s = {
        "events": len(tracks), "hard_n": len(hard), "group_n": len(grp), "held_n": len(held),
        "all": {k: {"top1": pct(acc(R[k], 1)), "top3": pct(acc(R[k], 3))} for k in keys},
        "hard": {k: pct(acc(sub(R[k], hard), 1)) for k in keys},
        "group": {k: pct(acc(sub(R[k], grp), 1)) for k in keys},
        "held": {k: pct(acc(sub(R[k], held), 1)) for k in keys},
        "moving": {k: pct(acc(sub(R[k], tracks - held), 1)) for k in keys},
        "by_time_away": {},
        "significance": {
            "v41_vs_v3": mcnemar(R["v41"], R["v3"]), "v42_vs_v3": mcnemar(R["v42"], R["v3"]),
            "v41_vs_v4": mcnemar(R["v41"], R["v4"]), "v42_vs_v41": mcnemar(R["v42"], R["v41"]),
            "v4_vs_v3": mcnemar(R["v4"], R["v3"]),
        },
        "pairs": [],
    }
    for n, lo, hi in BUCKETS:
        tr = {t for t, a in away.items() if lo <= a < hi}
        s["by_time_away"][n] = {"n": len(tr), **{k: pct(acc(sub(R[k], tr), 1)) for k in keys}}
    for (ta, ja), (tb, jb), name in PAIRS:
        a, b = slot_by_shirt(m, ta, ja), slot_by_shirt(m, tb, jb)
        s["pairs"].append({"pair": name, **{k: mixups(R[k], a, b) for k in ("v3", "v4", "v41", "v42")}})
    # overruled a close exit point: truth's predicted spot within 5 m, V3 right (not by the quick match), version wrong
    by3 = {r.event.track: r for r in R["v3"]}
    close = set()
    for r in R["v3"]:
        tc = next((c for c in r.event.candidates if c.slot == r.truth), None)
        if tc is not None and not r.decided and distance_v3(tc, r.event.entry_xy, r.event.t, p3) <= 5:
            close.add(r.event.track)
    s["close_exit"] = {"n": len(close), "v3_right": sum(by3[t].correct for t in close)}
    for k in ("v4", "v41", "v42"):
        byk = {r.event.track: r for r in R[k]}
        s["close_exit"][k] = {"broke": sum(by3[t].correct and not byk[t].correct for t in close),
                              "fixed": sum((not by3[t].correct) and byk[t].correct for t in close)}
    # how often the clue is switched on (time gate for the truth x agreement)
    s["switch"] = {}
    for k in ("v41", "v42"):
        groups = {}
        for r in R[k]:
            info = getattr(r.event, "info", None)
            if r.decided or info is None:
                g = "decided before the clue (only candidate / quick match)"
            elif truth_away(r) < GATE_S:
                g = "off: true player away < 5 s (time gate)"  # his own clue is off; a rival away >= 5 s can still get one
            else:
                g = {1.0: "on, full (all 3 agree)", 0.5: "on, half (2 agree)", 0.0: "off: voters disagree"}[info.agree]
            groups.setdefault(g, []).append(r)
        s["switch"][k] = {g: {"n": len(v), "share_pct": pct(len(v) / len(R[k])), "acc": pct(acc(v, 1)),
                              "v3_acc": pct(acc([by3[r.event.track] for r in v], 1))} for g, v in sorted(groups.items())}
    return s


def run(log=print):
    t0 = time.time()
    m = load_export(EXPORT)
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}
    split = split_frame(m.n_frames)
    build_end, valid_end = validation_frames(m.n_frames)
    v2, p3, p4 = saved_params()

    # 1) tuning on validation
    val, val_abs = build_part("validation", view, key, teams, gk, m.n_slots, build_end, build_end, valid_end, v2, p3)
    vs = build_set(view, key, teams, gk, val.models, p3, build_end, valid_end)
    cfg41 = {f"strength {'on' if s else 'off'}": ({"use_strength": s}, (lambda ev, s=s: clue41(ev, val.pm, Clue41Cfg(s)))) for s in (True, False)}
    best41, rows41 = search(vs, cfg41, "v41")
    cfg42 = {}
    for g in GRIDS:
        for r in RADII:
            for a in ALPHAS:
                for mn in MIN_NS:
                    for dw in (True, False):
                        c = Clue42Cfg(g, r, a, mn, dw)
                        cfg42[str(c)] = ({"grid": f"{g[0]}x{g[1]}", "radius": r, "alpha": a, "min_n": mn, "dist_weight": dw},
                                         (lambda ev, c=c: clue42(ev, val.cms[(c.grid, c.radius)], c)))
    best42, rows42 = search(vs, cfg42, "v42")
    v3_val = next(r["top1"] for r in rows41 if r["u_max"] == 0)
    log(f"tuned in {time.time() - t0:.0f} s: V3 {v3_val:.3f}, V4.1 {best41['top1']:.3f}, V4.2 {best42['top1']:.3f}")
    g41 = GateParams(best41["u_max"], best41["u_half"])
    c41 = Clue41Cfg(best41["use_strength"])
    g42 = GateParams(best42["u_max"], best42["u_half"])
    gx = tuple(int(x) for x in best42["grid"].split("x"))
    c42 = Clue42Cfg(gx, best42["radius"], best42["alpha"], best42["min_n"], best42["dist_weight"])

    # 2) every row on validation and on the test
    test, test_abs = build_part("test", view, key, teams, gk, m.n_slots, split, split, m.n_frames, v2, p3)
    for part, absm in ((val, val_abs), (test, test_abs)):
        ctx = Context(absm, v2)
        R = part.results
        for k in ("random", "last_seen", "v1"):
            R[k] = replay_v2(view, key, teams, part.start, V2_METHODS[k], ctx, end=part.end).results
        R["v3"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, None, GateParams(0.0), end=part.end).results
        R["v4"] = replay_v4(view, key, teams, gk, part.start, part.models, part.pm, p4, end=part.end).results
        R["v41"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, lambda ev, pm=part.pm: clue41(ev, pm, c41), g41, end=part.end).results
        R["v42"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, lambda ev, cm=part.cms[(c42.grid, c42.radius)]: clue42(ev, cm, c42), g42, end=part.end).results
        log(f"{part.name}: rows done ({time.time() - t0:.0f} s)")
    chosen = {"v41": {**best41}, "v42": {**best42}, "v3_validation_top1": v3_val}
    return {"m": m, "view": view, "key": key, "teams": teams, "gk": gk, "p3": p3, "p4": p4, "val": val, "test": test,
            "rows": rows41 + rows42, "chosen": chosen, "c41": c41, "g41": g41, "c42": c42, "g42": g42}


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}".rstrip("0").rstrip(".")


def tables(S: dict) -> str:
    L = ["# V4.1 and V4.2 vs V3 and V4 (fixed camera, independent scoring)", ""]
    c = S["chosen"]
    L += ["## Chosen settings (validation only)", "", "| version | settings | validation top-1 |", "| --- | --- | ---: |",
          f"| V3 | (unchanged) | {pct(c['v3_validation_top1'])} |",
          f"| V4.1 | strength {'on' if c['v41']['use_strength'] else 'off'}, u_max {c['v41']['u_max']}, u_half {c['v41']['u_half']} s | {pct(c['v41']['top1'])} |",
          f"| V4.2 | zones {c['v42']['grid']}, R {c['v42']['radius']} m, alpha {c['v42']['alpha']}, min N {c['v42']['min_n']}, distance weight {c['v42']['dist_weight']}, u_max {c['v42']['u_max']}, u_half {c['v42']['u_half']} s | {pct(c['v42']['top1'])} |", ""]
    for part in ("test", "validation"):
        x = S[part]
        L += [f"## {part.upper()} ({x['events']} re-entries; hard = {x['hard_n']}; group = {x['group_n']}; held = {x['held_n']})", "",
              "| method | top-1 | top-3 | hard | group | held | moving |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k in ROWS:
            L.append(f"| {LABEL[k]} | {x['all'][k]['top1']} | {x['all'][k]['top3']} | {x['hard'][k]} | {x['group'][k]} | {x['held'][k]} | {x['moving'][k]} |")
        L += ["", "| time away | n | " + " | ".join(LABEL[k] for k in ROWS) + " |", "| --- | ---: | " + " | ".join("---:" for _ in ROWS) + " |"]
        for n, v in x["by_time_away"].items():
            L.append(f"| {n} | {v['n']} | " + " | ".join(str(v[k]) for k in ROWS) + " |")
        L += ["", "| comparison | only first right | only second right | p |", "| --- | ---: | ---: | ---: |"]
        for k, v in x["significance"].items():
            L.append(f"| {k} | {v['only_first_right']} | {v['only_second_right']} | {fmt_p(v['p_value'])} |")
        ce = x["close_exit"]
        L += ["", f"Truth's predicted spot within 5 m, not the quick match: {ce['n']} re-entries, V3 right {ce['v3_right']}.", "",
              "| version | broke (V3 right, version wrong) | fixed |", "| --- | ---: | ---: |"]
        for k in ("v4", "v41", "v42"):
            L.append(f"| {LABEL[k]} | {ce[k]['broke']} | {ce[k]['fixed']} |")
        for k in ("v41", "v42"):
            L += ["", f"{LABEL[k]}: when is the clue on?", "", "| group | n | share % | version top-1 | V3 top-1 |", "| --- | ---: | ---: | ---: | ---: |"]
            for g, v in x["switch"][k].items():
                L.append(f"| {g} | {v['n']} | {v['share_pct']} | {v['acc']} | {v['v3_acc']} |")
        L += ["", "| pair | V3 | V4 | V4.1 | V4.2 |", "| --- | ---: | ---: | ---: | ---: |"]
        for p in x["pairs"]:
            L.append(f"| {p['pair']} | {p['v3']} | {p['v4']} | {p['v41']} | {p['v42']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    out = run()
    S = {"chosen": out["chosen"], "validation": summarise_part(out["val"], out["m"], out["p3"]), "test": summarise_part(out["test"], out["m"], out["p3"])}
    S["honesty"] = "Both designs were suggested after looking at the test part (DIAG_PARTNER.md). Settings were chosen on validation only; confirm on new data."
    (RESULTS / "v4_1_2_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "v4_1_2_tables.md").write_text(tables(S), encoding="utf-8")
    with open(RESULTS / "v4_1_2_tuning_grid.csv", "w", newline="", encoding="utf-8") as fh:
        fields = sorted({k for r in out["rows"] for k in r})
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out["rows"])
    from .examples import write_examples
    from .plots import make_all

    write_examples(out, RESULTS / "v4_1_2_examples.md", PLOTS)
    for p in make_all(out, S, PLOTS):
        print(f"wrote {p}")
    print("wrote reid/results/v4_1_2_summary.json, v4_1_2_tables.md, v4_1_2_tuning_grid.csv, v4_1_2_examples.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""V4.3 (football structure) vs V3 and V4.2, plus ablations built on V4.2. Fixed camera, independent scoring.

    python -m reid.v43.evaluate        # about 2 minutes; writes reid/results/v4_3_* and reid/plots/v4_3/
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
from ..v2.evaluate import acc, pct
from ..v2.replay import METHODS as V2_METHODS
from ..v2.replay import Context, replay_v2
from ..v2.tune import validation_frames
from ..v3.evaluate import PAIRS, mcnemar, mixups, slot_by_shirt
from ..v3.model import distance_v3
from ..v41.core import GATE_S, GateParams, replay_clue
from ..v41.evaluate import BUCKETS, EXPORT, build_part, saved_params, truth_away
from ..v41.tune import build_set, clue_arrays, score
from ..v42.company import Clue42Cfg, clue42
from .clue import Clue43Cfg, clue43, crowd_count, in_box
from .structure import learn_structure

RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "v4_3"
ROWS = ("random", "last_seen", "v3", "v42", "v43", "abl_struct", "abl_order", "abl_crowd")
LABEL = {"random": "Random", "last_seen": "Last seen", "v3": "V3", "v42": "V4.2", "v43": "V4.3",
         "abl_struct": "V4.2 + structural voters only", "abl_order": "V4.2 + order check", "abl_crowd": "V4.2 + crowd factor", "v1": "V1"}
U_GRID = {"u_max": (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0), "u_half": (2.0, 5.0, 15.0, 30.0)}
REPORT_CROWD_N = 6  # for the "crowded vs not" breakdown: in a penalty area or >= 6 players within 15 m


def v42_settings():
    c = json.loads((RESULTS / "v4_1_2_summary.json").read_text(encoding="utf-8"))["chosen"]["v42"]
    g = tuple(int(x) for x in c["grid"].split("x"))
    return Clue42Cfg(g, c["radius"], c["alpha"], c["min_n"], c["dist_weight"]), GateParams(c["u_max"], c["u_half"])


def configs(c42: Clue42Cfg) -> dict:
    out = {"v43": [], "abl_struct": [], "abl_order": [], "abl_crowd": []}
    crowds = [(1.0, math.inf)] + [(f, n) for f in (0.0, 0.25, 0.5) for n in (4, 6, 8)]
    for dist, (a, b), (cf, cn) in itertools.product((20.0, 30.0, 40.0), ((1, 0), (0, 1), (1, 1), (1, 0.5), (0.5, 1)), crowds):
        out["v43"].append(Clue43Cfg("structural", dist, a, b, cf, cn, True, c42))
    for dist in (20.0, 30.0, 40.0):
        out["abl_struct"].append(Clue43Cfg("structural", dist, 1, 0, 1.0, math.inf, True, c42))
    for b in (0.25, 0.5, 1.0):
        out["abl_order"].append(Clue43Cfg("nearest", 30.0, 1, b, 1.0, math.inf, True, c42))
    for cf, cn in ((f, n) for f in (0.0, 0.25, 0.5) for n in (4, 6, 8)):
        out["abl_crowd"].append(Clue43Cfg("nearest", 30.0, 1, 0, cf, cn, True, c42))
    return out


def tune(vs, cfgs: list, fn_of_cfg, label: str):
    rows = []
    for cfg in cfgs:
        clue, agree = clue_arrays(vs, fn_of_cfg(cfg))
        for u_max, u_half in itertools.product(*U_GRID.values()):
            t1, ll = score(vs, clue, agree, u_max, u_half)
            rows.append({"version": label, "mode": cfg.mode, "dist": cfg.dist, "a": cfg.a, "b": cfg.b, "crowd_factor": cfg.crowd_factor,
                         "crowd_n": cfg.crowd_n, "u_max": u_max, "u_half": u_half, "top1": t1, "loglik": ll, "_cfg": cfg})
    best = max(rows, key=lambda r: (round(r["top1"], 9), r["loglik"]))
    return best, rows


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
    val, val_abs = build_part("validation", view, key, teams, gk, m.n_slots, build_end, build_end, valid_end, v2, p3)
    test, test_abs = build_part("test", view, key, teams, gk, m.n_slots, split, split, m.n_frames, v2, p3)
    val.st = learn_structure(view, key, teams, gk, build_end)
    test.st = learn_structure(view, key, teams, gk, split)
    log(f"parts built ({time.time() - t0:.0f} s)")

    vs = build_set(view, key, teams, gk, val.models, p3, build_end, valid_end)
    cm_v = val.cms[(c42.grid, c42.radius)]
    chosen, all_rows = {}, []
    for label, cfgs in configs(c42).items():
        best, rows = tune(vs, cfgs, lambda cfg: (lambda ev: clue43(ev, val.st, cm_v, cfg)), label)
        chosen[label] = best
        all_rows += rows
    clue_v42, agree_v42 = clue_arrays(vs, lambda ev: clue42(ev, cm_v, c42))
    v42_val, _ = score(vs, clue_v42, agree_v42, g42.u_max, g42.u_half)
    v3_val, _ = score(vs, clue_v42, agree_v42, 0.0, 1.0)
    log(f"tuned ({time.time() - t0:.0f} s): V3 {v3_val:.3f}, V4.2 {v42_val:.3f}, " + ", ".join(f"{k} {v['top1']:.3f}" for k, v in chosen.items()))

    for part, absm in ((val, val_abs), (test, test_abs)):
        ctx = Context(absm, v2)
        R = part.results
        for k in ("random", "last_seen", "v1"):
            R[k] = replay_v2(view, key, teams, part.start, V2_METHODS[k], ctx, end=part.end).results
        R["v3"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, None, GateParams(0.0), end=part.end).results
        cm = part.cms[(c42.grid, c42.radius)]
        R["v42"] = replay_clue(view, key, teams, gk, part.start, part.models, p3, lambda ev, cm=cm: clue42(ev, cm, c42), g42, end=part.end).results
        for k in ("v43", "abl_struct", "abl_order", "abl_crowd"):
            b = chosen[k]
            cfg = b["_cfg"]
            R[k] = replay_clue(view, key, teams, gk, part.start, part.models, p3, lambda ev, cm=cm, st=part.st, cfg=cfg: clue43(ev, st, cm, cfg),
                               GateParams(b["u_max"], b["u_half"]), end=part.end).results
        log(f"{part.name}: rows done ({time.time() - t0:.0f} s)")
    return {"m": m, "view": view, "key": key, "teams": teams, "gk": gk, "p3": p3, "c42": c42, "g42": g42, "val": val, "test": test,
            "chosen": chosen, "rows": all_rows, "v3_val": v3_val, "v42_val": v42_val}


def summarise_part(part, m, p3) -> dict:
    R = part.results
    tracks = {r.event.track for r in R["v1"]}
    hard = {r.event.track for r in R["v1"] if not r.decided}
    grp = {r.event.track for r in R["v1"] if r.group_size >= 2}
    held = {r.event.track for r in R["v1"] if r.event.camera_held}
    crowd = {r.event.track for r in R["v3"] if in_box(*r.event.entry_xy) or crowd_count(r.event) >= REPORT_CROWD_N}
    away = {r.event.track: truth_away(r) for r in R["v1"]}
    sub = lambda res, tr: [r for r in res if r.event.track in tr]  # noqa: E731
    s = {
        "events": len(tracks), "hard_n": len(hard), "group_n": len(grp), "held_n": len(held), "crowded_n": len(crowd),
        "all": {k: {"top1": pct(acc(R[k], 1)), "top3": pct(acc(R[k], 3))} for k in ROWS},
        "hard": {k: pct(acc(sub(R[k], hard), 1)) for k in ROWS},
        "group": {k: pct(acc(sub(R[k], grp), 1)) for k in ROWS},
        "held": {k: pct(acc(sub(R[k], held), 1)) for k in ROWS},
        "moving": {k: pct(acc(sub(R[k], tracks - held), 1)) for k in ROWS},
        "crowded": {k: pct(acc(sub(R[k], crowd), 1)) for k in ROWS},
        "not_crowded": {k: pct(acc(sub(R[k], tracks - crowd), 1)) for k in ROWS},
        "by_time_away": {},
        "pairs": [],
        "significance": {"v43_vs_v3": mcnemar(R["v43"], R["v3"]), "v43_vs_v42": mcnemar(R["v43"], R["v42"]),
                         **{f"{k}_vs_v42": mcnemar(R[k], R["v42"]) for k in ("abl_struct", "abl_order", "abl_crowd")},
                         "v42_vs_v3": mcnemar(R["v42"], R["v3"])},
    }
    for n, lo, hi in BUCKETS:
        tr = {t for t, a in away.items() if lo <= a < hi}
        s["by_time_away"][n] = {"n": len(tr), **{k: pct(acc(sub(R[k], tr), 1)) for k in ROWS}}
    for (ta, ja), (tb, jb), name in PAIRS:
        a, b = slot_by_shirt(m, ta, ja), slot_by_shirt(m, tb, jb)
        s["pairs"].append({"pair": name, **{k: mixups(R[k], a, b) for k in ("v3", "v42", "v43", "abl_struct", "abl_order", "abl_crowd")}})
    by3 = {r.event.track: r for r in R["v3"]}
    close = set()
    for r in R["v3"]:
        tc = next((c for c in r.event.candidates if c.slot == r.truth), None)
        if tc is not None and not r.decided and distance_v3(tc, r.event.entry_xy, r.event.t, p3) <= 5:
            close.add(r.event.track)
    s["close_exit"] = {"n": len(close), "v3_right": sum(by3[t].correct for t in close)}
    for k in ("v42", "v43", "abl_struct", "abl_order", "abl_crowd"):
        byk = {r.event.track: r for r in R[k]}
        s["close_exit"][k] = {"broke": sum(by3[t].correct and not byk[t].correct for t in close),
                              "fixed": sum((not by3[t].correct) and byk[t].correct for t in close)}
    s["switch"] = {}
    for k in ("v42", "v43"):
        groups = {}
        for r in R[k]:
            info = getattr(r.event, "info", None)
            if r.decided or info is None:
                g = "decided before the clue"
            elif truth_away(r) < GATE_S:
                g = "true player away < 5 s (his clue off)"
            else:
                g = {1.0: "on, full", 0.5: "on, half", 0.0: "off: voters disagree / too few"}[info.agree]
                if g.startswith("on") and getattr(info, "crowded", False):
                    g += " (crowded: factor applied)"
            groups.setdefault(g, []).append(r)
        s["switch"][k] = {g: {"n": len(v), "share_pct": pct(len(v) / len(R[k])), "acc": pct(acc(v, 1)),
                              "v3_acc": pct(acc([by3[r.event.track] for r in v], 1))} for g, v in sorted(groups.items())}
    return s


def roles_table(st, m) -> list[dict]:
    out = []
    for r in st.roles:
        p = st.partners[r.slot]
        nm = lambda s: f"{m.slots[s].name.split()[-1]} ({m.slots[s].jersey})"  # noqa: E731
        out.append({"player": nm(r.slot), "team": m.slots[r.slot].team, "roster_position": m.slots[r.slot].position, "learned_role": r.name,
                    "forward_m": round(r.forward, 1), "left_m": round(r.left, 1),
                    "flank": [nm(x) for x in p["flank"]], "line": [nm(x) for x in p["line"]], "opponents": [nm(x) for x in p["opponents"]]})
    return out


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}".rstrip("0").rstrip(".")


def tables(S) -> str:
    L = ["# V4.3 vs V3 and V4.2 (fixed camera, independent scoring)", "", "## Learned roles and structural partners (test maps: frames 0-70 %)", "",
         "| player | team | roster (check only) | learned role | forward m | left m | flank triangle | line neighbours | direct opponents |",
         "| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |"]
    for r in S["roles"]:
        L.append(f"| {r['player']} | {r['team']} | {r['roster_position']} | {r['learned_role']} | {r['forward_m']} | {r['left_m']} | {', '.join(r['flank'])} | {', '.join(r['line'])} | {', '.join(r['opponents'])} |")
    L += ["", "## Chosen settings (validation only)", "", "| version | voters | dist | a | b | crowd factor | crowd n | u_max | u_half | validation top-1 |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    L.append(f"| V3 | | | | | | | 0 | | {pct(S['v3_val'])} |")
    L.append(f"| V4.2 | nearest 5 | | 1 | 0 | 1 | | {S['g42'][0]} | {S['g42'][1]} | {pct(S['v42_val'])} |")
    for k, c in S["chosen"].items():
        L.append(f"| {LABEL[k]} | {c['mode']} | {c['dist']} | {c['a']} | {c['b']} | {c['crowd_factor']} | {c['crowd_n']} | {c['u_max']} | {c['u_half']} | {pct(c['top1'])} |")
    for part in ("test", "validation"):
        x = S[part]
        L += ["", f"## {part.upper()} ({x['events']} re-entries; hard {x['hard_n']}; group {x['group_n']}; held {x['held_n']}; crowded {x['crowded_n']})", "",
              "| method | top-1 | top-3 | hard | group | held | moving | crowded | not crowded |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k in ROWS:
            L.append(f"| {LABEL[k]} | {x['all'][k]['top1']} | {x['all'][k]['top3']} | {x['hard'][k]} | {x['group'][k]} | {x['held'][k]} | {x['moving'][k]} | {x['crowded'][k]} | {x['not_crowded'][k]} |")
        L += ["", "| time away | n | " + " | ".join(LABEL[k] for k in ROWS) + " |", "| --- | ---: | " + " | ".join("---:" for _ in ROWS) + " |"]
        for n, v in x["by_time_away"].items():
            L.append(f"| {n} | {v['n']} | " + " | ".join(str(v[k]) for k in ROWS) + " |")
        L += ["", "| comparison | only first right | only second right | p |", "| --- | ---: | ---: | ---: |"]
        for k, v in x["significance"].items():
            L.append(f"| {k} | {v['only_first_right']} | {v['only_second_right']} | {fmt_p(v['p_value'])} |")
        ce = x["close_exit"]
        L += ["", f"Truth's predicted spot within 5 m (not the quick match): {ce['n']}, V3 right {ce['v3_right']}.", "", "| version | broke | fixed |", "| --- | ---: | ---: |"]
        for k in ("v42", "v43", "abl_struct", "abl_order", "abl_crowd"):
            L.append(f"| {LABEL[k]} | {ce[k]['broke']} | {ce[k]['fixed']} |")
        for k in ("v42", "v43"):
            L += ["", f"{LABEL[k]}: when is the clue on?", "", "| group | n | share % | top-1 | V3 top-1 |", "| --- | ---: | ---: | ---: | ---: |"]
            for g, v in x["switch"][k].items():
                L.append(f"| {g} | {v['n']} | {v['share_pct']} | {v['acc']} | {v['v3_acc']} |")
        L += ["", "| pair | V3 | V4.2 | V4.3 | struct | order | crowd |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for p in x["pairs"]:
            L.append(f"| {p['pair']} | {p['v3']} | {p['v42']} | {p['v43']} | {p['abl_struct']} | {p['abl_order']} | {p['abl_crowd']} |")
    return "\n".join(L) + "\n"


def build_summary(out) -> dict:
    chosen = {k: {kk: (vv if kk != "_cfg" else None) for kk, vv in v.items() if kk != "_cfg"} for k, v in out["chosen"].items()}
    return {"chosen": chosen, "v3_val": out["v3_val"], "v42_val": out["v42_val"], "g42": [out["g42"].u_max, out["g42"].u_half],
            "roles": roles_table(out["test"].st, out["m"]), "roles_validation_maps": roles_table(out["val"].st, out["m"]),
            "validation": summarise_part(out["val"], out["m"], out["p3"]), "test": summarise_part(out["test"], out["m"], out["p3"]),
            "honesty": "Designed after studying the test part (DIAG_PARTNER.md, REPORT_V4_1_2.md). Settings chosen on validation only; confirm on new data."}


def main() -> int:
    out = run()
    S = build_summary(out)
    (RESULTS / "v4_3_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "v4_3_tables.md").write_text(tables(S), encoding="utf-8")
    with open(RESULTS / "v4_3_tuning_grid.csv", "w", newline="", encoding="utf-8") as fh:
        rows = [{k: v for k, v in r.items() if k != "_cfg"} for r in out["rows"]]
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from .examples import write_examples
    from .plots import make_all

    write_examples(out, RESULTS / "v4_3_examples.md", PLOTS)
    for p in make_all(out, S, PLOTS):
        print(f"wrote {p}")
    print("wrote reid/results/v4_3_summary.json, v4_3_tables.md, v4_3_tuning_grid.csv, v4_3_examples.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

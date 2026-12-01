"""Failure report by scenario (test part). Tags come from tracking only: no ball, no events.

Mechanical tags (a re-entry can have several):
* same spot          2+ candidates left within 5 s of each other and within 5 m of the entry
* long absence, many in reach   truth away > 20 s and 2+ candidates' reach circles cover the entry
* group entry        2+ teammates enter on the same frame
* crowded box        entry inside a penalty area or >= 6 on-screen players within 15 m
* camera held
* neighbour pair     a structural partner / line neighbour of the truth is also a candidate whose
                     circle covers the entry (a tracking-only version of "truth and guess are partners")
* thin data          the truth has fewer than 100 sampled frames in the entry zone (V4.2's table)
Football situation (exactly one, first that applies), from the last 3 s of tracking:
* set-piece-like     all outfield players nearly still (mean speed < 1.2 m/s over the last 2 s)
* counter / transition   the newcomer's team centre moves >= 2.5 m/s along the pitch
* switch of play     the camera direction swings >= 30 degrees in the last 3 s
* build-up / settled the rest
"""

from __future__ import annotations

import math

import numpy as np

from ..v2.model import reach_radius
from ..v3.model import distance_v3
from ..v43.clue import crowd_count, in_box
from ..v4.plots import _aim_deg

LOOKBACK = 90  # frames (3 s at 30 fps)
VERSIONS = ("v3", "v42", "v43", "v44", "v44_slot")


def football_tag(m, f: int, team: str) -> str:
    f0 = max(0, f - LOOKBACK)
    outfield = [s.slot for s in m.slots if s.position != "GK"]
    f2 = max(0, f - 60)
    p = m.positions[outfield][:, [f2, f], :]
    speed = np.nanmean(np.hypot(p[:, 1, 0] - p[:, 0, 0], p[:, 1, 1] - p[:, 0, 1])) / max(m.time_s[f] - m.time_s[f2], 1e-6)
    if speed < 1.2:
        return "set-piece-like (players still)"
    mates = [s.slot for s in m.slots if s.team == team and s.position != "GK"]
    cx0, cx1 = np.nanmean(m.positions[mates, f0, 0]), np.nanmean(m.positions[mates, f, 0])
    if abs(cx1 - cx0) / max(m.time_s[f] - m.time_s[f0], 1e-6) >= 2.5:
        return "counter-attack / transition"
    if m.camera_triangle is not None:
        a = _aim_deg(m.camera_triangle[[f0, f]])
        if abs(a[1] - a[0]) >= 30:
            return "switch of play"
    return "build-up / settled play"


def tags_for(r, out, part) -> set[str]:
    ev, m, p3 = r.event, out["m"], out["p3"]
    tags = set()
    near = [c for c in ev.candidates if c.exit_xy is not None and c.distance(ev.entry_xy) <= 5]
    if any(abs(a.exit_t - b.exit_t) <= 5 for i, a in enumerate(near) for b in near[i + 1:]):
        tags.add("same spot")
    tc = next((c for c in ev.candidates if c.slot == r.truth), None)
    in_reach = [c for c in ev.candidates if c.exit_xy is not None and distance_v3(c, ev.entry_xy, ev.t, p3) <= reach_radius(c.time_away(ev.t), p3.v2())]
    if tc is not None and tc.time_away(ev.t) > 20 and len(in_reach) >= 2:
        tags.add("long absence, many in reach")
    if r.group_size >= 2:
        tags.add("group entry")
    if in_box(*ev.entry_xy) or crowd_count(ev) >= 6:
        tags.add("crowded box")
    if ev.camera_held:
        tags.add("camera held")
    partners = part.st.all_partners.get(r.truth, set())
    if any(c.slot in partners for c in in_reach):
        tags.add("neighbour pair")
    cm = part.cm
    if cm.N[cm.zone(*ev.entry_xy), r.truth] < 100:
        tags.add("thin data")
    tags.add(football_tag(m, ev.frame, ev.team or m.slots[r.truth].team))
    return tags


def failure_report(out, S) -> dict:
    part = out["test"]
    R = part.results
    best = max(VERSIONS, key=lambda k: S["test"]["all"][k]["top1"])
    by = {k: {r.event.track: r for r in R[k]} for k in VERSIONS + ("last_seen",)}
    tags = {r.event.track: tags_for(r, out, part) for r in R["v3"]}
    errors_best = [t for t in tags if not by[best][t].correct]
    rows = []
    for sc in sorted({x for v in tags.values() for x in v}):
        tr = [t for t, v in tags.items() if sc in v]
        be = [t for t in tr if not by[best][t].correct]
        win = [t for t in be if any(by[k][t].correct for k in VERSIONS + ("last_seen",) if k != best)]
        row = {"scenario": sc, "n": len(tr), "best_errors": len(be), "share_of_errors": round(100 * len(be) / max(len(errors_best), 1), 1),
               "winnable": len(win), "error_rate_best": round(100 * len(be) / len(tr), 1)}
        for k in ("v3", "v42", "v43", "v44"):
            right = sum(by[k][t].correct for t in tr)
            row[k] = {"right": right, "acc": round(100 * right / len(tr), 1)}
        rows.append(row)
    rows.sort(key=lambda r: (-r["best_errors"], -r["winnable"]))
    specific = [r for r in rows if r["scenario"] != "build-up / settled play"]
    top3 = [r["scenario"] for r in specific[:3]]
    examples, used = {}, set()
    for sc in top3:  # two different real events per scenario, never reused across scenarios
        evs = sorted((t for t in errors_best if sc in tags[t] and t not in used), key=lambda t: (by[best][t].event.frame, t))
        examples[sc] = evs[:2]
        used.update(evs[:2])
    fixed = {}
    for k_old in ("v3", "v43"):
        fixed[k_old] = {}
        for row in rows:
            tr = [t for t, v in tags.items() if row["scenario"] in v]
            fixed[k_old][row["scenario"]] = {"v44_fixed": sum(by["v44"][t].correct and not by[k_old][t].correct for t in tr),
                                             "v44_broke": sum(by[k_old][t].correct and not by["v44"][t].correct for t in tr)}
    return {"best": best, "errors_best": len(errors_best), "errors_v3": sum(not by["v3"][t].correct for t in tags),
            "table": rows, "top3": top3, "examples": {k: [int(x) for x in v] for k, v in examples.items()}, "v44_vs": fixed,
            "tag_counts": {sc: sum(sc in v for v in tags.values()) for sc in {x for v in tags.values() for x in v}}}

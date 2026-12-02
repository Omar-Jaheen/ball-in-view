"""The 4 checks ("when do partners get a say?") for the presentation's three Netherlands events, V4.4 and V5.

    python -m reid.v5.switch_events     # writes reid/results/v5_switch_events.json (re-runs the test part; decides nothing new)

Checks, in order (the same code as the models: reid/v44/model.py score_logs44):
  1. time gate: did V3's favourite leave 5 s or more ago?            no -> V3 decides alone
  2. near-tie:  are V3's top two within the margin (0.5)?             no -> V3 decides alone
  3. agreement: do the 3 nearest voters point at the same player?     none -> no push; 2 of 3 -> half; 3 of 3 -> full
  4. crowd:     in a penalty box, or crowd_n+ players within 15 m?    yes -> push x crowd factor
  push(X) = u(t_X) * agreement * centred clue(X);  total = V3 score + push.
"""

from __future__ import annotations

import json
import math

from ..data import build_view, load_export, split_frame
from ..v3.model import v3_log_score
from ..v41.core import GATE_S, gated_u
from ..v41.evaluate import build_part, saved_params
from ..v43.clue import crowd_count, in_box
from ..v43.evaluate import v42_settings
from ..v43.structure import learn_structure
from ..v44.model import centred
from ..v45.evaluate import v44_settings
from ..v45.model import train_gk_areas
from .evaluate import EXPORT, RESULTS
from .model import make_clue_fn5, pick_partners, replay5, train_zones

# the presentation's three events (track ids of the fixed-camera export)
EVENTS = {2029: "Aké vs de Jong (33:27)", 2404: "Gakpo vs Dumfries (39:10)", 2079: "Gakpo vs Janssen (34:05)"}


def _nm(m, s):
    if s is None:
        return None
    parts = m.slots[s].name.split()
    return " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].lower() in ("de", "van", "der", "den") else parts[-1]


def checks(r, models, p3, sp, cfg43, m, rule: str) -> dict:
    ev = r.event
    info = getattr(ev, "info", None)
    ls3 = {c.slot: v3_log_score(c, ev, models, p3) for c in ev.candidates}
    order = sorted(ls3, key=lambda s: (-ls3[s], s))
    fav = order[0]
    fav_c = next(c for c in ev.candidates if c.slot == fav)
    gap = ls3[order[0]] - ls3[order[1]] if len(order) >= 2 else math.inf
    gate = fav_c.time_away(ev.t) >= GATE_S
    tie = gap <= sp.margin
    out = {"truth": _nm(m, r.truth), "answer": _nm(m, r.ranking[0][0]), "ok": bool(r.correct), "v3_answer": _nm(m, fav),
           "v3": {_nm(m, s): round(ls3[s], 2) for s in order[:3]},
           "gate": {"pass": gate, "favourite": _nm(m, fav), "away_s": round(fav_c.time_away(ev.t), 1)},
           "near_tie": {"pass": tie, "gap": round(gap, 2), "margin": sp.margin}}
    # agreement: the 3 voters nearest to the entry, what each points at, and his best lift
    voters = {}
    for v in (info.voters if info else []):
        voters.setdefault(v["voter"], {"d": v["d"], "c": {}})["c"][v["cand"]] = (v.get("lift"), v["vote"])
    near = sorted(voters.items(), key=lambda kv: kv[1]["d"])[:3]
    pts = list(info.points) if info else []
    rows = []
    for (p, o), pt in zip(near, pts + [None] * 3):
        best = max(o["c"], key=lambda s: (o["c"][s][1], -s))
        lift = o["c"][best][0]
        rows.append({"voter": _nm(m, p), "d": round(o["d"], 1), "points_at": _nm(m, pt), "best": _nm(m, best),
                     "best_lift": None if lift is None else round(lift, 2)})
    agree = info.agree if info else 0.0
    out["agreement"] = {"value": agree, "pass": agree > 0, "voters": rows, "rule": rule}
    crowded = bool(getattr(info, "crowded", False)) if info else (in_box(*ev.entry_xy) or crowd_count(ev) >= cfg43.crowd_n)
    out["crowd"] = {"crowded": crowded, "in_box": bool(in_box(*ev.entry_xy)), "near_15m": int(crowd_count(ev)), "factor": cfg43.crowd_factor if crowded else 1.0,
                    "crowd_n": cfg43.crowd_n}
    active = info is not None and gate and tie
    cen = centred(info.clue, info.has) if info else {}
    out["push"] = {_nm(m, c.slot): round(gated_u(c.time_away(ev.t), sp.u_max, sp.u_half) * agree * cen.get(c.slot, 0.0), 3) if active else 0.0
                   for c in ev.candidates if c.slot in order[:3]}
    out["total"] = {k: round(out["v3"][k] + out["push"].get(k, 0.0), 2) for k in out["v3"]}
    out["stops_at"] = 1 if not gate else 2 if not tie else 3 if agree == 0 else None
    return out


def main() -> int:
    S = json.loads((RESULTS / "v5_summary.json").read_text(encoding="utf-8"))
    ch = S["chosen"]
    m = load_export(EXPORT)
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}
    split = split_frame(m.n_frames)
    v2, p3, _ = saved_params()
    c42, _ = v42_settings()
    cfg44, sp44, _, _ = v44_settings()
    test, _ = build_part("test", view, key, teams, gk, m.n_slots, split, split, m.n_frames, v2, p3)
    st = learn_structure(view, key, teams, gk, split)
    cm = test.cms[(c42.grid, c42.radius)]
    g = tuple(int(x) for x in ch["zone"]["grid"].split("x"))
    zm = pick_partners(train_zones(view, key, m.n_slots, split, grid=g, k=99, min_n=0.0), ch["zone"]["k"], ch["zone"]["min_n"])
    gka = train_gk_areas(view, key, teams, gk, split, st)
    logs = {"v44": replay5(view, key, teams, gk, split, test.models, p3, make_clue_fn5(st, cm, cfg44, None), sp44),
            "v5": replay5(view, key, teams, gk, split, test.models, p3, make_clue_fn5(st, cm, cfg44, zm), sp44, gka, ch["gk"]["gk_margin"])}
    rules = {"v44": "V4.4: a voter with votes for 2+ candidates points at his highest vote; with one, only if that vote is positive (lift above 1).",
             "v5": "V5: a voter points at the candidate he gives the highest lift, only if that lift is above 1."}
    out = {"events": []}
    for tr, title in EVENTS.items():
        e = {"track": tr, "title": title}
        for k, lg in logs.items():
            r = next(x for x in lg.results if x.event.track == tr)
            e[k] = checks(r, test.models, p3, sp44, cfg44, m, rules[k])
        e["differs"] = json.dumps(e["v44"], sort_keys=True) != json.dumps(e["v5"], sort_keys=True)
        out["events"].append(e)
    (RESULTS / "v5_switch_events.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for e in out["events"]:
        print(e["title"], "| V4.4 stops at", e["v44"]["stops_at"], e["v44"]["answer"], "| V5 stops at", e["v5"]["stops_at"], e["v5"]["answer"], "| differs", e["differs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

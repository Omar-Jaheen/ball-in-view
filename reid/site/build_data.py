"""Build the data files the site reads (LOCAL ONLY: they contain licensed PFF data, never upload them).

    python -m reid.site.build_data

Writes (both git-ignored):
* reid/site/data/sim_data.js   positions, camera, every test re-entry with every version's decision
                               and the numbers behind it, heatmaps, highlights
* reid/site/data/summaries.js  the numbers from reid/results/*.json, for the slides

The decisions are NOT recomputed by new code: V1, V2 and V3 are run with their own code
(reid.v3.evaluate.run, which runs V1 and V2 with the V1/V2 code and V3 with the V3 code). This
file only adds an "explanation" next to each decision (distance, closeness, heatmap value, ...),
computed with the same model functions, and checks that the explanation's winner is the real
decision on every event.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from ..data import find_tracks
from ..model import QM_BASE_M, QM_CAP_M, qm_radius, quick_match_fits
from ..v2.model import heat_weight, log_closeness, reach_radius, v2_log_score
from ..v3.model import distance_v3, log_closeness_v3, model_xy, predicted_point, v3_log_score

SITE = Path(__file__).resolve().parent
DATA = SITE / "data"
RESULTS = SITE.parent / "results"
EXPORT_FIXED = Path("exports") / "3812"
VERSIONS = ("v1", "v2", "v3", "v44")
TEST_STEP = 3  # 30 fps -> 10 fps
TRAIN_STEP = 6  # 30 fps -> 5 fps (context only)
V1_T = 3.0
V1_CELL = 5.0
FIELDS = ("slot", "ex", "ey", "away", "vx", "vy", "px", "py", "r", "d", "close", "heat", "w", "score", "prob", "fit")


def rnd(v, n=2):
    if v is None:
        return None
    v = float(v)
    if not math.isfinite(v):
        return None
    return round(v, n)


def short_name(name: str) -> str:
    parts = name.split()
    return " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].islower() else parts[-1]


def softmax(logs: list[float]) -> list[float]:
    top = max(logs)
    e = [math.exp(v - top) for v in logs]
    s = sum(e)
    return [x / s for x in e]


# --------------------------------------------------------------------------- explanations


def explain_v1(r, model) -> dict:
    ev = r.event
    cands = ev.candidates
    fits = quick_match_fits(ev.entry_xy, ev.t, cands, V1_T)
    fit_slots = {c.slot for c in fits}
    heats = [model.prob_at(c.slot, ev.entry_xy) for c in cands]
    total = sum(heats) or 1.0
    rows = []
    for c, h in zip(cands, heats):
        away = c.time_away(ev.t)
        rows.append([c.slot, *(c.exit_xy or (None, None)), away, None, None, None, None,
                     qm_radius(away) if math.isfinite(away) else None, c.distance(ev.entry_xy), None, h, 1.0, h, h / total, c.slot in fit_slots])
    if len(cands) == 1:
        rule, own = "only", cands[0].slot
    elif len(fits) == 1:
        rule, own = "qm_single", fits[0].slot
    else:
        rule = "score"
        own = max(zip(cands, heats), key=lambda x: (x[1], -x[0].slot))[0].slot
    return {"rule": rule, "own": own, "rows": rows}


def explain_v2(r, model, p) -> dict:
    ev = r.event
    cands = ev.candidates
    fits = []
    for c in cands:
        away = c.time_away(ev.t)
        if away <= p.T and c.distance(ev.entry_xy) <= min(QM_BASE_M + p.speed * away, QM_CAP_M):
            fits.append(c)
    fit_slots = {c.slot for c in fits}
    logs = [v2_log_score(c, ev.entry_xy, ev.t, model, p) for c in cands]
    probs = softmax(logs)
    rows = []
    for c, lg, pr in zip(cands, logs, probs):
        away = c.time_away(ev.t)
        rows.append([c.slot, *(c.exit_xy or (None, None)), away, None, None, None, None,
                     reach_radius(away, p) if math.isfinite(away) else None, c.distance(ev.entry_xy),
                     math.exp(log_closeness(c, ev.entry_xy, ev.t, p)), model.prob_at(c.slot, ev.entry_xy),
                     heat_weight(away, p), math.exp(lg), pr, c.slot in fit_slots])
    if len(cands) == 1:
        rule, own = "only", cands[0].slot
    elif fits:
        rule = "qm_single" if len(fits) == 1 else "qm_closest"
        own = min(fits, key=lambda c: (c.distance(ev.entry_xy), c.slot)).slot
    else:
        rule = "score"
        own = max(zip(cands, logs), key=lambda x: (x[1], -x[0].slot))[0].slot
    return {"rule": rule, "own": own, "rows": rows}


def explain_v3(r, models, p) -> dict:
    ev = r.event
    cands = ev.candidates
    fits = []
    for c in cands:
        away = c.time_away(ev.t)
        if away <= p.T and distance_v3(c, ev.entry_xy, ev.t, p) <= min(QM_BASE_M + p.speed * away, QM_CAP_M):
            fits.append(c)
    fit_slots = {c.slot for c in fits}
    logs = [v3_log_score(c, ev, models, p) for c in cands]
    probs = softmax(logs)
    model = models[(p.variant, p.cell)]
    rows = []
    for c, lg, pr in zip(cands, logs, probs):
        away = c.time_away(ev.t)
        q = predicted_point(c, ev.t, p)
        vx, vy = c.velocity(p.window)
        centre = ev.centres.get(c.team)
        rows.append([c.slot, *(c.exit_xy or (None, None)), away, vx, vy, *(q or (None, None)),
                     reach_radius(away, p.v2()) if math.isfinite(away) else None, distance_v3(c, ev.entry_xy, ev.t, p),
                     math.exp(log_closeness_v3(c, ev.entry_xy, ev.t, p)), model.prob_at(c.slot, model_xy(ev.entry_xy, centre, p.variant)),
                     heat_weight(away, p.v2()), math.exp(lg), pr, c.slot in fit_slots])
    if len(cands) == 1:
        rule, own = "only", cands[0].slot
    elif fits:
        rule = "qm_single" if len(fits) == 1 else "qm_closest"
        own = min(fits, key=lambda c: (distance_v3(c, ev.entry_xy, ev.t, p), c.slot)).slot
    else:
        rule = "score"
        own = max(zip(cands, logs), key=lambda x: (x[1], -x[0].slot))[0].slot
    return {"rule": rule, "own": own, "rows": rows}


def pack_rows(rows):
    out = []
    for row in rows:
        packed = []
        for name, v in zip(FIELDS, row):
            if name == "slot":
                packed.append(int(v))
            elif name == "fit":
                packed.append(1 if v else 0)
            elif name in ("heat", "prob", "score", "close"):
                packed.append(None if v is None else float(f"{float(v):.4g}"))
            else:
                packed.append(rnd(v, 2))
        out.append(packed)
    return out


# --------------------------------------------------------------------------- build


def run_models(log=print):
    """Fixed-camera export; V1/V2/V3 with their kept settings, V4.4 with its validation-chosen settings."""
    from ..data import build_view, load_export, split_frame
    from ..model import Grid, train_heatmaps
    from ..v2.replay import METHODS, Context, replay_v2
    from ..v3.replay import train_models
    from ..v41.core import GateParams, replay_clue
    from ..v41.evaluate import saved_params
    from ..v42.company import train_company
    from ..v43.clue import Clue43Cfg
    from ..v43.evaluate import v42_settings
    from ..v43.structure import learn_structure
    from ..v44.model import Score44, make_clue_fn, replay44

    m = load_export(EXPORT_FIXED)
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}  # only for V3's team picture, as in V3
    split = split_frame(m.n_frames)
    v2, p3, _ = saved_params()
    abs_models = {c: train_heatmaps(view, key, m.n_slots, split, Grid(c)) for c in {5.0, v2.cell, p3.cell}}
    models = train_models(view, key, teams, gk, split, {(p3.variant, p3.cell)} | {("abs", c) for c in abs_models}, abs_models)
    ctx = Context(abs_models, v2)
    res = {k: replay_v2(view, key, teams, split, METHODS[k], ctx).results for k in ("v1", "v2", "last_seen")}
    res["v3"] = replay_clue(view, key, teams, gk, split, models, p3, None, GateParams(0.0)).results
    c42, _ = v42_settings()
    cm = train_company(view, key, m.n_slots, split, grids=(c42.grid,), radii=(c42.radius,))[(c42.grid, c42.radius)]
    st = learn_structure(view, key, teams, gk, split)
    ch = json.loads((RESULTS / "v4_4_summary.json").read_text(encoding="utf-8"))["chosen"]["v44"]
    cfg = Clue43Cfg("structural", ch["dist"], ch["a"], ch["b"], ch["crowd_factor"], float(ch["crowd_n"]), True, c42)
    sp = Score44(ch["u_max"], ch["u_half"], True, True, float(ch["margin"]), 0.0)
    res["v44"] = replay44(view, key, teams, gk, split, models, p3, make_clue_fn(st, cm, cfg, True), sp).results
    log("models run")
    return m, split, res, models, v2, p3, st, cm, cfg, sp


def explain_v44(r, models, p3, st, cm, cfg, sp) -> dict:
    """V4.4's decision step by step (same functions as reid/v44/model.py)."""
    from ..v41.core import GATE_S, gated_u
    from ..v43.clue import crowd_count, in_box
    from ..v44.model import centred, make_clue_fn

    ev = r.event
    base = explain_v3(r, models, p3)  # V3 part: rule, closeness rows
    info = getattr(ev, "info", None) or (make_clue_fn(st, cm, cfg, True)(ev) if len(ev.candidates) >= 2 else None)
    ls3 = {c.slot: v3_log_score(c, ev, models, p3) for c in ev.candidates}
    fav = max(ev.candidates, key=lambda c: (ls3[c.slot], -c.slot))
    srt = sorted(ls3.values(), reverse=True)
    gap = srt[0] - srt[1] if len(srt) >= 2 else math.inf
    gate_open = fav.time_away(ev.t) >= GATE_S
    near_tie = gap <= sp.margin
    active = info is not None and len(ev.candidates) >= 2 and gate_open and near_tie
    cen = centred(info.clue, info.has) if info is not None else {}
    p44, total = [], {}
    for c in ev.candidates:
        u = gated_u(c.time_away(ev.t), sp.u_max, sp.u_half)
        add = u * info.agree * cen.get(c.slot, 0.0) if active else 0.0
        total[c.slot] = ls3[c.slot] + add
        p44.append([int(c.slot), rnd(info.clue.get(c.slot, 0.0) if info else 0.0, 3), rnd(cen.get(c.slot, 0.0), 3), rnd(u, 3), rnd(add, 3),
                    rnd(total[c.slot], 3), 1 if (info is not None and c.slot in info.has) else 0, rnd(ls3[c.slot], 3)])
    if base["rule"] in ("only", "qm_single", "qm_closest"):
        own = base["own"]
    else:
        own = max(ev.candidates, key=lambda c: (total[c.slot], -c.slot)).slot
    # company table cell used by each vote: entry zone z, raw share = frames with P near X / frames of X in z
    z = cm.zone(*ev.entry_xy)

    def share(x, p):
        n = float(cm.N[z, x])
        return rnd(float(cm.C[z, x, p]) / n, 3) if n > 0 else None

    voters = [[int(v["voter"]), int(v["cand"]), rnd(v["d"], 1), rnd(v["w"], 3), rnd(v["vote"], 3), rnd(v.get("lift"), 3),
               share(int(v["cand"]), int(v["voter"])), rnd(float(cm.typical[z, int(v["voter"])]), 3)] for v in (info.voters if info else [])]
    # agreement: the 3 voters nearest to the entry, what each points at (V4.4's rule) and his best vote / lift
    near3 = []
    if info is not None:
        by = {}
        for v in info.voters:
            by.setdefault(int(v["voter"]), {"d": v["d"], "c": {}})["c"][int(v["cand"])] = (v.get("lift"), v["vote"])
        for (p, o), pt in zip(sorted(by.items(), key=lambda kv: kv[1]["d"])[:3], list(info.points) + [None] * 3):
            best = max(o["c"], key=lambda s: (o["c"][s][1], -s))
            near3.append([p, rnd(o["d"], 1), -1 if pt is None else int(pt), best, rnd(o["c"][best][0], 2), rnd(o["c"][best][1], 2), len(o["c"])])
    sw = {"favourite": int(fav.slot), "favAway": rnd(fav.time_away(ev.t), 2), "gateOpen": bool(gate_open), "gap": rnd(gap, 3), "margin": sp.margin,
          "nearTie": bool(near_tie), "agree": info.agree if info else 0.0, "crowded": bool(getattr(info, "crowded", False)) if info else False,
          "crowdFactor": getattr(info, "crowd_factor", 1.0) if info else 1.0, "active": bool(active), "v3own": int(base["own"]),
          "near3": near3, "inBox": bool(in_box(*ev.entry_xy)), "crowdN": int(crowd_count(ev)), "crowdMin": cfg.crowd_n, "crowdF": cfg.crowd_factor}
    # usual spot of each candidate's role, placed on the pitch around his team's current centre
    spots = []
    for c in ev.candidates:
        centre = ev.centres.get(c.team)
        role = st.roles[c.slot]
        if centre is None:
            continue
        d = st.attack_dir[c.team]
        spots.append([int(c.slot), rnd(centre[0] + d * role.forward, 1), rnd(centre[1] + d * role.left, 1)])
    nx, ny = cm.grid
    sw["zone"] = [z // ny + 1, z % ny + 1, nx, ny]  # column, row, of nx, of ny
    return {"rule": base["rule"], "own": own, "rows": base["rows"], "p44": p44, "voters": voters, "sw": sw, "spots": spots,
            "centre": None if ev.centres.get(ev.team) is None else [rnd(ev.centres[ev.team][0]), rnd(ev.centres[ev.team][1])]}


def build(log=print) -> dict:
    started = time.time()
    m, split, res, models, p2, p3, st, cm, cfg, sp = run_models(log)
    t0 = float(m.time_s[0])
    last_seen = {r.event.track: r.correct for r in res["last_seen"]}
    by = {k: {r.event.track: r for r in v} for k, v in res.items()}
    tracks = [r.event.track for r in sorted(res["v1"], key=lambda r: (r.event.frame, r.event.track))]

    # accuracy check against the reports (fixed camera: REPORT_V4 for V1-V3, REPORT_V4_4 for V4.4)
    from ..evaluate import topk_hit

    acc = {k: round(100 * float(np.mean([r.correct for r in res[k]])), 1) for k in VERSIONS}
    s4 = json.loads((RESULTS / "v4_summary.json").read_text(encoding="utf-8"))
    s44 = json.loads((RESULTS / "v4_4_summary.json").read_text(encoding="utf-8"))
    expected = {"v1": s4["all"]["v1"]["top1"], "v2": s4["all"]["v2"]["top1"], "v3": s4["all"]["v3"]["top1"], "v44": s44["test"]["all"]["v44"]["top1"]}
    if acc != expected:
        raise SystemExit(f"accuracy mismatch: simulator {acc} vs reports {expected}")
    # confidence intervals: same bootstrap as reid/v44/evaluate.py (2,000 resamples, seed 0)
    C = {k: np.array([topk_hit(by[k][t].ranking, by[k][t].truth, 1) for t in sorted(tracks)]) for k in ("v1", "v2", "v3", "v44", "last_seen")}
    idx = np.random.default_rng(0).integers(0, len(tracks), size=(2000, len(tracks)))  # as in reid/v44/evaluate.py bootstrap()
    ci = {k: [round(100 * float(np.percentile(v[idx].mean(axis=1), q)), 1) for q in (2.5, 97.5)] for k, v in C.items()}
    for k in ("v3", "v44", "last_seen"):
        if ci[k] != s44["test"]["all"][k]["ci"]:
            raise SystemExit(f"CI mismatch for {k}: {ci[k]} vs {s44['test']['all'][k]['ci']}")

    events, mismatches = [], 0
    for i, tr in enumerate(tracks):
        r1, r2, r3, r4 = by["v1"][tr], by["v2"][tr], by["v3"][tr], by["v44"][tr]
        ev = r3.event
        ex = {"v1": explain_v1(r1, models[("abs", V1_CELL)]), "v2": explain_v2(r2, models[("abs", p2.cell)], p2),
              "v3": explain_v3(r3, models, p3), "v44": explain_v44(r4, models, p3, st, cm, cfg, sp)}
        vers = {}
        for k, r in (("v1", r1), ("v2", r2), ("v3", r3), ("v44", r4)):
            e = ex[k]
            rule = e["rule"]
            if r.guess != e["own"]:
                if k != "v1" and r.group_size >= 2:
                    rule = "group"
                else:
                    mismatches += 1
            vers[k] = {"rule": rule, "own": e["own"], "guess": r.guess, "ok": bool(r.correct), "top3": [s for s, _ in r.ranking[:3]], "cands": pack_rows(e["rows"])}
            if k == "v44":
                vers[k].update({"p44": e["p44"], "voters": e["voters"], "sw": e["sw"], "spots": e["spots"]})
        truth_c = next(c for c in ev.candidates if c.slot == r3.truth)
        centre = ev.centres.get(ev.team)
        events.append({
            "id": i, "track": tr, "f": int(ev.frame), "t": rnd(ev.t - t0, 2), "x": rnd(ev.entry_xy[0]), "y": rnd(ev.entry_xy[1]),
            "team": ev.team, "truth": int(r3.truth), "held": bool(ev.camera_held), "group": int(r3.group_size),
            "lastSeenOk": bool(last_seen[tr]), "away": rnd(truth_c.time_away(ev.t), 2),
            "centre": None if centre is None else [rnd(centre[0]), rnd(centre[1])],
            "partners": [[int(p), rnd(x, 1), rnd(y, 1)] for p, x, y in ev.partners], "v": vers,
        })
    if mismatches:
        raise SystemExit(f"{mismatches} events where the explanation's winner differs from the real decision")
    log(f"{len(events)} events explained, 0 mismatches; accuracy {acc}")

    # frames: test part at 10 fps, training part at 5 fps, plus every event frame
    F = m.n_frames
    fr = set(range(split, F, TEST_STEP)) | set(range(0, split, TRAIN_STEP)) | {e["f"] for e in events}
    fr |= {e["f"] - 1 for e in events if e["f"] > 0}
    frames = np.array(sorted(fr), dtype=np.int64)
    pos = m.positions[:, frames, :]  # [S, n, 2]
    posq = np.where(np.isfinite(pos), np.round(pos * 10), -9999).astype(np.int64)
    inside = (m.in_cam[:, frames] == 1)
    bits = np.zeros(len(frames), dtype=np.int64)
    for s in range(m.n_slots):
        bits |= inside[s].astype(np.int64) << s
    tri = m.camera_triangle[frames] if m.camera_triangle is not None else np.zeros((len(frames), 3, 2))
    triq = np.where(np.isfinite(tri), np.round(tri * 10), 0).astype(np.int64).reshape(len(frames), 6)

    # stays (continuous in-camera runs) per player, with the test event that started each one
    ev_of = {(e["truth"], e["f"]): e["id"] for e in events}
    stays = [[] for _ in range(m.n_slots)]
    for slot, a, b in find_tracks(m.in_cam):
        ex, ey = m.positions[slot, b]
        ok = bool(np.isfinite(ex) and np.isfinite(ey))
        stays[slot].append([int(a), int(b), ev_of.get((slot, a), -1), int(round(ex * 10)) if ok else -9999, int(round(ey * 10)) if ok else -9999])
    for s in stays:
        s.sort()

    # heatmaps (5 m cells, built on frames 0-70 %): absolute (V1/V2) and V3's relative variant
    def heat(model):
        return [[int(round(v * 1e4)) for v in model.prob(s).ravel()] for s in range(m.n_slots)]

    g = models[("abs", 5.0)].grid
    heatmaps = {
        "cell": g.cell, "nx": g.nx, "ny": g.ny,
        "abs": heat(models[("abs", 5.0)]),
        "rel": heat(models[(p3.variant, p3.cell)]),
        "relVariant": p3.variant,
    }

    roster = [{"slot": s.slot, "team": s.team, "jersey": s.jersey, "name": s.name, "short": short_name(s.name), "pos": s.position} for s in m.slots]
    data = {
        "matchId": m.match_id,
        "t0": t0,
        "splitFrame": int(split),
        "splitT": rnd(float(m.time_s[split]) - t0, 2),
        "nFramesFull": int(F),
        "pitch": [m.pitch_length, m.pitch_width],
        "roster": roster,
        "params": {"v1": {"T": V1_T, "speed": 8.0, "cell": V1_CELL}, "v2": p2.as_dict(), "v3": p3.as_dict(), "v44": {**p3.as_dict(),
                   "u_max": sp.u_max, "u_half": sp.u_half, "margin": sp.margin, "dist": cfg.dist, "qm_base": QM_BASE_M, "qm_cap": QM_CAP_M}},
        "ci": ci,
        "fields": list(FIELDS),
        "accuracy": acc,
        "facts": frozen_facts(m, split, t0),
        "factsFixed": {"heldPct": rnd(100 * float(np.mean(m.camera_held)), 1),
                       "heldEntryPct": rnd(100 * float(np.mean([e["held"] for e in events])), 1)},
        "frames": {
            "f": frames.tolist(),
            "t": [rnd(v - t0, 2) for v in m.time_s[frames]],
            "held": m.camera_held[frames].astype(int).tolist(),
            "in": bits.tolist(),
            "pos": posq.transpose(1, 0, 2).reshape(len(frames), -1).tolist(),
            "tri": triq.tolist(),
        },
        "stays": stays,
        "heatmaps": heatmaps,
        "events": events,
    }
    data["roles"] = [{"role": r.name, "flank": [int(x) for x in st.partners[r.slot]["flank"]], "line": [int(x) for x in st.partners[r.slot]["line"]],
                      "opponents": [int(x) for x in st.partners[r.slot]["opponents"]]} for r in st.roles]
    data["company"] = company_table(m, cm)
    data["highlights"] = pick_highlights(data)
    data["tour44"] = pick_tour44(data)
    data["flow"] = flow_example(data)
    log(f"built in {time.time() - started:.0f} s")
    return data


# --------------------------------------------------------------------------- highlights


TEAMNAME = {"home": "Senegal", "away": "Netherlands"}
PAIR_SHIRTS = ((("home", 21), ("home", 3)), (("away", 17), ("away", 21)), (("home", 3), ("home", 4)), (("home", 8), ("home", 6)), (("away", 8), ("away", 22)))


def pick_highlights(data: dict) -> list[dict]:
    ev = data["events"]
    ro = data["roster"]
    nm = lambda s: f"{ro[s]['short']} ({ro[s]['jersey']})"  # noqa: E731
    slot_of = {(p["team"], p["jersey"]): p["slot"] for p in ro}
    by_group: dict = {}
    for e in ev:
        by_group.setdefault((e["f"], e["team"]), []).append(e)

    def ok(e, *ks):
        return all(e["v"][k]["ok"] for k in ks)

    def wrong(e, *ks):
        return all(not e["v"][k]["ok"] for k in ks)

    def cand(e, k, slot):
        i = data["fields"].index
        for row in e["v"][k]["cands"]:
            if row[0] == slot:
                return {f: row[i(f)] for f in data["fields"]}
        return None

    used: set[int] = set(data.get("reportExamples", {}).values())

    def first(pred, n=1, key=None):
        pool = [e for e in ev if e["id"] not in used and pred(e)]
        if key:
            pool.sort(key=key)
        return pool[:n]

    def n_cands(e):
        return len(e["v"]["v3"]["cands"])

    def in_reach(e):
        rows = [cand(e, "v3", r[0]) for r in e["v"]["v3"]["cands"]]
        return sum(1 for c in rows if c["d"] is not None and c["r"] is not None and c["d"] <= c["r"])

    def fixA(e):
        tc = cand(e, "v3", e["truth"])
        return (not e["v"]["v2"]["ok"] and e["v"]["v3"]["ok"] and tc["vx"] is not None
                and math.hypot(tc["vx"], tc["vy"]) > 3 and 3 < (e["away"] or 0) < 20 and e["group"] == 1)

    def v1_dupes(e):
        grp = by_group[(e["f"], e["team"])]
        guesses = [g["v"]["v1"]["guess"] for g in grp]
        return len(guesses) != len(set(guesses))

    H = []

    def add(cat, title, events, narr, missing=None):
        used.update(e["id"] for e in events)
        H.append({"cat": cat, "title": title, "events": [e["id"] for e in events], "narration": [narr(e) for e in events], "missing": missing if not events else None})

    add(1, "Flicker: back in under half a second",
        first(lambda e: e["away"] is not None and e["away"] < 0.5 and e["v"]["v3"]["rule"] in ("qm_single", "qm_closest") and ok(e, "v1", "v2", "v3") and n_cands(e) >= 3),
        lambda e: f"{nm(e['truth'])} slips out of the picture and is back {e['away']:.1f} s later, right where he left. "
                  f"The quick match names him at once: nobody else could have got there. Every version is right.")
    add(2, "Only one candidate left",
        first(lambda e: n_cands(e) == 1),
        lambda e: f"Only one {TEAMNAME[ro[e['truth']]['team']]} player is outside the camera, {nm(e['truth'])}, so the newcomer must be him. "
                  f"No model is needed.")
    add(3, "Quick match, one fit",
        first(lambda e: e["v"]["v3"]["rule"] == "qm_single" and e["away"] is not None and 1 <= e["away"] <= 2 and (cand(e, "v3", e["truth"])["d"] or 99) < 5 and n_cands(e) >= 3 and ok(e, "v1", "v2", "v3")),
        lambda e: f"{nm(e['truth'])} left {e['away']:.1f} s ago, {cand(e, 'v2', e['truth'])['d']:.1f} m from where he comes back. "
                  f"He is the only one who could have run there in time, so the quick match decides.")
    aké, gakpo = slot_of[("away", 5)], slot_of[("away", 8)]
    qm2 = lambda e: e["v"]["v2"]["rule"] == "qm_closest" and not e["v"]["v1"]["ok"] and ok(e, "v2", "v3")  # noqa: E731
    pick4 = first(lambda e: qm2(e) and e["truth"] in (aké, gakpo) and e["v"]["v1"]["guess"] in (aké, gakpo)) or first(qm2)
    v1fits = lambda e: sum(1 for r in e["v"]["v1"]["cands"] if r[data["fields"].index("fit")])  # noqa: E731
    ake_case = first(lambda e: e["truth"] == aké and e["v"]["v1"]["guess"] == gakpo and v1fits(e) >= 2 and ok(e, "v2", "v3") and e["id"] not in {x["id"] for x in pick4})

    def narr4(e):
        if e["v"]["v2"]["rule"] == "qm_closest":
            return (f"Two or more players left close to this spot moments ago. V1 gave up on the quick match and asked the heatmap, "
                    f"which said {nm(e['v']['v1']['guess'])}: wrong. V2 and V3 take the closest exit point: {nm(e['truth'])}, right.")
        return (f"The case from the V2 report. With V1's sprint speed (8 m/s), {v1fits(e)} players fit the quick match, so V1 asked the heatmap, "
                f"which said {nm(e['v']['v1']['guess'])}: wrong. With V2's realistic speed only {nm(e['truth'])} still fits, "
                f"so V2 and V3 name him straight away.")

    add(4, "Quick match, 2+ fit: the closest wins", pick4 + ake_case, narr4)
    diatta, cisse = slot_of[("home", 15)], slot_of[("home", 4)]
    db = lambda e: (not e["v"]["v1"]["ok"] and e["v"]["v1"]["rule"] == "score" and e["v"]["v2"]["ok"] and e["v"]["v2"]["rule"] == "score"  # noqa: E731
                    and (cand(e, "v1", e["v"]["v1"]["guess"])["d"] or 999) > 20 and (cand(e, "v1", e["truth"])["d"] or 999) < 15)
    pick5 = first(lambda e: db(e) and {e["truth"], e["v"]["v1"]["guess"]} == {diatta, cisse}) or first(db)
    add(5, "Distance beats the heatmap", pick5,
        lambda e: f"V1 trusted the heatmap and said {nm(e['v']['v1']['guess'])}, whose exit point is {cand(e, 'v1', e['v']['v1']['guess'])['d']:.0f} m away. "
                  f"{nm(e['truth'])} left only {cand(e, 'v1', e['truth'])['d']:.0f} m away, {e['away']:.0f} s ago. V2 puts distance first and gets it right.")
    rep = data.get("reportExamples", {})
    add(6, "Fix A: he kept running", [ev[rep["Fix A fixed V2"]]] if "Fix A fixed V2" in rep else first(fixA),
        lambda e: f"{nm(e['truth'])} left running at {math.hypot(cand(e, 'v3', e['truth'])['vx'], cand(e, 'v3', e['truth'])['vy']):.1f} m/s. "
                  f"V3 moves his circle forward in that direction, so after {e['away']:.1f} s his predicted point is {cand(e, 'v3', e['truth'])['d']:.0f} m from the entry. "
                  f"V2 said {nm(e['v']['v2']['guess'])}; V3 is right.")
    fixB = lambda e: (not e["v"]["v2"]["ok"] and e["v"]["v3"]["ok"] and (e["away"] or 0) > 5 and e["group"] == 1 and not fixA(e))  # noqa: E731
    add(7, "Fix B: his place in the team", [ev[rep["Fix B fixed V2"]]] if "Fix B fixed V2" in rep else first(fixB, key=lambda e: -(e["away"] or 0)),
        lambda e: f"{nm(e['truth'])} has been away {e['away']:.0f} s, so where he left says little. Relative to his team's centre, the entry is "
                  f"{e['x'] - e['centre'][0]:+.0f} m along and {e['y'] - e['centre'][1]:+.0f} m across: that is his usual spot in the team. V2 said {nm(e['v']['v2']['guess'])}; V3 is right.")
    pair_ev = []
    for (a, b) in PAIR_SHIRTS:
        sa, sb = slot_of[a], slot_of[b]
        pair_ev = first(lambda e: {e["truth"], e["v"]["v2"]["guess"]} == {sa, sb} and e["v"]["v3"]["ok"])
        if pair_ev:
            break
    add(8, "Neighbour pair", pair_ev,
        lambda e: f"{nm(e['truth'])} and {nm(e['v']['v2']['guess'])} play next to each other, so their heatmaps on the pitch overlap. "
                  f"V2 mixed them up. Relative to the team they stand in different places, and V3 gets it right.")
    grp3 = first(lambda e: e["group"] >= 3 and v1_dupes(e) and ok(e, "v2", "v3"))
    missing9 = None
    if not grp3:
        missing9 = "No test event has 3+ teammates entering on one frame where V1 repeated a name and V2/V3 were both right."
        grp3 = first(lambda e: e["group"] >= 3 and v1_dupes(e))
    add(9, "Group entry: several teammates at once", grp3,
        lambda e: f"{e['group']} teammates come in on the same frame. V1 names each one on its own and gives two of them the same name. "
                  f"V2 and V3 name them together (Hungarian matching), so no name is used twice.")
    H[-1]["note"] = missing9
    add(10, "Long absence (over a minute)", first(lambda e: (e["away"] or 0) > 60 and e["group"] == 1 and n_cands(e) >= 3, n=2),
        lambda e: f"{nm(e['truth'])} was out of the camera for {e['away']:.0f} s. His exit point is old news; "
                  f"V1 {'right' if e['v']['v1']['ok'] else 'wrong'}, V2 {'right' if e['v']['v2']['ok'] else 'wrong'}, V3 {'right' if e['v']['v3']['ok'] else 'wrong'}.")
    add(11, "20-30 s away, several players in reach",
        first(lambda e: 20 <= (e["away"] or 0) < 30 and not e["v"]["v3"]["ok"] and in_reach(e) >= 2 and e["group"] == 1),
        lambda e: f"After {e['away']:.0f} s, {in_reach(e)} players' circles all cover the entry point. V3 picks {nm(e['v']['v3']['guess'])}, "
                  f"but it was {nm(e['truth'])}. Position alone cannot separate them.")
    add(12, "Frozen camera", first(lambda e: e["held"] and not e["v"]["v3"]["ok"] and e["group"] == 1),
        lambda e: f"The camera is frozen (held) here, so {nm(e['truth'])} 'enters' by walking into a still picture, at its edge, "
                  f"not where a moving camera would find him. V3 says {nm(e['v']['v3']['guess'])}: wrong.")
    add(13, "Everyone wrong", first(lambda e: wrong(e, "v1", "v2", "v3") and e["lastSeenOk"] is False and e["group"] == 1, key=lambda e: -(e["away"] or 0)),
        lambda e: f"V1, V2, V3 and last seen all miss {nm(e['truth'])}. A partner model (who he is usually seen with) "
                  f"or re-checking names later could help here.")
    add(14, "Last seen wrong, V3 right",
        first(lambda e: not e["lastSeenOk"] and e["v"]["v3"]["ok"] and e["v"]["v3"]["rule"] == "score" and e["group"] == 1 and (e["away"] or 0) > 10),
        lambda e: f"The closest exit point belongs to someone else, so 'last seen' is wrong. V3 combines distance, running direction and "
                  f"place in the team, and names {nm(e['truth'])} correctly.")
    return H



# --------------------------------------------------------------------------- V4.4 additions


def frozen_facts(m, split, t0) -> dict:
    """Last week's slides describe the frozen camera: those two numbers come from REPORT_V4's table."""
    cam = json.loads((RESULTS / "v4_summary.json").read_text(encoding="utf-8"))["camera"]
    return {
        "heldPct": cam["frozen"]["held_pct"],
        "heldPctFixed": cam["fixed"]["held_pct"],
        "heldEntryPct": rnd(100 * cam["test_reentries_held"]["frozen"] / cam["test_reentries"]["frozen"], 1),
        "halfMinutes": rnd((float(m.time_s[-1]) - t0) / 60, 1),
        "trainMinutes": rnd((float(m.time_s[split]) - t0) / 60, 1),
        "testMinutes": rnd((float(m.time_s[-1]) - float(m.time_s[split])) / 60, 1),
    }


def company_table(m, cm) -> dict:
    """Who is usually around Diallo in the zone where he spends most time (V4.2's table, test maps)."""
    from ..v43.evaluate import v42_settings

    c42, _ = v42_settings()
    x = next(s.slot for s in m.slots if s.team == "home" and s.jersey == 22)
    z = int(np.argmax(cm.N[:, x]))
    nx, ny = cm.grid
    rows = []
    for p in range(len(m.slots)):
        if p == x:
            continue
        lift = cm.lift(z, x, p, c42.alpha)
        if lift is None:
            continue
        rows.append({"slot": p, "name": short_name(m.slots[p].name), "jersey": m.slots[p].jersey, "team": m.slots[p].team,
                     "near": int(cm.C[z, x, p]), "share": rnd(float(cm.C[z, x, p]) / float(cm.N[z, x]), 3), "lift": rnd(lift, 2)})
    rows.sort(key=lambda r: -r["lift"])
    return {"player": short_name(m.slots[x].name), "jersey": m.slots[x].jersey, "zone_col": z // ny + 1, "zone_row": z % ny + 1,
            "nx": nx, "ny": ny, "frames": int(cm.N[z, x]), "radius": c42.radius, "rows": rows[:6]}


def _row(e, k, slot):
    i = FIELDS.index
    for r in e["v"][k]["cands"]:
        if r[0] == slot:
            return {f: r[i(f)] for f in FIELDS}
    return None


def _p44(e, slot):
    for r in e["v"]["v44"]["p44"]:
        if r[0] == slot:
            return dict(zip(("slot", "raw", "centred", "u", "add", "total", "has", "v3"), r))
    return None


def pick_tour44(data: dict) -> list[dict]:
    ev = data["events"]
    ro = data["roster"]
    nm = lambda s: f"{ro[s]['short']} ({ro[s]['jersey']})"  # noqa: E731
    nc = lambda e: len(e["v"]["v44"]["cands"])  # noqa: E731
    slot = lambda team, j: next(p["slot"] for p in ro if p["team"] == team and p["jersey"] == j)  # noqa: E731
    by_group = {}
    for e in ev:
        by_group.setdefault((e["f"], e["team"]), []).append(e)
    used = set()

    def first(pred, key=lambda e: (nc(e) > 3, nc(e), e["t"])):
        pool = sorted((e for e in ev if e["id"] not in used and pred(e)), key=key)
        if pool:
            used.add(pool[0]["id"])
            return pool[0]
        return None

    def speed(e):
        r = _row(e, "v3", e["truth"])
        return math.hypot(r["vx"] or 0, r["vy"] or 0) if r else 0

    T = []

    def add(title, e, narr):
        T.append({"title": title, "event": None if e is None else e["id"], "narration": "(no event found)" if e is None else narr(e)})

    e = first(lambda e: e["v"]["v44"]["rule"] == "qm_single" and e["v"]["v44"]["ok"] and 0.8 <= (e["away"] or 0) <= 1.5 and e["group"] == 1)
    add("1. Easy: the quick match", e, lambda e: f"{nm(e['truth'])} left the picture {e['away']:.1f} s ago, {_row(e, 'v44', e['truth'])['d']:.1f} m from where he comes back. "
        "Nobody else could have got there so fast, so the quick match names him at once.")
    e = first(lambda e: e["v"]["v44"]["ok"] and e["v"]["v3"]["ok"] and not e["v"]["v2"]["ok"] and e["group"] == 1 and e["v"]["v44"]["rule"] == "score"
              and speed(e) > 3 and 3 <= (e["away"] or 0) <= 15)
    add("2. The exit point decides: he kept running", e, lambda e: f"{nm(e['truth'])} left running at {speed(e):.1f} m/s, {e['away']:.0f} s ago. "
        f"V4.4 looks for him further along his running direction (his predicted spot is {_row(e, 'v44', e['truth'])['d']:.0f} m from the entry), so it picks him; "
        f"V2, which only used the exit point, said {nm(e['v']['v2']['guess'])}.")
    e = first(lambda e: e["v"]["v44"]["ok"] and not e["v"]["v3"]["ok"] and e["v"]["v44"]["sw"]["active"] and e["group"] == 1 and e["v"]["v44"]["rule"] == "score")
    add("3. Partners help: a near-tie broken the right way", e, lambda e: f"{nm(e['truth'])} was away {e['away']:.0f} s, and V3 had a near-tie: it said {nm(e['v']['v3']['guess'])}. "
        f"The players around the entry who usually stand next to {ro[e['truth']]['short']} tipped it, and V4.4 names him correctly.")
    ake = slot("away", 5)
    dejong = slot("away", 21)
    # the REPORT_V4_4 worked example: Aké back after 3.2 s, minute 35.8 of the video, V4.3 had said de Jong
    e = first(lambda e: e["truth"] == ake and not e["v"]["v44"]["sw"]["gateOpen"] and e["v"]["v44"]["ok"] and any(r[0] == dejong for r in e["v"]["v44"]["cands"]),
              key=lambda e: abs((e["t"] + data["t0"]) / 60 - 35.8))
    if e is None:
        e = first(lambda e: not e["v"]["v44"]["sw"]["gateOpen"] and e["v"]["v44"]["ok"] and e["v"]["v44"]["rule"] == "score" and e["group"] == 1)
    add("4. The safety gate: Aké vs de Jong", e, lambda e: f"V3's favourite, {nm(e['v']['v44']['sw']['favourite'])}, left only {e['v']['v44']['sw']['favAway']:.1f} s ago, "
        "so the partner clue is switched off for everyone and V3's distance evidence decides. Without this gate (V4.3), the partners wrongly picked de Jong here.")
    e = first(lambda e: e["group"] in (2, 3) and all(x["v"]["v44"]["ok"] for x in by_group[(e["f"], e["team"])]), key=lambda e: (-e["group"], e["t"]))
    add("5. Group entry: named together", e, lambda e: f"{e['group']} {('Senegal' if e['team'] == 'home' else 'Netherlands')} players come in on the same frame. "
        "They are named together, so no name is used twice, and all of them are right.")

    def in_reach(e):
        return sum(1 for r in e["v"]["v44"]["cands"] if r[FIELDS.index("d")] is not None and r[FIELDS.index("r")] is not None and r[FIELDS.index("d")] <= r[FIELDS.index("r")])

    e = first(lambda e: not e["v"]["v44"]["ok"] and e["group"] == 1 and (e["away"] or 0) > 20 and in_reach(e) >= 2 and e["v"]["v44"]["rule"] == "score")
    add("6. Still fails: long absence, several players in reach", e, lambda e: f"{nm(e['truth'])} was away {e['away']:.0f} s; {in_reach(e)} players could all have reached the spot, "
        f"and V4.4 picks {nm(e['v']['v44']['guess'])}. One frame is not enough here: the next few seconds (which lane he runs into) would tell.")
    return T


def flow_example(data: dict) -> dict:
    """The real event for the flowchart slide: the partner clue flips V3's near-tie to the right answer, few candidates."""
    ro = data["roster"]
    pool = [e for e in data["events"] if e["v"]["v44"]["ok"] and not e["v"]["v3"]["ok"] and e["v"]["v44"]["sw"]["active"]
            and e["group"] == 1 and e["v"]["v44"]["rule"] == "score"]
    if not pool:
        return {}
    e = min(pool, key=lambda e: (len(e["v"]["v44"]["cands"]), e["t"]))
    v = e["v"]["v44"]
    order = sorted(v["p44"], key=lambda r: -r[5])
    cands = []
    for r in order[:3]:
        row = _row(e, "v44", r[0])
        cands.append({"name": ro[r[0]]["short"], "jersey": ro[r[0]]["jersey"], "truth": r[0] == e["truth"], "away": rnd(row["away"], 1),
                      "d": rnd(row["d"], 1), "r": rnd(row["r"], 1), "close": rnd(row["close"], 2), "v3": rnd(r[7], 2), "raw": rnd(r[1], 2),
                      "centred": rnd(r[2], 2), "u": rnd(r[3], 2), "add": rnd(r[4], 3), "total": rnd(r[5], 2)})
    voters = {}
    for p, c, d, w, vote, lift, _share, _usual in v["voters"]:
        voters.setdefault(p, {"name": f"{ro[p]['short']} ({ro[p]['jersey']})", "d": d})
    sw = v["sw"]
    return {"event": e["id"], "minute": rnd(e["t"] / 60, 1), "n_cands": len(v["cands"]), "team": "Senegal" if e["team"] == "home" else "Netherlands",
            "truth": ro[e["truth"]]["short"], "v3_said": ro[e["v"]["v3"]["guess"]]["short"], "v44_said": ro[v["guess"]]["short"],
            "c": cands, "voters": ", ".join(f"{x['name']} ({x['d']:.0f} m)" for x in list(voters.values())[:4]) or "none",
            "fav": ro[sw["favourite"]]["short"], "fav_away": rnd(sw["favAway"], 1), "gap": rnd(sw["gap"], 2), "margin": sw["margin"],
            "agree": sw["agree"], "crowd": "crowded" if sw["crowded"] else "not crowded", "u_max": data["params"]["v44"]["u_max"]}


def main() -> int:
    data = build()
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "sim_data.js").write_text("window.SIM = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n", encoding="utf-8")
    summaries = {
        "v1": json.loads((RESULTS / "results.json").read_text(encoding="utf-8")),
        "v2": json.loads((RESULTS / "v2_summary.json").read_text(encoding="utf-8")),
        "v3": json.loads((RESULTS / "v3_summary.json").read_text(encoding="utf-8")),
        "v4": json.loads((RESULTS / "v4_summary.json").read_text(encoding="utf-8")),
        "v44": json.loads((RESULTS / "v4_4_summary.json").read_text(encoding="utf-8")),
        "sim": {"accuracy": data["accuracy"], "events": len(data["events"]), "facts": data["facts"], "factsFixed": data["factsFixed"], "ci": data["ci"]},
        "flow": data["flow"],
        "company": data["company"],
    }
    for k, f in (("v5", "v5_summary.json"), ("v5switch", "v5_switch_events.json")):  # V5 (reid/v5), when its results are here
        if (RESULTS / f).exists():
            summaries[k] = json.loads((RESULTS / f).read_text(encoding="utf-8"))
    (DATA / "summaries.js").write_text("window.SUMMARIES = " + json.dumps(summaries, ensure_ascii=False) + ";\n", encoding="utf-8")
    size = (DATA / "sim_data.js").stat().st_size / 1e6
    print(f"wrote {DATA / 'sim_data.js'} ({size:.1f} MB) and {DATA / 'summaries.js'}")
    for h in data["highlights"]:
        print(h["cat"], h["title"], h["events"], h.get("missing") or h.get("note") or "")
    for t in data["tour44"]:
        print(t["title"], t["event"], t["narration"])
    print("flow:", data["flow"].get("event"), data["flow"].get("truth"), data["flow"].get("v3_said"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

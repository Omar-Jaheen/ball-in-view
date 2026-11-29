"""Diagnostics for V4's partner clue. Understanding only: nothing here changes or chooses settings.

    python -m reid.v4.diagnose        # about 1 minute; writes reid/results/v4_diag_*.md/json and reid/plots/v4_diag/

Two parts of the half, labelled everywhere:
* "validation": maps and heatmaps from frames [0, 60%), re-entries in [60%, 70%) (as in V4's tuning);
* "test":       maps and heatmaps from frames [0, 70%), re-entries in [70%, 100%) (as in V4's results).
V3 and V4 decisions come from reid/v4/replay.py with the settings in reid/results/v4_summary.json
(u = 0 for V3, which is exactly V3).
"""

from __future__ import annotations

import json
import math
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from ..data import build_view, load_export, split_frame
from ..model import Grid, train_heatmaps
from ..plots import BAD, GOOD, INK, INK_2, SURFACE, draw_pitch
from ..v2.tune import validation_frames
from ..v3.model import V3Params, distance_v3, log_closeness_v3, predicted_point, v3_log_score
from ..v3.replay import collect_groups, score_groups, train_models
from .partner import ALPHA, MIN_TOGETHER, PartnerCfg, PartnerModel, log_clue, train_partners
from .replay import V4Params, partner_weight, replay_v4

EXPORT = Path("exports") / "3812"
RESULTS = Path("reid") / "results"
PLOTS = Path("reid") / "plots" / "v4_diag"
BUCKETS = (("< 1 s", 0, 1), ("1-2 s", 1, 2), ("2-5 s", 2, 5), ("5-10 s", 5, 10), ("10-20 s", 10, 20), ("20-30 s", 20, 30), ("> 30 s", 30, math.inf))
STRONG = 0.83  # a "strong" partner: strength in the top quarter of all pairs (strengths run from about 0.5 to 0.9)
KS = (1, 2, 3, 5, None)  # None = all


def v4_params() -> V4Params:
    s = json.loads((RESULTS / "v4_summary.json").read_text(encoding="utf-8"))["tuning"]["chosen"]["v4"]
    p3 = V3Params(**{k: s[k] for k in V3Params().as_dict()})
    return V4Params(p3, s["u_max"], s["u_half"], PartnerCfg(s["partner_cell"], float(s["partner_dist"]), s["partner_who"], s["partner_mix"]))


# --------------------------------------------------------------------------- collection


@dataclass
class Cand:
    slot: int
    team: str
    away: float
    exit_xy: tuple | None
    pred_xy: tuple | None
    dist: float  # entry to predicted point (V3)
    log_close: float  # V3 closeness only
    ls3: float  # V3 log score
    clue: float  # V4 log clue
    u: float
    ls4: float


@dataclass
class EventDiag:
    split: str
    track: int
    frame: int
    t: float
    entry: tuple
    team: str
    truth: int
    held: bool
    group: int
    decided: bool  # quick match (or only candidate) decided
    v3_guess: int | None
    v4_guess: int | None
    partners: tuple  # (slot, x, y)
    cands: list[Cand] = field(default_factory=list)
    ev: object = None

    def cand(self, slot):
        return next(c for c in self.cands if c.slot == slot)

    @property
    def truth_away(self):
        return self.cand(self.truth).away


def collect(split: str, view, key, teams, gk, train_end: int, start: int, end: int, p4: V4Params):
    p3 = p4.v3
    abs_models = {c: train_heatmaps(view, key, len(teams), train_end, Grid(c)) for c in {5.0, p3.cell}}
    models = train_models(view, key, teams, gk, train_end, {("abs", 5.0), (p3.variant, p3.cell)}, abs_models)
    pm = train_partners(view, key, teams, train_end, p4.partner.cell)
    r4 = replay_v4(view, key, teams, gk, start, models, pm, p4, end=end).results
    r3 = replay_v4(view, key, teams, gk, start, models, pm, V4Params(p3), end=end).results
    by3 = {r.event.track: r for r in r3}
    out = []
    for r in r4:
        ev = r.event
        e = EventDiag(split, ev.track, ev.frame, ev.t, ev.entry_xy, ev.team, r.truth, ev.camera_held, r.group_size, r.decided,
                      by3[ev.track].guess, r.guess, ev.partners, ev=ev)
        e.v3_correct, e.v4_correct = by3[ev.track].correct, r.correct
        for c in ev.candidates:
            u = partner_weight(c.time_away(ev.t), p4)
            cl = log_clue(pm, c.slot, c.team, ev.entry_xy, ev.partners, p4.partner)
            ls3 = v3_log_score(c, ev, models, p3)
            e.cands.append(Cand(c.slot, c.team, c.time_away(ev.t), c.exit_xy, predicted_point(c, ev.t, p3), distance_v3(c, ev.entry_xy, ev.t, p3),
                                log_closeness_v3(c, ev.entry_xy, ev.t, p3), ls3, cl, u, ls3 + u * cl))
        out.append(e)
    return out, pm, models, r3, r4


def votes(pm: PartnerModel, cand: int, cand_team: str, entry, partners, cfg: PartnerCfg):
    """Every on-screen player's contribution to one candidate's clue, exactly as log_clue computes it."""
    rows = []
    for p, px, py in partners:
        row = {"p": p, "team": pm.teams[p], "same_team": pm.teams[p] == cand_team, "d": math.hypot(entry[0] - px, entry[1] - py),
               "together": float(pm.together[p, cand]) if p != cand else 0.0, "used": False}
        if p == cand:
            rows.append({**row, "why": "is the candidate"})
            continue
        if (cfg.who == "team" and not row["same_team"]) or (cfg.who == "opp" and row["same_team"]):
            rows.append({**row, "why": "team filter"})
            continue
        if pm.together[p, cand] < MIN_TOGETHER:
            rows.append({**row, "why": f"together < {MIN_TOGETHER}"})
            continue
        s = pm.strength(p, cand)
        dw = 1.0 if not math.isfinite(cfg.dist) else math.exp(-row["d"] / cfg.dist)
        dx, dy = entry[0] - px, entry[1] - py
        ix, iy = pm.cell_of(dx, dy)
        c = pm.counts[p, cand]
        prob = (c[int(ix), int(iy)] + ALPHA) / (c.sum() + ALPHA * c.size)
        ratio = cfg.mix * prob * c.size + (1 - cfg.mix)
        rows.append({**row, "used": s * dw > 1e-9, "strength": s, "dw": dw, "w": s * dw, "dx": dx, "dy": dy, "prob": prob, "ratio": ratio, "vote": math.log(ratio)})
    return rows


def clue_from(rows, subset=None) -> float:
    used = [r for r in rows if r["used"] and (subset is None or r["p"] in subset)]
    den = sum(r["w"] for r in used)
    return sum(r["w"] * r["vote"] for r in used) / den if den > 0 else 0.0


# --------------------------------------------------------------------------- helpers


def top1(scores: list[float], truth_i: int) -> float:
    m = max(scores)
    win = [i for i, s in enumerate(scores) if abs(s - m) < 1e-12]
    return 1.0 / len(win) if truth_i in win else 0.0


def bucket(a: float) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= a < hi:
            return name
    return BUCKETS[-1][0]


def pct(x):
    return None if x is None else round(100 * x, 1)


def mean_or_none(xs):
    return float(np.mean(xs)) if xs else None


# --------------------------------------------------------------------------- part 3: bug checks


def bug_checks(split_data, view, key, teams, gk, p4, test_split: int, valid_end: int, build_end: int) -> list[dict]:
    out = []
    # 1 offset direction: training stores X - P; at a re-entry the look-up is entry - P for candidate X.
    from types import SimpleNamespace

    import numpy as _np

    from ..data import CameraView

    S = 2
    F = 200
    det_frame = _np.repeat(_np.arange(F), 2)
    det_track = _np.tile(_np.array([1, 2]), F)
    det_x = _np.tile(_np.array([0.0, 10.0]), F)  # player 1 (P) at x = 0, player 2 (X) always 10 m to his right
    det_y = _np.zeros(2 * F)
    v = CameraView(_np.arange(F) / 10.0, _np.arange(F), _np.zeros(F, bool), det_frame, det_track, det_x, det_y, _np.array(["home"] * (2 * F)))
    k = SimpleNamespace(slot_of=lambda t: int(t) - 1)
    pm = train_partners(v, k, ["home", "home"], F, 5.0, step=1)
    right = log_clue(pm, 1, "home", (10.0, 0.0), ((0, 0.0, 0.0),), PartnerCfg(dist=math.inf))
    left = log_clue(pm, 1, "home", (-10.0, 0.0), ((0, 0.0, 0.0),), PartnerCfg(dist=math.inf))
    out.append({"check": "Offset direction is the same in training (X - P) and at a re-entry (entry - P)", "pass": right > 0 > left,
                "detail": f"X always 10 m right of P in training: vote for an entry 10 m right of P = {right:+.2f}, 10 m left = {left:+.2f}"})
    # 2 orientation: one half only, teams do not swap sides inside it
    m = load_export(EXPORT)
    periods = set(_np.load(EXPORT / "arrays.npz")["period"].tolist())
    out.append({"check": "Team sides / pitch orientation handled the same in training and test", "pass": periods == {1},
                "detail": f"periods in the export: {sorted(periods)}; maps, validation and test all come from the same half, so nobody changes ends; positions are used as stored, no flipping anywhere"})
    # 3 same-frame newcomers are not partners
    bad = 0
    n = 0
    for e in split_data["validation"] + split_data["test"]:
        same_frame = {x.truth for x in split_data[e.split] if x.frame == e.frame}
        n += 1
        if same_frame & {p for p, _, _ in e.partners}:
            bad += 1
    out.append({"check": "Players entering on the same frame are not used as each other's partners", "pass": bad == 0,
                "detail": f"{bad} of {n} re-entries had a same-frame newcomer among the partners (partners = tracks already named before this frame's newcomers are revealed, replay.py line 107 vs 135)"})
    # 4 only past frames for the maps
    late = sum(1 for e in split_data["validation"] if e.frame < build_end) + sum(1 for e in split_data["test"] if e.frame < test_split)
    out.append({"check": "Only past training frames are used for the maps", "pass": late == 0,
                "detail": f"maps for validation use frames [0, {build_end}); validation re-entries start at {build_end}. Maps for the test use [0, {test_split}); test re-entries start at {test_split}. Re-entries before their map's end: {late}. (Unit test test_training_uses_only_frames_before_end also changes future frames and gets identical maps.)"})
    # 5 normalisation / range of clues
    rng = {}
    for sp in ("validation", "test"):
        clues = [c.clue for e in split_data[sp] for c in e.cands]
        per = {}
        for e in split_data[sp]:
            for c in e.cands:
                per.setdefault(c.slot, []).append(c.clue)
        means = sorted(((float(np.mean(v)), s) for s, v in per.items()), reverse=True)
        rng[sp] = {"min": round(min(clues), 2), "p5": round(float(np.percentile(clues, 5)), 2), "median": round(float(np.median(clues)), 2),
                   "p95": round(float(np.percentile(clues, 95)), 2), "max": round(max(clues), 2),
                   "share_zero": pct(np.mean([c == 0 for c in clues])),
                   "top_mean_players": [(m.slots[s].name, round(v, 2)) for v, s in means[:3]],
                   "bottom_mean_players": [(m.slots[s].name, round(v, 2)) for v, s in means[-3:]]}
    out.append({"check": "Maps normalised per pair (no player gets large values just for having more data)", "pass": None, "detail": rng})
    # 6 u = 0 gives V3
    test = split_data["test_objects"]
    v3_direct = score_groups(collect_groups(view, key, teams, gk, test["split"]), test["models"], p4.v3)
    by = {r.event.track: r for r in test["r3"]}
    same = all([s for s, _ in r.ranking] == [s for s, _ in by[r.event.track].ranking] for r in v3_direct) and len(v3_direct) == len(by)
    out.append({"check": "With u = 0, V4 = V3 exactly (test part)", "pass": same, "detail": f"{len(v3_direct)} re-entries compared, rankings identical: {same}"})
    return out


# --------------------------------------------------------------------------- part 4: measurements


def measurements(events: list[EventDiag], pm: PartnerModel, cfg: PartnerCfg) -> dict:
    res: dict = {}
    sc = [e for e in events if len(e.cands) >= 2]
    names = [b[0] for b in BUCKETS]

    # per-event vote tables (all candidates)
    for e in sc:
        e.vrows = {c.slot: votes(pm, c.slot, c.team, e.entry, e.partners, cfg) for c in e.cands}
        e.ti = [c.slot for c in e.cands].index(e.truth)

    # 1 clue alone vs exit point alone (V3 closeness), plus V3 and V4
    t1 = {n: {"n": 0, "close": [], "clue": [], "v3": [], "v4": [], "clue_informative": []} for n in names}
    for e in sc:
        b = t1[bucket(e.truth_away)]
        b["n"] += 1
        b["close"].append(top1([c.log_close for c in e.cands], e.ti))
        b["clue"].append(top1([c.clue for c in e.cands], e.ti))
        b["v3"].append(float(e.v3_correct))  # the real decisions (quick match and group step included)
        b["v4"].append(float(e.v4_correct))
        b["clue_informative"].append(len({round(c.clue, 12) for c in e.cands}) > 1)
    res["alone"] = {n: {"n": v["n"], **{k: pct(mean_or_none(v[k])) for k in ("close", "clue", "v3", "v4", "clue_informative")}} for n, v in t1.items()}

    # 2 nearest-k partners, same team vs both
    kk = {}
    for who in ("team", "both"):
        for k in KS:
            label = f"{who}, k={'all' if k is None else k}"
            per = {n: [] for n in names}
            for e in sc:
                ps = [(math.hypot(e.entry[0] - x, e.entry[1] - y), p) for p, x, y in e.partners if p is not None and (who == "both" or pm.teams[p] == e.team)]
                ps.sort()
                subset = {p for _, p in (ps if k is None else ps[:k])}
                per[bucket(e.truth_away)].append(top1([clue_from(e.vrows[c.slot], subset) for c in e.cands], e.ti))
            kk[label] = {"all": pct(mean_or_none([x for v in per.values() for x in v])), **{n: pct(mean_or_none(v)) for n, v in per.items()}}
    res["nearest_k"] = kk

    # 3 confidence groups
    def strong_near(e, slot, radius):
        return sum(1 for r in e.vrows[slot] if r["used"] and r.get("strength", 0) >= STRONG and r["d"] <= radius)

    def agreement(e):
        voters = []
        near = sorted(((math.hypot(e.entry[0] - x, e.entry[1] - y), p) for p, x, y in e.partners if p is not None))
        for _, p in near:
            vs = {c.slot: next(r for r in e.vrows[c.slot] if r["p"] == p) for c in e.cands}
            valid = {s: r["vote"] for s, r in vs.items() if r["used"]}
            if len(valid) >= 2:
                voters.append(max(valid, key=valid.get))
            if len(voters) == 3:
                break
        if not voters:
            return "no voter"
        if len(voters) == 1:
            return "1 voter"
        return "nearest voters agree" if len(set(voters)) == 1 else "nearest voters disagree"

    conf = {}
    for who_label, slot_of in (("true player", lambda e: e.truth), ("V3's top candidate (usable by the system)", lambda e: e.v3_guess)):
        for radius in (10, 20):
            g = {}
            for e in sc:
                s = slot_of(e)
                if s is None or s not in e.vrows:
                    continue
                n = strong_near(e, s, radius)
                key_ = "3+" if n >= 3 else str(n)
                g.setdefault(key_, []).append(top1([c.clue for c in e.cands], e.ti))
            conf[f"{who_label}, strong partners within {radius} m"] = {k: {"n": len(v), "clue_top1": pct(np.mean(v))} for k, v in sorted(g.items())}
    g = {}
    for e in sc:
        a = agreement(e)
        g.setdefault(a, []).append((top1([c.clue for c in e.cands], e.ti), float(e.v4_correct), float(e.v3_correct)))
    conf["agreement of the 3 nearest voters"] = {k: {"n": len(v), "clue_top1": pct(np.mean([x[0] for x in v])), "v4_top1": pct(np.mean([x[1] for x in v])), "v3_top1": pct(np.mean([x[2] for x in v]))} for k, v in sorted(g.items())}
    res["confidence"] = conf

    # 4 clue ratio best vs second best, and overrules
    rat = {n: [] for n in names}
    rat_u = {n: [] for n in names}
    for e in sc:
        order = sorted(e.cands, key=lambda c: -c.clue)
        rat[bucket(e.truth_away)].append(math.exp(order[0].clue - order[1].clue))
        uo = sorted(e.cands, key=lambda c: -c.u * c.clue)
        rat_u[bucket(e.truth_away)].append(math.exp(uo[0].u * uo[0].clue - uo[1].u * uo[1].clue))
    res["ratio"] = {n: {"n": len(rat[n]), "median_clue_ratio": round(float(np.median(rat[n])), 2) if rat[n] else None,
                        "p90_clue_ratio": round(float(np.percentile(rat[n], 90)), 1) if rat[n] else None,
                        "median_after_u": round(float(np.median(rat_u[n])), 2) if rat_u[n] else None,
                        "p90_after_u": round(float(np.percentile(rat_u[n], 90)), 2) if rat_u[n] else None} for n in names}
    close5 = [e for e in sc if e.cand(e.truth).dist <= 5 and not e.decided]
    res["overrule_close_exit"] = {
        "events_truth_within_5m_not_quick_match": len(close5),
        "v3_right": sum(e.v3_correct for e in close5),
        "v4_right": sum(e.v4_correct for e in close5),
        "v3_right_v4_wrong": sum(e.v3_correct and not e.v4_correct for e in close5),
        "v3_wrong_v4_right": sum((not e.v3_correct) and e.v4_correct for e in close5),
        "clue_alone_against_truth": sum(top1([c.clue for c in e.cands], e.ti) == 0 for e in close5),
    }
    over = [e for e in sc if not e.decided and top1([c.log_close for c in e.cands], e.ti) == 1.0]
    res["overrule_exit_alone_right"] = {"events_exit_alone_right_not_quick_match": len(over), "v4_wrong": sum(not e.v4_correct for e in over),
                                        "v3_wrong": sum(not e.v3_correct for e in over)}

    # 5 effective number of voters (for the true player)
    strengths = [r["strength"] for e in sc for r in e.vrows[e.truth] if r["used"]]
    neff, nused = [], []
    for e in sc:
        w = [r["w"] for r in e.vrows[e.truth] if r["used"]]
        nused.append(len(w))
        neff.append((sum(w) ** 2 / sum(x * x for x in w)) if w else 0.0)
    res["voters"] = {"events": len(sc), "on_screen_mean": round(float(np.mean([len(e.partners) for e in sc])), 1),
                     "used_mean": round(float(np.mean(nused)), 1), "used_median": float(np.median(nused)),
                     "effective_mean": round(float(np.mean(neff)), 2), "effective_median": round(float(np.median(neff)), 2),
                     "share_no_voter": pct(np.mean([n == 0 for n in nused])), "share_effective_below_2": pct(np.mean([x < 2 for x in neff])),
                     "strength_p10_p50_p90": [round(float(np.percentile(strengths, q)), 2) for q in (10, 50, 90)] if strengths else None}
    return res


# --------------------------------------------------------------------------- part 2: event breakdowns


def pick_events(test: list[EventDiag]) -> list[tuple[str, EventDiag]]:
    evs = sorted(test, key=lambda e: (e.frame, e.track))
    fixed = [e for e in evs if e.v4_correct and not e.v3_correct and e.group == 1 and not e.decided]
    wrong = [e for e in evs if not e.v4_correct and e.group == 1 and not e.decided and len(e.partners) >= 2]
    fixed.sort(key=lambda e: -(e.cand(e.truth).clue - e.cand(e.v3_guess).clue))  # same rule as reid/v4/plots.py plot_examples
    picks = [("plot v4/6: partner clue fixed V3", e) for e in fixed[:2]] + [("plot v4/6: V4 still wrong", e) for e in wrong[:2]]
    used = {e.track for _, e in picks}
    short = [e for e in evs if e.v3_correct and not e.v4_correct and 1 <= e.truth_away < 5 and e.track not in used][:3]
    long_ = [e for e in evs if e.v4_correct and not e.v3_correct and e.truth_away > 30 and e.track not in used][:3]
    return picks + [("V3 right, V4 wrong, away 1-5 s", e) for e in short] + [("V4 right, V3 wrong, away > 30 s", e) for e in long_]


def breakdown(label: str, e: EventDiag, pm: PartnerModel, cfg: PartnerCfg, m) -> tuple[str, dict]:
    nm = lambda s: m.slots[s].name.split()[-1] + f" ({m.slots[s].jersey})"  # noqa: E731
    other = e.v4_guess if e.v4_guess != e.truth else e.v3_guess
    show = [e.truth] + [s for s in (e.v3_guess, e.v4_guess) if s is not None and s != e.truth]
    show = list(dict.fromkeys(show))
    rows = {s: votes(pm, s, e.cand(s).team, e.entry, e.partners, cfg) for s in show}
    L = [f"#### {label}: truth {nm(e.truth)}, minute {e.t / 60:.1f} of the video (frame {e.frame})", ""]
    L.append(f"Truth away {e.truth_away:.1f} s; V3 said {nm(e.v3_guess)} ({'right' if e.v3_correct else 'wrong'}), "
             f"V4 said {nm(e.v4_guess)} ({'right' if e.v4_correct else 'wrong'}, away {e.cand(e.v4_guess).away:.1f} s). "
             f"{len(e.partners)} players on screen.")
    L += ["", "On-screen players (P) and their vote for each candidate. dist = P to entry; strength = share of the candidate's on-camera time that P was there too; "
              "dw = exp(-dist/20); w = strength × dw; offset = entry − P (the look-up); ratio = map value × number of cells (1 = chance); vote = log(ratio).", ""]
    head = "| P | team | dist m | " + " | ".join(f"{nm(s)}: strength / dw / w / offset / ratio / vote" for s in show) + " |"
    L += [head, "| --- | --- | ---: | " + " | ".join("---" for _ in show) + " |"]
    for i, (p, px, py) in enumerate(e.partners):
        cells = []
        for s in show:
            r = rows[s][i]
            if not r["used"]:
                cells.append(f"– ({r.get('why', 'w = 0')})")
            else:
                cells.append(f"{r['strength']:.2f} / {r['dw']:.2f} / {r['w']:.2f} / ({r['dx']:+.0f}, {r['dy']:+.0f}) / {r['ratio']:.2f} / {r['vote']:+.2f}")
        L.append(f"| {nm(p)} | {pm.teams[p]} | {rows[show[0]][i]['d']:.0f} | " + " | ".join(cells) + " |")
    L += ["", "| candidate | away s | dist to predicted point m | V3 log score | log clue (clue ×) | u | u × log clue | V4 log score |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for s in show:
        c = e.cand(s)
        L.append(f"| {nm(s)}{' ✔' if s == e.truth else ''} | {c.away:.1f} | {c.dist:.1f} | {c.ls3:+.2f} | {c.clue:+.2f} ({math.exp(c.clue):.2f}×) | {c.u:.3f} | {c.u * c.clue:+.3f} | {c.ls4:+.2f} |")
    a, b = e.cand(e.truth), e.cand(other)
    d3 = a.ls3 - b.ls3
    dp = a.u * a.clue - b.u * b.clue
    if d3 > 0 > d3 + dp:
        why = f"V3's score preferred the truth by {d3:.2f}; the partner term moved it by {dp:+.2f}, so the partner term flipped it to {nm(other)}."
    elif d3 < 0 < d3 + dp:
        why = f"V3's score preferred {nm(other)} by {-d3:.2f}; the partner term moved it by {dp:+.2f} towards the truth, so the partner term flipped it."
    elif d3 < 0:
        why = f"Both scores prefer {nm(other)}: V3 by {-d3:.2f}, partner term {dp:+.2f}. Nothing flipped."
    else:
        why = f"Both scores prefer the truth (V3 {d3:+.2f}, partner {dp:+.2f}); the final answer came from the group step."
    L += ["", f"**Which term decided:** {why}", ""]
    return "\n".join(L), {"label": label, "track": e.track, "truth": e.truth, "other": other, "why": why, "rows": rows, "show": show}


def draw_breakdowns(items, m, out: Path, name: str, title: str) -> Path:
    n = len(items)
    cols = 2 if n > 1 else 1
    rws = math.ceil(n / cols)
    fig, axes = plt.subplots(rws, cols, figsize=(7.5 * cols, 6.4 * rws))
    axes = np.atleast_1d(axes).ravel()
    nm = lambda s: f"{m.slots[s].jersey} {m.slots[s].name.split()[-1]}"  # noqa: E731
    for ax, (e, info) in zip(axes, items):
        draw_pitch(ax)
        if m.camera_triangle is not None:
            ax.add_patch(Polygon(m.camera_triangle[e.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
        rt = info["rows"][e.truth]
        ro = info["rows"].get(info["other"], rt)
        for i, (p, px, py) in enumerate(e.partners):
            a, b = rt[i], ro[i]
            w = max(a.get("w", 0) if a["used"] else 0, b.get("w", 0) if b["used"] else 0)
            if w > 0:
                fav = (a.get("vote", 0) if a["used"] else 0) - (b.get("vote", 0) if b["used"] else 0)
                ax.plot([px, e.entry[0]], [py, e.entry[1]], color=GOOD if fav > 0 else BAD, lw=0.6 + 7 * w, alpha=0.55, zorder=2)
            col = "#2a78d6" if m.slots[p].team == "home" else "#eb6834"
            ax.scatter(px, py, s=60, c=col, edgecolors=SURFACE, zorder=4)
            ax.annotate(str(m.slots[p].jersey), (px, py), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
        for c in e.cands:
            if c.exit_xy is None:
                continue
            is_t, is_o = c.slot == e.truth, c.slot == info["other"]
            colr = GOOD if is_t else (BAD if is_o else INK_2)
            ax.scatter(*c.exit_xy, s=55 if (is_t or is_o) else 18, marker="s", c=colr, edgecolors=SURFACE, zorder=5)
            if is_t or is_o:
                ax.annotate(f"{nm(c.slot)} ({c.away:.0f}s)", c.exit_xy, xytext=(4, -10), textcoords="offset points", fontsize=8, color=colr)
        ax.scatter(*e.entry, s=230, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
        ax.set_xlim(-56, 56)
        ax.set_ylim(-37, 37)
        ax.set_title(f"{info['label']}\ntruth {nm(e.truth)} vs {nm(info['other'])}; V3 {'right' if e.v3_correct else 'wrong'}, V4 {'right' if e.v4_correct else 'wrong'}", fontsize=9.5)
        ax.text(0, -39, textwrap.fill(info["why"], 90), ha="center", va="top", fontsize=8, color=INK_2)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title + "\nStar = entry; squares = exit points (green = truth, red = the other candidate); dots = on-screen players;\n"
                 "line thickness = the player's weight, green = his vote favours the truth, red = favours the other candidate", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=3.0)
    path = out / name
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- plots for part 4


def plot_alone(meas, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    names = [b[0] for b in BUCKETS]
    for ax, sp in zip(axes, ("validation", "test")):
        a = meas[sp]["alone"]
        x = np.arange(len(names))
        for key_, color, label in (("close", "#2a78d6", "exit point alone (V3 closeness)"), ("clue", "#e87ba4", "partner clue alone"), ("v3", "#6250d6", "V3"), ("v4", "#eb6834", "V4")):
            ax.plot(x, [a[n][key_] if a[n][key_] is not None else np.nan for n in names], marker="o", lw=2.4 if key_ in ("close", "clue") else 1.2,
                    ls="-" if key_ in ("close", "clue") else ":", color=color, label=label)
        for xi, n in zip(x, names):
            ax.text(xi, 2, f"n={a[n]['n']}", ha="center", fontsize=8, color=INK_2)
        ax.set_xticks(x, names)
        ax.set_title(f"{sp} part", fontsize=11)
        ax.set_xlabel("time away of the true player")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("top-1 (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Partner clue alone vs exit point alone, by time away (events with 2+ candidates)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / "1_clue_vs_exit_by_time_away.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_nearest_k(meas, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for ax, sp in zip(axes, ("validation", "test")):
        kk = meas[sp]["nearest_k"]
        labels = ["1", "2", "3", "5", "all"]
        for who, color in (("team", "#eda100"), ("both", "#e87ba4")):
            ax.plot(range(5), [kk[f"{who}, k={k}"]["all"] for k in labels], marker="o", lw=2, color=color, label="same team only" if who == "team" else "both teams")
        ax.set_xticks(range(5), labels)
        ax.set_xlabel("nearest k on-screen players to the entry")
        ax.set_title(f"{sp} part: partner clue alone, all time-aways", fontsize=11)
    axes[0].set_ylabel("top-1 of the clue alone (%)")
    axes[0].legend(fontsize=9)
    fig.suptitle("How many nearby partners to listen to", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = out / "2_nearest_k.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- main


def md_table(d: dict, cols: list[str], first: str) -> list[str]:
    L = [f"| {first} | " + " | ".join(cols) + " |", "| --- | " + " | ".join("---:" for _ in cols) + " |"]
    for k, v in d.items():
        L.append(f"| {k} | " + " | ".join("–" if v.get(c) is None else str(v.get(c)) for c in cols) + " |")
    return L


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    p4 = v4_params()
    m = load_export(EXPORT)
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}
    split = split_frame(m.n_frames)
    build_end, valid_end = validation_frames(m.n_frames)
    val, pm_v, _, _, _ = collect("validation", view, key, teams, gk, build_end, build_end, valid_end, p4)
    test, pm_t, models_t, r3_t, r4_t = collect("test", view, key, teams, gk, split, split, m.n_frames, p4)
    data = {"validation": val, "test": test, "test_objects": {"split": split, "models": models_t, "r3": r3_t}}
    # sanity: the test numbers equal V4's report
    s4 = json.loads((RESULTS / "v4_summary.json").read_text(encoding="utf-8"))
    acc3, acc4 = pct(np.mean([e.v3_correct for e in test])), pct(np.mean([e.v4_correct for e in test]))
    assert (acc3, acc4) == (s4["all"]["v3"]["top1"], s4["all"]["v4"]["top1"]), (acc3, acc4)
    print(f"test reproduces the V4 report: V3 {acc3}, V4 {acc4}; validation re-entries {len(val)}, test {len(test)}")

    checks = bug_checks(data, view, key, teams, gk, p4, split, valid_end, build_end)
    meas = {"validation": measurements(val, pm_v, p4.partner), "test": measurements(test, pm_t, p4.partner)}

    # part 2
    picks = pick_events(test)
    md, drawn = [], []
    for label, e in picks:
        text, info = breakdown(label, e, pm_t, p4.partner, m)
        md.append(text)
        drawn.append((label, e, info))
    paths = [
        draw_breakdowns([(e, i) for l, e, i in drawn if l.startswith("plot")], m, PLOTS, "3_breakdown_plot6_examples.png", "The 4 example events of plot v4/6 (test part)"),
        draw_breakdowns([(e, i) for l, e, i in drawn if l.startswith("V3 right")], m, PLOTS, "4_breakdown_short_absence.png", "V3 right, V4 wrong, truth away 1-5 s (test part)"),
        draw_breakdowns([(e, i) for l, e, i in drawn if l.startswith("V4 right")], m, PLOTS, "5_breakdown_long_absence.png", "V4 right, V3 wrong, truth away > 30 s (test part)"),
        plot_alone(meas, PLOTS),
        plot_nearest_k(meas, PLOTS),
    ]
    (RESULTS / "v4_diag_events.md").write_text("# V4 partner clue: event breakdowns (test part)\n\n" + "\n".join(md), encoding="utf-8")

    # tables
    T = ["# V4 partner clue: diagnostics tables", "", "## Bug checks", "", "| check | result | detail |", "| --- | --- | --- |"]
    for c in checks:
        res = "PASS" if c["pass"] is True else ("FAIL" if c["pass"] is False else "measured")
        T.append(f"| {c['check']} | {res} | {json.dumps(c['detail'], ensure_ascii=False) if isinstance(c['detail'], dict) else c['detail']} |")
    for sp in ("validation", "test"):
        x = meas[sp]
        T += ["", f"## {sp.upper()} part", "", "### 1. Partner clue alone vs exit point alone (top-1 %, events with 2+ candidates)", ""]
        T += md_table(x["alone"], ["n", "close", "clue", "v3", "v4", "clue_informative"], "time away")
        T += ["", "### 2. Nearest-k partners (top-1 % of the clue alone)", ""]
        T += md_table(x["nearest_k"], ["all"] + [b[0] for b in BUCKETS], "partners used")
        T += ["", "### 3. Confidence groups (top-1 % of the clue alone)", ""]
        for title, g in x["confidence"].items():
            T += [f"**{title}**", ""]
            cols = ["n", "clue_top1"] + (["v4_top1", "v3_top1"] if "agreement" in title else [])
            T += md_table(g, cols, "group") + [""]
        T += ["### 4. Clue ratio, best vs second-best candidate", ""]
        T += md_table(x["ratio"], ["n", "median_clue_ratio", "p90_clue_ratio", "median_after_u", "p90_after_u"], "time away")
        T += ["", f"Truth's predicted point within 5 m of the entry (not decided by the quick match): {json.dumps(x['overrule_close_exit'])}", "",
              f"Exit point alone picks the truth (not quick match): {json.dumps(x['overrule_exit_alone_right'])}", "",
              "### 5. Voters per event (for the true player)", "", json.dumps(x["voters"]), ""]
    (RESULTS / "v4_diag_tables.md").write_text("\n".join(T) + "\n", encoding="utf-8")
    (RESULTS / "v4_diag.json").write_text(json.dumps({"checks": checks, "measurements": meas, "events": [{"label": l, "track": e.track, "frame": e.frame, "why": i["why"]} for l, e, i in drawn]},
                                                     indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for p in paths:
        print(f"wrote {p}")
    print("wrote reid/results/v4_diag_tables.md, v4_diag_events.md, v4_diag.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

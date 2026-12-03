"""Paper test: injected name errors. How often and how fast does a re-check catch them?

* Every 15 s of the part a trial starts from the CORRECT names (a copy of the truth-fed state 10 s earlier;
  the method runs those 10 s as a warm-up, so it has its usual few seconds of evidence). At the start, ONE
  error is injected; then the system runs chained (its own names) for 60 s.
* Error types: A = swap the names of two on-screen teammates; B = give one on-screen player the name of an
  off-screen teammate. Pairs are "nearby" (within 10 m; for B the teammate's TRUE position, used only to
  choose the error) or "random". 5 random seeds choose the pair.
* Caught = every affected player who is on screen has his right name again (and at least one is on screen),
  held for at least 3 s. The time to catch is from the injection to the start of that 3 s hold.
  An affected player who leaves and comes back is named again at his entry, so a re-entry can also catch it.
* Control: the same windows without an injected error: false alarms = name changes to a wrong name per minute.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass

import numpy as np

from .engine import HOLD_S, Engine, Method
from .learn import SAMPLE

EVERY_S, WARM_S, LEN_S = 15.0, 10.0, 60.0
NEAR_M = 10.0
SEEDS = (0, 1, 2, 3, 4)
CONDS = ("A_near", "A_rand", "B_near", "B_rand")
CATCH_AT = (2.0, 5.0, 10.0, 30.0, 60.0)


@dataclass
class Start:
    i: int
    f_warm: int
    f_inj: int
    f_end: int
    t_inj: float
    core: object
    prev_t: float
    length: float = LEN_S


def prepare(ctx, start, end, every=EVERY_S, warm=WARM_S, length=LEN_S) -> list[Start]:
    """Run the truth-fed state through the part and keep a copy at each trial's warm-up frame."""
    view = ctx.view
    ref = Engine(ctx, Method("R0"), truth_names=True, record=False)
    t0, t1 = float(view.time_s[start]), float(view.time_s[end - 1])
    t_inj = [t0 + warm + every * k for k in range(100000) if t0 + warm + every * k + length + HOLD_S <= t1]
    if not t_inj:
        return []
    want = {}
    ts = view.time_s
    for i, ti in enumerate(t_inj):
        fw = int(np.searchsorted(ts, ti - warm))
        want.setdefault(fw, []).append(i)
    out = {}
    for f in range(end):
        tracks, xy, teams = view.frame(f)
        t = float(ts[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}
        if f in want:
            for i in want[f]:
                fi = int(np.searchsorted(ts, t_inj[i]))
                fe = int(np.searchsorted(ts, t_inj[i] + length + HOLD_S))
                out[i] = Start(i, f, fi, min(fe, end), float(ts[fi]), copy.deepcopy(ref.core), ref.prev_t, length)
        ref.step(f, t, tracks, xy, teams, now)
        if f > max(want):
            break
    return [out[i] for i in sorted(out)]


def inject(eng: Engine, cond: str, seed: int, positions, frame_index, f, start_i, force=None):
    """Make one error. Returns (affected true slots, description) or None when no pair fits.
    force = ("A", slot_a, slot_b) or ("B", slot_on_screen, slot_off_screen) makes that exact error (worked examples)."""
    cs, info = eng.cs, eng.core.info
    if force is not None:
        by_name = {n: tr for tr, n in cs.active.items() if n is not None and tr in info and n == info[tr].truth}
        if force[0] == "A":
            a, b = by_name.get(force[1]), by_name.get(force[2])
            if a is None or b is None:
                return None
            cs.active[a], cs.active[b] = force[2], force[1]
            return {force[1], force[2]}, ("A", a, b, force[1], force[2])
        tr = by_name.get(force[1])
        if tr is None or force[2] in set(cs.active.values()):
            return None
        cs.active[tr] = force[2]
        return {force[1]}, ("B", tr, force[2], force[1])
    rng = np.random.default_rng([seed, start_i, CONDS.index(cond)])
    on = [(tr, n) for tr, n in cs.active.items() if n is not None and tr in info and n == info[tr].truth]
    pos = {tr: (cs.hist[tr][-1][1], cs.hist[tr][-1][2]) for tr, _ in on}
    team = {tr: eng.ctx.slot_teams[n] for tr, n in on}
    if cond.startswith("A"):
        pairs = [(a, b) for i, (a, _) in enumerate(on) for (b, _) in on[i + 1:] if team[a] == team[b]
                 and (cond == "A_rand" or math.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]) <= NEAR_M)]
        if not pairs:
            return None
        a, b = pairs[rng.integers(len(pairs))]
        na, nb = cs.active[a], cs.active[b]
        cs.active[a], cs.active[b] = nb, na
        return {na, nb}, ("A", a, b, na, nb)
    held = {n for n in cs.active.values() if n is not None}
    fi = int(frame_index[f])
    pairs = []
    for tr, n in on:
        for y in range(cs.n_slots):
            if y in held or eng.ctx.slot_teams[y] != team[tr]:
                continue
            if cond == "B_near":
                p = positions[y, fi]
                if not np.isfinite(p).all() or math.hypot(p[0] - pos[tr][0], p[1] - pos[tr][1]) > NEAR_M:
                    continue
            pairs.append((tr, y))
    if not pairs:
        return None
    tr, y = pairs[rng.integers(len(pairs))]
    x = cs.active[tr]
    cs.active[tr] = y
    return {x}, ("B", tr, y, x)


def run_trial(ctx, method: Method, s: Start, cond: str | None, seed: int, positions, force=None, detail=False) -> dict:
    view = ctx.view
    eng = Engine(ctx, method)
    if detail:
        eng.keep_decisions = "all"
    eng.core = copy.deepcopy(s.core)
    eng.prev_t = s.prev_t
    eng.measure_from = s.t_inj
    affected, desc = None, None
    streak0, caught, by = None, None, None
    n_ch0 = 0
    for f in range(s.f_warm, s.f_end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}
        eng.step(f, t, tracks, xy, teams, now)
        if f == s.f_inj and cond is not None:
            got = inject(eng, cond, seed, positions, view.frame_index, f, s.i, force)
            if got is None:
                return {"start": s.i, "cond": cond, "seed": seed, "eligible": False}
            affected, desc = got
            n_ch0 = len(eng.changes)
        if affected is not None and f > s.f_inj and f % SAMPLE == 0 and caught is None:
            mine = [(tr, n) for tr, n in eng.cs.active.items() if tr in eng.core.info and eng.core.info[tr].truth in affected]
            ok = bool(mine) and all(n == eng.core.info[tr].truth for tr, n in mine)
            if ok:
                if streak0 is None:
                    streak0 = t
                    fixes = [c for c in eng.changes[n_ch0:] if c[4] in affected and c[3] == c[4]]
                    by = fixes[-1][5] if fixes else "entry"
                if t - streak0 >= HOLD_S and streak0 - s.t_inj <= s.length:
                    caught = streak0 - s.t_inj
            else:
                streak0 = None
    wrong = [c for c in eng.changes if s.t_inj <= c[0] <= s.t_inj + s.length and c[3] != c[4]]
    return {"start": s.i, "cond": cond or "control", "seed": seed, "eligible": True, "caught": caught, "by": by if caught is not None else None,
            "wrong_changes": len(wrong), "changes": sum(1 for c in eng.changes if s.t_inj <= c[0] <= s.t_inj + s.length),
            "desc": None if desc is None else [int(x) if not isinstance(x, str) else x for x in desc],
            **({"decisions": eng.decisions, "t_inj": s.t_inj, "affected": sorted(affected or [])} if detail else {})}


# --------------------------------------------------------------------------- parallel driver (each worker rebuilds the test context itself)

_W = {}


def _init(part):
    from .setup import load, make_ctx

    m, view, key = load()
    ctx = make_ctx(m, view, key, part, log=lambda *_: None)
    _W["ctx"], _W["pos"], _W["m"] = ctx, m.positions, m
    _W["starts"] = prepare(ctx, ctx.start, ctx.end)


def _task(args):
    method, i, jobs = args
    s = _W["starts"][i]
    return [run_trial(_W["ctx"], method, s, cond, seed, _W["pos"]) for cond, seed in jobs]


def _chain_task(args):
    """One chained run (segments from one start offset) in a worker: compact results only."""
    from types import SimpleNamespace

    from ..v44.failures import tags_for
    from .engine import run_segments, segment_stats

    method, offset, detail = args
    ctx = _W["ctx"]
    eng, b = run_segments(ctx, method, ctx.start, ctx.end, offset=offset, record_decisions="all" if detail else False)
    out = {"m": _W["m"], "p3": ctx.p3}
    part = SimpleNamespace(st=ctx.st, cm=ctx.cm)
    entries = []
    for e in eng.entries:
        r = e["result"]
        entries.append({"track": e["track"], "t": e["t"], "truth": e["truth"], "entry": e["entry"], "at": dict(e["at"]), "decided": e["decided"],
                        "group": r.group_size, "n_cands": len(r.event.candidates), "tags": sorted(tags_for(r, out, part))})
    res = {"offset": offset, "segments": segment_stats(eng, b), "entries": entries,
           "changes": [(c[0], c[1], c[2], c[3], c[4], c[5]) for c in eng.changes]}
    if detail:
        res["decisions"] = [d for d in eng.decisions]
    return res


def pool(part, workers=None):
    import multiprocessing as mp

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    return mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(part,))


def run_chained(p, methods: dict, offsets, detail_for=None) -> dict:
    """label -> list of per-offset results (run in the pool ``p``)."""
    tasks = [(meth, off, lab == detail_for and off == offsets[0]) for lab, meth in methods.items() for off in offsets]
    labels = [lab for lab in methods for _ in offsets]
    out = {lab: [] for lab in methods}
    for lab, res in zip(labels, p.imap(_chain_task, tasks, chunksize=1)):
        out[lab].append(res)
    return out


def run_trials(p, methods: dict, n_starts, seeds=SEEDS) -> dict:
    jobs = [(None, 0)] + [(c, sd) for c in CONDS for sd in seeds]
    tasks = [(meth, i, jobs) for meth in methods.values() for i in range(n_starts)]
    labels = [lab for lab in methods for _ in range(n_starts)]
    out = {lab: [] for lab in methods}
    for lab, res in zip(labels, p.imap(_task, tasks, chunksize=1)):
        out[lab] += res
    return out


def _count_starts(_):
    return len(_W["starts"])


def _forced(args):
    method, force, want = args
    ctx = _W["ctx"]
    for s in _W["starts"]:
        r = run_trial(ctx, method, s, "forced", 0, _W["pos"], force=force, detail=True)
        if r.get("eligible"):
            return {**r, "start": s.i}
    return None


def run_all(part, methods: dict, workers=None, seeds=SEEDS, log=print) -> dict:
    """methods: label -> Method. Returns label -> list of trial dicts (control + every condition x seed)."""
    import multiprocessing as mp

    from .setup import load, make_ctx

    m, view, key = load()
    ctx = make_ctx(m, view, key, part, log=lambda *_: None)
    n_starts = len(prepare(ctx, ctx.start, ctx.end))
    jobs = [("control" if c is None else c, sd) for c in (None,) for sd in (0,)] + [(c, sd) for c in CONDS for sd in seeds]
    jobs = [(None if c == "control" else c, sd) for c, sd in jobs]
    tasks = [(meth, i, jobs) for meth in methods.values() for i in range(n_starts)]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out = {k: [] for k in methods}
    label = {id(v): k for k, v in methods.items()}
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(part,)) as pool:
        for (meth, _, _), res in zip(tasks, pool.imap(_task, tasks, chunksize=1)):
            out[label[id(meth)]] += res
    log(f"trials: {n_starts} starts x {len(jobs)} runs x {len(methods)} methods")
    return out


def summarise(trials: list, n_boot=2000, seed=0) -> dict:
    """Per condition: % caught within 2/5/10/30/60 s with 95 % bootstrap CIs over trials, median time, % never caught;
    control: false alarms (wrong name changes) per minute."""
    rng = np.random.default_rng(seed)
    out = {}
    for cond in CONDS:
        T = [x for x in trials if x["cond"] == cond and x["eligible"]]
        if not T:
            out[cond] = {"n": 0}
            continue
        ct = np.array([np.inf if x["caught"] is None else x["caught"] for x in T])
        idx = rng.integers(0, len(T), size=(n_boot, len(T)))
        row = {"n": len(T), "skipped": sum(1 for x in trials if x["cond"] == cond and not x["eligible"])}
        for a in CATCH_AT:
            hit = (ct <= a).astype(float)
            row[f"within_{a:g}s"] = round(100 * hit.mean(), 1)
            row[f"within_{a:g}s_ci"] = [round(100 * float(np.percentile(hit[idx].mean(axis=1), q)), 1) for q in (2.5, 97.5)]
        fin = ct[np.isfinite(ct)]
        row["median_s"] = round(float(np.median(fin)), 1) if len(fin) else None
        row["never_pct"] = round(100 * float(np.mean(~np.isfinite(ct))), 1)
        by = {}
        for x in T:
            if x["caught"] is not None:
                by[x["by"]] = by.get(x["by"], 0) + 1
        row["caught_by"] = by
        row["curve"] = [round(100 * float((ct <= s_).mean()), 1) for s_ in np.arange(0, LEN_S + 0.01, 1.0)]
        out[cond] = row
    C = [x for x in trials if x["cond"] == "control"]
    if C:
        fa = np.array([x["wrong_changes"] for x in C], float) / (LEN_S / 60.0)
        idx = rng.integers(0, len(C), size=(n_boot, len(C)))
        out["control"] = {"n": len(C), "false_alarms_per_min": round(float(fa.mean()), 3),
                          "ci": [round(float(np.percentile(fa[idx].mean(axis=1), q)), 3) for q in (2.5, 97.5)],
                          "changes_per_min": round(float(np.mean([x["changes"] for x in C])) / (LEN_S / 60.0), 3)}
    return out

"""Phase 3, Stage 13: wrong-name injection harness (Zeyad's protocol, from his PDF report).

Simple picture
--------------
Setting: match 3812 (Senegal vs Netherlands), first half, the last 30% of the
half's play time (about 14.3 minutes). The system is the fold-0 final artificial
intelligence only model (seed 42; 3812 was never used to train or tune it) with
the fold-0 re-anchoring margin, or plain chained.

* A trial starts every 5 s. At its start every name on screen is correct and every
  earlier time on screen carries its true label (the test's starting condition, as
  in Zeyad's protocol; not an input). From the injection frame on, everything is the
  system's own labels.
* One error is injected (5 seeds per start, ``default_rng([seed, start, kind])``):
  **A** swap the names of two on-screen teammates; **B** give one on-screen player
  the name of an off-screen teammate whose name nobody on screen holds. Each kind
  **nearby** (within 10 m; for B the off-screen teammate's true position, used only
  to choose the pair) or **random**. A start where no pair fits is skipped.
* The system runs for 60 s (+3 s for the hold rule). The time on screen of an
  affected player is split at the injection frame, so rows before it keep their
  true label.
* **Detected**: the system changes the label of an affected player on screen.
  **Corrected**: every affected player on screen has his right name (at least one
  on screen). Both are reported plain and with the [Z] rule (from Zeyad's code):
  the change / the right names must stay for at least 3 s; the time is the start
  of that hold.
* **Left the camera before caught**: an affected player left the view before
  detection. **False alarms**: same windows, no error injected; a relabel that
  removes a correct name, per minute (plain and [Z]).

Zeyad's D3 learned from the first 60% of the same half of match 3812; our models
never saw match 3812.
"""

from __future__ import annotations

import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from app.reid import chained_final as F
from app.reid.chained import build_stays

MATCH = 3812
EVERY_S, LEN_S, HOLD_S = 5.0, 60.0, 3.0
NEAR_M = 10.0
SEEDS = (0, 1, 2, 3, 4)
CONDS = ("A_near", "A_rand", "B_near", "B_rand")
WITHIN = (2.0, 5.0, 10.0, 30.0)
ZEYAD_D3 = {"A_near": 0.4, "A_rand": 10.4, "B_near": 23.0, "B_rand": 57.2, "false_alarms_per_min": 0.56}
TEST_FROM = 0.70


class Harness:
    def __init__(self, obs: F.Observed, true_players: pd.DataFrame, positions: dict, model, setting, blocks):
        self.obs, self.model, self.setting, self.blocks = obs, model, setting, blocks
        self.clock = obs.built.clock
        self.stays = build_stays(obs.built)
        self.truth = F.truth_of_stays(obs, self.stays)
        runs = {k: g.sort_values("start_frame") for k, g in obs.score.groupby("key")}
        self.person = np.array([int(runs[int(k)].slot.iat[np.searchsorted(runs[int(k)].start_frame.to_numpy(), f,
                                                                          side="right") - 1])
                                for k, f in zip(self.stays.slot, self.stays.start_frame)])
        self.goalkeepers = {rid for rid, pos in positions.items() if str(pos).upper() in ("GK", "G", "GOALKEEPER")}
        tp = true_players
        self.true_pos = tp.set_index(["frame_index", "real_id"])[["x", "y"]]
        self.true_pos = self.true_pos[~self.true_pos.index.duplicated()]

    # ---- trial frames ------------------------------------------------------
    def starts(self) -> list[float]:
        p = self.obs.built.players
        first = p[p.period == p.period.min()].frame_index
        t0, t1 = float(self.clock.at[int(first.min())]), float(self.clock.at[int(first.max())])
        ws = t0 + TEST_FROM * (t1 - t0)
        out, t = [], ws
        while t + LEN_S + HOLD_S <= t1:
            out.append(t)
            t += EVERY_S
        return out

    def frame_at(self, t: float) -> int:
        c = self.clock
        return int(c.index[np.searchsorted(c.to_numpy(), t, side="left")])

    # ---- state at the injection frame ---------------------------------------
    def split_state(self, f: int):
        """Stays table with every stay on screen at ``f`` (started before) split at ``f``; preset true labels."""
        st = self.stays
        hist = self.obs.built.history
        rows, preset, post, origin = [], {}, [], []
        for i, r in enumerate(st.itertuples(index=False)):
            if r.start_frame < f <= r.end_frame:
                frames = hist.by_slot[int(r.slot)]["frame_index"]
                cut = int(np.searchsorted(frames, f, side="left"))
                rows.append(r._replace(end_frame=int(frames[cut - 1]), end_idx=cut))
                origin.append(i)
                rows.append(r._replace(start_frame=int(f), start_idx=cut))
                origin.append(i)
                post.append(len(rows) - 1)
            else:
                rows.append(r)
                origin.append(i)
        new = pd.DataFrame(rows, columns=st.columns)
        origin = np.array(origin)
        for j, (start, o) in enumerate(zip(new.start_frame.to_numpy(), origin)):
            if start < f or j in post:
                preset[j] = int(self.truth[o])
        return new, preset, post, origin

    def on_screen(self, new, post, origin, f):
        """(stay index, team, true label, x, y) of every on-screen player at the injection frame."""
        hist = self.obs.built.history
        out = []
        for j in post:
            r = new.iloc[j]
            a = hist.by_slot[int(r.slot)]
            k = int(r.start_idx)
            out.append((j, str(r.team), int(self.truth[origin[j]]), float(a["x"][k]), float(a["y"][k])))
        return sorted(out, key=lambda o: (o[1], o[2]))

    def inject(self, cond: str, seed: int, start_i: int, screen, f: int, team_ids):
        rng = np.random.default_rng([seed, start_i, CONDS.index(cond)])
        if cond.startswith("A"):
            pairs = [(a, b) for i, a in enumerate(screen) for b in screen[i + 1:] if a[1] == b[1]
                     and (cond == "A_rand" or math.hypot(a[3] - b[3], a[4] - b[4]) <= NEAR_M)]
            if not pairs:
                return None
            a, b = pairs[rng.integers(len(pairs))]
            return {"kind": "A", "changes": {a[0]: b[2], b[0]: a[2]}, "affected": {a[0]: a[2], b[0]: b[2]},
                    "distance": math.hypot(a[3] - b[3], a[4] - b[4]), "ids": (a[2], b[2])}
        held = {s[2] for s in screen}
        pairs = []
        for s in screen:
            for y in team_ids[s[1]]:
                if y in held:
                    continue
                if (f, y) not in self.true_pos.index:
                    continue
                py = self.true_pos.loc[(f, y)]
                d = math.hypot(float(py.x) - s[3], float(py.y) - s[4])
                if cond == "B_near" and d > NEAR_M:
                    continue
                pairs.append((s, y, d))
        if not pairs:
            return None
        s, y, d = pairs[rng.integers(len(pairs))]
        return {"kind": "B", "changes": {s[0]: y}, "affected": {s[0]: s[2]}, "distance": d, "ids": (s[2], y)}

    # ---- one trial -----------------------------------------------------------
    def run(self, t_inj: float, start_i: int, cond: str | None, seed: int, margin: float, spec=None,
            checker=None) -> dict | None:
        """One trial. ``spec`` / ``checker`` (Stage 14): run the window with the checker replay instead."""
        f = self.frame_at(t_inj)
        f_end = self.frame_at(t_inj + LEN_S + HOLD_S)
        new, preset, post, origin = self.split_state(f)
        screen = self.on_screen(new, post, origin, f)
        info = None
        if cond is not None:
            info = self.inject(cond, seed, start_i, screen, f, self.obs.team_ids)
            if info is None:
                return None
            preset.update(info["changes"])
        if spec is None:
            chain = F.LabelChain(self.obs, stays=new, start_frame=f, preset=preset, end_frame=f_end)
            opts = F.ChainOptions(anchor_margin=margin) if math.isfinite(margin) else F.OFF
        else:
            from app.reid.checker import CheckedChain

            chain = CheckedChain(self.obs, spec, checker=checker, stays=new, start_frame=f, preset=preset,
                                 end_frame=f_end)
            opts = spec.options()
        cost = F.label_cost_fn(self.model, self.setting, chain, self.blocks)
        chain.run_window(cost, opts, f, f_end)
        clock = self.clock
        t_of = lambda fr: float(clock.at[int(fr)]) - t_inj
        truth = self.truth[origin]
        person = self.person[origin]
        out = {"start": start_i, "seed": seed, "cond": cond, "t_inj": t_inj}
        if cond is None:
            return {**out, **self.false_alarms(chain, new, truth, f, t_inj)}
        affected = info["affected"]                       # post stay -> true label
        wrong = info["changes"]
        # detection: first label change away from the injected label on an affected post stay
        det = det_z = None
        left = False
        for j in affected:
            steps = sorted(chain.timelines[j], key=lambda s: s[0])
            end_t = t_of(new.end_frame.iat[j])
            for k, (fr, lab) in enumerate(steps):
                if fr <= f or lab == wrong[j]:
                    continue
                t = t_of(fr)
                det = t if det is None else min(det, t)
                back = next((t_of(fr2) for fr2, lab2 in steps[k + 1:] if lab2 == wrong[j]), None)
                held_until = min(end_t, back if back is not None else math.inf)
                if held_until - t >= HOLD_S:
                    det_z = t if det_z is None else min(det_z, t)
                break
        first_exit = min(t_of(new.end_frame.iat[j]) for j in affected)
        last_frame_t = t_of(f_end - 1)
        if first_exit < last_frame_t and (det is None or first_exit < det):
            left = True
        cor, cor_z, cor_route = self.correction(chain, new, truth, person, set(person[list(affected)]), f, f_end,
                                                t_inj, post_stays=set(affected))
        stay_s = min(t_of(new.end_frame.iat[j]) for j in affected)
        r = (truth[list(affected)])
        return {**out, "kind": info["kind"], "distance": info["distance"],
                "goalkeeper": bool(set(info["ids"]) & self.goalkeepers),
                "detected_s": det, "detected_z_s": det_z, "corrected_s": cor, "corrected_z_s": cor_z,
                "corrected_on_screen": cor_route, "left_before_caught": left, "on_screen_s": stay_s,
                "affected_ids": tuple(int(x) for x in r)}

    def correction(self, chain, new, truth, person, persons, f, f_end, t_inj, post_stays):
        """First time every affected player on screen has his right name (plain, and held 3 s [Z])."""
        clock = self.clock
        frames = np.arange(f, f_end)
        n = len(frames)
        any_on = np.zeros(n, dtype=bool)
        all_ok = np.ones(n, dtype=bool)
        for j in np.flatnonzero(np.isin(person, list(persons))):
            lo, hi = max(int(new.start_frame.iat[j]), f), min(int(new.end_frame.iat[j]), f_end - 1)
            if hi < lo:
                continue
            steps = sorted(chain.timelines[j], key=lambda s: s[0])
            starts = np.array([s for s, _ in steps])
            labels = np.array([lab for _, lab in steps])
            span = np.arange(lo, hi + 1)
            # only frames where this player is in view (rows of the stay)
            a = self.obs.built.history.by_slot[int(new.slot.iat[j])]["frame_index"]
            span = a[(a >= lo) & (a <= hi)]
            pos = np.searchsorted(starts, span, side="right") - 1
            lab = np.where(pos >= 0, labels[np.maximum(pos, 0)], -1)
            idx = span - f
            any_on[idx] = True
            all_ok[idx] &= lab == truth[j]
        good = any_on & all_ok
        bad = any_on & ~all_ok
        t = clock.reindex(frames).to_numpy() - t_inj
        cor = cor_z = None
        hits = np.flatnonzero(good)
        if hits.size:
            cor = float(t[hits[0]])
            for h in hits:
                until = t[h] + HOLD_S
                if until > t[-1]:
                    break
                window = (t >= t[h]) & (t <= until)
                if not bad[window].any():
                    cor_z = float(t[h])
                    break
        on_screen = None
        if cor is not None:
            first_exit = min(float(clock.at[int(new.end_frame.iat[j])]) - t_inj for j in post_stays)
            on_screen = cor <= first_exit
        return cor, cor_z, on_screen

    def false_alarms(self, chain, new, truth, f, t_inj) -> dict:
        clock = self.clock
        fa = fa_z = 0
        for j, steps in enumerate(chain.timelines):
            steps = sorted(steps, key=lambda s: s[0])
            end_t = float(clock.at[int(new.end_frame.iat[j])]) - t_inj
            for k in range(1, len(steps)):
                fr, lab = steps[k]
                prev = steps[k - 1][1]
                t = float(clock.at[int(fr)]) - t_inj
                if fr <= f or t > LEN_S or prev != truth[j] or lab == truth[j] or prev < 0:
                    continue
                fa += 1
                back = next((float(clock.at[int(fr2)]) - t_inj for fr2, lab2 in steps[k + 1:] if lab2 == truth[j]),
                            None)
                if min(end_t, back if back is not None else math.inf) - t >= HOLD_S:
                    fa_z += 1
        return {"false_alarms": fa, "false_alarms_z": fa_z, "minutes": LEN_S / 60.0}


# --------------------------------------------------------------------------- #
# Running it (4 processes).
# --------------------------------------------------------------------------- #

_H: Harness | None = None


def _init(state_path: str) -> None:
    global _H
    with open(state_path, "rb") as handle:
        s = pickle.load(handle)
    from app.reid.data import load_match
    from app.reid.entries import build_entries

    built = build_entries(load_match(MATCH))
    obs = F.observe(built)
    _H = Harness(obs, built.players, s["positions"], s["model"], s["setting"], F.final_blocks())


def _job(args):
    system, margin, cond, starts = args
    out = []
    for i, t in starts:
        for seed in (SEEDS if cond is not None else (0,)):
            r = _H.run(t, i, cond, seed, margin)
            if r is not None:
                r["system"] = system
                out.append(r)
    return out


def main() -> int:
    from app.reid import splits
    from app.reid.data import load_match
    from app.reid.entries import build_entries
    from app.reid.errors import roster_positions
    from app.reid.stage13 import caches_all, dump, load, log

    started = time.perf_counter()
    fold0 = load("fold0")
    margin = float(fold0["margin"])
    caches, rebuild = caches_all()
    train, _ = splits.train_and_test(0)
    trained = F.train_models(train, (42,), caches, rebuild, log=lambda *_: None)
    match = load_match(MATCH)
    positions = roster_positions(match)
    state = F.PHASE3_DIR / "stage13_harness_state.pkl"
    with open(state, "wb") as handle:
        pickle.dump({"model": trained["models"][42], "setting": trained["setting"], "positions": positions}, handle)
    del caches
    built = build_entries(match)
    h = Harness(F.observe(built), built.players, positions, None, None, None)
    starts = list(enumerate(h.starts()))
    log(f"  harness: {len(starts)} starts, margin {margin:g}")
    chunks = [starts[i::4] for i in range(4)]
    jobs = []
    for system, m in (("plain", math.inf), ("anchored", margin)):
        for cond in (*CONDS, None):
            jobs += [(system, m, cond, c) for c in chunks]
    rows = []
    with ProcessPoolExecutor(max_workers=4, initializer=_init, initargs=(str(state),)) as pool:
        for k, part in enumerate(pool.map(_job, jobs)):
            rows += part
            log(f"  harness job {k + 1}/{len(jobs)} done ({time.perf_counter() - started:.0f} s)")
    trials = pd.DataFrame(rows)
    window = (h.starts()[0], h.starts()[-1] + LEN_S + HOLD_S)
    dump({"trials": trials, "margin": margin, "n_starts": len(starts), "window_s": window,
          "runtime_s": time.perf_counter() - started}, "harness")
    log(f"harness done ({(time.perf_counter() - started) / 60:.0f} min)")
    return 0


def summarise(trials: pd.DataFrame) -> pd.DataFrame:
    """% detected / corrected within 2, 5, 10, 30 s (plain and [Z]) per system and kind; false alarms per minute."""
    rows = []
    for system, g in trials.groupby("system", sort=False):
        ctrl = g[g.cond.isna()]
        for cond in CONDS:
            c = g[g.cond == cond]
            if c.empty:
                continue
            r = {"system": system, "cond": cond, "n": len(c),
                 "left_before_caught": 100.0 * c.left_before_caught.mean()}
            for col, name in (("detected_s", "det"), ("detected_z_s", "det_z"), ("corrected_s", "cor"),
                              ("corrected_z_s", "cor_z")):
                v = c[col].to_numpy(dtype=float)
                for w in WITHIN:
                    r[f"{name}_{w:g}"] = 100.0 * float(np.mean(np.nan_to_num(v, nan=np.inf) <= w))
            long = c[c.on_screen_s >= 10]
            r["det_10_if_on_screen_10s"] = 100.0 * float(np.mean(np.nan_to_num(long.detected_s.to_numpy(float),
                                                                               nan=np.inf) <= 10)) if len(long) else np.nan
            r["n_on_screen_10s"] = len(long)
            rows.append(r)
        rows.append({"system": system, "cond": "control", "n": len(ctrl),
                     "false_alarms_per_min": ctrl.false_alarms.sum() / ctrl.minutes.sum() if len(ctrl) else np.nan,
                     "false_alarms_z_per_min": ctrl.false_alarms_z.sum() / ctrl.minutes.sum() if len(ctrl) else np.nan})
    return pd.DataFrame(rows)

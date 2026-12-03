"""Tuning on the VALIDATION part only (the test part is never touched here).

Stage 1 (R1 + evidence weights): record R1's decisions without acting on them (the names stay BASE's), then choose
  the watch window W, the E8 minimum, the E9 option (circle / nearest, entry / exit zone) and one weight per evidence
  (coordinate ascent over WEIGHT_GRID, ties keep the simpler value) plus the change margin m1, by the number of
  decisions that end on the right name.
Stage 2 (R2): K, L, m2 by validation identity accuracy (mean over the 4 start offsets).
Stage 3 (R3): tie, W3, m3. Stage 4 (R4): the E6 weight.
A method that does not beat the one below it on validation is reported but kept out of "the best method".
"""

from __future__ import annotations

import itertools

import numpy as np

from .engine import EVIDENCE, R2_EVIDENCE, Engine, Method, run_segments, segment_stats

WEIGHT_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
M1_GRID = (0.0, 0.25, 0.5, 1.0, 2.0)
W_GRID = (2.0, 4.0, 6.0, 8.0, 10.0)
E8_GRID = (3.0, 4.0, 5.0)
E9_OPTS = tuple(itertools.product(("r8", "r10", "nn1", "nn2"), ("here", "exit", "both")))
K_GRID = (2.0, 3.0, 5.0)
L_GRID = (3.0, 5.0)
M2_GRID = (4.0, 8.0, 16.0, 32.0, 64.0)
TIE_GRID = (0.25, 0.5, 1.0)
W3_GRID = (5.0, 10.0)
M3_GRID = (0.25, 0.5, 1.0)
E6_GRID = (0.0, 0.25, 0.5, 1.0, 2.0)
OFFSETS = (0.0, 30.0, 60.0, 90.0)
ALL_ON = Method("rec", w=tuple((k, 1.0 if k != "e6" else 1e-9) for k in EVIDENCE), r1=True, m1=1e9)


def decisions(ctx, W, e8_min=4.0, e9="r10", e9_zone="here"):
    """R1 decisions over validation (no change made), with every evidence's centred values."""
    m = Method("rec", w=ALL_ON.w, r1=True, m1=1e9, W=W, e8_min=e8_min, e9=e9, e9_zone=e9_zone)
    out = []
    for off in OFFSETS[:1]:
        eng, _ = run_segments(ctx, m, ctx.start, ctx.end, offset=off, record_decisions=True)
        for tr, truth, cur, sc in eng.decisions:
            cands = list(sc)
            P = np.array([[sc[s][1].get(k, 0.0) for k in EVIDENCE] for s in cands])
            out.append((np.array(cands), P, truth, cur))
    return out


def decide_score(D, w, m1):
    """Number of decisions that end on the right name with weights w (vector over EVIDENCE) and margin m1."""
    right = 0
    for cands, P, truth, cur in D:
        tot = P @ w
        b = int(np.argmax(tot))
        ci = np.nonzero(cands == cur)[0]
        final = cands[b] if (len(ci) == 0 or tot[b] - tot[ci[0]] > m1) else cur
        right += int(final == truth)
    return right


def tune_weights(D, log=print):
    keys = list(EVIDENCE)
    w = np.array([1.0 if k != "e6" else 0.0 for k in keys])
    m1 = 0.5
    best = decide_score(D, w, m1)
    for _ in range(3):
        moved = False
        for i, k in enumerate(keys):
            if k == "e6":
                continue  # E6 belongs to R4 (stage 4)
            for v in WEIGHT_GRID:
                w2 = w.copy()
                w2[i] = v
                sc = decide_score(D, w2, m1)
                if sc > best:
                    best, w, moved = sc, w2, True
        for v in M1_GRID:
            sc = decide_score(D, w, v)
            if sc > best:
                best, m1, moved = sc, v, True
        if not moved:
            break
    base = sum(int(cur == truth) for _, _, truth, cur in D)
    log(f"  weights {dict(zip(keys, w))} m1 {m1}: {best}/{len(D)} right (BASE {base})")
    return dict(zip(keys, w.tolist())), m1, best, base


class _Oracle(Engine):
    """Validation only: every newcomer gets his TRUE name, and every K s each team's evidence matrix is recorded
    (players x all the team's names) -- the data R2's own weights are tuned on."""

    def __init__(self, ctx, method, K, L):
        super().__init__(ctx, method)
        self.K, self.L, self.rows, self._last = K, L, [], -1e18
        self.measure_from = 1e18

    def name_newcomers(self, *a, **k):
        names = super().name_newcomers(*a, **k)
        self.due_r1, self.keep2 = [], {}
        return {tr: self.ctx.key.slot_of(tr) for tr in names}

    def recheck(self, t):
        if t - self._last < self.K - 1e-6:
            return
        self._last = t
        for team in self.ctx.teams:
            trs = [tr for tr, n in self.cs.active.items() if n is not None and tr in self.core.info and self.core.info[tr].team == team
                   and len([s for s in self.core.info[tr].samples if s[0] >= t - self.L]) >= 3]
            if len(trs) < 2:
                continue
            names = [s for s in range(self.cs.n_slots) if self.ctx.slot_teams[s] == team]
            P = np.zeros((len(trs), len(names), len(EVIDENCE)))
            for i, tr in enumerate(trs):
                sc = self.scores(tr, names, t - self.L, t, set(R2_EVIDENCE) | {"e6"}, w={k: 1.0 for k in EVIDENCE})
                for j, sname in enumerate(names):
                    if sname in sc:
                        for e, v in sc[sname][1].items():
                            P[i, j, EVIDENCE.index(e)] = v
                    else:
                        P[i, j, :] = -1e3  # removed by the goalkeeper filter
            truth = [names.index(self.core.info[tr].truth) for tr in trs]
            self.rows.append((P, np.array(truth)))


def r2_dataset(ctx, L, e8_min, e9, zone, K=3.0):
    m = Method("diag", w=tuple((k, 1.0) for k in EVIDENCE), r2=True, e8_min=e8_min, e9=e9, e9_zone=zone)
    eng = _Oracle(ctx, m, K, L)
    view = ctx.view
    for f in range(max(0, ctx.start - 3000), ctx.end):  # 100 s of warm-up before the part (names are the truth anyway)
        tracks, xy, teams = view.frame(f)
        eng.step(f, float(view.time_s[f]), tracks, xy, teams, {int(tr): i for i, tr in enumerate(tracks)})
    return [r for r in eng.rows if eng.cs is not None]


def r2_accuracy(D, w):
    from scipy.optimize import linear_sum_assignment

    ok = n = 0
    for P, truth in D:
        M = P @ w
        r, c = linear_sum_assignment(-M)
        ok += int((c == truth[r]).sum())
        n += len(truth)
    return ok / max(n, 1)


def per_evidence_power(D):
    """Each evidence alone: % of players whose true name is that evidence's best (players x team names), with chance."""
    out = {}
    for i, k in enumerate(EVIDENCE):
        if k not in ("e2", "e3", "e4", "e6", "e8", "e9"):
            continue  # E1/E5 act only at entries, E7 is a filter
        hit = tot = 0
        chance = []
        for P, truth in D:
            V = P[:, :, i]
            has = (V != 0).any(axis=1)
            for a in np.nonzero(has)[0]:
                hit += int(np.argmax(V[a]) == truth[a])
                tot += 1
                chance.append(1.0 / V.shape[1])
        if tot:
            out[k] = {"top1": round(100 * hit / tot, 1), "chance": round(100 * float(np.mean(chance)), 1), "n": tot}
    return out


def tune_w2(D, log=print):
    keys = list(EVIDENCE)
    w = np.array([1.0 if k in R2_EVIDENCE else 0.0 for k in keys])
    best = r2_accuracy(D, w)
    for _ in range(3):
        moved = False
        for i, k in enumerate(keys):
            if k not in R2_EVIDENCE:
                continue
            for v in WEIGHT_GRID:
                w2 = w.copy()
                w2[i] = v
                sc = r2_accuracy(D, w2)
                if sc > best + 1e-12:
                    best, w, moved = sc, w2, True
        if not moved:
            break
    log(f"  R2 weights {dict(zip(keys, w))}: joint naming right {100 * best:.1f} % of players (all names true)")
    return dict(zip(keys, w.tolist())), best


def identity(ctx, method, offsets=OFFSETS):
    vals, changes, right = [], 0, 0
    for off in offsets:
        eng, b = run_segments(ctx, method, ctx.start, ctx.end, offset=off)
        st = segment_stats(eng, b)
        vals += [s["identity"] for s in st if s["identity"] is not None]
        changes += sum(s["changes"] for s in st)
        right += sum(s["changes_right"] for s in st)
    return float(np.mean(vals)), changes, right


def tune_all(ctx, log=print) -> dict:
    rows = []
    # ---- stage 1: W, then E8/E9 options, then weights + m1
    best = None
    for W in W_GRID:
        D = decisions(ctx, W)
        w, m1, sc, base = tune_weights(D, log=lambda *_: None)
        rows.append({"stage": "W", "W": W, "right": sc, "n": len(D), "base": base})
        log(f"  W {W}: {sc}/{len(D)} (BASE {base})")
        if best is None or (sc - base) > (best[1] - best[2]) or ((sc - base) == (best[1] - best[2]) and W < best[0]):
            best = (W, sc, base)
    W = best[0]
    opt = None
    for e8 in E8_GRID:
        for e9, zone in E9_OPTS:
            D = decisions(ctx, W, e8, e9, zone)
            w, m1, sc, base = tune_weights(D, log=lambda *_: None)
            rows.append({"stage": "e8e9", "W": W, "e8_min": e8, "e9": e9, "e9_zone": zone, "right": sc, "n": len(D), "base": base})
            if opt is None or sc - base > opt[0]:
                opt = (sc - base, e8, e9, zone, w, m1, sc, base, len(D))
    _, e8, e9, zone, w, m1, sc, base, n = opt
    log(f"stage 1: W {W}, e8_min {e8}, e9 {e9}/{zone}, m1 {m1}: R1 decisions right {sc}/{n} (BASE {base}); weights {w}")
    r1 = Method("R1", w=tuple(w.items()), r1=True, W=W, m1=m1, e8_min=e8, e9=e9, e9_zone=zone)
    res = {"R0": identity(ctx, Method("R0")), "R1": identity(ctx, r1)}
    log(f"  identity R0 {res['R0'][0]:.4f}, R1 {res['R1'][0]:.4f}")
    # ---- stage 2: R2 (its own weights, tuned on validation windows with all names true; then K, L, m2 by identity)
    w2s, power = {}, None
    for L in L_GRID:
        D2 = r2_dataset(ctx, L, e8, e9, zone)
        w2s[L] = tune_w2(D2, log=log)
        rows.append({"stage": "R2w", "L": L, "w2": w2s[L][0], "joint_right": w2s[L][1], "checks": len(D2)})
        if L == max(L_GRID):
            power = per_evidence_power(D2)
    log(f"  evidence power (validation, all names true, window {max(L_GRID)} s): {power}")
    b2 = None
    for K, L, m2 in itertools.product(K_GRID, L_GRID, M2_GRID):
        mm = Method("R2", w=r1.w, w2=tuple(w2s[L][0].items()), r1=True, W=W, m1=m1, e8_min=e8, e9=e9, e9_zone=zone, r2=True, K=K, L=L, m2=m2)
        idv, ch, ok = identity(ctx, mm)
        rows.append({"stage": "R2", "K": K, "L": L, "m2": m2, "identity": idv, "changes": ch, "changes_right": ok})
        if b2 is None or idv > b2[0] + 1e-9:
            b2 = (idv, mm, ch, ok)
    r2 = b2[1]
    res["R2"] = b2[0], b2[2], b2[3]
    log(f"stage 2: R2 K {r2.K} L {r2.L} m2 {r2.m2}: identity {b2[0]:.4f} ({b2[2]} changes, {b2[3]} right)")
    # ---- stage 3: R3
    b3 = None
    for tie, W3, m3 in itertools.product(TIE_GRID, W3_GRID, M3_GRID):
        mm = Method("R3", w=r2.w, w2=r2.w2, r1=True, W=W, m1=m1, e8_min=e8, e9=e9, e9_zone=zone, r2=True, K=r2.K, L=r2.L, m2=r2.m2, r3=True, tie=tie, W3=W3, m3=m3)
        idv, ch, ok = identity(ctx, mm)
        rows.append({"stage": "R3", "tie": tie, "W3": W3, "m3": m3, "identity": idv, "changes": ch, "changes_right": ok})
        if b3 is None or idv > b3[0] + 1e-9:
            b3 = (idv, mm, ch, ok)
    r3 = b3[1]
    res["R3"] = b3[0], b3[2], b3[3]
    log(f"stage 3: R3 tie {r3.tie} W3 {r3.W3} m3 {r3.m3}: identity {b3[0]:.4f}")
    # ---- stage 4: R4 (E6)
    b4 = None
    for v in E6_GRID[1:]:
        mm = replace_name(r3.with_w(e6=v), "R4")
        idv, ch, ok = identity(ctx, mm)
        rows.append({"stage": "R4", "e6": v, "identity": idv, "changes": ch, "changes_right": ok})
        if b4 is None or idv > b4[0] + 1e-9:
            b4 = (idv, mm, ch, ok)
    r4 = b4[1]
    res["R4"] = b4[0], b4[2], b4[3]
    log(f"stage 4: R4 e6 {dict(r4.w)['e6']}: identity {b4[0]:.4f}")
    methods = {"R0": Method("R0"), "R1": r1, "R2": r2, "R3": r3, "R4": r4}
    order = ["R0", "R1", "R2", "R3", "R4"]
    best_name = max(order, key=lambda k: (round(res[k][0], 6), -order.index(k)))  # ties: the simpler method
    log(f"best on validation: {best_name}")
    return {"methods": methods, "validation": res, "best": best_name, "rows": rows, "power": power}


def replace_name(m, name):
    from dataclasses import replace
    return replace(m, name=name)

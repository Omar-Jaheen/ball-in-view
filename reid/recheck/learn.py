"""Everything a player "usually" does, learned from the TRAINING frames only (on-camera positions).

* heat      : V3's team-relative heatmaps, as a log table  logP[slot, ix, iy]                (E2)
* company   : V4.4's company table (zone grid, 20 m) as log lift, plus the structural-partner mask (E3)
* zones     : V5's zone partners (9x4), re-counted with a smaller circle (8 / 10 m) or the
              nearest 1-2 players, as  ZP[option][zone, X, P] = strength * log lift  (0 = not a partner) (E9)
* fingerprint: each player's way of moving over 5 s windows: mean speed, share of time sprinting
              (> 7 m/s), hard accelerations per second (|dv/dt| > 3 m/s^2), sideways share
              (|vy| / (|vx| + |vy|), y = across the pitch); mean and spread per player   (E8)
* slots     : V4.4's role slots (median offset from the team centre)                      (E6)
* gk        : V4.5's goalkeeper boxes (2-98 % of on-camera training positions)            (E7)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..v42.company import HALF_L, HALF_W, _zones

SAMPLE = 5  # frames between samples (6 per second at 30 fps)
FP_WINDOW_S = 5.0  # s, fingerprint windows in training
SPRINT = 7.0  # m/s
HARD_ACC = 3.0  # m/s^2
MAX_SPEED = 11.0  # m/s, cap against noisy positions
ZONE_GRID = (9, 4)
ZONE_K = 3  # V5's chosen zone partners per zone
ZONE_MIN_N = 100.0  # V5's chosen minimum sampled frames of X in a zone
MIN_NEAR = 10
ALPHA = 50.0
E9_OPTIONS = ("r8", "r10", "nn1", "nn2")  # circle 8 m, circle 10 m, nearest 1, nearest 2


# --------------------------------------------------------------------------- movement features (training and test alike)


def movement_features(ts, xs, ys) -> np.ndarray | None:
    """4 features from samples (t, x, y) of one player: mean speed, sprint share, hard accelerations / s, sideways share."""
    ts, xs, ys = np.asarray(ts, float), np.asarray(xs, float), np.asarray(ys, float)
    if len(ts) < 4:
        return None
    dt = np.diff(ts)
    ok = dt > 1e-6
    if ok.sum() < 3:
        return None
    vx = np.diff(xs)[ok] / dt[ok]
    vy = np.diff(ys)[ok] / dt[ok]
    sp = np.minimum(np.hypot(vx, vy), MAX_SPEED)
    tmid = (ts[1:][ok] + ts[:-1][ok]) / 2
    acc = np.abs(np.diff(sp)) / np.maximum(np.diff(tmid), 1e-6) if len(sp) >= 2 else np.zeros(0)
    span = max(ts[-1] - ts[0], 1e-6)
    side = np.abs(vy).sum() / max((np.abs(vx) + np.abs(vy)).sum(), 1e-6)
    return np.array([sp.mean(), (sp > SPRINT).mean(), (acc > HARD_ACC).sum() / span, side])


@dataclass
class Learned:
    n_slots: int
    slot_teams: list
    train_end: int
    heat_log: np.ndarray  # [S, nx, ny]
    heat_grid: object  # Grid
    variant: str
    logL: np.ndarray  # [Z, S, S] V4.4 company log lift (0 where unknown)
    company_ok: np.ndarray  # [Z, S] bool, N >= min_n
    cm_grid: tuple
    partner: np.ndarray  # [S, S] bool, structural partners (V4.4)
    ZP: dict  # option -> [Z, S, S] strength * log lift for zone partners (structural fallback where thin)
    fp_mean: np.ndarray  # [S, 4]
    fp_sd: np.ndarray  # [S, 4]
    slots: object  # v44 SlotModel
    gk: object  # v45 GkAreas
    last_frame: int = -1
    info: dict = field(default_factory=dict)

    def zone(self, x: float, y: float, grid=None) -> int:
        nx, ny = grid or ZONE_GRID
        ix = min(max(int((x + HALF_L) / (2 * HALF_L) * nx), 0), nx - 1)
        iy = min(max(int((y + HALF_W) / (2 * HALF_W) * ny), 0), ny - 1)
        return ix * ny + iy


def _zone_counts(view, key, n_slots, end, step=3):
    """One pass over training frames [0, end): N[z, X], and per option C[z, X, P], D1, D2 (distance sums) for zone partners."""
    Z = ZONE_GRID[0] * ZONE_GRID[1]
    N = np.zeros((Z, n_slots))
    C = {o: np.zeros((Z, n_slots, n_slots)) for o in E9_OPTIONS}
    D1 = {o: np.zeros((Z, n_slots, n_slots)) for o in E9_OPTIONS}
    D2 = {o: np.zeros((Z, n_slots, n_slots)) for o in E9_OPTIONS}
    last = -1
    for f in range(0, end, step):
        tracks, xy, _ = view.frame(f)
        if len(tracks) < 2:
            continue
        ok = np.isfinite(xy).all(axis=1)
        slots = np.array([key.slot_of(t) for t in tracks])[ok]
        xy = xy[ok]
        if len(slots) < 2:
            continue
        last = f
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        np.fill_diagonal(d, np.inf)
        z = _zones(xy, ZONE_GRID)
        np.add.at(N, (z, slots), 1.0)
        order = np.argsort(d, axis=1)
        for o in E9_OPTIONS:
            if o.startswith("r"):
                xi, pi = np.nonzero(d <= float(o[1:]))
            else:
                k = int(o[2:])
                xi = np.repeat(np.arange(len(slots)), k)
                pi = order[:, :k].ravel()
                keep = np.isfinite(d[xi, pi])
                xi, pi = xi[keep], pi[keep]
            idx = (z[xi], slots[xi], slots[pi])
            np.add.at(C[o], idx, 1.0)
            np.add.at(D1[o], idx, d[xi, pi])
            np.add.at(D2[o], idx, d[xi, pi] ** 2)
    return N, C, D1, D2, last


def _zone_partner_tables(N, C, D1, D2, partner_mask):
    """ZP[z, X, P] = lift * stability * log lift for X's top-k zone partners; where X has too little data in z,
    his structural partners with their zone log lift (strength 1)."""
    Z, S = N.shape
    num = C.sum(axis=1)
    den = N.sum(axis=1, keepdims=True) - N
    typical = np.divide(num, den, out=np.zeros_like(num), where=den > 0)  # [Z, P]
    rate = (C + ALPHA * typical[:, None, :]) / (N[:, :, None] + ALPHA)
    lift = np.divide(rate, typical[:, None, :], out=np.zeros_like(rate), where=typical[:, None, :] > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = D1 / C
        sd = np.sqrt(np.maximum(D2 / C - mean ** 2, 0.0))
    stab = 1.0 / (1.0 + np.nan_to_num(sd, nan=10.0) / 10.0)
    loglift = np.log(np.where(lift > 0, lift, 1.0))
    ZP = np.zeros((Z, S, S))
    for z in range(Z):
        for x in range(S):
            if N[z, x] >= ZONE_MIN_N:
                cand = [p for p in range(S) if p != x and C[z, x, p] >= MIN_NEAR and lift[z, x, p] > 1.0]
                cand.sort(key=lambda p: (-lift[z, x, p] * stab[z, x, p], p))
                for p in cand[:ZONE_K]:
                    ZP[z, x, p] = lift[z, x, p] * stab[z, x, p] * loglift[z, x, p]
            else:
                for p in np.nonzero(partner_mask[x])[0]:
                    ZP[z, x, p] = loglift[z, x, p]
    return ZP, lift, typical


def _fingerprints(view, key, n_slots, end):
    """Per player: mean and spread of the 4 movement features over 5 s training windows (one track stay at a time)."""
    per = {}
    for f in range(0, end, SAMPLE):
        tracks, xy, _ = view.frame(f)
        t = float(view.time_s[f])
        for i, tr in enumerate(tracks):
            if not np.isfinite(xy[i]).all():
                continue
            per.setdefault(int(tr), []).append((t, float(xy[i, 0]), float(xy[i, 1])))
    feats = {s: [] for s in range(n_slots)}
    for tr, pts in per.items():
        s = key.slot_of(tr)
        pts = np.array(pts)
        i = 0
        while i < len(pts):
            j = i
            while j + 1 < len(pts) and pts[j + 1, 0] - pts[i, 0] <= FP_WINDOW_S + 1e-6 and pts[j + 1, 0] - pts[j, 0] < 0.5:
                j += 1
            if pts[j, 0] - pts[i, 0] >= FP_WINDOW_S - 0.3:
                v = movement_features(pts[i:j + 1, 0], pts[i:j + 1, 1], pts[i:j + 1, 2])
                if v is not None:
                    feats[s].append(v)
            i = j + 1
    mean = np.zeros((n_slots, 4))
    sd = np.ones((n_slots, 4))
    floor = np.array([0.3, 0.03, 0.1, 0.05])
    allf = np.array([v for s in feats for v in feats[s]]) if any(feats.values()) else np.zeros((1, 4))
    for s in range(n_slots):
        a = np.array(feats[s]) if feats[s] else allf
        mean[s] = a.mean(axis=0)
        sd[s] = np.maximum(a.std(axis=0), floor)
    return mean, sd, {s: len(v) for s, v in feats.items()}


def learn(view, key, slot_teams, gk_slots, end, models, p3, cm, cfg43, st, sm, gka) -> Learned:
    """Everything from frames [0, end) on camera. ``models``/``cm``/``st``/``sm``/``gka`` are the V3/V4.4/V4.5 pieces
    already trained on the same frames."""
    S = len(slot_teams)
    hm = models[(p3.variant, p3.cell)]
    c = hm.counts + hm.alpha
    heat_log = np.log(c / c.sum(axis=(1, 2), keepdims=True))
    Z = cm.N.shape[0]
    logL = np.zeros((Z, S, S))
    for z in range(Z):
        for x in range(S):
            for p in range(S):
                if p == x:
                    continue
                lf = cm.lift(z, x, p, cfg43.company.alpha)
                if lf is not None and lf > 0:
                    logL[z, x, p] = math.log(lf)
    company_ok = cm.N >= cfg43.company.min_n
    partner = np.zeros((S, S), dtype=bool)
    for x in range(S):
        for p in range(S):
            partner[x, p] = p != x and st.is_partner(x, p)
    N, C, D1, D2, last = _zone_counts(view, key, S, end)
    ZP = {}
    for o in E9_OPTIONS:
        ZP[o], _, _ = _zone_partner_tables(N, C[o], D1[o], D2[o], partner)
    fm, fs, fn = _fingerprints(view, key, S, end)
    return Learned(S, list(slot_teams), end, heat_log, hm.grid, p3.variant, logL, company_ok, cm.grid, partner, ZP, fm, fs, sm, gka,
                   last_frame=last, info={"fingerprint_windows": fn})

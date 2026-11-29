"""Camera-fix and V4 plots (same style as V2/V3). Called from ``python -m reid.v4.evaluate``."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from ..data import load_export
from ..plots import BAD, BLUES, GOOD, INK, INK_2, RANDOM, SURFACE, draw_pitch
from ..v2.evaluate import acc, truth_away
from ..v3.evaluate import PAIRS, slot_by_shirt
from .evaluate import FIXED_EXPORT, FROZEN_EXPORT, V4Run
from .partner import OFFSET_HALF_X, OFFSET_HALF_Y, log_clue
from .replay import partner_weight

COLOR = {"random": RANDOM, "last_seen": "#2a78d6", "v1": "#eb6834", "v2": "#1baf7a", "v3": "#6250d6", "v4": "#e87ba4", "v4_team": "#eda100", "v4_opp": "#9a9893"}
NAME = {"random": "Random", "last_seen": "Last seen", "v1": "V1", "v2": "V2", "v3": "V3", "v4": "V4\n(V3 + partners)"}


def _nm(slot) -> str:
    parts = slot.name.split()
    last = " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].islower() else parts[-1]
    return f"{slot.jersey} {last}"


def _save(fig, out: Path, name: str, dpi=140) -> Path:
    path = out / name
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 0 camera fix


def _aim_deg(tri: np.ndarray) -> np.ndarray:
    """Direction of the camera (tip -> middle of the far side) in degrees from straight up the pitch
    (0 = towards the centre spot side, negative = to the left, positive = to the right). tri is [F, 3, 2], tip first."""
    tip = tri[:, 0]
    mid = (tri[:, 1] + tri[:, 2]) / 2
    return np.degrees(np.arctan2(mid[:, 0] - tip[:, 0], mid[:, 1] - tip[:, 1]))


def plot_camera_fix(out: Path) -> Path | None:
    if not (FROZEN_EXPORT / "arrays.npz").exists():
        return None
    old = load_export(FROZEN_EXPORT)
    new = load_export(FIXED_EXPORT)
    ball_new = np.load(FIXED_EXPORT / "arrays.npz")["ball"]
    h = old.camera_held.astype(int)
    edges = np.diff(np.concatenate([[0], h, [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    # the longest frozen stretch that the fix un-freezes almost completely (>= 90 % of frames now moving)
    dur = old.time_s[np.minimum(ends, old.n_frames - 1)] - old.time_s[starts]
    def swing(a, b):  # how far the fixed camera turns during the stretch (a long pass = a big swing)
        ang = _aim_deg(new.camera_triangle[a:b])
        return float(np.nanmax(ang) - np.nanmin(ang))

    good = [(swing(a, b), a, b) for d, a, b in zip(dur, starts, ends) if d >= 8 and np.mean(~new.camera_held[a:b]) >= 0.9]
    _, a, b = max(good) if good else max(zip(dur, starts, ends))
    a0, b0 = max(0, a - 150), min(old.n_frames, b + 150)
    t = (old.time_s[a0:b0] - old.time_s[0]) / 60
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    tip = old.camera_triangle[0, 0]
    bx, by = ball_new[a0:b0, 0], ball_new[a0:b0, 1]
    ball_deg = np.degrees(np.arctan2(bx - tip[0], by - tip[1]))
    ax.plot(t, ball_deg, color=INK_2, lw=1.4, ls=":", label="direction of the ball", zorder=5)
    ax.plot(t, _aim_deg(old.camera_triangle[a0:b0]), color=BAD, lw=2.4, label="camera before the fix")
    ax.plot(t, _aim_deg(new.camera_triangle[a0:b0]), color=GOOD, lw=2.4, label="camera after the fix")
    ax.axvspan((old.time_s[a] - old.time_s[0]) / 60, (old.time_s[b - 1] - old.time_s[0]) / 60, color="#f6d9a8", alpha=0.5, zorder=0)
    ax.text((old.time_s[a] - old.time_s[0]) / 60, ax.get_ylim()[1], " frozen before the fix", va="top", fontsize=9, color=INK_2)
    ax.set_xlabel("minutes into the half")
    ax.set_ylabel("camera direction (degrees)\n0 = straight ahead, - = left, + = right")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title(f"Camera direction over {(old.time_s[b - 1] - old.time_s[a]):.0f} s that used to be frozen", fontsize=11)
    ax = axes[1]
    draw_pitch(ax)
    ok = np.isfinite(bx) & np.isfinite(by)
    ax.plot(bx[ok], by[ok], color=INK, lw=1.2, alpha=0.8, label="ball path")
    mid_frame = a + (b - a) // 2
    ax.add_patch(Polygon(old.camera_triangle[mid_frame], closed=True, fc="none", ec=BAD, lw=2.2, ls="--", label="camera before (stuck)", zorder=4))
    ax.add_patch(Polygon(new.camera_triangle[mid_frame], closed=True, fc="#eda100", alpha=0.18, ec="#c98500", lw=1.5, label="camera after (follows the ball)"))
    if np.isfinite(ball_new[mid_frame]).all():
        ax.scatter(*ball_new[mid_frame], s=60, c=INK, zorder=5)
    ax.set_xlim(-56, 56)
    ax.set_ylim(-40, 37)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Halfway through that stretch", fontsize=11)
    fig.suptitle("The camera fix: the camera now follows the raw ball when the smoothed ball is missing", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out, "0_camera_fix.png")


# --------------------------------------------------------------------------- 1 bars


def plot_bars(s: dict, out: Path) -> Path:
    methods = ("random", "last_seen", "v1", "v2", "v3", "v4")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, (key, title) in zip(axes, (("all", f"All re-entries (n = {s['events']})"), ("hard", f"Hard re-entries (n = {s['hard_n']})"))):
        vals = [s[key][k]["top1"] for k in methods]
        bars = ax.bar(range(len(methods)), vals, 0.68, color=[COLOR[k] for k in methods])
        for bb, k, v in zip(bars, methods, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold" if k in ("v3", "v4") else None)
        ax.set_xticks(range(len(methods)), [NAME[k] for k in methods], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("top-1 accuracy (%)")
    sig = s["significance"]["v4_vs_v3"]
    fig.suptitle("V1 to V4 on the fixed camera (team known)", fontweight="bold")
    fig.text(0.5, 0.01, f"Same {s['events']} events: V4 right where V3 is wrong {sig['only_first_right']} times, the reverse {sig['only_second_right']} times (p = {sig['p_value']}).",
             ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return _save(fig, out, "1_v1_to_v4_top1.png")


def plot_before_after(s: dict, out: Path) -> Path:
    methods = ("random", "last_seen", "v1", "v2", "v3")
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(methods))
    before = [s["before_after"][k]["top1"][0] for k in methods]
    after = [s["before_after"][k]["top1"][1] for k in methods]
    b1 = ax.bar(x - 0.2, before, 0.38, color="#c9c7c1", label=f"frozen camera ({s['before_after_n']['events'][0]} re-entries)")
    b2 = ax.bar(x + 0.2, after, 0.38, color=[COLOR[k] for k in methods], label=f"fixed camera ({s['before_after_n']['events'][1]} re-entries)")
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1, f"{bb.get_height():.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, [NAME[k].replace("\n", " ") for k in methods])
    ax.set_ylim(0, 105)
    ax.set_ylabel("top-1 accuracy (%)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Before vs after the camera fix: same code, same settings (grey = before, colour = after)")
    fig.tight_layout()
    return _save(fig, out, "8_before_after_camera_fix.png")


# --------------------------------------------------------------------------- 2 time away


def plot_time_away(run_: V4Run, out: Path) -> Path:
    edges = [0, 1, 2, 3, 5, 10, 20, 30, 60, 1e9]
    names = ["<1", "1-2", "2-3", "3-5", "5-10", "10-20", "20-30", "30-60", ">60"]
    away = {r.event.track: truth_away(r) for r in run_.results["v1"]}
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names))
    for k in ("last_seen", "v2", "v3", "v4"):
        res = run_.results[k]
        ys = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            g = [r for r in res if lo <= away[r.event.track] < hi]
            ys.append(100 * acc(g, 1) if g else np.nan)
        ax.plot(x, ys, lw=2.6 if k == "v4" else 2, marker="o", ms=6, color=COLOR[k], label=NAME[k].replace("\n", " "))
    for xi, (lo, hi) in zip(x, zip(edges[:-1], edges[1:])):
        ax.text(xi, 2, f"n={sum(1 for a in away.values() if lo <= a < hi)}", ha="center", fontsize=8, color=INK_2)
    ax.set_xticks(x, names)
    ax.set_xlabel("time away from the camera before re-entering (s)")
    ax.set_ylabel("top-1 accuracy (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left", ncol=4, bbox_to_anchor=(0, 0.06))
    ax.set_title("Accuracy vs time away, fixed camera (team known)")
    fig.tight_layout()
    return _save(fig, out, "2_accuracy_vs_time_away.png")


# --------------------------------------------------------------------------- 3 partner maps


def plot_partner_maps(run_: V4Run, out: Path) -> Path:
    m = run_.match
    pm = run_.partners[run_.params["v4"].partner.cell]
    pairs = [(("home", 22), ("home", 18)), (("home", 3), ("away", 7)), (("away", 8), ("away", 22))]  # (P = reference, X)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    for ax, (pk, xk) in zip(axes, pairs):
        p, x = slot_by_shirt(m, *pk), slot_by_shirt(m, *xk)
        prob = pm.prob_map(p, x)
        ax.imshow(prob.T, origin="lower", extent=(-OFFSET_HALF_X, -OFFSET_HALF_X + pm.nx * pm.cell, -OFFSET_HALF_Y, -OFFSET_HALF_Y + pm.ny * pm.cell), cmap=BLUES)
        ax.scatter([0], [0], marker="X", s=140, c=BAD, edgecolors=SURFACE, zorder=3)
        ax.annotate(_nm(m.slots[p]), (0, 0), xytext=(6, -14), textcoords="offset points", fontsize=9, color=BAD)
        ax.axhline(0, color=INK_2, lw=0.6, ls=":")
        ax.axvline(0, color=INK_2, lw=0.6, ls=":")
        ax.set_xlim(-45, 45)
        ax.set_ylim(-35, 35)
        ax.set_aspect("equal")
        ax.grid(False)
        rel = "teammate" if m.slots[p].team == m.slots[x].team else "opponent"
        ax.set_title(f"Where {_nm(m.slots[x])} stands\nrelative to {_nm(m.slots[p])} ({rel}); seen together {int(pm.together[p, x])}×", fontsize=10)
        ax.set_xlabel("metres along the pitch from the reference player")
    axes[0].set_ylabel("metres across the pitch")
    fig.suptitle("Partner maps: where a player usually is, measured from one partner (red X). Darker = more often", fontweight="bold")
    fig.text(0.5, 0.01, f"Built from frames 0-70 % where both players were on camera; {pm.cell:g} m cells, lightly smoothed.", ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    return _save(fig, out, "3_partner_maps.png")


# --------------------------------------------------------------------------- 4 confusion


def plot_confusion(run_: V4Run, out: Path) -> Path:
    m = run_.match
    S = m.n_slots
    pairs = [(slot_by_shirt(m, *a), slot_by_shirt(m, *b)) for a, b, _ in PAIRS]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2))
    from matplotlib.patches import Rectangle

    for ax, k in zip(axes, ("v3", "v4")):
        res = run_.results[k]
        mat = np.zeros((S, S))
        for r in res:
            if r.guess is not None:
                mat[r.truth, r.guess] += 1
        rows = mat.sum(axis=1, keepdims=True)
        share = np.divide(mat, rows, out=np.zeros_like(mat), where=rows > 0)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        labels = [_nm(sl) for sl in m.slots]
        ax.set_xticks(range(S), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(S), labels, fontsize=7)
        ax.grid(False)
        for i in range(S):
            for j in range(S):
                if mat[i, j] > 0:
                    ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=6, color=SURFACE if share[i, j] > 0.5 else INK)
        for a_, b_ in pairs:
            for i, j in ((a_, b_), (b_, a_)):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=BAD, lw=1.6, zorder=3))
        home = sum(1 for sl in m.slots if sl.team == "home")
        ax.axhline(home - 0.5, color=INK_2, lw=1)
        ax.axvline(home - 0.5, color=INK_2, lw=1)
        ax.set_xlabel("guessed")
        ax.set_ylabel("true player")
        ax.set_title(f"{NAME[k].splitlines()[0]}: top-1 {100 * acc(res, 1):.1f}%; neighbour-pair mix-ups: {int(sum(mat[a_, b_] + mat[b_, a_] for a_, b_ in pairs))}", fontsize=10)
    fig.suptitle("Who gets mistaken for whom, V3 vs V4, fixed camera (numbers = events; colour = share)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out, "4_confusion_v3_vs_v4.png", dpi=130)


# --------------------------------------------------------------------------- 5 tuning


def plot_tuning(run_: V4Run, out: Path) -> Path:
    rows = run_.tuning["rows"]
    v3 = 100 * run_.tuning["v3_top1"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    us = sorted({r["u_max"] for r in rows})
    for who, color, label in (("both", COLOR["v4"], "both teams (V4)"), ("team", COLOR["v4_team"], "teammates only"), ("opp", COLOR["v4_opp"], "opponents only")):
        ys = [100 * max((r["top1"] for r in rows if (r["who"] == who or r["u_max"] == 0) and r["u_max"] == u), default=np.nan) for u in us]
        axes[0].plot(us, ys, marker="o", lw=2, color=color, label=label)
    axes[0].set_xlabel("partner weight u_max (0 = V3)")
    axes[0].set_title("How much the partner clue counts", fontsize=10)
    axes[0].legend(fontsize=8, loc="lower left")
    for ax, key, label in ((axes[1], "dist", "partner distance scale (m)"), (axes[2], "u_half", "u_half (s): how fast the weight grows")):
        vals = sorted({r[key] for r in rows if r["u_max"] > 0}, key=lambda v: (math.isinf(v), v))
        ys = [100 * max(r["top1"] for r in rows if r["u_max"] > 0 and r["who"] == "both" and r[key] == v) for v in vals]
        ax.bar(range(len(vals)), ys, 0.6, color=COLOR["v4"])
        for i, y in enumerate(ys):
            ax.text(i, y + 0.4, f"{y:.1f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(vals)), ["no drop" if math.isinf(v) else f"{v:g}" for v in vals])
        ax.set_xlabel(label)
        ax.set_title("Best validation top-1 (both teams)", fontsize=10)
    for ax in axes:
        ax.axhline(v3, color=COLOR["v3"], ls="--", lw=1.2)
        ax.text(ax.get_xlim()[0], v3 + 0.3, " V3", color=COLOR["v3"], fontsize=8, va="bottom")
    axes[0].set_ylabel("validation top-1 (%)")
    axes[0].set_ylim(60, 90)
    p = run_.params["v4"]
    fig.suptitle(f"Tuning on validation only ({run_.validation_events} re-entries). Chosen: u_max {p.u_max:g}, u_half {p.u_half:g} s, "
                 f"{p.partner.cell:g} m cells, distance scale {p.partner.dist:g} m", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, out, "5_validation_tuning.png")


# --------------------------------------------------------------------------- 6 examples


def _clue(run_: V4Run, ev, slot):
    p = run_.params["v4"]
    pm = run_.partners[p.partner.cell]
    c = next(c for c in ev.candidates if c.slot == slot)
    return log_clue(pm, slot, c.team, ev.entry_xy, ev.partners, p.partner), partner_weight(c.time_away(ev.t), p)


def plot_examples(run_: V4Run, out: Path) -> Path:
    m = run_.match
    by3 = {r.event.track: r for r in run_.results["v3"]}
    r4s = sorted(run_.results["v4"], key=lambda r: (r.event.frame, r.event.track))
    fixed = [r for r in r4s if r.correct and not by3[r.event.track].correct and r.group_size == 1 and not r.decided]
    wrong = [r for r in r4s if not r.correct and r.group_size == 1 and not r.decided and len(r.event.partners) >= 2]
    fixed.sort(key=lambda r: -(_clue(run_, r.event, r.truth)[0] - _clue(run_, r.event, by3[r.event.track].guess)[0]))
    picks = [("Partner clue fixed V3", r) for r in fixed[:2]] + [("V4 still wrong", r) for r in wrong[:2]]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, (label, r) in zip(axes.ravel(), picks):
        ev = r.event
        r3 = by3[ev.track]
        draw_pitch(ax)
        if m.camera_triangle is not None:
            ax.add_patch(Polygon(m.camera_triangle[ev.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
        for slot, px, py in ev.partners:
            if slot is None:
                continue
            col = "#2a78d6" if m.slots[slot].team == "home" else "#eb6834"
            ax.scatter(px, py, s=70, c=col, edgecolors=SURFACE, zorder=4)
            ax.annotate(str(m.slots[slot].jersey), (px, py), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
        for c in ev.candidates:
            if c.exit_xy is None:
                continue
            is_t, is_4, is_3 = c.slot == r.truth, c.slot == r.guess, c.slot == r3.guess
            col = GOOD if is_t else (BAD if (is_4 or is_3) else INK_2)
            ax.scatter(*c.exit_xy, s=55 if (is_t or is_4 or is_3) else 20, c=col, marker="s", edgecolors=SURFACE, zorder=5)
            tag = (" V4" if is_4 else "") + (" V3" if is_3 else "")
            ax.annotate(f"{m.slots[c.slot].jersey} ({c.time_away(ev.t):.0f}s){tag}", c.exit_xy, xytext=(4, -10), textcoords="offset points", fontsize=7.5, color=col)
        ax.scatter(*ev.entry_xy, s=230, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
        ct, u = _clue(run_, ev, r.truth)
        cg, _ = _clue(run_, ev, r.guess if label.startswith("V4") else r3.guess)
        other = r.guess if label.startswith("V4") else r3.guess
        ok = lambda x: "right" if x else "wrong"  # noqa: E731
        ax.set_title(f"{label}\nTruth {_nm(m.slots[r.truth])}. V3 {ok(r3.correct)} ({_nm(m.slots[r3.guess])}), V4 {ok(r.correct)} ({_nm(m.slots[r.guess])})", fontsize=10)
        away = truth_away(r)
        if label.startswith("Partner"):
            reason = (f"Away {away:.0f} s. With the {len(ev.partners)} players on screen, the entry fits {_nm(m.slots[r.truth])}'s usual place next to his partners "
                      f"(clue {math.exp(ct):.1f}×) far better than {_nm(m.slots[other])}'s ({math.exp(cg):.2f}×); weight u = {u:.2f}.")
        else:
            reason = (f"Away {away:.0f} s. The partners on screen point to {_nm(m.slots[other])} (clue {math.exp(cg):.1f}×) rather than "
                      f"{_nm(m.slots[r.truth])} ({math.exp(ct):.2f}×): partners say where a player usually is, not where he is today.")
        ax.text(0, -39, textwrap.fill(reason, 95), ha="center", va="top", fontsize=8.5, color=INK_2)
        ax.set_xlim(-56, 56)
        ax.set_ylim(-37, 37)
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    fig.suptitle("Example re-entries, fixed camera. Star = entry; squares = candidates' exit points (green = truth, red = a wrong guess);\n"
                 "dots = players on screen used as partners (blue = Senegal, orange = Netherlands)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, "6_example_events.png", dpi=115)


# --------------------------------------------------------------------------- 7 chained


def plot_chained(run_: V4Run, out: Path, window: int = 50) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    t0 = float(run_.match.time_s[run_.split])
    res = sorted(run_.chained.results, key=lambda r: (r.event.frame, r.event.track))
    ok = np.array([r.correct for r in res], dtype=float)
    tt = np.array([(r.event.t - t0) / 60 for r in res])
    ind = np.array([r.correct for r in sorted(run_.results["v4"], key=lambda r: (r.event.frame, r.event.track))], dtype=float)
    k = np.ones(window) / window
    axes[0].plot(tt[window - 1:], np.convolve(ok, k, mode="valid") * 100, color=COLOR["v4"], lw=2, label="V4 chained (keeps its own names)")
    axes[0].plot(tt[window - 1:], np.convolve(ind, k, mode="valid") * 100, color=COLOR["v4"], lw=1.2, ls=":", label="V4 case by case (told the truth)")
    axes[0].set_title(f"Rolling top-1 over the last {window} re-entries", fontsize=10)
    axes[0].set_ylabel("top-1 accuracy (%)")
    axes[0].legend(fontsize=9, loc="lower left")
    nm = np.array(run_.chained.naming, dtype=float)
    smooth = 20
    wrong = np.convolve(nm[:, 2], np.ones(smooth), mode="valid")
    shown = np.convolve(nm[:, 1], np.ones(smooth), mode="valid")
    axes[1].plot((nm[smooth - 1:, 0] - t0) / 60, 100 * wrong / np.maximum(shown, 1), color=COLOR["v4"], lw=1.8)
    axes[1].set_title("On-screen players with a wrong name (chained, ~20 s smoothing)", fontsize=10)
    axes[1].set_ylabel("% of on-screen players misnamed")
    for ax in axes:
        ax.set_xlabel("minutes into the test part")
        ax.set_ylim(0, 100)
    fig.suptitle("V4 in chained mode: the starting point for re-checking names", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, out, "7_chained_v4.png")


def make_all(run_: V4Run, s: dict, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [plot_camera_fix(out), plot_bars(s, out), plot_time_away(run_, out), plot_partner_maps(run_, out),
             plot_confusion(run_, out), plot_tuning(run_, out), plot_examples(run_, out), plot_chained(run_, out), plot_before_after(s, out)]
    return [p for p in paths if p is not None]

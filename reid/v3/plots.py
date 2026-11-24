"""V2 vs V3 plots (same style as V1/V2). Called from ``python -m reid.v3.evaluate``."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

from ..plots import BAD, BLUES, GOOD, INK, INK_2, RANDOM, SURFACE, draw_pitch
from ..v2.evaluate import acc, truth_away
from .evaluate import LABELS, PAIRS, V3Run, slot_by_shirt
from .model import VARIANT_LABEL, predicted_point, model_xy, run_on_time
from .state import walk

COLOR = {
    "random": RANDOM,
    "last_seen": "#2a78d6",
    "v1": "#eb6834",
    "v2": "#1baf7a",
    "v2_A": "#eda100",
    "v2_B": "#e87ba4",
    "v3": "#6250d6",
    "v3_free": "#9a9893",
}
NAME = {
    "random": "Random",
    "last_seen": "Last seen",
    "v1": "V1",
    "v2": "V2",
    "v2_A": "V2 + fix A\n(exit\ndirection)",
    "v2_B": "V2 + fix B\n(relative\nheatmaps)",
    "v3": "V3\n(both fixes)",
}


def _nm(slot) -> str:
    """Shirt + surname, keeping particles like 'de' / 'van'."""
    parts = slot.name.split()
    last = " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].islower() else parts[-1]
    return f"{slot.jersey} {last}"


def _res(run_: V3Run, k: str, setting: str = "a"):
    return run_.results[(setting, k)]


def _save(fig, out: Path, name: str, dpi=140) -> Path:
    path = out / name
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 1 headline bars


def plot_headline(run_: V3Run, s: dict, out: Path) -> Path:
    a = s["settings"]["a"]
    methods = ("v1", "v2", "v2_A", "v2_B", "v3", "last_seen", "random")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, (key, title) in zip(axes, (("all", f"All re-entries (n = {a['events']})"), ("hard_v1", f"Hard re-entries: V1's quick match undecided (n = {a['hard_v1']['n']})"))):
        vals = [a[key][k]["top1"] for k in methods]
        bars = ax.bar(range(len(methods)), vals, 0.68, color=[COLOR[k] for k in methods])
        v2 = a[key]["v2"]["top1"]
        for b, k, v in zip(bars, methods, vals):
            delta = f"\n({v - v2:+.1f})" if k in ("v2_A", "v2_B", "v3") else ""
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}{delta}", ha="center", va="bottom", fontsize=9, color=INK,
                    fontweight="bold" if k == "v3" else None)
        ax.axhline(v2, color=COLOR["v2"], ls="--", lw=1.2)
        ax.set_xticks(range(len(methods)), [NAME[k] for k in methods], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("top-1 accuracy (%)")
    sig = a["significance"]["v3_vs_v2"]
    fig.suptitle(f"V3 vs V2: who is the player coming back into the camera? (team known; points vs V2 in brackets)", fontweight="bold")
    fig.text(0.5, 0.01, f"Same 709 events: V3 right where V2 is wrong {sig['only_first_right']} times, the reverse {sig['only_second_right']} times "
             f"(p {'< 0.0001' if sig['p_value'] < 1e-4 else '= ' + str(sig['p_value'])}).", ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return _save(fig, out, "1_v2_vs_v3_top1.png")


# --------------------------------------------------------------------------- 2 time away


def plot_time_away(run_: V3Run, out: Path) -> Path:
    edges = [0, 1, 2, 3, 5, 10, 20, 30, 60, 1e9]
    names = ["<1", "1-2", "2-3", "3-5", "5-10", "10-20", "20-30", "30-60", ">60"]
    away = {r.event.track: truth_away(r) for r in _res(run_, "v1")}
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names))
    for k in ("last_seen", "v2", "v2_A", "v3"):
        res = _res(run_, k)
        ys = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            g = [r for r in res if lo <= away[r.event.track] < hi]
            ys.append(100 * acc(g, 1) if g else np.nan)
        ax.plot(x, ys, lw=2.6 if k == "v3" else 2, marker="o", ms=6, color=COLOR[k], label=NAME[k].replace("\n", " "))
    for xi, (lo, hi) in zip(x, zip(edges[:-1], edges[1:])):
        n = sum(1 for a in away.values() if lo <= a < hi)
        ax.text(xi, 2, f"n={n}", ha="center", fontsize=8, color=INK_2)
    ax.axvspan(3.5, 8.5, color="#f0efec", zorder=0)
    ax.text(6, 97, "fix A's target: 5 s and longer", ha="center", va="top", fontsize=9, color=INK_2)
    ax.set_xticks(x, names)
    ax.set_xlabel("time away from the camera before re-entering (s)")
    ax.set_ylabel("top-1 accuracy (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left", ncol=4, bbox_to_anchor=(0, 0.06))
    ax.set_title("Accuracy vs time away (team known)")
    fig.tight_layout()
    return _save(fig, out, "2_accuracy_vs_time_away.png")


# --------------------------------------------------------------------------- 3 heatmaps


def plot_heatmaps(run_: V3Run, s: dict, out: Path) -> Path:
    m = run_.match
    players = [slot_by_shirt(m, "home", 21), slot_by_shirt(m, "home", 3), slot_by_shirt(m, "away", 17), slot_by_shirt(m, "away", 21)]
    variant = run_.params["v3"].variant
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6))
    for row, v in enumerate(("abs", variant)):
        model = run_.models[(v, 5.0)]
        g = model.grid
        for ax, slot in zip(axes[row], players):
            p = model.prob(slot)
            ext = (-52.5, -52.5 + g.nx * g.cell, -34, -34 + g.ny * g.cell)
            ax.imshow(p.T, origin="lower", extent=ext, cmap=BLUES, zorder=0, vmin=0, vmax=p.max())
            if v == "abs":
                draw_pitch(ax)
                ax.set_title(_nm(m.slots[slot]), fontsize=11, fontweight="bold")
            else:
                ax.axhline(0, color=INK_2, lw=0.8, ls=":")
                ax.axvline(0, color=INK_2, lw=0.8, ls=":")
                ax.scatter([0], [0], marker="x", s=60, c=BAD, zorder=3)
                ax.set_xlim(-45, 45)
                ax.set_ylim(-34, 34)
                ax.set_xlabel("metres from team centre (along the pitch)", fontsize=8)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.tick_params(labelsize=7)
        axes[row, 0].set_ylabel("absolute position (V2)" if v == "abs" else f"relative to team centre (V3)\nred x = team centre", fontsize=10)
    ov = {p["pair"]: p for p in s["pair_overlap"]}
    a, b = ov["Sabaly / Koulibaly"], ov["Blind / de Jong"]
    fig.suptitle("Where each player is seen: on the pitch (top) vs relative to his team (bottom)", fontweight="bold")
    fig.text(0.5, 0.01,
             f"Overlap of the two maps (1 = identical, 0 = none): Sabaly/Koulibaly {a['abs']:.2f} absolute vs {a[variant]:.2f} relative; "
             f"Blind/de Jong {b['abs']:.2f} vs {b[variant]:.2f}. Heatmaps from frames 0-70 %, 5 m cells.",
             ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return _save(fig, out, "3_absolute_vs_relative_heatmaps.png", dpi=125)


# --------------------------------------------------------------------------- 4 confusion


def plot_confusion(run_: V3Run, out: Path) -> Path:
    m = run_.match
    S = m.n_slots
    pairs = [(slot_by_shirt(m, *a), slot_by_shirt(m, *b)) for a, b, _ in PAIRS]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2))
    for ax, k in zip(axes, ("v2", "v3")):
        res = _res(run_, k)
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
        for a, b in pairs:
            for i, j in ((a, b), (b, a)):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=BAD, lw=1.6, zorder=3))
        home = sum(1 for sl in m.slots if sl.team == "home")
        ax.axhline(home - 0.5, color=INK_2, lw=1)
        ax.axvline(home - 0.5, color=INK_2, lw=1)
        ax.set_xlabel("guessed")
        ax.set_ylabel("true player")
        n_pairs = sum(mat[a, b] + mat[b, a] for a, b in pairs)
        ax.set_title(f"{NAME[k].splitlines()[0]}: top-1 {100 * acc(res, 1):.1f}%; neighbour-pair mix-ups (red boxes): {int(n_pairs)}", fontsize=10)
    fig.suptitle("Who gets mistaken for whom, V2 vs V3 (numbers = events; colour = share of that player's events)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out, "4_confusion_v2_vs_v3.png", dpi=130)


# --------------------------------------------------------------------------- 5 tuning


def plot_tuning(run_: V3Run, s: dict, out: Path) -> Path:
    rows = run_.tuning["rows"]
    v2_val = 100 * run_.tuning["v2_top1"]
    ch = run_.params
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    # (a) t_cap, fix A alone
    ax = axes[0]
    for w, ls in ((0.5, "-"), (1.0, ":")):
        tc = sorted({r["t_cap"] for r in rows if r["stage"] == "A"})
        ys = [100 * next(r["top1"] for r in rows if r["stage"] == "A" and r["t_cap"] == t and r["window"] == w) for t in tc]
        ax.plot(tc, ys, color=COLOR["v2_A"], ls=ls, lw=2, marker="o", label=f"V2 + A, velocity from last {w:g} s")
    tc = sorted({r["t_cap"] for r in rows if r["stage"] == "V3"})
    ys = [100 * max(r["top1"] for r in rows if r["stage"] == "V3" and r["t_cap"] == t) for t in tc]
    ax.plot(tc, ys, color=COLOR["v3"], lw=2, marker="s", ms=5, label="V3, best of the other settings")
    ax.axvline(ch["v2_A"].t_cap, color=INK_2, ls="--", lw=1)
    ax.set_xlabel("t_cap (s): how long he keeps running the same way")
    ax.set_title(f"Fix A: chosen t_cap = {ch['v2_A'].t_cap:g} s, window {ch['v2_A'].window:g} s (t_cap 0 = V2)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    # (b) heatmap variant
    ax = axes[1]
    vb = s["tuning"]["validation_best_top1_by_variant"]
    vars_ = list(VARIANT_LABEL)
    bars = ax.bar(range(3), [vb[v] for v in vars_], 0.6, color=[COLOR["v2"], COLOR["v2_B"], "#f3b8d0"])
    for b, v in zip(bars, vars_):
        ax.text(b.get_x() + b.get_width() / 2, vb[v] + 0.5, f"{vb[v]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(3), [VARIANT_LABEL[v].replace(" (V2)", "\n(V2)").replace(" in x", "\nin x") for v in vars_], fontsize=9)
    ax.set_title("Fix B: best validation top-1 per heatmap type\n(t_cap = 0, best cell / w_max / t_half each)", fontsize=10)
    # (c) w_max per variant
    ax = axes[2]
    for v, color in zip(vars_, (COLOR["v2"], COLOR["v2_B"], "#f3b8d0")):
        wm = sorted({r["w_max"] for r in rows if r["stage"] == "B_all"})
        ys = [100 * max(r["top1"] for r in rows if r["stage"] == "B_all" and r["variant"] == v and r["w_max"] == w) for w in wm]
        ax.plot(wm, ys, color=color, lw=2, marker="o", label=VARIANT_LABEL[v])
    wm = sorted({r["w_max"] for r in rows if r["stage"] == "V3"})
    ys = [100 * max(r["top1"] for r in rows if r["stage"] == "V3" and r["w_max"] == w) for w in wm]
    ax.plot(wm, ys, color=COLOR["v3"], lw=2, marker="s", ms=5, label=f"V3 ({VARIANT_LABEL[ch['v3'].variant]} + fix A)")
    ax.axvline(ch["v3"].w_max, color=INK_2, ls="--", lw=1)
    ax.set_xlabel("heatmap weight w_max")
    ax.set_title(f"Heatmap weight (best of the other settings)\nV3 chose w_max = {ch['v3'].w_max:g}, t_half = {ch['v3'].t_half:g} s, cell {ch['v3'].cell:g} m", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    for ax in axes:
        ax.axhline(v2_val, color=COLOR["v2"], ls="--", lw=1.2)
        ax.text(ax.get_xlim()[0], v2_val + 0.3, " V2", fontsize=8, color=COLOR["v2"], va="bottom")
    axes[0].set_ylabel("validation top-1 (%)")
    axes[0].set_ylim(50, 85)
    fig.suptitle(f"Tuning on validation only ({run_.validation_events} re-entries; {len(rows)} settings tried)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, out, "5_validation_tuning.png")


# --------------------------------------------------------------------------- 6 team centre


def plot_team_centre(run_: V3Run, s: dict, out: Path) -> Path:
    d = run_.diag
    err = np.hypot(*(d["rough"] - d["true"]).T)
    t0 = float(run_.match.time_s[0])
    split_t = float(run_.match.time_s[run_.split])
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    for team, color, label in ((0, "#2a78d6", "home (Senegal)"), (1, "#eb6834", "away (Netherlands)")):
        sel = d["team"] == team
        tt = (d["t"][sel] - t0) / 60
        e = err[sel]
        k = 40  # 40 samples x 0.5 s = 20 s
        sm = np.convolve(e, np.ones(k) / k, mode="valid")
        ax.plot(tt[k - 1:], sm, color=color, lw=1.6, label=label)
    ax.axvline((split_t - t0) / 60, color=INK_2, ls="--", lw=1)
    ax.text((split_t - t0) / 60 + 0.3, ax.get_ylim()[1] * 0.92, "test part", fontsize=9, color=INK_2)
    ax.set_xlabel("minutes into the half")
    ax.set_ylabel("rough minus true centre (m), 20 s average")
    ax.set_title("Error of the rough team centre over time", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")
    ax = axes[1]
    ax.hist(err, bins=np.arange(0, 20.5, 0.5), color="#6250d6", alpha=0.85)
    med = s["team_centre_diagnostic"]["median_error_m"]
    ax.axvline(med, color=INK, ls="--", lw=1.2)
    ax.text(med + 0.3, ax.get_ylim()[1] * 0.9, f"median {med:g} m", fontsize=9)
    ax.set_xlabel("error (m)")
    ax.set_ylabel("samples (every 0.5 s, both teams)")
    ax.set_title("How big the error usually is", fontsize=10)
    dd = s["team_centre_diagnostic"]
    fig.suptitle(f"Diagnostic only: rough team centre (what the system can know) vs the true centre (answer key). "
                 f"Median {dd['median_error_m']:g} m, along the pitch {dd['median_error_x_m']:g} m", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out, "6_team_centre_diagnostic.png")


# --------------------------------------------------------------------------- 7 examples


def _examples(run_: V3Run):
    by = {k: {r.event.track: r for r in _res(run_, k)} for k in ("v2", "v2_A", "v2_B", "v3", "last_seen")}
    pA = run_.params["v2_A"]
    tracks = [r.event.track for r in _res(run_, "v2")]
    used = set()

    def truth_c(tr):
        r = by["v3"][tr]
        return next(c for c in r.event.candidates if c.slot == r.truth)

    def pick(label, pred):
        for tr in tracks:
            if tr not in used and pred(tr):
                used.add(tr)
                return label, tr
        return None

    def fixed_by(k, tr):
        return not by["v2"][tr].correct and by[k][tr].correct and by["v3"][tr].correct

    def speed(tr):
        return math.hypot(*truth_c(tr).velocity(pA.window))

    picks = [
        pick("Fix A fixed V2: he kept running", lambda tr: fixed_by("v2_A", tr) and speed(tr) > 3 and 3 < truth_away(by["v2"][tr]) < 20 and by["v2"][tr].group_size == 1),
        pick("Fix B fixed V2: his place in the team", lambda tr: fixed_by("v2_B", tr) and not by["v2_A"][tr].correct and truth_away(by["v2"][tr]) > 5 and by["v2"][tr].group_size == 1),
        pick("V3 still wrong: long absence", lambda tr: not by["v3"][tr].correct and truth_away(by["v3"][tr]) > 20 and by["v3"][tr].group_size == 1),
        pick("V3 still wrong: camera held", lambda tr: not by["v3"][tr].correct and by["v3"][tr].event.camera_held and by["v3"][tr].group_size == 1),
    ]
    if picks[3] is None:
        picks[3] = pick("V3 still wrong", lambda tr: not by["v3"][tr].correct and by["v3"][tr].group_size == 1)
    return [p for p in picks if p is not None], by


def _circle(ax, centre, r, color, ls):
    ax.add_patch(Circle(centre, r, fill=False, ec=color, lw=1.4, ls=ls, zorder=3))


def plot_examples(run_: V3Run, out: Path) -> Path:
    m = run_.match
    picks, by = _examples(run_)
    pv2, pA, pB, p3 = (run_.params[k] for k in ("v2", "v2_A", "v2_B", "v3"))
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6))
    axes = axes.ravel()
    for ax, (label, tr) in zip(axes, picks):
        r3 = by["v3"][tr]
        r2 = by["v2"][tr]
        ev = r3.event
        draw_pitch(ax)
        if m.camera_triangle is not None:
            ax.add_patch(Polygon(m.camera_triangle[ev.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
        tc = next(c for c in ev.candidates if c.slot == r3.truth)
        g2 = next((c for c in ev.candidates if c.slot == r2.guess), None)
        g3 = next((c for c in ev.candidates if c.slot == r3.guess), None)
        p_show = pA if label.startswith("Fix A") else p3
        if label.startswith("Fix B"):
            centre = ev.centres.get(tc.team)
            model = run_.models[(pB.variant, pB.cell)]
            g = model.grid
            if centre is not None:
                ext = (-52.5 + centre[0], -52.5 + g.nx * g.cell + centre[0], -34 + centre[1], -34 + g.ny * g.cell + centre[1])
                ax.imshow(model.prob(tc.slot).T, origin="lower", extent=ext, cmap=BLUES, alpha=0.5, zorder=0)
                ax.scatter(*centre, marker="X", s=140, c=BAD, edgecolors=SURFACE, zorder=6)
                ax.annotate("team centre", centre, xytext=(6, -10), textcoords="offset points", fontsize=8, color=BAD)
                ax.set_xlim(-55, 55)
                ax.set_ylim(-37, 37)
        for c in ev.candidates:
            if c.exit_xy is None:
                continue
            is_t, is_2, is_3 = c.slot == r3.truth, c.slot == r2.guess, c.slot == r3.guess
            color = GOOD if is_t else (BAD if (is_2 or is_3) else INK_2)
            big = is_t or is_2 or is_3
            ax.scatter(*c.exit_xy, s=60 if big else 22, c=color, marker="s", edgecolors=SURFACE, zorder=5)
            tag = (" V2" if is_2 else "") + (" V3" if is_3 else "")
            ax.annotate(f"{m.slots[c.slot].jersey} ({c.time_away(ev.t):.0f}s){tag}", c.exit_xy, xytext=(4, 4), textcoords="offset points", fontsize=7.5, color=color)
            if big and not label.startswith("Fix B"):
                away = c.time_away(ev.t)
                r_ = p_show.a + p_show.speed * away
                q = predicted_point(c, ev.t, p_show)
                if q != c.exit_xy:
                    ax.annotate("", q, c.exit_xy, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8), zorder=6)
                    _circle(ax, c.exit_xy, r_, color, ":")
                _circle(ax, q, r_, color, "-")
        ax.scatter(*ev.entry_xy, s=220, marker="*", c=INK, edgecolors=SURFACE, zorder=7)
        ok = lambda r: "right" if r.correct else "wrong"  # noqa: E731
        ax.set_title(f"{label}\nTruth {_nm(m.slots[r3.truth])}. V2 {ok(r2)} ({_nm(m.slots[r2.guess])}), V3 {ok(r3)} ({_nm(m.slots[r3.guess])})", fontsize=10)
        ax.text(0, -39, textwrap.fill(_reason(label, r2, r3, tc, g2, g3, run_), 95), ha="center", va="top", fontsize=8.5, color=INK_2)
        ax.set_xlim(-56, 56)
        ax.set_ylim(-37, 37)
    for ax in axes[len(picks):]:
        ax.axis("off")
    fig.suptitle(
        "Example re-entries (team known). Star = entry point. Squares = exit points (green = truth, red = a wrong guess), label = shirt (seconds away).\n"
        "Arrow = his running direction at exit, carried on for tau(t); solid circle = reach circle around the predicted point, dotted = V2's circle around the exit point.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, "7_example_events.png", dpi=115)


def _reason(label, r2, r3, tc, g2, g3, run_: V3Run) -> str:
    m = run_.match
    ev = r3.event
    pA, pB, p3 = run_.params["v2_A"], run_.params["v2_B"], run_.params["v3"]
    away = tc.time_away(ev.t)
    if label.startswith("Fix A"):
        q = predicted_point(tc, ev.t, pA)
        d_exit = tc.distance(ev.entry_xy)
        d_pred = math.hypot(ev.entry_xy[0] - q[0], ev.entry_xy[1] - q[1])
        v = math.hypot(*tc.velocity(pA.window))
        return (f"He left running at {v:.1f} m/s. After {away:.0f} s his exit point is {d_exit:.0f} m from the entry, but the predicted point "
                f"(exit + {run_on_time(away, pA.t_cap):.1f} s of running) is only {d_pred:.0f} m away, so he beats {_nm(m.slots[g2.slot])}.")
    if label.startswith("Fix B"):
        c = ev.centres.get(tc.team)
        rel = model_xy(ev.entry_xy, c, pB.variant)
        return (f"Entry is {rel[0]:+.0f} m along and {rel[1]:+.0f} m across from the team centre: that is where {_nm(m.slots[tc.slot])} "
                f"usually is relative to his team, not {_nm(m.slots[g2.slot])}.")
    q_t = predicted_point(tc, ev.t, p3)
    q_g = predicted_point(g3, ev.t, p3)
    dt = math.hypot(ev.entry_xy[0] - q_t[0], ev.entry_xy[1] - q_t[1]) if q_t else math.inf
    dg = math.hypot(ev.entry_xy[0] - q_g[0], ev.entry_xy[1] - q_g[1]) if q_g else math.inf
    held = " The camera was held, so entries happen at the frame edge, not where players really are." if ev.camera_held else ""
    return (f"Truth away {away:.0f} s, {dt:.0f} m from his predicted point; {_nm(m.slots[g3.slot])} away {g3.time_away(ev.t):.0f} s, "
            f"only {dg:.0f} m. Position alone cannot tell them apart.{held}")


def make_all(run_: V3Run, s: dict, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        plot_headline(run_, s, out),
        plot_time_away(run_, out),
        plot_heatmaps(run_, s, out),
        plot_confusion(run_, out),
        plot_tuning(run_, s, out),
        plot_team_centre(run_, s, out),
        plot_examples(run_, out),
    ]

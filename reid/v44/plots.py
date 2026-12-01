"""V4.4 plots (same style as before)."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

from ..plots import BAD, GOOD, INK, INK_2, RANDOM, SURFACE, draw_pitch
from ..v2.model import reach_radius
from ..v3.model import predicted_point, v3_log_score
from ..v41.core import GATE_S, gated_u
from .model import centred, make_clue_fn

COLOR = {"random": RANDOM, "last_seen": "#2a78d6", "v3": "#6250d6", "v42": "#1baf7a", "v43": "#d03b3b", "v44": "#eda100", "v44_slot": "#e87ba4",
         "fix1": "#c9c7c1", "fix2": "#b5b3ad", "fix3": "#a19f99", "fix4": "#8d8b85"}
NAME = {"random": "Random", "last_seen": "Last\nseen", "v3": "V3", "v42": "V4.2", "v43": "V4.3", "v44": "V4.4", "v44_slot": "V4.4 +\nempty slot",
        "fix1": "V4.3 +\nfix 1", "fix2": "V4.3 +\nfix 2", "fix3": "V4.3 +\nfix 3", "fix4": "V4.3 +\nfix 4"}


def _save(fig, out: Path, name: str, dpi=140) -> Path:
    p = out / name
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p


def _nm(m, s):
    parts = m.slots[s].name.split()
    last = " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].islower() else parts[-1]
    return f"{last} ({m.slots[s].jersey})"


def plot_bars(S, out: Path) -> Path:
    keys = ("v3", "v42", "v43", "v44", "v44_slot", "fix1", "fix2", "fix3", "fix4", "last_seen")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), sharey=True)
    for ax, part in zip(axes, ("test", "validation")):
        a = S[part]["all"]
        vals = [a[k]["top1"] for k in keys]
        lo = [a[k]["top1"] - a[k]["ci"][0] for k in keys]
        hi = [a[k]["ci"][1] - a[k]["top1"] for k in keys]
        bars = ax.bar(range(len(keys)), vals, 0.66, color=[COLOR[k] for k in keys], yerr=[lo, hi], capsize=4, ecolor=INK_2)
        for bb, v, k in zip(bars, vals, keys):
            ax.text(bb.get_x() + bb.get_width() / 2, a[k]["ci"][1] + 0.6, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold" if k == "v44" else None)
        ax.set_xticks(range(len(keys)), [NAME[k] for k in keys], fontsize=8.5)
        ax.set_title(f"{part} part (n = {S[part]['events']}); bars = 95 % bootstrap CI", fontsize=10)
        ax.set_ylim(60, 96)
    axes[0].set_ylabel("top-1 accuracy (%)")
    mm = S["test"]["meaningful"]
    fig.suptitle("V4.4 with confidence intervals", fontweight="bold")
    fig.text(0.5, 0.01, f"Test: one event = {mm['one_event_points']} points; a single top-1 is known to about ±{mm['ci_half_width_points_single']} points; "
             f"a paired V4.4 − V3 difference needs about {mm['events_needed_paired_v44_v3']} events to be meaningful.", ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return _save(fig, out, "1_bars_with_ci.png")


def plot_time_away(S, out: Path) -> Path:
    keys = ("v3", "v42", "v43", "v44", "v44_slot")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, part in zip(axes, ("test", "validation")):
        b = S[part]["by_time_away"]
        names = list(b)
        x = np.arange(len(names))
        for k in keys:
            ax.plot(x, [b[n][k] for n in names], marker="o", lw=2.6 if k == "v44" else 1.6, color=COLOR[k], label=NAME[k].replace("\n", " "))
        for xi, n in zip(x, names):
            ax.text(xi, 2, f"n={b[n]['n']}", ha="center", fontsize=8, color=INK_2)
        ax.set_xticks(x, names)
        ax.set_title(f"{part} part", fontsize=11)
        ax.set_xlabel("time away of the true player")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("top-1 (%)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Accuracy vs time away", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out, "2_accuracy_vs_time_away.png")


def plot_scenarios(S, out: Path) -> Path:
    f = S["failures"]
    rows = f["table"]
    names = [r["scenario"] for r in rows]
    keys = ("v3", "v42", "v43", "v44")
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))
    y = np.arange(len(rows))
    h = 0.2
    for i, k in enumerate(keys):
        errs = [r["n"] - r[k]["right"] for r in rows]
        axes[0].barh(y + (i - 1.5) * h, errs, h * 0.92, color=COLOR[k], label=NAME[k])
        accs = [r[k]["acc"] for r in rows]
        axes[1].barh(y + (i - 1.5) * h, accs, h * 0.92, color=COLOR[k], label=NAME[k])
    for ax in axes:
        ax.set_yticks(y, [f"{r['scenario']} (n = {r['n']})" for r in rows], fontsize=9)
        ax.invert_yaxis()
    axes[0].set_xlabel("wrong answers in this scenario")
    axes[0].set_title("Errors per scenario (a re-entry can be in several)", fontsize=10)
    axes[0].legend(fontsize=9)
    axes[1].set_xlabel("top-1 in this scenario (%)")
    axes[1].set_xlim(50, 100)
    axes[1].set_title("Accuracy per scenario", fontsize=10)
    fig.suptitle(f"Where we fail (test part; sorted by the best version's errors, best = V4.2: {f['errors_best']} errors)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, "3_failure_scenarios.png")


def _draw_event(ax, out, r, title, reason):
    m, part, p3 = out["m"], out["test"], out["p3"]
    ev = r.event
    draw_pitch(ax)
    if m.camera_triangle is not None:
        ax.add_patch(Polygon(m.camera_triangle[ev.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
    st = part.st
    voters = st.all_partners.get(r.truth, set()) | st.all_partners.get(r.guess, set())
    for p, px, py in ev.partners:
        ax.scatter(px, py, s=55, c="#2a78d6" if m.slots[p].team == "home" else "#eb6834", edgecolors=SURFACE, zorder=4)
        ax.annotate(str(m.slots[p].jersey), (px, py), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
        if p in voters and math.hypot(px - ev.entry_xy[0], py - ev.entry_xy[1]) <= 40:
            col = GOOD if p in st.all_partners.get(r.truth, set()) else BAD
            ax.plot([px, ev.entry_xy[0]], [py, ev.entry_xy[1]], color=col, lw=1.2, alpha=0.5, ls="--", zorder=2)
    for c in ev.candidates:
        if c.exit_xy is None:
            continue
        is_t, is_g = c.slot == r.truth, c.slot == r.guess
        col = GOOD if is_t else (BAD if is_g else INK_2)
        ax.scatter(*c.exit_xy, s=55 if (is_t or is_g) else 18, marker="s", c=col, edgecolors=SURFACE, zorder=5)
        if is_t or is_g:
            q = predicted_point(c, ev.t, p3)
            ax.scatter(*q, s=30, marker="o", facecolors="none", edgecolors=col, zorder=5)
            ax.add_patch(Circle(q, reach_radius(c.time_away(ev.t), p3.v2()), fill=False, ec=col, lw=1, alpha=0.6))
            ax.annotate(f"{_nm(m, c.slot)} ({c.time_away(ev.t):.0f}s)", c.exit_xy, xytext=(4, -10), textcoords="offset points", fontsize=8, color=col)
    ax.scatter(*ev.entry_xy, s=230, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
    ax.set_xlim(-56, 56)
    ax.set_ylim(-37, 37)
    ax.set_title(title, fontsize=9.5)
    ax.text(0, -39, textwrap.fill(reason, 92), ha="center", va="top", fontsize=8, color=INK_2)


def scenario_reason(out, r, sc) -> str:
    m = out["m"]
    ev = r.event
    tc = next(c for c in ev.candidates if c.slot == r.truth)
    gc = next(c for c in ev.candidates if c.slot == r.guess)
    return (f"{sc}: truth {_nm(m, r.truth)} away {tc.time_away(ev.t):.0f} s, exit {tc.distance(ev.entry_xy):.0f} m from the entry; "
            f"guess {_nm(m, r.guess)} away {gc.time_away(ev.t):.0f} s, exit {gc.distance(ev.entry_xy):.0f} m. {len(ev.partners)} players on screen.")


def plot_examples(out, S, path: Path) -> Path:
    f = S["failures"]
    best = f["best"]
    R = {r.event.track: r for r in out["test"].results[best]}
    items = [(sc, t) for sc in f["top3"] for t in f["examples"][sc]]
    fig, axes = plt.subplots(len(f["top3"]), 2, figsize=(15, 6.3 * len(f["top3"])))
    axes = np.atleast_2d(axes)
    for ax, (sc, t) in zip(axes.ravel(), items):
        r = R[t]
        _draw_event(ax, out, r, f"{sc}: truth {_nm(out['m'], r.truth)}, V4.2 said {_nm(out['m'], r.guess)}", scenario_reason(out, r, sc))
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    fig.suptitle("Top-3 failure scenarios, 2 real test events each (V4.2's mistakes). Star = entry; squares = exit points; circles = reach around the predicted spot;\n"
                 "dashed lines = structural partners on screen (green = the truth's, red = the guess's)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=5)
    return _save(fig, path.parent, path.name, dpi=105)


def plot_tuning(out, out_dir: Path) -> Path:
    rows = [r for r in out["rows"] if r["version"] == "v44"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    us = sorted({r["u_max"] for r in rows})
    for mg, col in zip(sorted({r["margin"] for r in rows}, key=lambda v: (math.isinf(v), v)), ("#2a78d6", "#1baf7a", "#eda100", "#d03b3b")):
        axes[0].plot(us, [100 * max(r["top1"] for r in rows if r["u_max"] == u and r["margin"] == mg) for u in us], marker="o", lw=2, color=col,
                     label="always" if math.isinf(mg) else f"near-tie margin {mg:g}")
    axes[0].set_xlabel("u_max (0 = V3)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("V4.4: small weight and near-tie margin", fontsize=10)
    ab = sorted({(r["a"], r["b"]) for r in rows})
    ys = [100 * max(r["top1"] for r in rows if (r["a"], r["b"]) == v and r["u_max"] > 0) for v in ab]
    axes[1].bar(range(len(ab)), ys, 0.6, color=COLOR["v44"])
    axes[1].set_xticks(range(len(ab)), [f"a={a:g}\nb={b:g}" for a, b in ab])
    axes[1].set_title("V4.4: company (a) vs better order (b)", fontsize=10)
    v3 = 100 * max(r["top1"] for r in rows if r["u_max"] == 0)
    for ax in axes:
        ax.axhline(v3, color=COLOR["v3"], ls="--", lw=1.2)
        ax.text(ax.get_xlim()[0], v3 + 0.15, " V3", color=COLOR["v3"], fontsize=8, va="bottom")
    axes[0].set_ylabel("validation top-1 (%)")
    axes[0].set_ylim(76, 82)
    fig.suptitle("Tuning on validation only (229 re-entries, no group step)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, out_dir, "5_validation_tuning.png")


def ake_example(out):
    m, part, p3 = out["m"], out["test"], out["p3"]
    ake = next(s.slot for s in m.slots if s.team == "away" and s.jersey == 5)
    dejong = next(s.slot for s in m.slots if s.team == "away" and s.jersey == 21)
    r43 = next((r for r in part.results["v43"] if r.truth == ake and r.guess == dejong), None)
    if r43 is None:
        return None
    ev = r43.event
    rows = {}
    cfg43 = out["cfg43"]
    info43 = make_clue_fn(part.st, part.cm, cfg43, False)(ev)
    c44 = out["chosen"]["v44"]
    info44 = make_clue_fn(part.st, part.cm, c44["cfg"], True)(ev)
    ls3 = {c.slot: v3_log_score(c, ev, part.models, p3) for c in ev.candidates}
    fav = max(ev.candidates, key=lambda c: (ls3[c.slot], -c.slot))
    cen = centred(info44.clue, info44.has)
    top = sorted(ls3.values(), reverse=True)
    for s in (ake, dejong):
        c = next(c for c in ev.candidates if c.slot == s)
        u43 = gated_u(c.time_away(ev.t), 2.0, 5.0)
        u44 = gated_u(c.time_away(ev.t), c44["u_max"], c44["u_half"])
        rows[s] = {"away": c.time_away(ev.t), "v3": ls3[s], "clue43": info43.clue.get(s, 0.0), "u43": u43, "add43": u43 * info43.agree * info43.clue.get(s, 0.0),
                   "clue44_raw": info44.clue.get(s, 0.0), "clue44_centred": cen.get(s, 0.0), "u44": u44}
    gate = fav.time_away(ev.t) < GATE_S
    return {"ev": ev, "truth": ake, "rival": dejong, "rows": rows, "agree43": info43.agree, "agree44": info44.agree, "fav": fav.slot,
            "fav_away": fav.time_away(ev.t), "gate_closed": gate, "gap": top[0] - top[1], "margin": c44["margin"],
            "v44_guess": next(r.guess for r in part.results["v44"] if r.event.track == ev.track),
            "has44": sorted(info44.has), "mean44": (sum(info44.clue[s] for s in info44.has) / len(info44.has)) if info44.has else 0.0}


def plot_ake(out, out_dir: Path):
    ex = ake_example(out)
    if ex is None:
        return None
    m = out["m"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    r = next(r for r in out["test"].results["v43"] if r.event.track == ex["ev"].track)
    _draw_event(axes[0], out, r, f"Aké (truth) vs de Jong: V4.3 said de Jong, V4.4 says {_nm(m, ex['v44_guess'])}",
                f"V3's favourite {_nm(m, ex['fav'])} left {ex['fav_away']:.1f} s ago → V4.4's one gate is {'CLOSED: no partner term for anyone' if ex['gate_closed'] else 'open'}.")
    ax = axes[1]
    labels, a_vals, d_vals = ["V3 score", "V4.3: added", "V4.3: final", "V4.4: added", "V4.4: final"], [], []
    for s, vals in ((ex["truth"], a_vals), (ex["rival"], d_vals)):
        rw = ex["rows"][s]
        add44 = 0.0 if ex["gate_closed"] else rw["u44"] * ex["agree44"] * rw["clue44_centred"]
        vals += [rw["v3"], rw["add43"], rw["v3"] + rw["add43"], add44, rw["v3"] + add44]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, a_vals, 0.38, color=GOOD, label=f"{_nm(m, ex['truth'])} (truth)")
    ax.bar(x + 0.2, d_vals, 0.38, color=BAD, label=_nm(m, ex["rival"]))
    for xi, a, d in zip(x, a_vals, d_vals):
        ax.text(xi - 0.2, a + (0.02 if a >= 0 else -0.05), f"{a:+.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, d + (0.02 if d >= 0 else -0.05), f"{d:+.2f}", ha="center", fontsize=8)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(x, labels, fontsize=9)
    ax.legend(fontsize=9)
    ra, rd = ex["rows"][ex["truth"]], ex["rows"][ex["rival"]]
    ax.set_title(textwrap.fill(f"V4.3 gave de Jong +{rd['add43']:.2f} (his gate open, Aké's closed). V4.4: raw clues Aké {ra['clue44_raw']:+.2f}, de Jong {rd['clue44_raw']:+.2f} → "
                               f"centred {ra['clue44_centred']:+.2f} / {rd['clue44_centred']:+.2f}; and the one gate is closed, so nothing is added.", 80), fontsize=9)
    fig.suptitle("Worked example: the Aké vs de Jong case under V4.3 and V4.4 (log scores; higher wins)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, out_dir, "6_worked_example_ake.png", dpi=120)


def make_all(out, S, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [plot_bars(S, out_dir), plot_time_away(S, out_dir), plot_scenarios(S, out_dir), plot_examples(out, S, out_dir / "4_top3_scenario_examples.png"),
             plot_tuning(out, out_dir), plot_ake(out, out_dir)]
    return [p for p in paths if p is not None]

"""Plots for V4.5 (reid/plots/v4_5/)."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

from ..plots import BAD, GOOD, INK, INK_2, SURFACE, draw_pitch
from ..v2.model import reach_radius
from ..v3.evaluate import slot_by_shirt
from ..v3.model import predicted_point, v3_log_score
from ..v44.model import score_logs44
from .model import departure_groups, group_bonus, slot_xy

COLOR = {"random": "#9a9893", "last_seen": "#2a78d6", "v3": "#6250d6", "v44": "#eda100", "a_group": "#1baf7a", "a_mem": "#0f8b8d",
         "a_tslot": "#b5651d", "a_gk": "#7b2cbf", "v45": "#c2255c"}
NAME = {"random": "Random", "last_seen": "Last\nseen", "v3": "V3", "v44": "V4.4", "a_group": "+ left\ntogether", "a_mem": "+ departure\nmemory",
        "a_tslot": "+ tighter\nempty slot", "a_gk": "+ goalkeeper\nrule", "v45": "V4.5\n(all four)"}
ADD_KEYS = ("a_group", "a_mem", "a_tslot", "a_gk")


def _save(fig, out: Path, name: str, dpi=140) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p


def _nm(m, s):
    if s is None:
        return "nobody"
    parts = m.slots[s].name.split()
    last = " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].islower() else parts[-1]
    return f"{last} ({m.slots[s].jersey})"


def plot_bars(S, out: Path) -> Path:
    keys = ("v3", "v44") + ADD_KEYS + ("v45",)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), sharey=True)
    for ax, part in zip(axes, ("test", "validation")):
        a = S[part]["all"]
        vals = [a[k]["top1"] for k in keys]
        lo = [a[k]["top1"] - a[k]["ci"][0] for k in keys]
        hi = [a[k]["ci"][1] - a[k]["top1"] for k in keys]
        bars = ax.bar(range(len(keys)), vals, 0.66, color=[COLOR[k] for k in keys], yerr=[lo, hi], capsize=4, ecolor=INK_2)
        for bb, v, k in zip(bars, vals, keys):
            ax.text(bb.get_x() + bb.get_width() / 2, a[k]["ci"][1] + 0.5, f"{v:.1f}", ha="center", fontsize=10, fontweight="bold" if k in ("v44", "v45") else None)
        ax.set_xticks(range(len(keys)), [NAME[k] for k in keys], fontsize=9)
        ax.set_title(f"{part} part (n = {S[part]['events']}); bars = 95 % bootstrap CI", fontsize=10)
        ax.set_ylim(70, 100)
    axes[0].set_ylabel("top-1 accuracy (%)")
    fig.suptitle("V4.5 and each addition on top of V4.4", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, "1_bars_with_ci.png")


def plot_time_away(S, out: Path) -> Path:
    keys = ("v3", "v44") + ADD_KEYS + ("v45",)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, part in zip(axes, ("test", "validation")):
        b = S[part]["by_time_away"]
        names = list(b)
        x = np.arange(len(names))
        for k in keys:
            ax.plot(x, [b[n][k] for n in names], marker="o", lw=2.8 if k in ("v44", "v45") else 1.3, alpha=1 if k in ("v3", "v44", "v45") else 0.7,
                    color=COLOR[k], label=NAME[k].replace("\n", " "))
        for xi, n in zip(x, names):
            ax.text(xi, 32, f"n={b[n]['n']}", ha="center", fontsize=8, color=INK_2)
        ax.set_xticks(x, names)
        ax.set_title(f"{part} part", fontsize=11)
        ax.set_xlabel("time away of the true player")
        ax.set_ylim(30, 102)
    axes[0].set_ylabel("top-1 (%)")
    axes[0].legend(loc="lower left", fontsize=8.5, ncol=2)
    fig.suptitle("Accuracy vs time away", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out, "2_accuracy_vs_time_away.png")


def plot_scenarios(S, out: Path) -> Path:
    rows = S["scenarios"]["table"]
    keys = ("v44",) + ADD_KEYS + ("v45",)
    fig, ax = plt.subplots(figsize=(15, 7.5))
    y = np.arange(len(rows))
    h = 0.13
    for i, k in enumerate(keys):
        ax.barh(y + (i - 2.5) * h, [r[k]["acc"] for r in rows], h * 0.92, color=COLOR[k], label=NAME[k].replace("\n", " "))
    for yi, r in zip(y, rows):
        ax.text(101, yi, f"V4.5 vs V4.4: +{r['v45']['fixed']} / −{r['v45']['broke']}", va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y, [f"{r['scenario']} (n = {r['n']})" for r in rows], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(50, 118)
    ax.set_xlabel("top-1 in this scenario (%)")
    ax.legend(fontsize=9, loc="lower left")
    fig.suptitle("Failure scenarios (test): V4.4 vs each addition vs V4.5 (+fixed / −broke vs V4.4 on the right)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out, "3_failure_scenarios.png")


def plot_chained(out, S, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for k in ("v44", "v45"):
        lg = out["chained"][k]
        res = sorted(lg.results, key=lambda r: (r.event.frame, r.event.track))
        t = np.array([r.event.t for r in res]) / 60
        ok = np.array([r.correct for r in res], dtype=float)
        w = 50
        roll = np.convolve(ok, np.ones(w) / w, mode="valid") * 100
        c = S["chained"][k]
        axes[0].plot(t[w - 1:], roll, color=COLOR[k], lw=2.2, label=f"{NAME[k].splitlines()[0]}: {c['top1']} % (CI {c['ci'][0]}–{c['ci'][1]})")
        nm = np.array(lg.naming, dtype=float)
        axes[1].plot(nm[:, 0] / 60, 100 * nm[:, 2] / np.maximum(nm[:, 1], 1), color=COLOR[k], lw=1.6,
                     label=f"{NAME[k].splitlines()[0]}: mean {c['misnamed_on_screen_mean_pct']} %")
    axes[0].set_title("Chained top-1, rolling over 50 re-entries", fontsize=10)
    axes[0].set_ylabel("%")
    axes[0].set_xlabel("minutes since kick-off of the half (test part)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=9)
    axes[1].set_title("Share of on-screen players with a wrong name", fontsize=10)
    axes[1].set_xlabel("minutes since kick-off of the half (test part)")
    axes[1].set_ylim(0, 100)
    axes[1].legend(fontsize=9)
    fig.suptitle("Chained mode: the system keeps its own names (test part)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, path.parent, path.name)


def plot_tuning(out, path: Path) -> Path:
    rows = out["rows"]
    spec = (("group", "c_group", "1. left together"), ("mem", "c_mem", "2. departure memory"), ("tslot", "c_tslot", "3. tighter empty slot"),
            ("gk", "c_gk", "4. goalkeeper rule"))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, (name, wk, title) in zip(axes, spec):
        rs = [r for r in rows if r["addition"] == name]
        ws = sorted({r[wk] for r in rs})
        best = [100 * max(r["top1"] for r in rs if r[wk] == w) for w in ws]
        ax.plot(range(len(ws)), best, marker="o", color=INK, lw=2)
        ch = out["chosen"][name]
        ax.axvline(ws.index(ch[wk]), color=BAD, ls="--", lw=1.2)
        ax.set_xticks(range(len(ws)), [str(w) for w in ws])
        ax.set_xlabel(f"weight {wk} (best over its other settings)")
        ax.set_title(f"{title}\nchosen: {wk} = {ch[wk]}", fontsize=10)
    axes[0].set_ylabel("validation top-1 (%)")
    fig.suptitle("Validation tuning, one addition at a time on top of V4.4 (dashed = chosen)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return _save(fig, path.parent, path.name)


# --------------------------------------------------------------------------- worked examples


def _pitch(ax, out, ev, part):
    m = out["m"]
    draw_pitch(ax)
    if m.camera_triangle is not None:
        ax.add_patch(Polygon(m.camera_triangle[ev.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
    for p, px, py in ev.partners:
        ax.scatter(px, py, s=50, c="#2a78d6" if m.slots[p].team == "home" else "#eb6834", edgecolors=SURFACE, zorder=4)
        ax.annotate(str(m.slots[p].jersey), (px, py), xytext=(3, 3), textcoords="offset points", fontsize=7, color=INK_2)
    ax.set_xlim(-56, 56)
    ax.set_ylim(-37, 37)


def _cand(ax, out, ev, c, col, label=True):
    p3, m = out["p3"], out["m"]
    if c.exit_xy is None:
        return
    ax.scatter(*c.exit_xy, s=55, marker="s", c=col, edgecolors=SURFACE, zorder=5)
    q = predicted_point(c, ev.t, p3)
    ax.add_patch(Circle(q, reach_radius(c.time_away(ev.t), p3.v2()), fill=False, ec=col, lw=1, alpha=0.5))
    if label:
        ax.annotate(f"{_nm(m, c.slot)} ({c.time_away(ev.t):.0f}s)", c.exit_xy, xytext=(4, -10), textcoords="offset points", fontsize=8, color=col)


def numbers_text(out, ev, slots, name, rows_label) -> list[str]:
    """V3 -> V4.4 -> + addition -> total, for the shown candidates."""
    part, p3 = out["test"], out["p3"]
    from .evaluate import v44_settings

    _, sp44, _, _ = v44_settings()
    l44 = score_logs44(ev, part.models, p3, getattr(ev, "info", None), sp44)
    terms = (getattr(ev, "terms45", None) or {}).get(name, {})
    lines = []
    for s in slots:
        c = next(c for c in ev.candidates if c.slot == s)
        v3 = v3_log_score(c, ev, part.models, p3)
        t = terms.get(s, 0.0)
        lines.append(f"{rows_label(s)}: V3 {v3:+.2f}, partners {l44[s] - v3:+.2f} → V4.4 {l44[s]:+.2f}; {name} {t:+.2f} → total {l44[s] + t:+.2f}")
    return lines


def _by(out, k):
    return {r.event.track: r for r in out["test"].results[k]}


def find_fixed(out, k, prefer=None):
    b44, bk = _by(out, "v44"), _by(out, k)
    tags = out["S"]["scenarios"]["tags"]
    fixed = sorted((t for t in bk if bk[t].correct and not b44[t].correct), key=lambda t: (bk[t].event.frame, t))
    if prefer:
        pref = [t for t in fixed if any(p in tags.get(t, []) for p in prefer)]
        fixed = pref + [t for t in fixed if t not in pref]
    return fixed


def example_group(out, ax):
    m = out["m"]
    b44, bk = _by(out, "v44"), _by(out, "a_group")
    add = out["configs"]["a_group"]
    fixed = find_fixed(out, "a_group")
    if not fixed:
        ax.axis("off")
        ax.text(0.5, 0.5, "Left together: no test group entry where it changed V4.4's answer.", ha="center", fontsize=11, transform=ax.transAxes)
        return "Left together: no test event changed."
    r = bk[fixed[0]]
    ev = r.event
    members = [x for x in out["test"].results["a_group"] if x.event.frame == ev.frame and x.event.team == ev.team]
    _pitch(ax, out, ev, out["test"])
    groups = departure_groups(ev.candidates, add.lt_dt, add.lt_d)
    by = {c.slot: c for c in ev.candidates}
    lines = []
    for x in members:
        o = b44[x.event.track]
        ax.scatter(*x.event.entry_xy, s=200, marker="*", c=GOOD if x.correct else BAD, edgecolors=SURFACE, zorder=6)
        _cand(ax, out, ev, by[x.truth], GOOD)
        lines.append(f"newcomer (truth {_nm(m, x.truth)}): V4.4 said {_nm(m, o.guess)}, with the bonus {_nm(m, x.guess)} {'✓' if x.correct else '✗'}")
    for g in groups:
        pts = [by[s].exit_xy for s in g]
        for i, a in enumerate(pts):
            for b in pts[i + 1:]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=GOOD, lw=2, alpha=0.6)
    names44 = [b44[x.event.track].guess for x in members]
    names45 = [x.guess for x in members]
    B44, B45 = group_bonus(names44, by, groups, add.lt_dt, add.lt_d), group_bonus(names45, by, groups, add.lt_dt, add.lt_d)
    lines.append(f"Departure groups among the candidates (left within {add.lt_dt:g} s and {add.lt_d:g} m): " +
                 "; ".join("{" + ", ".join(_nm(m, s) for s in sorted(g)) + "}" for g in groups))
    lines.append(f"Bonus B: V4.4's names {B44:.2f}, new names {B45:.2f}; weight {add.c_group:g} → +{add.c_group * (B45 - B44):.2f} in log score for the new names.")
    ax.set_title(f"1. Left together: {len(members)} {ev.team} players enter at {ev.t / 60:.1f} min (green lines = left together)", fontsize=10)
    ax.text(0, -39, "\n".join(textwrap.fill(s, 110) for s in lines), ha="center", va="top", fontsize=8, color=INK_2)
    return lines


def example_score(out, ax, k, name, title, prefer=None, draw_extra=None):
    m = out["m"]
    b44, bk = _by(out, "v44"), _by(out, k)
    fixed = find_fixed(out, k, prefer)
    if not fixed and k == "a_tslot":
        return example_tslot_off(out, ax, title)
    if not fixed:
        ax.axis("off")
        ax.text(0.5, 0.5, f"{title}: no test event where it changed V4.4's answer.", ha="center", fontsize=11, transform=ax.transAxes)
        return [f"{title}: no test event changed."]
    r = bk[fixed[0]]
    ev, o = r.event, b44[fixed[0]]
    _pitch(ax, out, ev, out["test"])
    by = {c.slot: c for c in ev.candidates}
    _cand(ax, out, ev, by[r.truth], GOOD)
    _cand(ax, out, ev, by[o.guess], BAD)
    if draw_extra:
        draw_extra(ax, ev, r, o)
    ax.scatter(*ev.entry_xy, s=230, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
    lines = numbers_text(out, ev, [r.truth, o.guess], name, lambda s: _nm(m, s))
    lines.insert(0, f"Truth {_nm(m, r.truth)}; V4.4 said {_nm(m, o.guess)} ✗; with {title.lower()} → {_nm(m, r.guess)} ✓.")
    ax.set_title(f"{title}: {ev.team} re-entry at {ev.t / 60:.1f} min", fontsize=10)
    ax.text(0, -39, "\n".join(textwrap.fill(s, 110) for s in lines), ha="center", va="top", fontsize=8, color=INK_2)
    return lines


def example_tslot_off(out, ax, title):
    """Validation chose weight 0: show what the clue WOULD say on a long absence V4.4 gets wrong."""
    from .model import tslot_clue

    m, add = out["m"], out["configs"]["v45"]
    ch = out["chosen"]["tslot"]
    b44 = _by(out, "v44")
    tags = out["S"]["scenarios"]["tags"]
    pool = sorted((t for t in b44 if not b44[t].correct and b44[t].group_size == 1 and "long absence, many in reach" in tags.get(t, [])),
                  key=lambda t: (b44[t].event.frame, t))
    r = b44[pool[0]]
    out["_used"] = {r.event.track}
    ev = r.event
    _pitch(ax, out, ev, out["test"])
    by = {c.slot: c for c in ev.candidates}
    _cand(ax, out, ev, by[r.truth], GOOD)
    _cand(ax, out, ev, by[r.guess], BAD)
    sm = out["test"].sm
    clue, has = tslot_clue(ev, out["test"].ctx, ch["tslot_spread"], ch["tslot_min_away"])
    lines = [f"Validation chose weight 0 for this addition, so it decided nothing on the test. What it would say here (spread {ch['tslot_spread']:g} m, "
             f"only candidates away > {ch['tslot_min_away']:g} s whose slot is empty):"]
    for s, col in ((r.truth, GOOD), (r.guess, BAD)):
        P = slot_xy(by[s], ev, sm)
        if P is not None:
            ax.scatter(*P, s=160, marker="D", c=col, edgecolors=SURFACE, zorder=6)
            ax.add_patch(Circle(P, ch["tslot_spread"], fill=False, ec=col, lw=1.5, ls=":"))
        d = math.hypot(ev.entry_xy[0] - P[0], ev.entry_xy[1] - P[1]) if P is not None else float("nan")
        lines.append(f"{_nm(m, s)}: slot {d:.0f} m from the entry; " + (f"clue {clue[s]:+.1f}" if s in has else "no clue (slot taken or not away long enough)"))
    ax.scatter(*ev.entry_xy, s=230, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
    lines.insert(0, f"Truth {_nm(m, r.truth)}; V4.4 said {_nm(m, r.guess)} ✗.")
    ax.set_title(f"{title}: a long absence at {ev.t / 60:.1f} min (switched off by validation)", fontsize=10)
    ax.text(0, -39, "\n".join(textwrap.fill(s, 110) for s in lines), ha="center", va="top", fontsize=8, color=INK_2)
    return lines


def _draw_memory(out):
    def f(ax, ev, r, o):
        on = {p: (x, y) for p, x, y in ev.partners}
        for s, col in ((r.truth, GOOD), (o.guess, BAD)):
            for p, _ in (ev.memory.get(s) or ()):
                if p in on:
                    ax.plot([on[p][0], ev.entry_xy[0]], [on[p][1], ev.entry_xy[1]], color=col, lw=1.6, ls="--", alpha=0.8)
    return f


def _draw_slot(out):
    def f(ax, ev, r, o):
        sm = out["test"].sm
        for s, col in ((r.truth, GOOD), (o.guess, BAD)):
            c = next(c for c in ev.candidates if c.slot == s)
            P = slot_xy(c, ev, sm)
            if P is not None:
                ax.scatter(*P, s=160, marker="D", c=col, edgecolors=SURFACE, zorder=6)
                ax.add_patch(Circle(P, out["configs"]["a_tslot"].tslot_spread, fill=False, ec=col, lw=1.5, ls=":"))
    return f


def _draw_gk(out):
    def f(ax, ev, r, o):
        for s, box in out["test"].gka.box.items():
            x0, x1, y0, y1 = box
            mg = out["configs"]["a_gk"].gk_margin
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#7b2cbf", lw=1.8))
            ax.add_patch(Rectangle((x0 - mg, y0 - mg), x1 - x0 + 2 * mg, y1 - y0 + 2 * mg, fill=False, ec="#7b2cbf", lw=1, ls=":"))
            ax.annotate(f"area of {_nm(out['m'], s)}", (x0, y1 + 1), fontsize=7.5, color="#7b2cbf")
    return f


def mendy_case(out):
    """The REPORT_V4_4 case: goalkeeper E. Mendy (away 118 s) wrongly beat Cissé."""
    m = out["m"]
    try:
        mendy, cisse = slot_by_shirt(m, "home", 16), slot_by_shirt(m, "home", 4)
    except Exception:
        return None
    for part in ("test", "val"):
        R = out[part].results
        b44 = {r.event.track: r for r in R["v44"]}
        for r in R["a_gk"]:
            o = b44[r.event.track]
            if r.truth == cisse and o.guess == mendy:
                return part, r, o
    return None


def example_gk(out, ax):
    m = out["m"]
    mc = mendy_case(out)
    if mc is None:
        return example_score(out, ax, "a_gk", "gk", "4. Goalkeeper rule", draw_extra=_draw_gk(out))
    part, r, o = mc
    ev = r.event
    _pitch(ax, out, ev, out[part])
    by = {c.slot: c for c in ev.candidates}
    _cand(ax, out, ev, by[r.truth], GOOD)
    _cand(ax, out, ev, by[o.guess], BAD)
    _draw_gk(out)(ax, ev, r, o)
    ax.scatter(*ev.entry_xy, s=230, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
    saved = out["test"]
    out["test"] = out[part]
    lines = numbers_text(out, ev, [r.truth, o.guess], "gk", lambda s: _nm(m, s))
    out["test"] = saved
    lines.insert(0, f"Truth {_nm(m, r.truth)}; V4.4 said {_nm(m, o.guess)} ✗ (away {by[o.guess].time_away(ev.t):.0f} s); with the goalkeeper rule → "
                    f"{_nm(m, r.guess)} {'✓' if r.correct else '✗'}. ({part} part)")
    ax.set_title(f"4. Goalkeeper rule: the E. Mendy vs Cissé case, {ev.t / 60:.1f} min", fontsize=10)
    ax.text(0, -39, "\n".join(textwrap.fill(s, 110) for s in lines), ha="center", va="top", fontsize=8, color=INK_2)
    return lines


def example_wrong(out, ax, used=()):
    m = out["m"]
    b45 = _by(out, "v45")
    tags = out["S"]["scenarios"]["tags"]
    wrong = sorted((t for t in b45 if not b45[t].correct and t not in used and "long absence, many in reach" in tags.get(t, []) and b45[t].group_size == 1),
                   key=lambda t: (b45[t].event.frame, t))
    if not wrong:
        wrong = sorted((t for t in b45 if not b45[t].correct and b45[t].group_size == 1), key=lambda t: (b45[t].event.frame, t))
    r = b45[wrong[0]]
    ev = r.event
    _pitch(ax, out, ev, out["test"])
    by = {c.slot: c for c in ev.candidates}
    _cand(ax, out, ev, by[r.truth], GOOD)
    _cand(ax, out, ev, by[r.guess], BAD)
    ax.scatter(*ev.entry_xy, s=230, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
    tc, gc = by[r.truth], by[r.guess]
    reason = (f"Truth {_nm(m, r.truth)} away {tc.time_away(ev.t):.0f} s, guess {_nm(m, r.guess)} away {gc.time_away(ev.t):.0f} s; both could have reached the "
              f"entry and no addition separates them: one frame is not enough, the next seconds would tell. Tags: {', '.join(tags.get(r.event.track, []))}.")
    ax.set_title(f"5. Still wrong in V4.5: {ev.team} re-entry at {ev.t / 60:.1f} min", fontsize=10)
    ax.text(0, -39, textwrap.fill(reason, 110), ha="center", va="top", fontsize=8, color=INK_2)
    return [reason]


def plot_examples(out, S, path: Path) -> tuple[Path, dict]:
    out["S"] = S
    fig, axes = plt.subplots(3, 2, figsize=(16, 21))
    ax = axes.ravel()
    texts = {"group": example_group(out, ax[0]),
             "mem": example_score(out, ax[1], "a_mem", "mem", "2. Departure memory", ("neighbour pair", "same spot"), _draw_memory(out)),
             "tslot": example_score(out, ax[2], "a_tslot", "tslot", "3. Tighter empty slot", ("long absence, many in reach",), _draw_slot(out)),
             "gk": example_gk(out, ax[3]),
             "wrong": example_wrong(out, ax[4], out.get("_used", set()))}
    ax[5].axis("off")
    ax[5].text(0.02, 0.95, "How to read the pictures\n\n★ = where the player came back in\n■ = exit points (green = truth, red = V4.4's wrong guess)\n"
               "○ = how far each could have got\ndots = players on screen (blue Senegal, orange Netherlands)\n\n2: dashed lines = remembered players\n   who are near the entry now\n"
               "3: ◆ = role slot, dotted circle = its spread\n4: purple box = goalkeeper's area, dotted = + margin", va="top", fontsize=11, transform=ax[5].transAxes)
    fig.suptitle("V4.5 worked examples (test part unless noted)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=7)
    return _save(fig, path.parent, path.name, dpi=100), texts


def make_all(out, S, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ps = [plot_bars(S, out_dir), plot_time_away(S, out_dir), plot_scenarios(S, out_dir), plot_chained(out, S, out_dir / "4_chained.png"),
          plot_tuning(out, out_dir / "5_validation_tuning.png")]
    p, texts = plot_examples(out, S, out_dir / "6_worked_examples.png")
    S["worked_examples"] = texts
    return ps + [p]

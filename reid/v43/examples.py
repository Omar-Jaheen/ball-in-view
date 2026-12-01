"""V4.3 worked examples: every number, step by step, plus pitch pictures."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

from ..plots import BAD, GOOD, INK, INK_2, SURFACE, draw_pitch
from ..v3.model import distance_v3, v3_log_score
from ..v41.core import GATE_S, gated_u
from .clue import BOX_X, BOX_Y, CROWD_RADIUS, clue43, crowd_count, in_box


def _nm(m, s):
    parts = m.slots[s].name.split()
    last = " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].islower() else parts[-1]
    return f"{last} ({m.slots[s].jersey})"


def find_examples(out) -> list[tuple[str, int]]:
    m = out["m"]
    R = out["test"].results
    slot = lambda team, j: next(s.slot for s in m.slots if s.team == team and s.jersey == j)  # noqa: E731
    blind, dejong, bergwijn, diallo = slot("away", 17), slot("away", 21), slot("away", 7), slot("home", 22)
    by = {k: {r.event.track: r for r in R[k]} for k in ("v3", "v42", "v43")}
    ex = []
    r = next((r for r in R["v42"] if r.truth == blind and r.guess == bergwijn), None)
    if r:
        ex.append(("Crowded box: Blind vs Bergwijn (V4.2 wrong)", r.event.track))
    cands = [r for r in R["v43"] if r.truth in (blind, dejong) and {blind, dejong} <= {c.slot for c in r.event.candidates}
             and not r.decided and getattr(r.event, "info", None) is not None and any("order" in v for v in r.event.info.voters)]
    pick = next((r for r in cands if by["v42"][r.event.track].guess in (blind, dejong) and not by["v42"][r.event.track].correct), None) or (cands[0] if cands else None)
    if pick:
        ex.append(("Blind vs de Jong: the order check", pick.event.track))
    r = next((r for r in R["v3"] if r.event.frame == 76193 and r.truth == diallo), None)
    if r:
        ex.append(("Diallo vs Sarr: who votes now", r.event.track))
    tr_used = {t for _, t in ex}
    r = next((r for r in sorted(R["v43"], key=lambda r: (r.event.frame, r.event.track))
              if not r.correct and by["v3"][r.event.track].correct and not r.decided and r.group_size == 1 and r.event.track not in tr_used
              and next(c for c in r.event.candidates if c.slot == r.truth).time_away(r.event.t) < GATE_S), None)
    if r:
        ex.append(("V4.3 still wrong (truth just left)", r.event.track))
    return ex


def explain(out, label, track):
    m, part, p3 = out["m"], out["test"], out["p3"]
    R = part.results
    rv = {k: next(r for r in R[k] if r.event.track == track) for k in ("v3", "v42", "v43")}
    ev = rv["v3"].event
    truth = rv["v3"].truth
    rival = next((rv[k].guess for k in ("v43", "v42", "v3") if rv[k].guess != truth), None)
    if rival is None:
        rival = max((c for c in ev.candidates if c.slot != truth), key=lambda c: v3_log_score(c, ev, part.models, p3)).slot
    show = [truth, rival]
    cand = {c.slot: c for c in ev.candidates}
    b = out["chosen"]["v43"]
    cfg = b["_cfg"]
    cm = part.cms[(cfg.company.grid, cfg.company.radius)]
    info = clue43(ev, part.st, cm, cfg)
    n15 = crowd_count(ev)
    L = [f"### {label}", "",
         f"Test part, minute {ev.t / 60:.1f} of the video. Truth **{_nm(m, truth)}**; {len(ev.candidates)} candidates; {len(ev.partners)} players on screen.", "",
         "| | V3 | V4.2 | V4.3 |", "| --- | --- | --- | --- |",
         "| guess | " + " | ".join(f"{_nm(m, rv[k].guess)} {'✔' if rv[k].correct else '✘'}" for k in ("v3", "v42", "v43")) + " |", "",
         "**1. V3's score**", "", "| candidate | away s | distance to predicted spot m | V3 log score |", "| --- | ---: | ---: | ---: |"]
    for s in show:
        c = cand[s]
        L.append(f"| {_nm(m, s)}{' ✔' if s == truth else ''} | {c.time_away(ev.t):.1f} | {distance_v3(c, ev.entry_xy, ev.t, p3):.1f} | {v3_log_score(c, ev, part.models, p3):+.2f} |")
    L += ["", f"**2. Crowd check:** entry {'inside' if in_box(*ev.entry_xy) else 'outside'} a penalty area; {n15} on-screen players within 15 m "
              f"(crowded if in the box or ≥ {cfg.crowd_n:g}). → {'CROWDED: factor ' + format(cfg.crowd_factor, 'g') if info.crowded else 'not crowded: factor 1'}.", ""]
    L += ["**3. Structural voters** (each candidate's own partners on screen within " + f"{cfg.dist:g} m of the entry)", ""]
    for s in show:
        p = part.st.partners[s]
        L.append(f"- {_nm(m, s)}'s structural partners: flank {', '.join(_nm(m, x) for x in p['flank']) or '–'}; line {', '.join(_nm(m, x) for x in p['line']) or '–'}; "
                 f"opponents {', '.join(_nm(m, x) for x in p['opponents']) or '–'}.")
    L += ["", "| candidate | voter | dist m | weight | company lift (log) | order vote | vote = a·company + b·order |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for s in show:
        rows = [r for r in info.voters if r["cand"] == s]
        if not rows:
            L.append(f"| {_nm(m, s)} | (no structural partner on screen → neutral) | | | | | |")
        for r in rows:
            comp = f"{r['lift']:.2f} ({r['company']:+.2f})" if "company" in r else "–"
            order = f"{r['order']:+.2f}" if "order" in r else "–"
            L.append(f"| {_nm(m, s)} | {_nm(m, r['voter'])} | {r['d']:.0f} | {r['w']:.2f} | {comp} | {order} | {r['vote']:+.2f} |")
    L += ["", f"**4. Agreement:** the 3 nearest structural voters point at {', '.join('–' if p is None else _nm(m, p) for p in info.points) or '–'} → factor **{info.agree:g}**.", "",
          f"**5. Final score** = V3 + u(t) × agreement × crowd × clue (a = {cfg.a:g}, b = {cfg.b:g}, u_max {b['u_max']:g}, u_half {b['u_half']:g} s)", "",
          "| candidate | clue | u | added | final |", "| --- | ---: | ---: | ---: | ---: |"]
    for s in show:
        c = cand[s]
        u = gated_u(c.time_away(ev.t), b["u_max"], b["u_half"])
        add = u * info.agree * info.clue.get(s, 0.0)
        L.append(f"| {_nm(m, s)} | {info.clue.get(s, 0.0):+.2f} | {u:.2f}{' (gate closed)' if c.time_away(ev.t) < GATE_S else ''} | {add:+.2f} | {v3_log_score(c, ev, part.models, p3) + add:+.2f} |")
    L += ["", f"→ V4.3 says **{_nm(m, rv['v43'].guess)}** ({'right' if rv['v43'].correct else 'wrong'}){' (quick match)' if rv['v43'].decided else ''}.", ""]
    return "\n".join(L), (ev, truth, rival, info, rv, cfg)


def draw(out, items, path: Path) -> Path:
    m = out["m"]
    n = len(items)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(15, 6.6 * ((n + 1) // 2)))
    axes = np.atleast_1d(axes).ravel()
    for ax, (label, (ev, truth, rival, info, rv, cfg)) in zip(axes, items):
        draw_pitch(ax)
        for sx in (-1, 1):
            ax.add_patch(Rectangle((sx * BOX_X if sx > 0 else -52.5, -BOX_Y), 16.5, 2 * BOX_Y, fc="#d03b3b", alpha=0.05, ec="none"))
        if m.camera_triangle is not None:
            ax.add_patch(Polygon(m.camera_triangle[ev.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
        ax.add_patch(Circle(ev.entry_xy, CROWD_RADIUS, fill=False, ec=BAD if info.crowded else INK_2, ls=":", lw=1.2, zorder=2))
        for p, px, py in ev.partners:
            ax.scatter(px, py, s=55, c="#2a78d6" if m.slots[p].team == "home" else "#eb6834", edgecolors=SURFACE, zorder=4)
            ax.annotate(str(m.slots[p].jersey), (px, py), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
        pos = {p: (px, py) for p, px, py in ev.partners}
        for r in info.voters:
            if r["cand"] not in (truth, rival):
                continue
            px, py = pos[r["voter"]]
            col = GOOD if r["cand"] == truth else BAD
            ax.annotate("", ev.entry_xy, (px, py), arrowprops=dict(arrowstyle="->", color=col, lw=0.8 + 4 * r["w"], alpha=0.6), zorder=3)
            ax.text((px + ev.entry_xy[0]) / 2, (py + ev.entry_xy[1]) / 2, f"{r['vote']:+.1f}", fontsize=7, color=col)
        for c in ev.candidates:
            if c.exit_xy is None:
                continue
            colr = GOOD if c.slot == truth else (BAD if c.slot == rival else INK_2)
            ax.scatter(*c.exit_xy, s=55 if c.slot in (truth, rival) else 18, marker="s", c=colr, edgecolors=SURFACE, zorder=5)
            if c.slot in (truth, rival):
                ax.annotate(f"{_nm(m, c.slot)} ({c.time_away(ev.t):.0f}s)", c.exit_xy, xytext=(4, -10), textcoords="offset points", fontsize=8, color=colr)
        ax.scatter(*ev.entry_xy, s=230, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
        ax.set_xlim(-56, 56)
        ax.set_ylim(-37, 37)
        r4 = rv["v43"]
        ax.set_title(f"{label}\nV4.3 says {_nm(m, r4.guess)} ({'right' if r4.correct else 'wrong'}); agreement {info.agree:g}; "
                     f"{'crowded (factor ' + format(cfg.crowd_factor, 'g') + ')' if info.crowded else 'not crowded'}", fontsize=9.5)
        ax.text(0, -39, textwrap.fill("Arrows = structural voters (green = vote for the truth, red = for the rival; number = vote; thickness = weight). "
                                      "Dotted circle = 15 m crowd zone; shaded = penalty areas.", 95), ha="center", va="top", fontsize=8, color=INK_2)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("V4.3 worked examples (test part). Star = entry; squares = exit points (green = truth, red = rival)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=5)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def write_examples(out, md_path: Path, plots_dir: Path) -> Path:
    plots_dir.mkdir(parents=True, exist_ok=True)
    parts, items = [], []
    for label, tr in find_examples(out):
        text, data = explain(out, label, tr)
        parts.append(text)
        items.append((label, data))
    md_path.write_text("# V4.3 worked examples (test part)\n\n" + "\n".join(parts), encoding="utf-8")
    return draw(out, items, plots_dir / "7_worked_examples.png")

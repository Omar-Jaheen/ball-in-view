"""Worked examples for REPORT_V4_1_2.md: every number, step by step, plus a pitch picture."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from ..plots import BAD, GOOD, INK, INK_2, SURFACE, draw_pitch
from ..v3.model import distance_v3, v3_log_score
from ..v42.company import clue42
from .clue import clue41
from .core import gated_u, nearest


def _nm(m, s):
    parts = m.slots[s].name.split()
    last = " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].islower() else parts[-1]
    return f"{last} ({m.slots[s].jersey})"


def find_examples(out) -> list[tuple[str, int]]:
    """(label, track) on the test part."""
    m = out["m"]
    R = out["test"].results
    slot = lambda team, j: next(s.slot for s in m.slots if s.team == team and s.jersey == j)  # noqa: E731
    diallo = slot("home", 22)
    ex = []
    for frame, label in ((76193, "Diallo vs Sarr (Diallo away 24 s)"), (60500, "Diallo vs Diatta (Diallo away 3 s)")):
        r = next((r for r in R["v3"] if r.event.frame == frame and r.truth == diallo), None)
        if r is not None:
            ex.append((label, r.event.track))
    b41 = {r.event.track: r for r in R["v41"]}
    for r in sorted(R["v42"], key=lambda r: (r.event.frame, r.event.track)):
        o = b41[r.event.track]
        if r.correct != o.correct and not r.decided and r.group_size == 1 and getattr(r.event, "info", None) is not None and r.event.info.agree > 0:
            ex.append((f"V4.2 {'right' if r.correct else 'wrong'}, V4.1 {'right' if o.correct else 'wrong'}", r.event.track))
            break
    return ex


def explain(out, label: str, track: int):
    m, part, p3 = out["m"], out["test"], out["p3"]
    R = part.results
    rv = {k: next(r for r in R[k] if r.event.track == track) for k in ("v3", "v4", "v41", "v42")}
    ev = rv["v3"].event
    truth = rv["v3"].truth
    rival = next((rv[k].guess for k in ("v41", "v42", "v4", "v3") if rv[k].guess != truth), None)
    if rival is None:  # everyone right: the strongest other candidate by V3
        rival = max((c for c in ev.candidates if c.slot != truth), key=lambda c: v3_log_score(c, ev, part.models, p3)).slot
    show = [truth, rival]
    cand = {c.slot: c for c in ev.candidates}
    L = [f"### {label}", "",
         f"Test part, minute {ev.t / 60:.1f} of the video. A {('Senegal' if ev.team == 'home' else 'Netherlands')} player comes back in; the truth is **{_nm(m, truth)}**. "
         f"{len(ev.candidates)} candidates, {len(ev.partners)} players on screen.", "",
         "| answer | V3 | V4 | V4.1 | V4.2 |", "| --- | --- | --- | --- | --- |",
         "| guess | " + " | ".join(f"{_nm(m, rv[k].guess)} {'✔' if rv[k].correct else '✘'}" for k in ("v3", "v4", "v41", "v42")) + " |", "",
         "**Step 1, V3's score** (closeness to the predicted spot × heatmap^w, in logs):", "",
         "| candidate | away s | distance to predicted spot m | V3 log score |", "| --- | ---: | ---: | ---: |"]
    for s in show:
        c = cand[s]
        L.append(f"| {_nm(m, s)}{' ✔' if s == truth else ''} | {c.time_away(ev.t):.1f} | {distance_v3(c, ev.entry_xy, ev.t, p3):.1f} | {v3_log_score(c, ev, part.models, p3):+.2f} |")
    pics = {}
    for k, fn, g, title in (("v41", lambda e: clue41(e, part.pm, out["c41"]), out["g41"], "V4.1 (partner maps, 5 nearest voters)"),
                            ("v42", lambda e: clue42(e, part.cms[(out["c42"].grid, out["c42"].radius)], out["c42"]), out["g42"], "V4.2 (zone company)")):
        info = fn(ev)
        voters = nearest(ev.partners, ev.entry_xy, k=5, radius=out["c42"].radius if k == "v42" else None)
        L += ["", f"**{title}**", ""]
        if k == "v42":
            cm = part.cms[(out["c42"].grid, out["c42"].radius)]
            z = cm.zone(*ev.entry_xy)
            nx, ny = cm.grid
            L.append(f"Entry zone: column {z // ny + 1} of {nx} (left to right), row {z % ny + 1} of {ny} (bottom to top). Voters = on-screen players within {out['c42'].radius:g} m of the entry, nearest 5.")
            L.append("")
            L.append("| voter | dist m | weight | " + " | ".join(f"{_nm(m, s)}: frames near him (C) / his frames in zone (N) / typical / lift / vote" for s in show) + " | points at |")
            L.append("| --- | ---: | ---: | " + " | ".join("---" for _ in show) + " | --- |")
            for i, (d, p, _, _) in enumerate(voters):
                cells = []
                for s in show:
                    row = next((r for r in info.voters if r["voter"] == p and r["cand"] == s), None)
                    cells.append("–" if row is None else f"{row['C']:.0f} / {row['N']:.0f} / {row['typical']:.2f} / {row['lift']:.2f} / {row['vote']:+.2f}")
                pt = info.points[i] if i < len(info.points) else None
                L.append(f"| {_nm(m, p)} | {d:.0f} | {math.exp(-d / 20) if out['c42'].dist_weight else 1:.2f} | " + " | ".join(cells) + f" | {'–' if pt is None else _nm(m, pt)} |")
        else:
            L.append("| voter | dist m | " + " | ".join(f"{_nm(m, s)}: weight / offset / vote" for s in show) + " | points at |")
            L.append("| --- | ---: | " + " | ".join("---" for _ in show) + " | --- |")
            for i, (d, p, _, _) in enumerate(voters):
                cells = []
                for s in show:
                    row = next((r for r in info.voters if r["voter"] == p and r["cand"] == s), None)
                    cells.append("–" if row is None else f"{row['w']:.2f} / ({row['dx']:+.0f}, {row['dy']:+.0f}) / {row['vote']:+.2f}")
                pt = info.points[i] if i < len(info.points) else None
                L.append(f"| {_nm(m, p)} | {d:.0f} | " + " | ".join(cells) + f" | {'–' if pt is None else _nm(m, pt)} |")
        L += ["", f"Agreement of the 3 nearest voters: {', '.join('–' if p is None else _nm(m, p) for p in info.points)} → factor **{info.agree:g}**.", "",
              "| candidate | clue (log) | u (time gate) | u × agreement × clue | final log score |", "| --- | ---: | ---: | ---: | ---: |"]
        for s in show:
            c = cand[s]
            u = gated_u(c.time_away(ev.t), g.u_max, g.u_half)
            add = u * info.agree * info.clue.get(s, 0.0)
            L.append(f"| {_nm(m, s)} | {info.clue.get(s, 0.0):+.2f} | {u:.3f}{' (gate closed: < 5 s)' if c.time_away(ev.t) < 5 else ''} | {add:+.3f} | {v3_log_score(c, ev, part.models, p3) + add:+.2f} |")
        L += ["", f"→ {title.split(' ')[0]} says **{_nm(m, rv[k].guess)}** ({'right' if rv[k].correct else 'wrong'}){' (decided by the quick match)' if rv[k].decided else ''}.", ""]
        pics[k] = (info, voters)
    return "\n".join(L), (ev, truth, rival, pics, rv)


def draw(out, items, path: Path) -> Path:
    m = out["m"]
    fig, axes = plt.subplots(len(items), 2, figsize=(15, 6.3 * len(items)))
    axes = np.atleast_2d(axes)
    for row, (label, (ev, truth, rival, pics, rv)) in zip(axes, items):
        for ax, k in zip(row, ("v41", "v42")):
            info, voters = pics[k]
            draw_pitch(ax)
            if m.camera_triangle is not None:
                ax.add_patch(Polygon(m.camera_triangle[ev.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
            for i, (d, p, px, py) in enumerate(voters):
                w = max((r["w"] for r in info.voters if r["voter"] == p), default=0.0)
                pt = info.points[i] if i < 3 and i < len(info.points) else None
                col = GOOD if pt == truth else (BAD if pt is not None else INK_2)
                ax.plot([px, ev.entry_xy[0]], [py, ev.entry_xy[1]], color=col, lw=1 + 6 * w, alpha=0.55, zorder=2)
            for p, px, py in ev.partners:
                ax.scatter(px, py, s=55, c="#2a78d6" if m.slots[p].team == "home" else "#eb6834", edgecolors=SURFACE, zorder=4)
                ax.annotate(str(m.slots[p].jersey), (px, py), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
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
            name = "V4.1" if k == "v41" else "V4.2"
            r = rv[k]
            ax.set_title(f"{label}: {name} says {_nm(m, r.guess)} ({'right' if r.correct else 'wrong'})\nagreement factor {info.agree:g}", fontsize=10)
            u_t = gated_u(next(c for c in ev.candidates if c.slot == truth).time_away(ev.t), (out["g41"] if k == "v41" else out["g42"]).u_max, (out["g41"] if k == "v41" else out["g42"]).u_half)
            ax.text(0, -39, textwrap.fill(f"Lines = voters (thickness = weight; green = points at the truth, red = at another candidate, grey = no opinion or not among the 3 nearest). "
                                          f"Time gate for the truth: u = {u_t:.2f}.", 95), ha="center", va="top", fontsize=8, color=INK_2)
    fig.suptitle("Worked examples (test part). Star = entry; squares = exit points (green = truth, red = the rival)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=5)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def write_examples(out, md_path: Path, plots_dir: Path):
    plots_dir.mkdir(parents=True, exist_ok=True)
    parts, items = [], []
    for label, tr in find_examples(out):
        text, data = explain(out, label, tr)
        parts.append(text)
        items.append((label, data))
    md_path.write_text("# V4.1 / V4.2 worked examples (test part)\n\n" + "\n".join(parts), encoding="utf-8")
    return draw(out, items, plots_dir / "6_worked_examples.png")

"""Plots for V5 (reid/plots/v5/). Netherlands players in the pictures where possible."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

from ..plots import BAD, GOOD, INK, INK_2, SURFACE, draw_pitch
from ..v3.model import predicted_point
from .model import HALF_L, HALF_W, zone_partner_table

COLOR = {"random": "#9a9893", "last_seen": "#2a78d6", "v3": "#6250d6", "v44": "#eda100", "gk": "#7b2cbf", "zone": "#0f8b8d", "v5": "#c2255c"}
NAME = {"random": "Random", "last_seen": "Last\nseen", "v3": "V3", "v44": "V4.4", "gk": "+ GK\nfilter", "zone": "+ zone\npartners", "v5": "V5\n(both)"}
ROWS = ("random", "last_seen", "v3", "v44", "gk", "zone", "v5")
NL = "away"  # the Netherlands
TEAM_COL = {"home": "#2a78d6", "away": "#eb6834"}
ZCOL = ["#0f8b8d", "#c2255c", "#7b2cbf"]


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
    last = " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].lower() in ("de", "van", "der", "den") else parts[-1]
    return f"{last} ({m.slots[s].jersey})"


def _clock(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


# --------------------------------------------------------------------------- 1. bars


def plot_bars(S, out: Path) -> Path:
    x = S["test"]["all"]
    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=SURFACE)
    for i, k in enumerate(ROWS):
        v, (lo, hi) = x[k]["top1"], x[k]["ci"]
        ax.bar(i, v, color=COLOR[k], width=0.7)
        ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=5, lw=1.4)
        ax.text(i, hi + 1.2, f"{v:.1f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(ROWS)), [NAME[k] for k in ROWS], fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_ylabel("top-1 accuracy on the test part (%)")
    ax.set_title(f"Test re-entries ({S['test']['events']}): top-1 with 95 % bootstrap confidence intervals", fontsize=12, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "1_bars_with_ci.png")


# --------------------------------------------------------------------------- 2. Blind's zone partners


def blind_zones(out, S, n_zones=3) -> dict:
    m, part = out["m"], out["test"]
    zm, st = part.zm, part.st
    x = next(s.slot for s in m.slots if "Blind" in s.name)
    N = zm.cm.N[:, x]
    zones = [int(z) for z in np.argsort(-N) if (int(z), x) in zm.partners and zm.partners[(int(z), x)]][:n_zones]
    info = {"player": _nm(m, x), "grid": list(zm.grid), "zones": []}
    for z in zones:
        col, row = zm.zone_rc(z)
        info["zones"].append({"zone": z, "col": col, "row": row, "frames": int(N[z]),
                              "partners": [{**r, "name": _nm(m, r["slot"]), "team": m.slots[r["slot"]].team} for r in zone_partner_table(zm, x, z)]})
    # his overall structural partners (the same list everywhere, V4.4), with overall share and lift
    C, Nall = zm.cm.C, zm.cm.N
    overall = []
    for kind in ("flank", "line", "opponents"):
        for p in st.partners[x][kind]:
            share = float(C[:, x, p].sum() / max(Nall[:, x].sum(), 1))
            usual = float((C[:, :, p].sum() - C[:, x, p].sum()) / max(Nall.sum() - Nall[:, p].sum() - Nall[:, x].sum(), 1))
            overall.append({"slot": int(p), "name": _nm(m, p), "kind": kind, "team": m.slots[p].team, "share": round(share, 3),
                            "usual": round(usual, 3), "lift": round(share / usual, 2) if usual > 0 else None})
    info["overall"] = overall
    S["blind_zone_partners"] = info
    return info


def plot_blind(out, S, outdir: Path) -> Path:
    info = blind_zones(out, S)
    zm = out["test"].zm
    nx, ny = zm.grid
    cw, ch = 2 * HALF_L / nx, 2 * HALF_W / ny
    nz = len(info["zones"])
    fig = plt.figure(figsize=(16, 9.5), facecolor=SURFACE)
    gs = fig.add_gridspec(2, nz + 1, height_ratios=[1.0, 1.25], hspace=0.25, wspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    draw_pitch(ax)
    for i in range(1, nx):
        ax.axvline(-HALF_L + i * cw, color="#d8d7d2", lw=0.8, zorder=1)
    for j in range(1, ny):
        ax.axhline(-HALF_W + j * ch, color="#d8d7d2", lw=0.8, zorder=1)
    for i, zz in enumerate(info["zones"]):
        x0, y0 = -HALF_L + (zz["col"] - 1) * cw, -HALF_W + (zz["row"] - 1) * ch
        ax.add_patch(Rectangle((x0, y0), cw, ch, fc=ZCOL[i], alpha=0.25, ec=ZCOL[i], lw=2.5, zorder=2))
        ax.text(x0 + cw / 2, y0 + ch / 2, f"{i + 1}", ha="center", va="center", fontsize=16, fontweight="bold", color=ZCOL[i], zorder=3)
    ax.set_xlim(-56, 56)
    ax.set_ylim(-37, 37)
    ax.set_title(f"{info['player']}: partners per zone (his 3 most common zones, training part only)", fontsize=14, loc="left")

    def bars(axb, rows, title, col):
        rows = [r for r in rows if r.get("lift") is not None]
        y = np.arange(len(rows))[::-1]
        axb.barh(y, [r["lift"] for r in rows], color=[TEAM_COL[r["team"]] for r in rows], height=0.6)
        axb.axvline(1.0, color=INK_2, ls="--", lw=1)
        for yy, r in zip(y, rows):
            axb.text(0.05, yy + 0.42, r["name"], fontsize=10.5, fontweight="bold", va="center")
            axb.text(r["lift"] + 0.05, yy, f"{r['lift']:.2f}× · near him {100 * r['share']:.0f}%\nvs usually {100 * r['usual']:.0f}%", fontsize=9, va="center")
        axb.set_yticks([])
        axb.set_xlim(0, max([r["lift"] for r in rows] + [2.0]) * 1.6)
        axb.set_ylim(-0.7, max(len(rows), 1) - 0.1)
        axb.set_title(title, fontsize=12, color=col, loc="left", fontweight="bold")
        axb.spines[["top", "right", "left"]].set_visible(False)

    for i, zz in enumerate(info["zones"]):
        bars(fig.add_subplot(gs[1, i]), zz["partners"], f"Zone {i + 1}\ncolumn {zz['col']}, row {zz['row']} · {zz['frames']} frames", ZCOL[i])
    bars(fig.add_subplot(gs[1, nz]), info["overall"], "Overall list\n(V4.4, same everywhere)", INK)
    fig.text(0.01, 0.015, textwrap.fill("Bars = lift: how much more often than usual a player is within 20 m of him there. Blue = Senegal, orange = Netherlands. 1× = as often as usual. In V5 only the zone list votes at a re-entry in that zone; "
             "with too little data in a zone, the overall list is used.", 190), fontsize=10, color=INK_2)
    return _save(fig, outdir, "2_blind_zone_partners.png")


# --------------------------------------------------------------------------- 3. scenarios


def plot_scenarios(S, out: Path) -> Path:
    rows = S["scenarios"]["table"]
    fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=SURFACE)
    xs = np.arange(len(rows))
    for j, k in enumerate(("v44", "v5")):
        vals = [r[k]["acc"] for r in rows]
        ax.bar(xs + (j - 0.5) * 0.38, vals, width=0.38, color=COLOR[k], label={"v44": "V4.4", "v5": "V5"}[k])
    for i, r in enumerate(rows):
        ax.text(i + 0.19, r["v5"]["acc"] + 1.5, f"+{r['v5']['fixed']}/−{r['v5']['broke']}", ha="center", fontsize=8.5, color=INK_2)
    ax.set_xticks(xs, [f"{textwrap.fill(r['scenario'], 14)}\n(n={r['n']})" for r in rows], fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("top-1 on the test part (%)")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Failure scenarios: V4.4 vs V5 (labels = re-entries V5 fixed / broke compared with V4.4)", fontsize=12, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "3_failure_scenarios.png")


# --------------------------------------------------------------------------- 4. stable chained metric


def plot_chained(S, out: Path) -> Path:
    c = S["chained"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=SURFACE)
    for ax, key, title in ((axes[0], "top1", "Chained top-1 per 2-minute segment"), (axes[1], "identity", "Identity accuracy per segment\n(% of on-screen player-time with the right name)")):
        for j, k in enumerate(("v44", "v5")):
            seg = c[k]["segments"]
            xs = np.arange(len(seg))
            vals = [np.nan if s[key] is None else 100 * s[key] for s in seg]
            ax.bar(xs + (j - 0.5) * 0.38, vals, width=0.38, color=COLOR[k], label=f"{'V4.4' if k == 'v44' else 'V5'}: mean {c[k][key + '_mean']} % "
                   f"(CI {c[k][key + '_ci'][0]}–{c[k][key + '_ci'][1]})")
        ax.set_xticks(xs, [f"{s + 1}" for s in range(len(xs))])
        ax.set_xlabel("segment (names reset to the truth at the start of each)")
        ax.set_ylim(0, 110)
        ax.set_title(title, fontsize=12, loc="left")
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "4_stable_chained.png")


# --------------------------------------------------------------------------- 5. worked examples


def _probs(r):
    return {s: p for s, p in r.ranking}


def pick_examples(out) -> list:
    part = out["test"]
    R = part.results
    by = {k: {r.event.track: r for r in R[k]} for k in ("v3", "v44", "gk", "zone", "v5")}
    tr = [r.event.track for r in R["v44"]]
    nl = lambda t: by["v44"][t].event.team == NL  # noqa: E731
    ex = []
    zone = [t for t in tr if by["zone"][t].correct and not by["v44"][t].correct and not by["v44"][t].decided and by["v5"][t].correct]
    zone.sort(key=lambda t: (not nl(t), len(by["v44"][t].event.candidates), by["v44"][t].event.t))
    if zone:
        ex.append(("zone", zone[0], "Zone partners decided it right"))
    rem = dict(part.logs["gk"].removed)
    gkx = [t for t in tr if t in rem and by["v44"][t].ranking[0][0] in rem[t] and by["gk"][t].correct]
    gkx.sort(key=lambda t: (not nl(t), by["v44"][t].event.t))
    if gkx:
        ex.append(("gk", gkx[0], "The goalkeeper filter removed a wrong keeper"))
    bad = [t for t in tr if not by["v5"][t].correct and not by["v5"][t].decided and by["v5"][t].group_size == 1]
    bad.sort(key=lambda t: (not nl(t), by["v44"][t].correct, len(by["v5"][t].event.candidates) > 3, by["v5"][t].event.t))  # both wrong first
    if bad:
        ex.append(("wrong", bad[0], "V5 still gets it wrong"))
    return ex


def example_numbers(out, kind, t) -> dict:
    m, part = out["m"], out["test"]
    by = {k: {r.event.track: r for r in part.results[k]} for k in ("v3", "v44", "gk", "zone", "v5")}
    r44, r5 = by["v44"][t], by["v5"][t]
    ev = r44.event
    p44, p5 = _probs(r44), _probs(r5)
    cands = sorted(ev.candidates, key=lambda c: -p5.get(c.slot, p44.get(c.slot, 0)))[:4]
    if not any(c.slot == r44.truth for c in cands):
        cands = cands[:3] + [c for c in ev.candidates if c.slot == r44.truth]
    info5 = getattr(r5.event, "info", None)
    voters = []
    if info5 is not None:
        for v in info5.voters:
            if any(c.slot == v["cand"] for c in cands):
                voters.append({"voter": _nm(m, v["voter"]), "for": _nm(m, v["cand"]), "d": round(v["d"], 1), "lift": round(v["lift"], 2),
                               "share": None if v["share"] is None else round(v["share"], 3), "usual": round(v["usual"], 3), "source": v["source"]})
    t_sim = ev.t - float(out["view"].time_s[0])  # the simulator's clock
    return {"kind": kind, "track": int(t), "clock": _clock(t_sim), "minute": round(t_sim / 60, 1), "team": "Netherlands" if ev.team == NL else "Senegal",
            "truth": _nm(m, r44.truth), "v3": _nm(m, by["v3"][t].ranking[0][0]), "v44": _nm(m, r44.ranking[0][0]), "v5": _nm(m, r5.ranking[0][0]),
            "v44_ok": bool(r44.correct), "v5_ok": bool(r5.correct), "removed": [_nm(m, s) for s in getattr(r5.event, "removed", [])],
            "agree_v44": getattr(getattr(r44.event, "info", None), "agree", None), "agree_v5": getattr(info5, "agree", None),
            "candidates": [{"name": _nm(m, c.slot), "away_s": round(c.time_away(ev.t), 1), "p_v44": round(100 * p44.get(c.slot, 0), 1),
                            "p_v5": round(100 * p5.get(c.slot, 0), 1), "truth": c.slot == r44.truth} for c in cands], "voters": voters}


def plot_examples(out, S, outdir: Path) -> Path:
    m, p3, part = out["m"], out["p3"], out["test"]
    ex = pick_examples(out)
    S["worked_examples"] = []
    fig, axes = plt.subplots(1, max(len(ex), 1), figsize=(7 * max(len(ex), 1), 7.2), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, (kind, t, title) in zip(axes, ex):
        info = example_numbers(out, kind, t)
        S["worked_examples"].append({"title": title, **info})
        r5 = next(r for r in part.results["v5"] if r.event.track == t)
        r44 = next(r for r in part.results["v44"] if r.event.track == t)
        ev = r44.event
        draw_pitch(ax)
        if m.camera_triangle is not None:
            ax.add_patch(Polygon(m.camera_triangle[ev.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
        for p, px, py in ev.partners:
            ax.scatter(px, py, s=30, c="#c9c8c3", zorder=3)
        voter_slots = {v["voter"] for v in (r5.event.info.voters if getattr(r5.event, "info", None) else [])}
        for p, px, py in ev.partners:
            if p in voter_slots:
                ax.plot([px, ev.entry_xy[0]], [py, ev.entry_xy[1]], color=INK_2, lw=1.2, zorder=3)
                ax.scatter(px, py, s=90, c=TEAM_COL[m.slots[p].team], edgecolors=INK, zorder=5)
                ax.annotate(_nm(m, p), (px, py), xytext=(4, -10), textcoords="offset points", fontsize=8.5, fontweight="bold")
        p44, p5 = _probs(r44), _probs(r5)
        for c in ev.candidates:
            if c.exit_xy is None:
                continue
            col = GOOD if c.slot == r44.truth else (BAD if c.slot in (r44.ranking[0][0], r5.ranking[0][0]) else INK_2)
            q = predicted_point(c, ev.t, p3) or c.exit_xy
            ax.scatter(*c.exit_xy, marker="s", s=70, c=col, zorder=6)
            ax.annotate("", q, c.exit_xy, arrowprops=dict(arrowstyle="->", color=col, lw=1.4), zorder=6)
            removed = c.slot in getattr(r5.event, "removed", [])
            ax.annotate(f"{_nm(m, c.slot)}{' (removed: far from his area)' if removed else ''}\nV4.4 {100 * p44.get(c.slot, 0):.0f}% · V5 {100 * p5.get(c.slot, 0):.0f}%",
                        c.exit_xy, xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=col, fontweight="bold")
        if kind == "gk":
            for s, box in part.gka.box.items():
                if s in getattr(r5.event, "removed", []):
                    ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fc="none", ec=BAD, ls="--", lw=1.5, zorder=4))
        ax.scatter(*ev.entry_xy, marker="*", s=420, c=INK, edgecolors="white", zorder=7)
        ax.set_xlim(-56, 56)
        ax.set_ylim(-37, 37)
        ax.set_title(f"{title}\n{info['clock']} · {info['team']} · truth {info['truth']}\nV4.4 said {info['v44']} {'✓' if info['v44_ok'] else '✗'} · "
                     f"V5 said {info['v5']} {'✓' if info['v5_ok'] else '✗'}", fontsize=11, loc="left")
    fig.text(0.01, 0.01, "★ entry · squares = candidates' exit points (green = the real player, red = a wrong pick), arrow = running · "
             "big dots + lines = V5's voters (zone partners on screen) · grey = other players (no vote) · % = each version's share for that candidate",
             fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, outdir, "5_worked_examples.png")


def make_all(out, S, outdir: Path) -> list[Path]:
    return [plot_bars(S, outdir), plot_blind(out, S, outdir), plot_scenarios(S, outdir), plot_chained(S, outdir), plot_examples(out, S, outdir)]

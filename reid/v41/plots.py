"""V4.1 / V4.2 plots (same style as V2-V4)."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..plots import INK_2, RANDOM

COLOR = {"random": RANDOM, "last_seen": "#2a78d6", "v3": "#6250d6", "v4": "#e87ba4", "v41": "#eda100", "v42": "#1baf7a"}
NAME = {"random": "Random", "last_seen": "Last seen", "v3": "V3", "v4": "V4", "v41": "V4.1\n(fixed partners)", "v42": "V4.2\n(zone company)"}


def _save(fig, out: Path, name: str, dpi=140) -> Path:
    p = out / name
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p


def plot_bars(S, out: Path) -> Path:
    keys = ("v3", "v4", "v41", "v42", "last_seen", "random")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    t = S["test"]
    for ax, (k2, title) in zip(axes, (("all", f"All test re-entries (n = {t['events']})"), ("hard", f"Hard re-entries (n = {t['hard_n']})"))):
        vals = [t["all"][k]["top1"] if k2 == "all" else t["hard"][k] for k in keys]
        bars = ax.bar(range(len(keys)), vals, 0.66, color=[COLOR[k] for k in keys])
        for b, v, k in zip(bars, vals, keys):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=10, fontweight="bold" if k in ("v41", "v42") else None)
        ax.set_xticks(range(len(keys)), [NAME[k] for k in keys], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("top-1 accuracy (%)")
    s1, s2 = t["significance"]["v41_vs_v3"], t["significance"]["v42_vs_v3"]
    fig.suptitle("V3, V4, V4.1 and V4.2 on the fixed camera (test part)", fontweight="bold")
    fig.text(0.5, 0.01, f"Same events vs V3: V4.1 {s1['only_first_right']} won / {s1['only_second_right']} lost (p = {s1['p_value']}); "
             f"V4.2 {s2['only_first_right']} won / {s2['only_second_right']} lost (p = {s2['p_value']}).", ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return _save(fig, out, "1_bars.png")


def plot_time_away(S, out: Path) -> Path:
    keys = ("v3", "v4", "v41", "v42")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, part in zip(axes, ("test", "validation")):
        b = S[part]["by_time_away"]
        names = list(b)
        x = np.arange(len(names))
        for k in keys:
            ax.plot(x, [b[n][k] for n in names], marker="o", lw=2.6 if k in ("v41", "v42") else 1.8, color=COLOR[k], label=NAME[k].replace("\n", " "))
        for xi, n in zip(x, names):
            ax.text(xi, 2, f"n={b[n]['n']}", ha="center", fontsize=8, color=INK_2)
        ax.axvspan(-0.5, 2.5, color="#f0efec", zorder=0)
        ax.text(1, 97, "time gate: clue off for players away < 5 s", ha="center", va="top", fontsize=8, color=INK_2)
        ax.set_xticks(x, names)
        ax.set_title(f"{part} part", fontsize=11)
        ax.set_xlabel("time away of the true player")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("top-1 accuracy (%)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Accuracy vs time away", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out, "2_accuracy_vs_time_away.png")


def plot_company(out_run, out: Path) -> Path:
    m = out_run["m"]
    c42 = out_run["c42"]
    cm = out_run["test"].cms[(c42.grid, c42.radius)]
    slot = lambda team, j: next(s.slot for s in m.slots if s.team == team and s.jersey == j)  # noqa: E731
    players = [slot("home", 22), slot("home", 18)]  # Diallo, Sarr
    nx, ny = cm.grid
    # the two zones where these players spend most time
    zones = list(np.argsort(-(cm.N[:, players[0]] + cm.N[:, players[1]]))[:2])
    nm = lambda s: m.slots[s].name.split()[-1] + f" ({m.slots[s].jersey})"  # noqa: E731
    fig, axes = plt.subplots(len(players), len(zones), figsize=(14, 9))
    for i, x in enumerate(players):
        for j, z in enumerate(zones):
            ax = axes[i, j]
            lifts = [(cm.lift(z, x, p, c42.alpha) or 0, p) for p in range(len(m.slots)) if p != x]
            lifts.sort(reverse=True)
            top = lifts[:8]
            ax.barh(range(len(top))[::-1], [l for l, _ in top], color=["#2a78d6" if m.slots[p].team == "home" else "#eb6834" for _, p in top])
            ax.set_yticks(range(len(top))[::-1], [nm(p) for _, p in top], fontsize=9)
            ax.axvline(1, color=INK_2, ls="--", lw=1)
            for k, (l, p) in enumerate(top):
                ax.text(l + 0.03, len(top) - 1 - k, f"{l:.2f}× (near him {cm.C[z, x, p]:.0f} of {cm.N[z, x]:.0f})", va="center", fontsize=7.5)
            ax.set_xlim(0, max(l for l, _ in top) * 1.5)
            col, row = z // ny + 1, z % ny + 1
            ax.set_title(f"{nm(x)} in zone column {col}/{nx}, row {row}/{ny}", fontsize=10)
            ax.set_xlabel(f"lift: how much more often than usual a player is within {c42.radius:g} m of him (1 = usual)")
    fig.suptitle("V4.2 company tables (frames 0-70 %): who is usually around Diallo and Sarr in their two most common zones\n"
                 "blue = Senegal, orange = Netherlands", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out, "3_company_tables.png", dpi=120)


def plot_tuning(out_run, out: Path) -> Path:
    rows = out_run["rows"]
    v3 = 100 * out_run["chosen"]["v3_validation_top1"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
    us = sorted({r["u_max"] for r in rows})
    for k, color, label in (("v41", COLOR["v41"], "V4.1"), ("v42", COLOR["v42"], "V4.2")):
        axes[0].plot(us, [100 * max(r["top1"] for r in rows if r["version"] == k and r["u_max"] == u) for u in us], marker="o", lw=2, color=color, label=label)
    axes[0].set_xlabel("u_max (0 = V3)")
    axes[0].set_title("Partner weight u_max (best of the rest)", fontsize=10)
    axes[0].legend(fontsize=9)
    for ax, key, title in ((axes[1], "grid", "V4.2: zone grid"), (axes[2], "radius", "V4.2: company radius R (m)")):
        vals = sorted({r[key] for r in rows if r["version"] == "v42"}, key=str)
        ys = [100 * max(r["top1"] for r in rows if r["version"] == "v42" and r[key] == v and r["u_max"] > 0) for v in vals]
        ax.bar(range(len(vals)), ys, 0.6, color=COLOR["v42"])
        for i, y in enumerate(ys):
            ax.text(i, y + 0.3, f"{y:.1f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(vals)), [str(v) for v in vals])
        ax.set_title(title, fontsize=10)
    for ax in axes:
        ax.axhline(v3, color=COLOR["v3"], ls="--", lw=1.2)
        ax.text(ax.get_xlim()[0], v3 + 0.2, " V3", color=COLOR["v3"], fontsize=8, va="bottom")
    axes[0].set_ylabel("validation top-1 (%)")
    axes[0].set_ylim(70, 86)
    c = out_run["chosen"]
    fig.suptitle(f"Tuning on validation only (229 re-entries, no group step). V4.1: strength {'on' if c['v41']['use_strength'] else 'off'}, u_max {c['v41']['u_max']}, u_half {c['v41']['u_half']} s. "
                 f"V4.2: {c['v42']['grid']}, R {c['v42']['radius']} m, u_max {c['v42']['u_max']}", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, out, "4_validation_tuning.png")


def plot_agreement(S, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    order = ["on, full (all 3 agree)", "on, half (2 agree)", "off: voters disagree", "off: true player away < 5 s (time gate)", "decided before the clue (only candidate / quick match)"]
    short = ["full on\n(all 3 agree)", "half on\n(2 agree)", "off:\ndisagree", "off for the truth:\naway < 5 s", "decided before\n(quick match)"]
    for ax, k in zip(axes, ("v41", "v42")):
        g = S["test"]["switch"][k]
        x = np.arange(len(order))
        a = [g.get(o, {}).get("acc", np.nan) or np.nan for o in order]
        b = [g.get(o, {}).get("v3_acc", np.nan) or np.nan for o in order]
        ax.bar(x - 0.2, b, 0.38, color=COLOR["v3"], label="V3")
        ax.bar(x + 0.2, a, 0.38, color=COLOR[k], label=NAME[k].replace("\n", " "))
        for xi, o in zip(x, order):
            ax.text(xi, 2, f"n={g.get(o, {}).get('n', 0)}", ha="center", fontsize=8, color=INK_2)
        ax.set_xticks(x, short, fontsize=8.5)
        ax.set_title(f"{NAME[k].replace(chr(10), ' ')}: accuracy by how much the clue is switched on (test)", fontsize=10)
        ax.legend(fontsize=9, loc="upper center", ncol=2)
        ax.set_ylim(0, 118)
    axes[0].set_ylabel("top-1 accuracy (%)")
    fig.tight_layout()
    return _save(fig, out, "5_agreement_groups.png")


def make_all(out_run, S, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [plot_bars(S, out), plot_time_away(S, out), plot_company(out_run, out), plot_tuning(out_run, out), plot_agreement(S, out), out / "6_worked_examples.png"]

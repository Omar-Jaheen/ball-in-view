"""V4.3 plots (same style as before)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..plots import INK, INK_2, RANDOM, SURFACE
from .structure import LANES, LINES

COLOR = {"random": RANDOM, "last_seen": "#2a78d6", "v3": "#6250d6", "v42": "#1baf7a", "v43": "#d03b3b",
         "abl_struct": "#eda100", "abl_order": "#e87ba4", "abl_crowd": "#9a9893"}
NAME = {"random": "Random", "last_seen": "Last seen", "v3": "V3", "v42": "V4.2", "v43": "V4.3",
        "abl_struct": "V4.2 +\nstructural\nvoters", "abl_order": "V4.2 +\norder", "abl_crowd": "V4.2 +\ncrowd"}
TEAM_NAME = {"home": "Senegal", "away": "Netherlands"}


def _save(fig, out: Path, name: str, dpi=140) -> Path:
    p = out / name
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p


def _nm(m, s):
    parts = m.slots[s].name.split()
    last = " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].islower() else parts[-1]
    return f"{last} {m.slots[s].jersey}"


def plot_formation(out_run, out: Path) -> Path:
    m, st = out_run["m"], out_run["test"].st
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, team in zip(axes, ("home", "away")):
        rs = [r for r in st.roles if r.team == team]
        for r in rs:
            col = "#6250d6" if r.gk else ["#2a78d6", "#1baf7a", "#eb6834"][r.line]
            ax.scatter(r.left, r.forward, s=420, c=col, edgecolors=SURFACE, lw=2, zorder=3)
            ax.text(r.left, r.forward, str(m.slots[r.slot].jersey), ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=4)
            ax.text(r.left, r.forward - 2.4, f"{_nm(m, r.slot)}\n{r.name}\n(roster: {m.slots[r.slot].position})", ha="center", va="top", fontsize=7, color=INK_2)
        outf = [r for r in rs if not r.gk]
        for line in range(3):
            ys = [r.forward for r in outf if r.line == line]
            if ys:
                ax.axhspan(min(ys) - 1.5, max(ys) + 1.5, color=["#2a78d6", "#1baf7a", "#eb6834"][line], alpha=0.07)
                ax.text(-24, np.mean(ys), LINES[line], fontsize=9, color=INK_2, va="center")
        lefts = sorted(r.left for r in outf)
        for k in range(1, 5):  # lane borders: between the 2nd/3rd, 4th/5th, ... players from the right
            i = len(lefts) * k // 5
            ax.axvline((lefts[i - 1] + lefts[i]) / 2, color=INK_2, ls=":", lw=0.8)
        for k, lane in enumerate(LANES):
            ax.text(20 - k * 10, 21, lane, ha="center", fontsize=8, color=INK_2)
        ax.set_xlim(26, -26)  # the team's left on the left of the picture
        ax.set_ylim(-28, 23)
        ax.set_xlabel("metres to the team's LEFT of the team centre")
        ax.set_ylabel("metres AHEAD of the team centre (towards the goal it attacks)")
        ax.set_title(f"{TEAM_NAME[team]}: learned formation (median position relative to the team centre)", fontsize=10)
        ax.grid(False)
    fig.suptitle("Step 1: roles learned from tracking (frames 0-70 %, in-camera only). Colour = line; dotted = lane borders; roster shown only as a check",
                 fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, "1_learned_formation.png", dpi=120)


def plot_network(out_run, out: Path) -> Path:
    m, st = out_run["m"], out_run["test"].st
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    styles = {"flank": ("#1baf7a", "-", 2.6), "line": ("#2a78d6", "--", 1.8), "opponents": ("#d03b3b", ":", 1.6)}
    for ax, team in zip(axes, ("home", "away")):
        d = st.attack_dir[team]
        rs = {r.slot: r for r in st.roles}
        pos = lambda s: (rs[s].left if rs[s].team == team else -rs[s].left, rs[s].forward if rs[s].team == team else -rs[s].forward - 4)  # noqa: E731
        for s, r in rs.items():
            if r.team != team:
                continue
            for kind, (col, ls, lw) in styles.items():
                for p in st.partners[s][kind]:
                    (x0, y0), (x1, y1) = pos(s), pos(p)
                    ax.plot([x0, x1], [y0, y1], color=col, ls=ls, lw=lw, alpha=0.7, zorder=2)
        for s, r in rs.items():
            x, y = pos(s)
            own = r.team == team
            ax.scatter(x, y, s=380 if own else 200, c=("#2a78d6" if r.team == "home" else "#eb6834"), alpha=1 if own else 0.45, edgecolors=SURFACE, lw=2, zorder=3)
            ax.text(x, y, str(m.slots[s].jersey), ha="center", va="center", color="white", fontsize=9 if own else 7, fontweight="bold", zorder=4)
            if own:
                ax.text(x, y - 2.6, _nm(m, s), ha="center", va="top", fontsize=7.5, color=INK_2)
        for kind, (col, ls, lw) in styles.items():
            ax.plot([], [], color=col, ls=ls, lw=lw, label={"flank": "flank triangle", "line": "line neighbour", "opponents": "direct opponent"}[kind])
        ax.legend(loc="lower left", fontsize=8)
        ax.set_xlim(26, -26)
        ax.set_ylim(-32, 26)
        ax.set_title(f"{TEAM_NAME[team]}'s structural partners (opponents drawn faded, mirrored to face them)", fontsize=10)
        ax.set_xlabel("metres to the team's left")
        ax.set_ylabel("metres ahead")
        ax.grid(False)
        void = d
    fig.suptitle("Step 2: structural partners learned from tracking (most stable relationships)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, "2_partner_network.png", dpi=120)


def plot_bars(S, out: Path) -> Path:
    keys = ("v3", "v42", "v43", "abl_struct", "abl_order", "abl_crowd", "last_seen", "random")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    t = S["test"]
    for ax, (k2, title) in zip(axes, (("all", f"All test re-entries (n = {t['events']})"), ("hard", f"Hard (n = {t['hard_n']})"))):
        vals = [t["all"][k]["top1"] if k2 == "all" else t["hard"][k] for k in keys]
        bars = ax.bar(range(len(keys)), vals, 0.66, color=[COLOR[k] for k in keys])
        for bb, v, k in zip(bars, vals, keys):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=9.5, fontweight="bold" if k == "v43" else None)
        ax.set_xticks(range(len(keys)), [NAME[k] for k in keys], fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("top-1 accuracy (%)")
    s = t["significance"]["v43_vs_v3"]
    fig.suptitle("V4.3 and the ablations (test part)", fontweight="bold")
    fig.text(0.5, 0.01, f"V4.3 vs V3 on the same events: {s['only_first_right']} won, {s['only_second_right']} lost (p = {s['p_value']:.2g}).", ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return _save(fig, out, "3_bars.png")


def plot_time_away(S, out: Path) -> Path:
    keys = ("v3", "v42", "v43")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, part in zip(axes, ("test", "validation")):
        b = S[part]["by_time_away"]
        names = list(b)
        x = np.arange(len(names))
        for k in keys:
            ax.plot(x, [b[n][k] for n in names], marker="o", lw=2.6 if k == "v43" else 1.8, color=COLOR[k], label=NAME[k])
        for xi, n in zip(x, names):
            ax.text(xi, 2, f"n={b[n]['n']}", ha="center", fontsize=8, color=INK_2)
        ax.set_xticks(x, names)
        ax.set_title(f"{part} part", fontsize=11)
        ax.set_xlabel("time away of the true player")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("top-1 (%)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Accuracy vs time away: V3, V4.2, V4.3", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out, "4_accuracy_vs_time_away.png")


def plot_crowd(S, out: Path) -> Path:
    keys = ("v3", "v42", "v43", "abl_crowd")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, part in zip(axes, ("test", "validation")):
        x = S[part]
        groups = (("crowded", f"crowded (n = {x['crowded_n']})"), ("not_crowded", f"not crowded (n = {x['events'] - x['crowded_n']})"))
        xs = np.arange(len(groups))
        w = 0.2
        for i, k in enumerate(keys):
            vals = [x[g][k] for g, _ in groups]
            bars = ax.bar(xs + (i - 1.5) * w, vals, w * 0.92, color=COLOR[k], label=NAME[k].replace("\n", " "))
            for bb, v in zip(bars, vals):
                ax.text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8)
        ax.set_xticks(xs, [t for _, t in groups])
        ax.set_title(f"{part} part", fontsize=11)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("top-1 (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Crowded entries (inside a penalty area, or 6+ players within 15 m) vs not crowded", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, out, "5_crowded_vs_not.png")


def plot_tuning(out_run, out: Path) -> Path:
    rows = out_run["rows"]
    v3 = 100 * out_run["v3_val"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
    us = sorted({r["u_max"] for r in rows})
    for k in ("v43", "abl_struct", "abl_order", "abl_crowd"):
        axes[0].plot(us, [100 * max(r["top1"] for r in rows if r["version"] == k and r["u_max"] == u) for u in us], marker="o", lw=2, color=COLOR[k], label=NAME[k].replace("\n", " "))
    axes[0].set_xlabel("u_max (0 = V3)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Clue weight u_max (best of the rest)", fontsize=10)
    ab = sorted({(r["a"], r["b"]) for r in rows if r["version"] == "v43"})
    ys = [100 * max(r["top1"] for r in rows if r["version"] == "v43" and (r["a"], r["b"]) == v and r["u_max"] > 0) for v in ab]
    axes[1].bar(range(len(ab)), ys, 0.6, color=COLOR["v43"])
    axes[1].set_xticks(range(len(ab)), [f"a={a:g}\nb={b:g}" for a, b in ab])
    axes[1].set_title("V4.3: company (a) vs order (b)", fontsize=10)
    cr = sorted({(r["crowd_factor"], r["crowd_n"]) for r in rows if r["version"] == "v43"}, key=lambda v: (v[0], v[1]))
    ys = [100 * max(r["top1"] for r in rows if r["version"] == "v43" and (r["crowd_factor"], r["crowd_n"]) == v and r["u_max"] > 0) for v in cr]
    axes[2].bar(range(len(cr)), ys, 0.6, color=COLOR["v43"])
    axes[2].set_xticks(range(len(cr)), ["no crowd\nrule" if f == 1 else f"×{f:g}\nif ≥{n:g}" for f, n in cr], fontsize=8)
    axes[2].set_title("V4.3: crowd factor and threshold (box always counts)", fontsize=10)
    for ax in axes:
        ax.axhline(v3, color=COLOR["v3"], ls="--", lw=1.2)
        ax.text(ax.get_xlim()[0], v3 + 0.2, " V3", color=COLOR["v3"], fontsize=8, va="bottom")
    axes[0].set_ylabel("validation top-1 (%)")
    axes[0].set_ylim(65, 85)
    fig.suptitle("Tuning on validation only (229 re-entries, no group step)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, out, "6_validation_tuning.png")


def make_all(out_run, S, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [plot_formation(out_run, out), plot_network(out_run, out), plot_bars(S, out), plot_time_away(S, out), plot_crowd(S, out),
            plot_tuning(out_run, out), out / "7_worked_examples.png"]

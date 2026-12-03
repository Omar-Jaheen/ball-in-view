"""Plots for Run B (reid/plots/recheck/). Netherlands players in the examples."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..plots import INK, INK_2, SURFACE
from .engine import EVIDENCE
from .trials import CONDS

COL = {"R0": "#9a9893", "R1": "#2a78d6", "R2": "#eda100", "R3": "#7b2cbf", "R4": "#c2255c"}
ORDER = ("R0", "R1", "R2", "R3", "R4")
EVNAME = {"e1": "E1 exit point + running", "e2": "E2 role over time", "e3": "E3 structural partners", "e4": "E4 departure memory",
          "e5": "E5 left together", "e6": "E6 empty slot", "e7": "E7 goalkeeper filter", "e8": "E8 movement fingerprint", "e9": "E9 zone partners"}
FEATS = ("mean speed (m/s)", "time sprinting (> 7 m/s)", "hard accelerations per s", "sideways share")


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
    return " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].lower() in ("de", "van", "der", "den") else parts[-1]


def _shown(m, s):
    return "(left the picture)" if s is None else _nm(m, s)


def _clock(t, t0):
    t = t - t0
    return f"{int(t // 60)}:{int(t % 60):02d}"


def plot_bars(S, out):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=SURFACE)
    for i, k in enumerate(ORDER):
        x = S["test"][k]
        v, (lo, hi) = x["identity"], x["ci"]
        ax.bar(i, v, color=COL[k], width=0.65)
        ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=5)
        lab = f"{v:.1f}"
        if k != "R0":
            lab += f"\n{x['better_segments']} better / {x['worse_segments']} worse"
        ax.text(i, hi + 1.5, lab, ha="center", fontsize=10)
    ax.set_xticks(range(5), ["R0 BASE", "R1 watch him", "R2 re-check all", "R3 keep two", "R4 + empty slot"])
    ax.set_ylim(0, 110)
    ax.set_ylabel("identity accuracy (%)")
    ax.set_title("Chained, 2-minute segments reset to the truth, 4 start offsets (test part): identity accuracy with 95 % CIs over segments",
                 fontsize=10.5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "1_identity_bars_with_ci.png")


def plot_after_entry(S, best, out):
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    for k in dict.fromkeys(("R0", best)):
        c = S["test"][k]["curve"]
        ax.plot(range(11), c, "-o", color=COL[k], label=f"{k}" + (" (BASE)" if k == "R0" else " (best on validation)"), lw=2.5)
    ax.set_xlabel("seconds after the entry")
    ax.set_ylabel("% of newcomers (still on screen) shown with the right name")
    ax.set_title("The 10 seconds after an entry (test part, chained)", loc="left")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "2_after_entry.png")


def plot_caught(I, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE, sharey=True)
    for ax, cond, title in ((axes[0], "A_near", "A: two nearby teammates' names swapped"), (axes[1], "B_near", "B: a nearby off-screen teammate's name given")):
        for k in ORDER:
            row = I["methods"][k][cond]
            if row.get("n"):
                ax.plot(range(len(row["curve"])), row["curve"], color=COL[k], lw=2.5, label=f"{k} ({row['within_10s']} % by 10 s)")
        ax.set_title(f"{title} (n = {I['methods']['R0'][cond].get('n', 0)} trials)", fontsize=11, loc="left")
        ax.set_xlabel("seconds after the injected error")
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% caught (right names held for 3 s)")
    fig.tight_layout()
    return _save(fig, out, "3_caught_vs_time.png")


def plot_evidence(E, out):
    rows = [k for k in EVIDENCE if "minus" in E["rows"][k]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=SURFACE)
    for ax, key, title in ((axes[0], "drop_identity", "identity accuracy (chained)"), (axes[1], "drop_A_near", "% caught by 10 s, A nearby"),
                           (axes[2], "drop_B_near", "% caught by 10 s, B nearby")):
        vals = [E["rows"][k].get(key) for k in rows]
        y = np.arange(len(rows))[::-1]
        for yy, k, v in zip(y, rows, vals):
            if v is None:
                ax.text(0, yy, "  not applicable", va="center", fontsize=9, color=INK_2)
                continue
            ax.barh(yy, v, color="#0f8b8d" if v > 0 else "#d03b3b", height=0.6)
            ax.text(v, yy, f" {v:+.1f}", va="center", fontsize=9)
        ax.axvline(0, color=INK_2, lw=1)
        ax.set_yticks(y, [EVNAME[k] for k in rows], fontsize=9)
        ax.set_title(f"Drop when removed:\n{title}", fontsize=10.5, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"What each evidence adds inside {E['best']} (points lost when it is removed; positive = it helps)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return _save(fig, out, "4_what_each_evidence_adds.png")


def fingerprint(out):
    m, L = out["m"], out["test"].L
    a = next(s.slot for s in m.slots if "Dumfries" in s.name)
    b = next(s.slot for s in m.slots if "de Jong" in s.name)
    return {"players": [_nm(m, a), _nm(m, b)], "features": list(FEATS),
            "mean": [L.fp_mean[a].round(3).tolist(), L.fp_mean[b].round(3).tolist()], "sd": [L.fp_sd[a].round(3).tolist(), L.fp_sd[b].round(3).tolist()],
            "windows": [L.info["fingerprint_windows"].get(a), L.info["fingerprint_windows"].get(b)]}


def plot_fingerprint(F, out):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), facecolor=SURFACE)
    for i, ax in enumerate(axes):
        for j, (nm, col) in enumerate(zip(F["players"], ("#eb6834", "#7b2cbf"))):
            ax.bar(j, F["mean"][j][i], yerr=F["sd"][j][i], color=col, capsize=5, width=0.6)
        ax.set_xticks([0, 1], F["players"])
        ax.set_title(FEATS[i], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"E8 movement fingerprint, learned from training (5 s windows: {F['windows'][0]} for {F['players'][0]}, {F['windows'][1]} for {F['players'][1]}); "
                 "bars = mean, whiskers = spread", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return _save(fig, out, "5_fingerprint_dumfries_vs_dejong.png")


def _parts_line(sc, a, b, w):
    """Evidence by evidence: weighted centred value of a minus b (positive = favours a)."""
    if a not in sc or b not in sc:
        return {}
    pa, pb = sc[a][1], sc[b][1]
    return {k: round(w.get(k, 0) * (pa.get(k, 0.0) - pb.get(k, 0.0)), 3) for k in sorted(set(pa) | set(pb))}


def worked_examples(out, S):
    m, test, best = out["m"], out["test"], out["best"]
    t0 = float(test.view.time_s[0])
    w = dict(out["methods"][best].w)
    ex = []
    # (1) Blind vs De Ligt at 41:36 (track 2521): chained, offset 0
    det = next(r for r in out["chained"][best] if r["offset"] == 0)
    r0 = next(r for r in out["chained"]["R0"] if r["offset"] == 0)
    tr = 2521
    e_b = next((e for e in det["entries"] if e["track"] == tr), None)
    e_0 = next((e for e in r0["entries"] if e["track"] == tr), None)
    decs = [d for d in det.get("decisions", []) if d[2] == tr]
    if e_b is not None:
        item = {"title": "Blind vs De Ligt", "clock": _clock(e_b["t"], t0), "truth": _nm(m, e_b["truth"]),
                "R0": {"entry": _nm(m, e_0["entry"]) if e_0 else None, "at": {k: _shown(m, v) for k, v in (e_0 or {"at": {}})["at"].items()}},
                best: {"entry": _nm(m, e_b["entry"]), "at": {k: _shown(m, v) for k, v in e_b["at"].items()}}, "decisions": []}
        for d in decs:
            kind, t, _, truth, cur, new, sc = d
            top = sorted(sc, key=lambda s: -sc[s][0])[:2]
            item["decisions"].append({"by": kind, "after_s": round(t - e_b["t"], 1), "from": _nm(m, cur), "to": _nm(m, new if new is not None else top[0]),
                                      "top2": [_nm(m, s) for s in top], "evidence_for_first_minus_second": _parts_line(sc, top[0], top[1], w) if len(top) == 2 else {}})
        ex.append(item)
    # (2), (3) forced mid-play errors
    for label, title in (("ake_vandijk", "Aké and van Dijk swapped mid-play"), ("blind_as_bergwijn", 'Blind shown as "Bergwijn"')):
        F = out["forced"].get(label, {})
        item = {"title": title}
        for k, r in F.items():
            if r is None:
                item[k] = "no start where both fit"
                continue
            fixes = [d for d in r["decisions"] if d[0] == "R2" and r["t_inj"] <= d[1] and d[3] in r["affected"] and d[5] == d[3]]
            first = fixes[0] if fixes else None
            item[k] = {"clock": _clock(r["t_inj"], t0), "caught_after_s": None if r["caught"] is None else round(r["caught"], 1), "by": r["by"],
                       "fix": None if first is None else {"after_s": round(first[1] - r["t_inj"], 1), "from": _nm(m, first[4]), "to": _nm(m, first[5]),
                                                          "evidence_right_minus_wrong": _parts_line(first[6], first[5], first[4], w)}}
        ex.append(item)
    return ex


def plot_examples(ex, best, out):
    fig, axes = plt.subplots(1, len(ex), figsize=(6.2 * len(ex), 6), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, it in zip(axes, ex):
        ax.axis("off")
        lines = [it["title"]]
        if "decisions" in it:
            lines += [f"{it['clock']} · truth {it['truth']}", f"R0 at the entry: {it['R0']['entry']}; 10 s later: {it['R0']['at'].get(10)}",
                      f"{best} at the entry: {it[best]['entry']}; 10 s later: {it[best]['at'].get(10)}", ""]
            for d in it["decisions"]:
                lines.append(f"{d['by']} after {d['after_s']} s: {d['from']} → {d['to']}")
                lines += [f"   {k}: {v:+.2f}" for k, v in d["evidence_for_first_minus_second"].items() if abs(v) >= 0.005]
        else:
            for k in ("R0", best):
                r = it.get(k)
                if isinstance(r, str) or r is None:
                    lines.append(f"{k}: {r}")
                    continue
                lines.append(f"{k} ({r['clock']}): " + ("never caught in 60 s" if r["caught_after_s"] is None else f"caught after {r['caught_after_s']} s ({r['by']})"))
                if r.get("fix"):
                    lines.append(f"   fix after {r['fix']['after_s']} s: {r['fix']['from']} → {r['fix']['to']}")
                    lines += [f"   {k2}: {v:+.2f}" for k2, v in r["fix"]["evidence_right_minus_wrong"].items() if abs(v) >= 0.005]
        ax.text(0, 1, "\n".join(textwrap.fill(x, 60, subsequent_indent="   ") for x in lines), va="top", family="monospace", fontsize=9.5,
                transform=ax.transAxes)
    fig.suptitle("Worked examples (Netherlands; test part). Evidence lines = weighted evidence for the chosen name minus the other.", x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, out, "6_worked_examples.png")


def make_all(out, S, I, E, outdir):
    paths = [plot_bars(S, outdir), plot_after_entry(S, out["best"], outdir), plot_caught(I, outdir), plot_evidence(E, outdir)]
    F = fingerprint(out)
    paths.append(plot_fingerprint(F, outdir))
    ex = worked_examples(out, S)
    paths.append(plot_examples(ex, out["best"], outdir))
    for p in paths:
        print(f"wrote {p}")
    m = out["methods"][out["best"]]
    return ex, F, {"e9": m.e9, "e9_zone": m.e9_zone, "e8_min": m.e8_min}

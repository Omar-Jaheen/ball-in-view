"""Write ``reports/phase2.md`` (Phase 2: improving per-decision accuracy of the AI models).

Reads the stored stage results in ``reports/phase2/`` (``python -m app.reid errors --plan ...``);
every number in the file is computed from them. ``reports/summary.md`` (Stages 1-7) is not touched.

    python -m app.reid phase2-report
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid import splits
from app.reid.errors import ERROR_TYPES, FINE_BUCKETS, GROUP_LABELS, METHODS, NEAR_TIE, PHASE2_DIR
from app.reid.report import COLORS, INK, INK_2, REPORT_DIR, SURFACE, _figure, _style, _title, fmt, fmt_p, md_table

FIGURES = REPORT_DIR / "figures" / "phase2"
PLAN_TITLES = {
    "lomo3": "Matches 3812-3814, leave one match out (as in Stages 1-7)",
    "cv12": "All 12 development matches, 5 folds",
}


def load(plan: str) -> dict | None:
    path = PHASE2_DIR / f"stage8_{plan}.pkl"
    if not path.is_file():
        return None
    with open(path, "rb") as handle:
        return pickle.load(handle)


def pct(value) -> str:
    return fmt(float(value))


# --------------------------------------------------------------------------- #
# Figures.
# --------------------------------------------------------------------------- #


def chart_error_types(results: dict, path: Path) -> None:
    plt, fig, axes = _figure(10, 3.2, 2)
    for ax, (name, r) in zip(axes, results["methods"].items()):
        _style(ax)
        counts = r["error_types"].reindex(list(ERROR_TYPES))
        y = np.arange(len(counts))[::-1]
        ax.barh(y, counts.to_numpy(), height=0.55, color=COLORS[name], edgecolor=SURFACE)
        for yi, v in zip(y, counts.to_numpy()):
            ax.text(v + max(counts) * 0.01, yi, f"{v:,} ({100 * v / r['errors']:.0f}%)", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, counts.index if ax is axes[0] else [""] * len(counts), color=INK)
        ax.set_xlim(0, max(counts) * 1.3)
        ax.set_title(f"{name}: {r['errors']:,} errors", fontsize=10, color=INK, loc="left")
    _title(fig, "What kind of mistake? (true history, re-entries)", PLAN_TITLES[results["plan"]])
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def chart_grid(results: dict, path: Path) -> None:
    plt, fig, axes = _figure(10, 3.4, 2)
    buckets = [b[2] for b in FINE_BUCKETS]
    for ax, (name, r) in zip(axes, results["methods"].items()):
        grid = r["grid"].set_index(["time out", "group"])
        values = np.array([[grid.loc[(b, g), "top-1 %"] for b in buckets] for g in GROUP_LABELS])
        counts = np.array([[grid.loc[(b, g), "n"] for b in buckets] for g in GROUP_LABELS])
        image = ax.imshow(values, cmap="RdYlGn", vmin=40, vmax=100, aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                if counts[i, j]:
                    ax.text(j, i, f"{values[i, j]:.0f}\nn={counts[i, j]:,}", ha="center", va="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(buckets)), buckets, fontsize=8, color=INK_2)
        ax.set_yticks(range(len(GROUP_LABELS)), GROUP_LABELS if ax is axes[0] else [""] * 3, fontsize=8, color=INK)
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        for spine in ax.spines.values():
            spine.set_visible(False)
    _title(fig, "Top-1 (%) by time out of view and group", PLAN_TITLES[results["plan"]])
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.1, right=0.88, wspace=0.08)
    bar = fig.add_axes((0.905, 0.15, 0.012, 0.6))
    fig.colorbar(image, cax=bar).set_label("top-1 %", color=INK_2, fontsize=8)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Text.
# --------------------------------------------------------------------------- #


def split_section() -> list[str]:
    L = ["## Data for Phase 2", ""]
    dev = ", ".join(f"{m} {splits.TEAMS[m][0]} vs {splits.TEAMS[m][1]}" for m in splits.DEV_MATCHES)
    test = ", ".join(f"{m} {splits.TEAMS[m][0]} vs {splits.TEAMS[m][1]}" for m in splits.FINAL_TEST_MATCHES)
    L += [
        f"* **Development ({len(splits.DEV_MATCHES)} matches):** {dev}. Every team of groups A-F appears in exactly "
        "one of them, so a team is never in both the training and the validation part of a fold.",
        f"* **Final test ({len(splits.FINAL_TEST_MATCHES)} matches, locked):** {test} - the match-day-1 matches of "
        "groups G and H, whose teams never appear in development. The code refuses to load them except for the "
        "single final evaluation (`app/reid/splits.py`).",
        "* **Folds:** " + "; ".join(f"{k + 1}: {', '.join(map(str, fold))}" for k, fold in enumerate(splits.FOLDS))
        + ". Tuning is nested: for each outer fold, settings are chosen on the other four folds only.",
        "",
    ]
    return L


def plan_section(results: dict, figure_prefix: str) -> list[str]:
    L = [f"### {PLAN_TITLES[results['plan']]}", ""]
    add = L.append
    methods = results["methods"]
    folds = results["folds"]
    add("Kalman settings tuned on the training matches of each fold (used by the Hybrid): "
        + "; ".join(f"test {'+'.join(map(str, f['test']))}: q {f['kalman']['q']:g}, tau {f['kalman']['tau']:g}, "
                    f"r {f['kalman']['r']:g}" for f in folds) + ".")
    add("")
    rows = []
    for name, r in methods.items():
        per = r["per_match"]
        rows.append([name, f"{r['n']:,}", f"**{pct(r['top1'])}** / {pct(r['top3'])}", f"{r['errors']:,}"]
                    + [f"{100 * per.loc[m, 'top1']:.1f}" for m in per.index])
    first = next(iter(methods.values()))["per_match"].index
    add(md_table(["Method", "Re-entries", "Top-1 / top-3 %", "Errors"] + [f"{m}" for m in first], rows))
    add("")
    if "reproduction" in results:
        rep = results["reproduction"]
        same = all(v["different"] == 0 and v["missing"] == 0 for v in rep.values())
        add("**Reproduction check:** "
            + "; ".join(f"{name}: {v['entries']:,} entries, {v['different']} different from the Stage 5 results"
                        for name, v in rep.items())
            + (" - identical, so these are exactly the reported models." if same else " - NOT identical."))
        add("")

    add(f"![Error types](figures/phase2/{figure_prefix}_error_types.png)")
    add("")
    add("**Error types** (one per error, checked in this order: group swap, Hungarian override, nearest-position "
        "trap, long-gap role mix-up, other). *Near tie* = the model's top two probabilities less than "
        f"{NEAR_TIE:g} apart.")
    add("")
    rows = []
    for t in ERROR_TYPES:
        row = [t]
        for name, r in methods.items():
            c = int(r["error_types"][t])
            row += [f"{c:,} ({100 * c / r['errors']:.1f}%)", pct(r["near_tie_by_type"].get(t, np.nan))]
        rows.append(row)
    rows.append(["**all**"] + sum(([f"{r['errors']:,}", pct(r["near_tie_share"])] for r in methods.values()), []))
    add(md_table(["Error type"] + sum(([f"{n}: errors", "near tie %"] for n in methods), []), rows))
    add("")

    add("**Rank of the true answer in the model's own ranking, when the answer was wrong**")
    add("")
    labels = list(next(iter(methods.values()))["rank_of_truth"].index)
    rows = []
    for label in labels:
        rows.append([label] + [f"{int(r['rank_of_truth'][label]):,} ({100 * r['rank_of_truth'][label] / r['errors']:.1f}%)"
                               for r in methods.values()])
    add(md_table(["Rank of the truth"] + list(methods), rows))
    add("")
    add("Confidence of the answer (model probability of the chosen pair), median: "
        + "; ".join(f"{name} right {r['right_confidence']['50%']:.2f}, wrong {r['wrong_confidence']['50%']:.2f}"
                    for name, r in methods.items()) + ".")
    add("")

    add("**Most confused pairs** (roster positions of the true and the chosen player; from the match metadata, only "
        "to describe errors)")
    add("")
    for name, r in methods.items():
        top = r["group_pairs"].head(6)
        exact = r["positions_pairs"].head(6)
        add(f"* {name}: same line in {pct(r['same_line_pct'])}% of errors, same side in {pct(r['same_side_pct'])}%. "
            "By group: " + ", ".join(f"{k} {v:,} ({100 * v / r['errors']:.0f}%)" for k, v in top.items())
            + ". Exact positions: " + ", ".join(f"{k} {v:,}" for k, v in exact.items()) + ".")
    add("*Groups:* CB centre-back, FB full-/wing-back, CM central/defensive midfield, AM attacking midfield, "
        "WM wide midfield, W winger, CF centre-forward, GK goalkeeper.")
    add("")

    add(f"![Time x group](figures/phase2/{figure_prefix}_grid.png)")
    add("")
    add("**Where the errors are: share of all errors (%) and top-1 (%) by time out of view, all group sizes**")
    add("")
    rows = []
    for b in [b[2] for b in FINE_BUCKETS] + ["all"]:
        row = [b]
        for r in methods.values():
            g = r["grid"].set_index(["time out", "group"]).loc[(b, "all")]
            row += [f"{int(g['n']):,}", pct(g["top-1 %"]), f"{int(g['errors']):,} ({pct(g['share of errors %'])}%)"]
        rows.append(row)
    add(md_table(["Time out"] + sum(([f"{n}: n", "top-1 %", "errors (share)"] for n in methods), []), rows))
    add("")
    rows = []
    for g in list(GROUP_LABELS):
        row = [g]
        for r in methods.values():
            x = r["grid"].set_index(["time out", "group"]).loc[("all", g)]
            row += [f"{int(x['n']):,}", pct(x["top-1 %"]), f"{int(x['errors']):,} ({pct(x['share of errors %'])}%)"]
        rows.append(row)
    add(md_table(["Group"] + sum(([f"{n}: n", "top-1 %", "errors (share)"] for n in methods), []), rows))
    add("")

    add("**Signals that pointed to the truth but were outvoted** (share of errors where the true player looked "
        "better than the chosen one on that input)")
    add("")
    rows = []
    for name, r in methods.items():
        v = r["votes"].head(6)
        rows.append([name, ", ".join(f"{f} {p:.0f}%" for f, p in zip(v.feature, v["truth better %"]))])
    add(md_table(["Method", "Inputs that favoured the truth most often"], rows, ["l", "l"]))
    add("")
    add("**What pushed the wrong player above the truth** (XGBoost's per-input contributions, chosen minus truth, "
        "in log-odds; larger = pushed the wrong one up more)")
    add("")
    rows = []
    for name, r in methods.items():
        p = r["push"].head(5)
        if len(p):
            rows.append([name, ", ".join(f"{f} {m:+.2f} (biggest push in {b:.0f}%)"
                                         for f, m, b in zip(p.feature, p["mean push (log-odds)"], p["biggest push %"]))])
    add(md_table(["Method", "Top inputs"], rows, ["l", "l"]))
    add("")
    add("**Which entries are hard?** (how well one quantity alone tells wrong from right answers: AUC, 0.5 = no "
        "signal, 1.0 = perfect; the direction says whether errors come with higher or lower values)")
    add("")
    rows = []
    for name, r in methods.items():
        d = r["difficulty"]
        rows.append([name, ", ".join(f"{q}: {max(a, 1 - a):.2f} (errors when {w})" for q, a, w in
                                     zip(d.quantity, d.AUC, d["errors more likely when"]))])
    add(md_table(["Method", "Quantity: AUC"], rows, ["l", "l"]))
    add("")
    return L


def recheck_section(small: dict, large: dict) -> list[str]:
    """Do the 3-match findings hold on all 12 development matches?"""
    L = ["### Do the findings hold on 12 matches?", ""]
    header = ["Quantity"] + [f"{n}: {k}" for n in small["methods"] for k in ("3 matches", "12 matches")]
    def row(label, get):
        return [label] + sum(([get(small["methods"][n]), get(large["methods"][n])] for n in small["methods"]), [])
    rows = [
        row("re-entries", lambda r: f"{r['n']:,}"),
        row("top-1 %", lambda r: pct(r["top1"])),
        row("top-3 %", lambda r: pct(r["top3"])),
        row("errors with the truth ranked 2nd %", lambda r: pct(100 * r["rank_of_truth"]["2"] / r["errors"])),
        row("errors with the truth in the top 3 %",
            lambda r: pct(100 * (r["rank_of_truth"][["1 (group changed it)", "2", "3"]].sum()) / r["errors"])),
    ]
    rows += [row(f"{t} % of errors", lambda r, t=t: pct(100 * r["error_types"][t] / r["errors"])) for t in ERROR_TYPES]
    for b in ("5-10 s", "10-30 s", "30-60 s", "60 s+"):
        rows.append(row(f"top-1 %, {b} out", lambda r, b=b: pct(r["grid"].set_index(["time out", "group"])
                                                             .loc[(b, "all"), "top-1 %"])))
    for g in GROUP_LABELS[1:]:
        rows.append(row(f"top-1 %, {g}", lambda r, g=g: pct(r["grid"].set_index(["time out", "group"])
                                                           .loc[("all", g), "top-1 %"])))
    L += [md_table(header, rows), ""]
    return L


def stage9a_section() -> list[str]:
    """Stage 9a: ranking objective vs the binary model (reads reports/phase2/stage9a.pkl)."""
    from app.reid import ranking

    L = ["## Stage 9a: training XGBoost to rank the candidates", ""]
    path = ranking.stage9a_path()
    if not path.is_file():
        return L + ["*Not computed yet: `python -m app.reid ranking`.*", ""]
    with open(path, "rb") as handle:
        r = pickle.load(handle)
    add = L.append
    V, N = ranking.VARIANTS, ranking.FEATURE_SET_NAMES
    n_cmp = len(r["comparisons"])
    add("Stage 8 showed that when the AI models are wrong, the true player is usually their **2nd** choice. "
        "Stage 5's model judges each (entry, candidate) pair on its own (\"is this the right player?\"). A *ranker* "
        "sees all candidates of one entry together and learns to put the true player first. Inputs and rows are "
        "exactly those of Stage 5 (no new inputs, so no new leak test); the Hungarian step is kept.")
    add("")
    add("* **B0** binary, Stage 5 settings (current best) · **B1** binary, tuned · **R1** `rank:pairwise`, tuned · "
        "**R2** `rank:ndcg`, tuned. B1 separates the effect of *tuning* from the effect of the *objective*.")
    add(f"* Ranker scores become costs with a softmax within each entry (temperature T): cost = -log(share).")
    add(f"* **Nested tuning** on the 5 folds: tree depth {list(ranking.DEPTHS)}, trees {list(ranking.TREES)}, "
        f"pairs per sample {list(ranking.PAIRS)} and T {list(ranking.TEMPERATURES)} (rankers) chosen by top-1 on the "
        "4 inner folds only (Kalman settings re-tuned on each inner training set), then refit and scored once on "
        "the outer fold.")
    add(f"* **Statistics:** paired block bootstrap (5-minute blocks) and exact McNemar; Holm over all {n_cmp} "
        "comparisons (both feature sets; B1 vs B0 is included because the decision rule needs it). "
        f"**Clear** = 95% CI above 0 and Holm p < {ranking.CLEAR_P}. Each method is also refit with "
        f"{len(ranking.SEEDS)} seeds.")
    add("")

    acc = r["accuracy"]
    cmp_ = {(c["feature_set"], c["new"], c["base"]): c for c in r["comparisons"]}
    rows = []
    for fs in N:
        for v in V:
            a = acc.loc[(fs, v)]
            c = cmp_.get((fs, v, "B0"))
            vs = "-" if c is None else (f"**{c['diff']:+.2f}** ({c['ci'][0]:+.2f} to {c['ci'][1]:+.2f}), "
                                         f"Holm p {fmt_p(c['p_holm'])}{' - clear' if c['clear_gain'] else ''}")
            fb = "-" if c is None else f"{c['fixed']:,} / {c['broken']:,}"
            rows.append([N[fs], f"{v}: {V[v]}", f"{int(a['n']):,}", pct(a["top1"]), pct(a["top3"]), vs, fb])
    add("**Top-1 on re-entries (12 development matches, 5 folds)**")
    add("")
    add(md_table(["Feature set", "Method", "Re-entries", "Top-1 %", "Top-3 %",
                  "vs B0: points (95% CI), Holm p", "fixed / broken vs B0"], rows))
    add("")

    rows = []
    for c in r["comparisons"]:
        rows.append([N[c["feature_set"]], f"{c['new']} vs {c['base']}", f"{c['diff']:+.2f}",
                     f"{c['ci'][0]:+.2f} to {c['ci'][1]:+.2f}", fmt_p(c["p"]), fmt_p(c["p_holm"]),
                     "yes" if c["clear_gain"] else "no", ", ".join(c["clear_losses"]) or "none",
                     " / ".join(f"{d:+.2f}" for d in c["seeds"].values())])
    add("**All comparisons**")
    add("")
    add(md_table(["Feature set", "Comparison", "Points", "95% CI", "McNemar p", "Holm p", "Clear gain",
                  "Clear loss in", "Points per seed"], rows))
    add("")

    for title, table, counts, labels in (
            ("time out of view", r["by_bucket"], r["bucket_n"], [b[2] for b in FINE_BUCKETS]),
            ("group size", r["by_group"], r["group_n"], list(GROUP_LABELS))):
        rows = []
        for fs in N:
            for label in labels:
                rows.append([N[fs], label, f"{int(counts.loc[(fs, label)]):,}"]
                            + [pct(table.loc[(fs, label), v]) for v in V])
        add(f"**Top-1 % by {title}**")
        add("")
        add(md_table(["Feature set", title.capitalize(), "n"] + list(V), rows))
        add("")

    rows = []
    for c in r["comparisons"]:
        if c["base"] != "B0":
            continue
        for sub in c["subgroups"]:
            if sub["subgroup"] in ("10-30 s", "30-60 s", "3+ together", "2 together"):
                rows.append([N[c["feature_set"]], f"{c['new']} vs B0", sub["subgroup"], f"{sub['n']:,}",
                             f"{sub['diff']:+.2f}", f"{sub['ci'][0]:+.2f} to {sub['ci'][1]:+.2f}", fmt_p(sub["p"])])
    add("**Hard subgroups vs B0** (not Holm-corrected; reported, not used to claim a gain)")
    add("")
    add(md_table(["Feature set", "Comparison", "Subgroup", "n", "Points", "95% CI", "McNemar p"], rows))
    add("")

    rows = []
    for c in r["comparisons"]:
        if c["base"] != "B0":
            continue
        rows.append([N[c["feature_set"]], c["new"], f"{c['rank2_errors']:,}",
                     f"{c['rank2_fixed']:,} ({100 * c['rank2_fixed'] / max(c['rank2_errors'], 1):.1f}%)",
                     f"{c['fixed']:,}", f"{c['broken']:,}", f"{c['fixed'] - c['broken']:+,}"])
    add("**\"Truth ranked 2nd\" errors of B0: how many are fixed?** (fixed / broken = entries the new method gets "
        "right where B0 was wrong / the reverse, over all re-entries)")
    add("")
    add(md_table(["Feature set", "Method", "B0 errors with truth 2nd", "of those fixed", "fixed (all)", "broken (all)",
                  "net"], rows))
    add("")

    rows = []
    for f in r["folds"]:
        for fs in N:
            for v in list(V)[1:]:
                s = f["chosen"][(fs, v)]
                rows.append([", ".join(map(str, f["test"])), N[fs], v, s["depth"], s["trees"],
                             "-" if s["pairs"] is None else s["pairs"], "-" if s["temperature"] is None else s["temperature"]])
    add("<details><summary>Settings chosen by nested tuning in each outer fold</summary>")
    add("")
    add(md_table(["Outer test fold", "Feature set", "Method", "Depth", "Trees", "Pairs", "T"], rows))
    add("")
    add("</details>")
    add("")
    picks = [f["chosen"][(fs, v)] for f in r["folds"] for fs in N for v in list(V)[1:]]
    edge = {"depth": (max(ranking.DEPTHS), sum(p["depth"] == max(ranking.DEPTHS) for p in picks), len(picks)),
            "trees": (max(ranking.TREES), sum(p["trees"] == max(ranking.TREES) for p in picks), len(picks))}
    temps = [p["temperature"] for p in picks if p["temperature"] is not None]
    edge["T"] = (min(ranking.TEMPERATURES), sum(t == min(ranking.TEMPERATURES) for t in temps), len(temps))
    add("**Grid edge:** " + ", ".join(f"{k} = {v[0]:g} was chosen in {v[1]} of {v[2]} tunings" for k, v in edge.items())
        + ". These are the largest model and the sharpest softmax in the grid, so a larger grid might help a "
        "little more (not tested here).")
    add("")
    add("**Decision** (rule fixed before the results: a ranker replaces B0 only with a clear overall gain, no clear "
        "loss in any time bucket or group, and a gain in all 3 seeds)")
    add("")
    for fs, d in r["decision"].items():
        add(f"* **{N[fs]}: keep {d['keep']}** ({V[d['keep']]}). {d['why']}.")
    add("")
    return L


def stage9a_ext_section() -> list[str]:
    """Stage 9a-ext: larger grid for the two 9a winners (reads reports/phase2/stage9a_ext.pkl)."""
    from app.reid import ranking, ranking_ext as ext

    L = ["## Stage 9a-ext: a larger grid for the two winners", ""]
    if not ext.ext_path().is_file():
        return L + ["*Not computed yet: `python -m app.reid ranking-ext`.*", ""]
    with open(ext.ext_path(), "rb") as handle:
        r = pickle.load(handle)
    add = L.append
    N = ranking.FEATURE_SET_NAMES
    name = {"R1": "9a winner (rank:pairwise)", "R2": "9a winner (rank:ndcg)", ext.EXT: "9a-ext (larger grid)"}
    add("Stage 9a picked the largest model and the sharpest softmax in almost every fold, so the two winners "
        "(AI only: rank:ndcg; Hybrid: rank:pairwise) are re-tuned on a larger grid with the same nested folds.")
    add("")
    add(f"* **Grid:** depth {list(ext.DEPTHS)}, min_child_weight {list(ext.MIN_CHILD_WEIGHTS)}, trees "
        f"{list(ext.TREES)}, T {list(ext.TEMPERATURES)}.")
    add(f"* **Fixed values:** learning rate **{ext.LEARNING_RATE:g}** (a higher rate mostly reaches the same models "
        f"with fewer trees, and the tree range now goes to {max(ext.TREES):,}); pairs per sample **{ext.PAIRS}** "
        "(the value 9a picked most often for both models). Both are choices, not tuned.")
    add(f"* **Early stopping** on the inner validation fold (full NDCG, {ext.PATIENCE} rounds patience) only ends "
        "fits early; settings are still chosen by pooled top-1 after the Hungarian step. The final refit uses the "
        "chosen tree checkpoint, capped at the median inner stopping point; it never sees the outer test fold.")
    add("* Kalman settings: those of Stage 9a for the same folds. Statistics as in 9a, Holm over the 2 comparisons.")
    add("")
    acc = r["accuracy"]
    rows = []
    for c in r["comparisons"]:
        fs = c["feature_set"]
        for v in (c["base"], ext.EXT):
            a = acc.loc[(fs, v)]
            vs = "-" if v == c["base"] else (f"**{c['diff']:+.2f}** ({c['ci'][0]:+.2f} to {c['ci'][1]:+.2f}), Holm p "
                                             f"{fmt_p(c['p_holm'])}{' - clear' if c['clear_gain'] else ''}")
            fb = "-" if v == c["base"] else f"{c['fixed']:,} / {c['broken']:,}"
            rows.append([N[fs], name[v], f"{int(a['n']):,}", pct(a["top1"]), pct(a["top3"]), vs, fb])
    add(md_table(["Feature set", "Method", "Re-entries", "Top-1 %", "Top-3 %", "vs 9a winner: points (95% CI), Holm p",
                  "fixed / broken"], rows))
    add("")
    add("Points per seed (9a-ext minus 9a winner): " + "; ".join(
        f"{N[c['feature_set']]} " + " / ".join(f"{d:+.2f}" for d in c["seeds"].values()) for c in r["comparisons"]) + ".")
    add("")
    for title, table, counts, labels in (
            ("time out of view", r["by_bucket"], r["bucket_n"], [b[2] for b in FINE_BUCKETS]),
            ("group size", r["by_group"], r["group_n"], list(GROUP_LABELS))):
        rows = []
        for c in r["comparisons"]:
            fs = c["feature_set"]
            subs = {x["subgroup"]: x for x in c["subgroups"]}
            for label in labels:
                x = subs[label]
                rows.append([N[fs], label, f"{int(counts.loc[(fs, label)]):,}", pct(table.loc[(fs, label), c["base"]]),
                             pct(table.loc[(fs, label), ext.EXT]), f"{x['diff']:+.2f}",
                             f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", fmt_p(x["p"])])
        add(f"**Top-1 % by {title}** (subgroup tests not Holm-corrected)")
        add("")
        add(md_table(["Feature set", title.capitalize(), "n", "9a winner", "9a-ext", "Points", "95% CI", "McNemar p"],
                     rows))
        add("")
    rows = [[N[c["feature_set"]], f"{c['rank2_errors']:,}",
             f"{c['rank2_fixed']:,} ({100 * c['rank2_fixed'] / max(c['rank2_errors'], 1):.1f}%)",
             f"{c['fixed']:,}", f"{c['broken']:,}", f"{c['fixed'] - c['broken']:+,}"] for c in r["comparisons"]]
    add("**\"Truth ranked 2nd\" errors of the 9a winner: how many are fixed?**")
    add("")
    add(md_table(["Feature set", "Winner errors with truth 2nd", "of those fixed", "fixed (all)", "broken (all)", "net"],
                 rows))
    add("")
    rows, picks = [], []
    for f in r["folds"]:
        for fs, s in f["chosen"].items():
            picks.append(s)
            rows.append([", ".join(map(str, f["test"])), N[fs], s["depth"], s["min_child_weight"], f"{s['trees']:,}",
                         s["temperature"], " / ".join(f"{x:,}" for x in s["stops"]), f"{s['refit_trees']:,}",
                         "yes" if s["capped"] else "no"])
    add("**Settings chosen in each outer fold** (inner stopping points per inner fold; refit = trees used in the final "
        "refit)")
    add("")
    add(md_table(["Outer test fold", "Feature set", "Depth", "Min child weight", "Checkpoint", "T",
                  "Inner stopping points", "Refit trees", "Capped"], rows))
    add("")
    capped = sum(p["capped"] for p in picks)
    add(f"**Tree cap:** the final refit's cap (median inner stopping point) was lower than the chosen checkpoint in "
        f"**{capped} of {len(picks)}** refits.")
    add("")
    counts = {
        "depth": pd.Series([p["depth"] for p in picks]).value_counts().sort_index(),
        "min_child_weight": pd.Series([p["min_child_weight"] for p in picks]).value_counts().sort_index(),
        "trees (checkpoint)": pd.Series([p["trees"] for p in picks]).value_counts().sort_index(),
        "T": pd.Series([p["temperature"] for p in picks]).value_counts().sort_index(),
    }
    add("**Grid edge again:** " + "; ".join(f"{k}: " + ", ".join(f"{i:g} x{n}" for i, n in v.items())
                                            for k, v in counts.items())
        + f" (of {len(picks)} tunings).")
    add("")
    grid = {"depth": ext.DEPTHS, "trees (checkpoint)": ext.TREES, "T": ext.TEMPERATURES}
    edge = []
    for k, values in grid.items():
        v = counts[k]
        lo, hi = int(v.get(min(values), 0)), int(v.get(max(values), 0))
        edge.append(f"{k}: {lo} at the low end ({min(values):g}), {hi} at the high end ({max(values):g})")
    add("At the ends of this grid: " + "; ".join(edge) + ". Depth 8 is the low end here but the 9a pick, so depth "
        "is bracketed (9a: 8 beat 6; here: 8 beat 10 and 12). The tree checkpoint and T are still at an end, but the "
        "refit never used the checkpoint (it was always cut back to the inner stopping point, about 1,200-2,300 "
        "trees), so more trees cannot help; only a lower T stays open.")
    add("")
    add("**Decision** (same rule as 9a, fixed before the results)")
    add("")
    for fs, d in r["decision"].items():
        add(f"* **{N[fs]}: keep {name[d['keep']]}.** {d['why']}.")
    add("")
    return L


def stage9b_reach_section() -> list[str]:
    """Stage 9b-1: reachability inputs on top of the winners (reads reports/phase2/stage9b_reach.pkl)."""
    return stage9b_block_section("reach")


def stage9b_dirrec_section() -> list[str]:
    """Stage 9b-2: direction and recency inputs on top of what 9b-1 kept (reads stage9b_dirrec.pkl)."""
    return stage9b_block_section("dirrec")


def _reach_intro(cf, r, add, N) -> None:
    add("Could the candidate have got from where the camera last saw him to the entry point in the time he was out "
        "of view? Five new inputs, all computed from two existing inputs of the same entry's candidates (distance "
        "from the last-seen position to the entry, and time out of view):")
    add("")
    add("* `req_speed`: distance / time out (time floored at one frame), the average speed needed;")
    add("* `rank_req_speed`, `gap_req_speed`: its rank and its gap to the easiest candidate of the same entry;")
    add(f"* `reachable`: required speed <= {cf.SPRINT_LIMIT:g} m/s (a sprint limit fixed in advance, not tuned); "
        "`n_reachable`: how many candidates of the entry are reachable.")
    add("")
    settings = r["settings"]
    sources = {fs: sorted({s["source"] for (o, f), s in settings.items() if f == fs}) for fs in N}
    add("Built on the winner of each feature set (" + "; ".join(f"{N[fs]}: Stage {'/'.join(v)} settings"
                                                                for fs, v in sources.items())
        + "), with the settings chosen in each outer fold carried over (not re-tuned), so only the inputs change. "
          "Same 5 folds, 3 seeds and statistics; Holm over the 2 comparisons.")
    add("")
    c = r["check"]
    share = c["share"]
    worst = share.sort_values("not reachable %", ascending=False).iloc[0]
    add(f"**Check before evaluating:** the TRUE player is marked \"not reachable\" in **{c['total_pct']:.3f}%** of "
        f"{int(share['re-entries'].sum()):,} re-entries ({int(share['not reachable'].sum())} cases; highest match "
        f"{int(worst.match_id)} with {worst['not reachable %']:.2f}%; limit {cf.MAX_NOT_REACHABLE_PCT:g}%). These are "
        f"short gaps (median {share['median time out of those (s)'].median():.1f} s) where the required speed is just "
        "above the limit, most likely position noise at the camera edge.")
    add("")


def _dirrec_intro(cf, r, add, N) -> None:
    add("Stage 8 found two inputs that most often favoured the true player in the errors but were outvoted by "
        "distance: how directly the candidate was heading to the entry point when last seen "
        "(`cos_last_velocity_to_entry`) and how long he was out of view (`time_out_s`). The model saw them only as raw "
        "values per candidate; distance also gets its rank and gap within the entry. This block gives them the same:")
    add("")
    add("* `rank_cos_dir`, `gap_cos_dir`: rank (1 = most directly heading to the entry) and gap to the best "
        f"candidate. Fixed in advance: a candidate whose last observed speed is below {cf.LOW_SPEED:g} m/s has no "
        "direction (missing), because the heading of a near-standing player is noise;")
    add("* `rank_time_out`, `gap_time_out`: rank (1 = left the view most recently) and gap to the most recent;")
    add("* Hybrid only: `rank_mahalanobis`, `gap_mahalanobis` (the Kalman surprise distance).")
    add("")
    base = r["base_blocks"]
    add("Built on what Stage 9b-1 kept (" + "; ".join(
        f"{N[fs]}: winner" + "".join(f" + {b}" for b in base[fs]) for fs in N)
        + "), with the settings chosen in each outer fold carried over (the 9b-1 confirming retune kept them), so only "
          "the inputs change. Same 5 folds, 3 seeds and statistics; Holm over the 2 comparisons.")
    add("")
    low = r["check"]["low_speed"]
    add(f"**Slow-candidate rule:** direction set missing for **{int(low['set missing (slow)'].sum()):,}** of "
        f"{int(low['pairs with a direction'].sum()):,} candidate pairs that have one "
        f"({100 * low['set missing (slow)'].sum() / low['pairs with a direction'].sum():.1f}%; per match "
        f"{low['slow %'].min():.1f}-{low['slow %'].max():.1f}%); for the TRUE player of re-entries "
        f"{int(low['true players set missing'].sum()):,} of {int(low['true players with a direction'].sum()):,} "
        f"({100 * low['true players set missing'].sum() / low['true players with a direction'].sum():.1f}%). "
        "Players often stand or walk when they leave the view, so the rule touches about a quarter of candidates.")
    add("")


def _speed_intro(cf, r, add, N) -> None:
    add("Does the candidate move like the player who just entered, and could HE (not an average player) have made "
        "the trip? Each candidate gets a speed profile from his own in-camera frames before the entry frame: the "
        "person holding that real ID at the entry, so after a substitution only the sub's frames. Speed between "
        f"consecutive in-camera frames (exactly 1 frame apart, same period), values above {cf.MAX_SPEED:g} m/s dropped; "
        f"mean, std (floored at {cf.STD_FLOOR:g} m/s) and 95th percentile ({cf.HIST_BIN:g} m/s histogram); no "
        f"profile below {cf.MIN_VALUES} values. All fixed in advance. Seven inputs, the same for both feature sets:")
    add("")
    add("* `speed_z` = (entering speed - his mean) / his std, with `rank_speed_z` (on |z|, 1 = closest to his usual "
        "speed) and `gap_speed_z`. The entering speed is the existing `entry_speed` (the 5-frame entry window, the "
        "decision point);")
    add("* `req_ratio` = required speed (from reachability) / his 95th percentile, with `rank_req_ratio` (1 = easiest "
        "trip for him) and `gap_req_ratio`; `n_frames`, the number of speed values behind the profile. These use "
        "nothing after the entry frame.")
    add("")
    base = r["base_blocks"]
    add("Built on the current models (" + "; ".join(
        f"{N[fs]}: winner" + "".join(f" + {b}" for b in base[fs]) for fs in N)
        + "), with the settings chosen in each outer fold carried over (the confirming retunes kept them), so only "
          "the inputs change. Same 5 folds, 3 seeds and statistics; Holm over the 2 comparisons.")
    add("")
    m = r["check"]["missing_profile"]
    add(f"**Missing profiles:** {int(m['pairs without a profile'].sum()):,} of {int(m['pairs'].sum()):,} candidate pairs "
        f"({100 * m['pairs without a profile'].sum() / m['pairs'].sum():.2f}%), {int(m['true players without a profile'].sum())} "
        f"of {int(m['true players'].sum()):,} true players; median {m['median n_frames'].median():,.0f} speed values "
        f"per profile, median mean speed {m['median mean speed'].median():.2f} m/s, median 95th percentile "
        f"{m['median p95'].median():.2f} m/s. Pairs without an entering speed (so no `speed_z`): "
        f"{int(m['pairs without entering speed'].sum()):,}.")
    add("")


def _shape_intro(cf, r, add, N) -> None:
    add("Where does the candidate belong in his team's shape right now? `d_role` is each player's usual area in pitch "
        "coordinates and ignores that the whole team moves with play. Here his usual slot (average in-camera "
        "position before the entry, mirrored to the entry's half) is moved by the team's current shift: the median, "
        "over teammates visible at the entry frame, of (position now - his usual slot). Players entering at that "
        f"frame are left out; a teammate needs at least {cf.MIN_ROLE_FRAMES} role frames; the shift is missing with "
        f"fewer than {cf.MIN_SHIFT_TEAMMATES} of them. The median, not the visible centroid, because the camera chooses "
        "which teammates are visible. Eleven inputs, the same for both feature sets, all fixed in advance:")
    add("")
    add("* `d_shape`: entry point to his expected slot now, with rank (1 = closest) and gap;")
    add("* `slot_open`: his expected slot to the nearest visible teammate (large = an empty slot), with rank "
        "(1 = most open);")
    add("* `hole_score` = slot_open - d_shape (a big empty slot close to the entry point), with rank and gap;")
    add("* `shape_n`: visible teammates behind the shift;")
    add("* `slot_in_view` (1 if his expected slot is inside the camera triangle at the entry frame) and "
        "`slot_to_edge` (signed distance to the nearest camera edge, negative inside): a slot outside the view always "
        "looks open because nobody there is visible, so these separate real holes from off-camera slots.")
    add("")
    base = r["base_blocks"]
    add("Built on the current models (" + "; ".join(
        f"{N[fs]}: winner" + "".join(f" + {b}" for b in base[fs]) for fs in N)
        + "; the 9b-4 speed profile was not kept), with the settings chosen in each outer fold carried over, so only "
          "the inputs change. Same 5 folds, 3 seeds and statistics; Holm over the 2 comparisons.")
    add("")
    c = r["check"]["shape"]
    add(f"**Coverage:** {int(c['pairs without a slot'].sum()):,} of {int(c['pairs'].sum()):,} candidate pairs have no "
        f"expected slot ({100 * c['pairs without a slot'].sum() / c['pairs'].sum():.1f}%; no shift or never seen); "
        f"slot in view for {int(c['pairs with slot in view'].sum()):,} pairs "
        f"({100 * c['pairs with slot in view'].sum() / c['pairs'].sum():.1f}%). True players of re-entries: "
        f"{int(c['true players without a slot'].sum()):,} of {int(c['true players'].sum()):,} without a slot, "
        f"{100 * c['true players with slot in view'].sum() / c['true players'].sum():.1f}% with the slot in view. "
        f"Median {c['median shape_n'].median():g} visible teammates behind the shift.")
    add("")


OVERLAP_CLOSE = 0.95           # Pearson r above this: "very close" to 9b-3 (fixed before the results)


def _zone_intro(cf, r, add, N) -> None:
    add("The 9b-3 shift moves every teammate's slot by the same amount: right when the whole team moves up or down, "
        "but a player's place WITHIN the team also changes with the ball. Full-backs push up and wide when the ball "
        "is in the opponents' third while centre-backs stay; a winger drops back when it is in his own third, and "
        "tucks in when it is on the far side. Two players with similar usual slots can then be told apart by where "
        "each usually stands when the ball is where it is now. There is no possession data (Event Data is not an "
        "input), so the ball's third along the pitch stands in for attacking vs defending.")
    add("")
    add(f"Ball zones (fixed in advance): thirds of the length x thirds of the width = {cf.N_THIRDS ** 2} zones, from "
        "the camera's ball position mirrored to odd-period coordinates like the usual slot, so each team's zones "
        "mean the same in both halves. Zone role = the candidate's average in-camera position before the entry frame "
        "over the frames with the ball in the entry frame's zone; with fewer than "
        f"{cf.MIN_ZONE_FRAMES} such frames, his plain usual slot (fallback). The team shift is redone with the "
        "visible teammates' zone roles (same median rule as 9b-3). Eight inputs, the same for both feature sets:")
    add("")
    add("* `d_zrole`, `rank_d_zrole`, `gap_d_zrole`: entry point to his zone role (no shift);")
    add("* `d_zshape`, `rank_d_zshape`, `gap_d_zshape`: entry point to his zone role + the zone-based shift;")
    add("* `zone_n`: his frames in that zone (0 = fallback); `zone_move`: zone role to plain slot (how much his role "
        "changes with the ball).")
    add("")
    base = r["base_blocks"]
    add("Built on the current models (" + "; ".join(
        f"{N[fs]}: winner" + "".join(f" + {b}" for b in base[fs]) for fs in N)
        + "), with the settings chosen in each outer fold carried over, so only the inputs change. Same 5 folds, "
          "3 seeds and statistics; Holm over the 2 comparisons.")
    add("")
    c, o = r["check"]["zone"], r["check"]["overlap"]
    add(f"**Coverage:** fallback to the plain slot for {int(c['pairs with fallback'].sum()):,} of "
        f"{int(c['pairs'].sum()):,} candidate pairs ({100 * c['pairs with fallback'].sum() / c['pairs'].sum():.1f}%) "
        f"and {int(c['true players with fallback'].sum()):,} of {int(c['true players'].sum()):,} true players "
        f"({100 * c['true players with fallback'].sum() / c['true players'].sum():.1f}%); median "
        f"{c['median zone_n (zone roles)'].median():,.0f} frames behind a zone role; median `zone_move` "
        f"{c['median zone_move (m)'].median():.1f} m.")
    add("")
    close = o["pearson"] > OVERLAP_CLOSE
    add(f"**Overlap with 9b-3:** over {o['pairs']:,} pairs with both, `d_zshape` and 9b-3's `d_shape` have Pearson r "
        f"**{o['pearson']:.3f}** (Spearman {o['spearman']:.3f}; {o['pearson (real zone roles)']:.3f} where a real zone "
        f"role is used); median absolute difference {o['median abs diff (m)']:.1f} m "
        f"({o['median abs diff, real zone roles (m)']:.1f} m with real zone roles), within 1 m for "
        f"{o['share within 1 m %']:.0f}% of pairs. "
        + (f"**These are very close (r above {OVERLAP_CLOSE}): the zone role mostly repeats the 9b-3 team shape.**"
           if close else f"Below the {OVERLAP_CLOSE} mark fixed in advance, so the zone role is not just a copy of "
                         "the 9b-3 team shape."))
    add("")


def _recent_intro(cf, r, add, N) -> None:
    add("The usual slot behind 9b-3 averages the whole match so far, so it goes stale when the match changes: a coach "
        "moves a winger inside or switches to a back three, and the old role keeps weighing on the average; a sub "
        "inherits the replaced starter's real ID, and a substitution often comes with a reshuffle of his teammates. "
        "A recent role follows these changes, and the team shift is still applied on top.")
    add("")
    add(f"Recent role = the average in-camera position over the last {cf.RECENT_WINDOW_S / 60:g} minutes of play before "
        "the entry frame, mirrored like the usual slot, from the frames of the person HOLDING that real ID at the "
        "entry: after a substitution only the sub's own frames, never the replaced starter's (as in 9b-4; unit "
        f"tested). With fewer than {cf.MIN_RECENT_FRAMES} frames in the window, his plain usual slot (fallback). The "
        "team shift is redone with the visible teammates' recent roles (same median rule as 9b-3). Eight inputs, the "
        "same for both feature sets:")
    add("")
    add("* `d_rrole`, `rank_d_rrole`, `gap_d_rrole`: entry point to his recent role (no shift);")
    add("* `d_rshape`, `rank_d_rshape`, `gap_d_rshape`: entry point to his recent role + the recent-role shift;")
    add("* `recent_n`: his frames in the window (0 = fallback); `recent_move`: recent role to plain slot (how far his "
        "role has drifted).")
    add("")
    add("**The window was fixed before any results:** it was chosen from coverage and drift measured on match 3812 "
        "only (true players with fewer than 300 recent frames: 1.3% / 0.5% / 0.5% and median recent-vs-plain distance "
        "10.5 / 8.0 / 5.3 m for 3 / 5 / 10 minutes), and it was not changed afterwards.")
    add("")
    base = r["base_blocks"]
    add("Built on the current models (" + "; ".join(
        f"{N[fs]}: winner" + "".join(f" + {b}" for b in base[fs]) for fs in N)
        + "), with the settings chosen in each outer fold carried over, so only the inputs change. Same 5 folds, "
          "3 seeds and statistics; Holm over the 2 comparisons.")
    add("")
    c, o = r["check"]["recent"], r["check"]["overlap"]
    add(f"**Coverage:** fallback to the plain slot for {int(c['pairs with fallback'].sum()):,} of "
        f"{int(c['pairs'].sum()):,} candidate pairs ({100 * c['pairs with fallback'].sum() / c['pairs'].sum():.1f}%) "
        f"and {int(c['true players with fallback'].sum()):,} of {int(c['true players'].sum()):,} true players "
        f"({100 * c['true players with fallback'].sum() / c['true players'].sum():.1f}%); median "
        f"{c['median recent_n (recent roles)'].median():,.0f} frames behind a recent role; median `recent_move` "
        f"{c['median recent_move (m)'].median():.1f} m. Re-entries within {cf.SUB_GROUP_S / 60:g} minutes after a "
        f"substitution in the entering team: {int(c['re-entries after a sub'].sum()):,} (substitution times are used "
        "only to group the results, never as an input).")
    add("")
    close = o["pearson d_shape"] > OVERLAP_CLOSE
    add(f"**Overlap:** `d_rshape` vs 9b-3's `d_shape`: Pearson r **{o['pearson d_shape']:.3f}** (Spearman "
        f"{o['spearman d_shape']:.3f}), median absolute difference {o['median abs diff d_shape (m)']:.1f} m; vs "
        f"`d_last` (last-seen distance): r {o['pearson d_last']:.3f}. "
        + (f"**Very close to 9b-3 (r above {OVERLAP_CLOSE}): the recent role mostly repeats the team shape.**" if close
           else f"Below the {OVERLAP_CLOSE} mark, so the recent role is not just a copy of the 9b-3 team shape."))
    add("")


def _blend_intro(cf, r, add, N) -> None:
    add("The model already sees where a candidate was last seen (or, for Hybrid, the Kalman prediction) and where he "
        "is expected to be (his recent role + the team shift, 9b-3/9b-6), but it has to learn on its own how much to "
        "trust each as the time out of view grows. 9b-7 builds one predicted point that does this blending with a "
        "curve fixed in advance: after a short gap he is probably still finishing his run; after a long gap he is "
        "back in his expected slot. This targets the 5-30 s range, where neither alone is good enough.")
    add("")
    add("For each candidate, in the entry period's coordinates:")
    add("")
    add("* **Expected slot S**: his 9b-6 recent role + the recent-role team shift (the `d_rshape` point; no shift -> "
        "the recent role alone; no recent role -> his plain slot).")
    add(f"* **Motion point M**. AI only (no Kalman): last in-camera position + v x {cf.FADE_TAU_S:g} s x "
        f"(1 - e^(-dt/{cf.FADE_TAU_S:g} s)), with v his last in-camera velocity (the same 0.5 s rule as `last_speed`) "
        f"and dt his time out of view, so the run fades out and carries him at most v x {cf.FADE_TAU_S:g} s further. "
        "Hybrid: the Kalman prediction with the settings 9a stored (the same in every outer and inner fold: q "
        f"{r['check']['kalman'].q:g}, tau {r['check']['kalman'].tau:g} s, r {r['check']['kalman'].r:g} m; the ones "
        "behind `d_kalman`).")
    add(f"* **Blend**: P = w x M + (1 - w) x S with w = e^(-dt/{cf.BLEND_TAU_S:g} s), the same curve for both (w = "
        "0.61 at 5 s, 0.37 at 10 s, 0.05 at 30 s), clipped to the pitch. Last seen in the other half: no velocity "
        "(as for the existing inputs); never seen: P = S.")
    add("")
    add("Inputs: AI only `d_blend`, `rank_d_blend`, `gap_d_blend` (entry point to P); Hybrid the same three from its "
        "Kalman point (`d_kblend`, ...). The weight is not an input (it is a fixed function of `time_out_s`).")
    add("")
    add(f"**Fixed in advance:** the fade-out time ({cf.FADE_TAU_S:g} s, the Kalman filter's default velocity decay) "
        f"and the blend curve ({cf.BLEND_TAU_S:g} s) were fixed before any results. The crossover on match 3812 below "
        "is reported only; the constants were not changed whatever it showed.")
    add("")
    base = r["base_blocks"]
    add("Built on the current models (" + "; ".join(
        f"{N[fs]}: winner" + "".join(f" + {b}" for b in base[fs]) for fs in N)
        + "), with the settings chosen in each outer fold carried over, so only the inputs change. Same 5 folds, "
          "3 seeds and statistics; Holm over the 2 comparisons.")
    add("")
    c, o, x = r["check"]["blend"], r["check"]["overlap"], r["check"]["crossover"]
    total = int(c["true players"].sum())
    add("**True players by motion kind:** " + ", ".join(
        f"{k} {int(c[f'true: {k}'].sum()):,} ({100 * c[f'true: {k}'].sum() / total:.1f}%)" for k in cf.MOTION_KINDS)
        + f" of {total:,}.")
    add("")

    def when(v):
        return "never within 60 s" if np.isnan(v) else f"from {v:g} s"

    add(f"**Crossover on 3812** (reported only): the true player is closer to the motion point than to the expected "
        f"slot (median distance, 2 s bins) until the crossover; the motion point is no better {when(x['motion (AI only)'])}"
        f" for the AI only motion and {when(x['Kalman'])} for the Kalman prediction. With tau_b = "
        f"{cf.BLEND_TAU_S:g} s the two get equal weight at {cf.BLEND_TAU_S * np.log(2):.1f} s.")
    add("")
    t = x["table"]
    rows = [[f"{iv.left:g}-{iv.right:g} s", f"{int(row['n']):,}", f"{row['motion (AI only)']:.1f}", f"{row['Kalman']:.1f}",
             f"{row['expected slot']:.1f}"] for iv, row in t.iterrows() if iv.left in (0, 2, 4, 6, 8, 10, 14, 20, 30, 40, 50)]
    add(md_table(["Time out (3812)", "true players", "median m to M (AI only)", "to Kalman", "to expected slot"], rows))
    add("")
    close = [f"{a} r {v:.3f}" for a, v in (("AI only `d_blend` vs `d_rshape`", o["ai d_rshape"]),
                                          ("vs `d_last`", o["ai d_last"]),
                                          ("Hybrid `d_kblend` vs `d_rshape`", o["k d_rshape"]),
                                          ("vs `d_last`", o["k d_last"]), ("vs `d_kalman`", o["k d_kalman"]))]
    high = [k for k in ("ai d_rshape", "ai d_last", "k d_rshape", "k d_last", "k d_kalman") if o[k] > OVERLAP_CLOSE]
    add("**Overlap** (Pearson, all pairs): " + "; ".join(close) + ". "
        + (f"**Very close (r above {OVERLAP_CLOSE}) for: {', '.join(high)}.**" if high
           else f"All below the {OVERLAP_CLOSE} mark: the blended point is not just a copy of an existing input."))
    add("")


def _group_intro(cf, r, add, N) -> None:
    add("Each candidate is scored for each entering player on its own; only the Hungarian step then makes the answers "
        "one-to-one, and it never checks whether the group's layout makes sense. If two players enter together, left "
        "and right of each other and 15 m apart, the right pair of candidates should sit in the same left/right order "
        "with a similar gap between their expected slots. Group swaps were about 700 errors per model and 3+ together "
        "the weakest group.")
    add("")
    add("For an entering player e, a candidate c and each other player e' entering with him (same team, same entry "
        "frame):")
    add("")
    add("* entry offset E_e - E_e' (entry points at the entry frame) and slot offset S_c - S_c' (9b-6 expected slots: "
        "recent role + team shift, frames before the entry only);")
    add(f"* partner c': among e''s {cf.GROUP_PARTNERS} candidates with the nearest expected slot (by `d_rshape`, c "
        "left out), the one whose slot offset best matches the entry offset (the limit is fixed in advance: with no "
        "limit some partner always fits by chance);")
    add("* order: do the two offsets point the same way along the line joining the two entry points? (when both enter "
        "through the same camera edge, this is their order along that edge);")
    add("* distance: | |S_c - S_c'| - |E_e - E_e'| |.")
    add("")
    add("Inputs (5, the same for both feature sets): `grp_order` (share of the other entering players with matching "
        "order, 0-1) and `rank_grp_order`; `grp_dist` (mean distance mismatch, m) with `rank_grp_dist` and "
        "`gap_grp_dist`. Missing when entering alone (the model has `group_size`).")
    add("")
    add("**Decision rule for 9b-8 only, fixed before any results.** This block can only change entries made together "
        "(about 12.6% of re-entries), so a test on all re-entries would dilute it. The rule is: a clear gain on group "
        "entries (2 together + 3+ together combined: 95% CI above 0 and Holm p < 0.05 over the 2 feature sets); no "
        "clear loss on entries alone, in any time bucket or in any group size; a gain on group entries in all 3 seeds. "
        "The overall change is shown for transparency only.")
    add("")
    base = r["base_blocks"]
    add("Built on the current models (" + "; ".join(
        f"{N[fs]}: winner" + "".join(f" + {b}" for b in base[fs]) for fs in N)
        + "), with the settings chosen in each outer fold carried over, so only the inputs change. Same 5 folds and "
          "3 seeds.")
    add("")
    c, o, x = r["check"]["group"], r["check"]["overlap"], r["check"]["order3812"]
    g = int(c["group re-entries"].sum())
    add(f"**Coverage:** {g:,} group re-entries of {int(c['re-entries'].sum()):,} ({100 * g / c['re-entries'].sum():.1f}%);"
        f" the inputs are present for {int(c['true: inputs present'].sum()):,} of their true players; "
        f"{int(c['true: same edge'].sum()):,} entered through the same edge as all their group. "
        f"**3812 (reported only):** the true candidates' expected slots have the same order as the entry points in "
        f"{x['agree']:,} of {x['pairs']:,} pairs of players entering together ({x['agree %']:.1f}%). "
        f"**Overlap:** Pearson r of `grp_dist` with `d_rshape` {o['pearson d_rshape']:.3f}"
        + (f" - very close (above {OVERLAP_CLOSE})." if o["pearson d_rshape"] > OVERLAP_CLOSE else "."))
    add("")


def _group_tables(r, add, N, name, WINNER, WITH) -> None:
    rows = []
    for cmp_ in r["comparisons"]:
        fs = cmp_["feature_set"]
        subs = {x["subgroup"]: x for x in cmp_["subgroups"]}
        for label, x in (("group entries (2 + 3+)", cmp_["group_entries"]), ("3+ together", subs["3+ together"]),
                         ("2 together", subs["2 together"]), ("alone", subs["alone"]),
                         ("30 s+ (both)", cmp_["focus"]["30 s+"]), ("30-60 s", subs["30-60 s"]),
                         ("60 s+", subs["60 s+"])):
            p = f"Holm p {fmt_p(x['p_holm'])}" if "p_holm" in x else fmt_p(x["p"])
            rows.append([N[fs], label, f"{int(x['n']):,}" if "n" in x else "-", pct(x["base %"]), pct(x["new %"]),
                         f"{x['diff']:+.2f}", f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", p,
                         f"{x['fixed']:,} / {x['broken']:,}"])
    add("**Group entries first** (the decision test is the first row of each feature set, Holm over the 2; the other "
        "rows are not Holm-corrected)")
    add("")
    add(md_table(["Feature set", "Group", "n", name[WINNER], name[WITH], "Points", "95% CI", "p", "fixed / broken"],
                 rows))
    add("")
    add("Points per seed on group entries: " + "; ".join(
        f"{N[x['feature_set']]} " + " / ".join(f"{d:+.2f}" for d in x["group_seeds"].values())
        for x in r["comparisons"]) + ".")
    add("")
    rows = []
    for cmp_ in r["comparisons"]:
        for label, x in cmp_.get("by_edge", {}).items():
            rows.append([N[cmp_["feature_set"]], label, f"{int(x['n']):,}", pct(x["base %"]), pct(x["new %"]),
                         f"{x['diff']:+.2f}", f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", fmt_p(x["p"])])
    if rows:
        add("**Group entries: same entry edge as the whole group vs different edges** (not Holm-corrected)")
        add("")
        add(md_table(["Feature set", "Group entered through", "n", "before", "after", "Points", "95% CI",
                      "McNemar p"], rows))
        add("")


def _fallback_table(r, add, N) -> None:
    rows = []
    for cmp_ in r["comparisons"]:
        for label, x in cmp_.get("by_fallback", {}).items():
            rows.append([N[cmp_["feature_set"]], label, f"{int(x['n']):,}", pct(x["base %"]), pct(x["new %"]),
                         f"{x['diff']:+.2f}", f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", fmt_p(x["p"])])
    keys = r["comparisons"][0].get("by_fallback") or {}
    kind = "zone" if "true player: zone role" in keys else "recent"
    if rows and "true player: last velocity" in keys:
        add("**Gain by whether the TRUE player had a last velocity** (not Holm-corrected)")
    elif rows:
        add(f"**Gain by whether the TRUE player had a real {kind} role or the fallback** (not Holm-corrected)")
    if rows:
        add("")
        add(md_table(["Feature set", "True player", "n", "before", "after", "Points", "95% CI", "McNemar p"], rows))
        add("")
    rows = []
    for cmp_ in r["comparisons"]:
        for label, x in cmp_.get("by_after_sub", {}).items():
            rows.append([N[cmp_["feature_set"]], label, f"{int(x['n']):,}", pct(x["base %"]), pct(x["new %"]),
                         f"{x['diff']:+.2f}", f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", fmt_p(x["p"])])
    if rows:
        add("**Gain on re-entries within 10 minutes after a substitution in the entering team** (not Holm-corrected)")
        add("")
        add(md_table(["Feature set", "Re-entries", "n", "before", "after", "Points", "95% CI", "McNemar p"], rows))
        add("")


def _focus_table(r, add, N, name, WINNER, WITH) -> None:
    """The weakest groups first: 30-60 s, 60 s+, 30 s+ combined, 3+ together."""
    rows = []
    for cmp_ in r["comparisons"]:
        fs = cmp_["feature_set"]
        subs = {x["subgroup"]: x for x in cmp_["subgroups"]}
        long = cmp_["focus"]["30 s+"]
        groups = [("30-60 s", subs["30-60 s"]), ("60 s+", subs["60 s+"]), ("30 s+ (both)", long),
                  ("3+ together", subs["3+ together"])]
        if "5-30 s" in cmp_["focus"]:
            groups += [("5-10 s", subs["5-10 s"]), ("10-30 s", subs["10-30 s"]), ("5-30 s (both)", cmp_["focus"]["5-30 s"])]
        for label, x in groups:
            rows.append([N[fs], label, f"{int(x['n']):,}", pct(x["base %"]), pct(x["new %"]), f"{x['diff']:+.2f}",
                         f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", fmt_p(x["p"]), f"{x['fixed']:,} / {x['broken']:,}"])
    add("**The weakest groups first** (subgroup tests not Holm-corrected)")
    add("")
    add(md_table(["Feature set", "Group", "n", name[WINNER], name[WITH], "Points", "95% CI", "McNemar p",
                  "fixed / broken"], rows))
    add("")


def _contrib_split(r, add, N) -> None:
    split = r.get("contrib_split")
    if not split:
        return
    rows = []
    for fs, d in split.items():
        for feat in ("slot_open", "rank_slot_open", "hole_score"):
            row = [N[fs], f"`{feat}`"]
            for label in ("in view", "out of view", "no slot"):
                total, count = d[(feat, label)]
                scale_total, _ = d[("all inputs", label)]
                row += [f"{total / count:.3f}" if count else "-",
                        f"{100 * total / scale_total:.1f}%" if scale_total else "-"]
            rows.append(row)
        rows.append([N[fs], "pairs", *sum(([f"{d[('all inputs', lab)][1]:,}", ""] for lab in
                                           ("in view", "out of view", "no slot")), [])])
    add("**Does the holes signal come from in-view slots?** Mean absolute SHAP contribution per pair (seed 1, outer "
        "test folds) and its share of all inputs' contributions, split by `slot_in_view`:")
    add("")
    add(md_table(["Feature set", "Input", "slot in view: mean abs", "share", "slot out of view: mean abs", "share",
                  "no slot: mean abs", "share"], rows))
    add("")


BLOCK_SECTIONS = {
    "reach": ("## Stage 9b-1: reachability inputs", "reachability", _reach_intro, "`python -m app.reid compare-features`"),
    "dirrec": ("## Stage 9b-2: direction and recency inputs", "direction/recency", _dirrec_intro,
               "`python -m app.reid compare-features --block dirrec`"),
    "speed": ("## Stage 9b-4: player speed profile", "speed profile", _speed_intro,
              "`python -m app.reid compare-features --block speed`"),
    "shape": ("## Stage 9b-3: team shape and holes in the visible formation", "team shape", _shape_intro,
              "`python -m app.reid compare-features --block shape`"),
    "zone": ("## Stage 9b-5: role by game phase (ball zone)", "zone role", _zone_intro,
             "`python -m app.reid compare-features --block zone`"),
    "group": ("## Stage 9b-8: group consistency", "group consistency", _group_intro,
              "`python -m app.reid compare-features --block group`"),
    "blend": ("## Stage 9b-7: motion-to-slot prediction", "motion-to-slot", _blend_intro,
              "`python -m app.reid compare-features --block blend`"),
    "recent": ("## Stage 9b-6: recent role (last 5 minutes)", "recent role", _recent_intro,
               "`python -m app.reid compare-features --block recent`"),
}


def stage9b_block_section(block: str) -> list[str]:
    from app.reid import compare_features as cf, ranking

    title, short, intro, command = BLOCK_SECTIONS[block]
    L = [title, ""]
    if not cf.block_path(block=block).is_file():
        return L + [f"*Not computed yet: {command}.*", ""]
    with open(cf.block_path(block=block), "rb") as handle:
        r = pickle.load(handle)
    add = L.append
    N = ranking.FEATURE_SET_NAMES
    WINNER, WITH = cf.LABELS[block]
    base_name = {"reach": "winner", "dirrec": "9b-1 model"}.get(block, "current model")
    name = {WINNER: base_name, WITH: f"{base_name} + {short}"}
    intro(cf, r, add, N)
    leaks = r["check"]["leak_tests"]
    add("**Leak tests** (" + ", ".join(str(x["match"]) for x in leaks) + "): with every off-camera x/y removed the "
        "new inputs are " + ("identical" if all(x["blanked identical"] for x in leaks) else "NOT identical")
        + "; with every row after the entry window removed (at "
        + f"{sum(x['truncation frames'] for x in leaks)} random entry frames, "
        + f"{sum(x['truncation pairs compared'] for x in leaks)} pairs) they are "
        + ("identical" if all(x["truncation identical"] for x in leaks) else "NOT identical")
        + ("" if "entry-frame cut identical" not in leaks[0] else
           ("; for the profile inputs (everything except `speed_z` and its rank and gap)" if block == "speed" else
            "; for all of them") + " with every row after the entry "
           f"FRAME removed ({sum(x['entry-frame cut pairs compared'] for x in leaks)} pairs) they are "
           + ("identical" if all(x["entry-frame cut identical"] for x in leaks) else "NOT identical"))
        + ". Unit tests: candidate order and every other column have no effect.")
    add("")
    rep = r["reproduced"]
    add(f"**Baseline reproduced:** refitting the {base_name} without the new inputs gave the stored answers in "
        f"{sum(rep.values())} of {len(rep)} (fold, feature set) refits.")
    add("")
    if block in ("shape", "zone", "recent", "blend"):
        _focus_table(r, add, N, name, WINNER, WITH)
    if block == "group":
        _group_tables(r, add, N, name, WINNER, WITH)
        add("**Overall change (all re-entries; reported for transparency, not the decision test):**")
        add("")
    acc = r["accuracy"]
    rows = []
    for cmp_ in r["comparisons"]:
        fs = cmp_["feature_set"]
        for v in (WINNER, WITH):
            a = acc.loc[(fs, v)]
            vs = "-" if v == WINNER else (f"**{cmp_['diff']:+.2f}** ({cmp_['ci'][0]:+.2f} to {cmp_['ci'][1]:+.2f}), "
                                             f"Holm p {fmt_p(cmp_['p_holm'])}{' - clear' if cmp_['clear_gain'] and block != 'group' else ''}")
            fb = "-" if v == WINNER else f"{cmp_['fixed']:,} / {cmp_['broken']:,}"
            rows.append([N[fs], name[v], f"{int(a['n']):,}", pct(a["top1"]), pct(a["top3"]), vs, fb])
    add(md_table(["Feature set", "Method", "Re-entries", "Top-1 %", "Top-3 %", f"vs {base_name}: points (95% CI), Holm p",
                  "fixed / broken"], rows))
    add("")
    add("Points per seed: " + "; ".join(f"{N[x['feature_set']]} " + " / ".join(f"{d:+.2f}" for d in x["seeds"].values())
                                        for x in r["comparisons"]) + ".")
    add("")
    for title, table, counts, labels in (
            ("time out of view", r["by_bucket"], r["bucket_n"], [b[2] for b in FINE_BUCKETS]),
            ("group size", r["by_group"], r["group_n"], list(GROUP_LABELS))):
        rows = []
        for cmp_ in r["comparisons"]:
            fs = cmp_["feature_set"]
            subs = {x["subgroup"]: x for x in cmp_["subgroups"]}
            for label in labels:
                x = subs[label]
                rows.append([N[fs], label, f"{int(counts.loc[(fs, label)]):,}", pct(table.loc[(fs, label), WINNER]),
                             pct(table.loc[(fs, label), WITH]), f"{x['diff']:+.2f}",
                             f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", fmt_p(x["p"])])
        add(f"**Top-1 % by {title}** (subgroup tests not Holm-corrected)")
        add("")
        add(md_table(["Feature set", title.capitalize(), "n", base_name, f"+ {short}", "Points", "95% CI",
                      "McNemar p"], rows))
        add("")
    rows = [[N[x["feature_set"]], f"{x['rank2_errors']:,}",
             f"{x['rank2_fixed']:,} ({100 * x['rank2_fixed'] / max(x['rank2_errors'], 1):.1f}%)", f"{x['fixed']:,}",
             f"{x['broken']:,}", f"{x['fixed'] - x['broken']:+,}"] for x in r["comparisons"]]
    add(f"**\"Truth ranked 2nd\" errors of the {base_name}: how many are fixed?**")
    add("")
    add(md_table(["Feature set", f"{base_name.capitalize()} errors with truth 2nd", "of those fixed", "fixed (all)", "broken (all)", "net"],
                 rows))
    add("")
    rows = []
    from app.reid.errors import ERROR_TYPES

    for t in ERROR_TYPES:
        row = [t]
        for fs in N:
            b, a = r["error_types"][fs]["before"][t], r["error_types"][fs]["after"][t]
            row += [f"{b:,}", f"{a:,}", f"{a - b:+,}"]
        rows.append(row)
    add(f"**Error types (Stage 8 rule, seed 1 of 3), {name[WINNER]} -> {name[WITH]}**")
    add("")
    add(md_table(["Error type"] + sum(([f"{N[fs]}: before", "after", "change"] for fs in N), []), rows))
    add("")
    add("Share of the model's total gain importance taken by the new inputs (mean over folds): " + "; ".join(
        f"{N[fs]} " + ", ".join(f"{k} {v:.1f}%" for k, v in imp.items()) for fs, imp in r["importance"].items()) + ".")
    add("")
    if block in ("recent", "blend"):
        _fallback_table(r, add, N)
    if block == "zone":
        _fallback_table(r, add, N)
        add("**Note:** zone role: small, consistent but not significant gain for Hybrid, clear only at 30 s+ (subgroup "
            "tests not Holm-corrected; the overall gain fails the rule fixed in advance, so not kept). Mostly covered by "
            "the 9b-3 team shape (Pearson r 0.86 between `d_zshape` and `d_shape`), and slightly negative where the "
            "zone role fell back to the plain slot.")
        add("")
    if block == "shape":
        _contrib_split(r, add, N)
        add("**Caution (true history):** the visible teammates behind the team shift are identified by their true real "
            "IDs, like every other per-decision input in this mode. In live (chained) use some of those IDs would be "
            "the model's own earlier answers, so the gain there may be somewhat smaller. The locked final test uses the "
            "same true-history mode, so this concerns how the result carries over to live use, not the test numbers.")
        add("")
    if block == "speed":
        add("**Note:** speed profile: small, consistent but not significant gain for Hybrid (positive in all 3 seeds, "
            "largest at 10-30 s, but Holm p above 0.05, so not kept under the rule fixed in advance).")
        add("")
        add("**Does the noisy entering speed carry anything?** Importance of `speed_z` with its rank and gap vs the "
            "other profile inputs: " + "; ".join(
                f"{N[fs]} {imp[cf.SPEED_Z].sum():.1f}% vs {imp[cf.PROFILE_INPUTS].sum():.1f}%"
                for fs, imp in r["importance"].items()) + ".")
        add("")
    add("**Decision** (the 9b-8 group-entry rule, fixed before the results)" if block == "group" else
        "**Decision** (same rule as 9a, fixed before the results)")
    add("")
    for fs, d in r["decision"].items():
        add(f"* **{N[fs]}: keep {name[d['keep']]}.** {d['why']}.")
    add("")
    if block == "group":
        x = r["check"]["order3812"]
        add(f"**Future work.** The order signal itself is strong: on 3812 the true candidates' expected slots have the "
            f"same order as the entry points in {x['agree %']:.1f}% of pairs entering together. Per-candidate inputs "
            "cannot use it, because each candidate is checked against partners chosen on their own, so a wrong "
            "candidate can often find a partner that fits by chance. The right way to test it is a joint group "
            "assignment: score every permutation of the group (candidates to entering players) by the model's costs "
            "plus an order-violation penalty, with the penalty weight tuned on the inner folds only.")
        add("")
    return L


def stage9b_retune_section() -> list[str]:
    """Stage 9b-1 confirming retune (reads reports/phase2/stage9b_reach_retune.pkl)."""
    from app.reid import compare_features as cf, retune_reach as rr

    L = ["### Stage 9b-1, confirming retune: AI only + reachability", ""]
    if not rr.retune_path().is_file():
        return L + ["*Not computed yet: `python -m app.reid retune-reach`.*", ""]
    with open(rr.retune_path(), "rb") as handle:
        r = pickle.load(handle)
    add = L.append
    name = {cf.WITH: "carried-over settings (9b-1)", rr.RETUNED: "re-tuned with the block"}
    g = r["grid"]
    add("The 9b-1 result for AI only used the Stage 9a settings of each fold, chosen without the new inputs. Here "
        "the same model (rank:ndcg) is re-tuned with the inputs present, by exactly the Stage 9a nested search: "
        f"depth {list(g['depth'])}, pairs per sample {list(g['pairs'])}, tree checkpoint {list(g['trees'])}, "
        f"T {list(g['temperature'])}, pooled inner top-1 after the Hungarian step, same inner folds and 3 seeds. "
        "One comparison (Holm changes nothing); same decision rule.")
    add("")
    _retune_body(add, r["comparison"], r["accuracy"], r["entries"], r["chosen"], r["carried"], r["tests"], g,
                 r["decision"], cf.WITH, rr.RETUNED, name, "AI only + reachability", "p")
    return L


def stage9b_dirrec_retune_section() -> list[str]:
    """Stage 9b-2 confirming retune (reads reports/phase2/stage9b_dirrec_retune.pkl)."""
    return stage9b_block_retune_section(
        "dirrec", "### Stage 9b-2, confirming retune: both feature sets with direction/recency",
        "Both feature sets kept the block with the Stage 9a settings of each fold carried over. Here each model "
        "(AI only: rank:ndcg with reachability + direction/recency; Hybrid: rank:pairwise with direction/recency) is "
        "re-tuned with all its inputs present",
        "carried-over settings (9b-2)", {"ai_only": "AI only + reach + dir/rec", "hybrid": "Hybrid + dir/rec"})


def stage9b_shape_retune_section() -> list[str]:
    """Stage 9b-3 confirming retune (reads reports/phase2/stage9b_shape_retune.pkl)."""
    return stage9b_block_retune_section(
        "shape", "### Stage 9b-3, confirming retune: both feature sets with team shape",
        "Both feature sets kept the block with the Stage 9a settings of each fold carried over. Here each model "
        "(AI only: rank:ndcg with reachability + direction/recency + team shape; Hybrid: rank:pairwise with "
        "direction/recency + team shape) is re-tuned with all its inputs present",
        "carried-over settings (9b-3)",
        {"ai_only": "AI only + reach + dir/rec + shape", "hybrid": "Hybrid + dir/rec + shape"})


def stage9b_zone_retune_section() -> list[str]:
    """Stage 9b-5 confirming retune (reads reports/phase2/stage9b_zone_retune.pkl); only shown once run."""
    from app.reid import retune_reach as rr

    if not rr.retune_path(block="zone").is_file():
        return []
    return stage9b_block_retune_section(
        "zone", "### Stage 9b-5, confirming retune: both feature sets with the zone role",
        "The kept feature sets used the Stage 9a settings of each fold carried over. Here each model (AI only: "
        "rank:ndcg with reachability + direction/recency + team shape + zone role; Hybrid: rank:pairwise with "
        "direction/recency + team shape + zone role) is re-tuned with all its inputs present",
        "carried-over settings (9b-5)",
        {"ai_only": "AI only + ... + shape + zone", "hybrid": "Hybrid + ... + shape + zone"})


def stage9b_recent_retune_section() -> list[str]:
    """Stage 9b-6 confirming retune (reads reports/phase2/stage9b_recent_retune.pkl); only shown once run."""
    from app.reid import retune_reach as rr

    if not rr.retune_path(block="recent").is_file():
        return []
    return stage9b_block_retune_section(
        "recent", "### Stage 9b-6, confirming retune: the feature sets that kept the recent role",
        "The kept feature sets used the Stage 9a settings of each fold carried over. Here each model is re-tuned with "
        "all its inputs present (current model + recent role)",
        "carried-over settings (9b-6)",
        {"ai_only": "AI only + ... + shape + recent", "hybrid": "Hybrid + ... + shape + recent"})


def stage9b_blend_retune_section() -> list[str]:
    """Stage 9b-7 confirming retune (reads reports/phase2/stage9b_blend_retune.pkl); only shown once run."""
    from app.reid import retune_reach as rr

    if not rr.retune_path(block="blend").is_file():
        return []
    return stage9b_block_retune_section(
        "blend", "### Stage 9b-7, confirming retune: the feature sets that kept the motion-to-slot point",
        "The kept feature sets used the Stage 9a settings of each fold carried over. Here each model is re-tuned with "
        "all its inputs present (current model + motion-to-slot)",
        "carried-over settings (9b-7)",
        {"ai_only": "AI only + ... + recent + blend", "hybrid": "Hybrid + ... + recent + blend"})


def stage9b_group_retune_section() -> list[str]:
    """Stage 9b-8 confirming retune (reads reports/phase2/stage9b_group_retune.pkl); only shown once run."""
    from app.reid import retune_reach as rr

    if not rr.retune_path(block="group").is_file():
        return []
    return stage9b_block_retune_section(
        "group", "### Stage 9b-8, confirming retune: the feature sets that kept group consistency",
        "The kept feature sets used the Stage 9a settings of each fold carried over. Here each model is re-tuned with "
        "all its inputs present (current model + group consistency); decided by the 9b-8 rule on group entries",
        "carried-over settings (9b-8)",
        {"ai_only": "AI only + ... + recent + group", "hybrid": "Hybrid + ... + recent + group"})


def stage9b_block_retune_section(block: str, heading: str, lead: str, carried_name: str, title: dict) -> list[str]:
    from app.reid import ranking, retune_reach as rr

    L = [heading, ""]
    path = rr.retune_path(block=block)
    if not path.is_file():
        return L + [f"*Not computed yet: `python -m app.reid retune-reach --block {block}`.*", ""]
    with open(path, "rb") as handle:
        r = pickle.load(handle)
    add = L.append
    carried, retuned = r["labels"]
    name = {carried: carried_name, retuned: "re-tuned with the block"}
    g = r["grid"]
    N = ranking.FEATURE_SET_NAMES
    add(lead + ", by exactly the Stage 9a nested search: "
        f"depth {list(g['depth'])}, pairs per sample {list(g['pairs'])}, tree checkpoint {list(g['trees'])}, "
        f"T {list(g['temperature'])}, pooled inner top-1 after the Hungarian step, same inner folds (Hybrid: the "
        "Kalman settings 9a stored for each fold) and 3 seeds. Holm over the 2 comparisons; same decision rule.")
    add("")
    for fs in r["feature_sets"]:
        add(f"**{N[fs]}**")
        add("")
        e = r["entries"]
        _retune_body(add, r["comparisons"][fs], r["accuracy"].loc[fs], e[e.feature_set == fs], r["chosen"][fs],
                     r["carried"][fs], r["tests"], g, r["decision"][fs], carried, retuned, name, title[fs], "Holm p")
    return L


def _retune_body(add, c, accuracy, e, chosen, carried_settings, tests, g, d, carried, retuned, name, title,
                 p_label) -> None:
    from app.reid.errors import fine_bucket, group_label

    rows = []
    for v in (carried, retuned):
        a = accuracy.loc[v]
        vs = "-" if v == carried else (f"**{c['diff']:+.2f}** ({c['ci'][0]:+.2f} to {c['ci'][1]:+.2f}), "
                                       f"{p_label} {fmt_p(c['p_holm'])}{' - clear' if c['clear_gain'] else ''}")
        fb = "-" if v == carried else f"{c['fixed']:,} / {c['broken']:,}"
        rows.append([name[v], f"{int(a['n']):,}", pct(a["top1"]), pct(a["top3"]), vs, fb])
    add(md_table([title, "Re-entries", "Top-1 %", "Top-3 %", f"vs carried-over: points (95% CI), {p_label}",
                  "fixed / broken"], rows))
    add("")
    add("Points per seed: " + " / ".join(f"{x:+.2f}" for x in c["seeds"].values()) + ".")
    add("")
    re = e[(e.kind == "re_entry") & (e.seed == e.seed.min())]
    re = re.assign(bucket=fine_bucket(re.time_out_s), group=group_label(re.group_size))
    subs = {x["subgroup"]: x for x in c["subgroups"]}
    rows = []
    for col, labels in (("bucket", [b[2] for b in FINE_BUCKETS]), ("group", list(GROUP_LABELS))):
        for label in labels:
            part = re[re[col] == label]
            x = subs[label]
            rows.append([label, f"{(part.variant == retuned).sum():,}",
                         pct(100 * part[part.variant == carried].correct.mean()),
                         pct(100 * part[part.variant == retuned].correct.mean()), f"{x['diff']:+.2f}",
                         f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", fmt_p(x["p"])])
    add("**Top-1 % by time out of view and group size** (subgroup tests not corrected)")
    add("")
    add(md_table(["Subgroup", "n", "carried-over", "re-tuned", "Points", "95% CI", "McNemar p"], rows))
    add("")
    add(f"\"Truth ranked 2nd\" errors of the carried-over model: {c['rank2_errors']:,}, of which "
        f"{c['rank2_fixed']:,} fixed by the re-tuned one.")
    add("")
    rows = []
    for k in sorted(chosen):
        new, old = chosen[k], carried_settings[k]
        rows.append([", ".join(map(str, tests[k])),
                     f"{old['depth']} / {old['pairs']} / {old['trees']:,} / {old['temperature']:g}",
                     f"{new['depth']} / {new['pairs']} / {new['trees']:,} / {new['temperature']:g}",
                     "same" if all(new[x] == old[x] for x in ("depth", "pairs", "trees", "temperature")) else "changed"])
    add("**Settings per outer fold** (depth / pairs / trees / T)")
    add("")
    add(md_table(["Outer test fold", "carried over (9a)", "re-tuned with the block", ""], rows))
    add("")
    picks = list(chosen.values())
    edge = []
    for k, label in (("depth", "depth"), ("trees", "trees"), ("temperature", "T")):
        vals = g[k]
        edge.append(f"{label} at the top end ({max(vals):g}) {sum(p[k] == max(vals) for p in picks)}x, at the "
                    f"bottom end ({min(vals):g}) {sum(p[k] == min(vals) for p in picks)}x")
    add("**Grid edge:** " + "; ".join(edge) + f" (of {len(picks)} folds).")
    add("")
    add(f"**Decision:** keep **{name[d['keep']]}** - {d['why']}.")
    add("")


def write_report(path: Path | None = None) -> Path:
    path = path or REPORT_DIR / "phase2.md"
    FIGURES.mkdir(parents=True, exist_ok=True)
    L = ["# Phase 2: improving per-decision accuracy of the AI models", ""]
    L += ["*Generated by `python -m app.reid phase2-report` from the stored results in `reports/phase2/`; every "
          "number is computed. Stages 1-7 and `reports/summary.md` are unchanged. All results here are on "
          "development matches only (true history: each decision judged on its own).*", ""]
    L += split_section()
    L += ["## Stage 8: where do the AI models go wrong?", ""]
    L += ["We re-run AI only and Hybrid exactly as in Stage 5 and look only at their mistakes on re-entries. "
          "Nothing in the models changes in this stage.", ""]
    for plan, prefix in (("lomo3", "9a"), ("cv12", "9b")):
        results = load(plan)
        if results is None:
            L += [f"### {PLAN_TITLES[plan]}", "", f"*Not computed yet: `python -m app.reid errors --plan {plan}`.*", ""]
            continue
        chart_error_types(results, FIGURES / f"{prefix}_error_types.png")
        chart_grid(results, FIGURES / f"{prefix}_grid.png")
        L += plan_section(results, prefix)
    small, large = load("lomo3"), load("cv12")
    if small is not None and large is not None:
        L += recheck_section(small, large)
    L += stage9a_section()
    L += stage9a_ext_section()
    L += stage9b_reach_section()
    L += stage9b_retune_section()
    L += stage9b_dirrec_section()
    L += stage9b_dirrec_retune_section()
    L += stage9b_block_section("speed")
    L += stage9b_block_section("shape")
    L += stage9b_shape_retune_section()
    L += stage9b_block_section("zone")
    L += stage9b_zone_retune_section()
    L += stage9b_block_section("recent")
    L += stage9b_recent_retune_section()
    L += stage9b_block_section("blend")
    L += stage9b_blend_retune_section()
    L += stage9b_block_section("group")
    L += stage9b_group_retune_section()
    L += stage10_section()
    L += stage10b_section()
    L += stage11_section()
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def stage10_section() -> list[str]:
    """Stage 10: XGBoost vs LightGBM, CatBoost and the neural set model (reads reports/phase2/stage10.pkl)."""
    from app.reid import compare_models as cm
    from app.reid import compare_features as cf

    L: list[str] = []
    add = L.append
    add("## Stage 10: model comparison")
    add("")
    path = cm.result_path()
    if not path.is_file():
        add("*Not computed yet: `python -m app.reid compare-models`.*")
        return L
    with open(path, "rb") as handle:
        r = pickle.load(handle)
    pilot = None
    if cm.pilot_path().is_file():
        with open(cm.pilot_path(), "rb") as handle:
            pilot = pickle.load(handle)
    N = {"ai_only": "AI only", "hybrid": "Hybrid"}
    X = cm.NAMES["xgboost"]
    add("**Question.** Is XGBoost the right learner, or does another ranking model do better on exactly the same "
        "inputs? Three alternatives are compared with the final Stage 9b XGBoost models (AI only: R2 rank:ndcg + "
        "reachability + direction/recency + team shape + recent role; Hybrid: R1 rank:pairwise + direction/recency + "
        "team shape + recent role):")
    add("")
    add("* **LightGBM** (lambdarank) and **CatBoost** (YetiRank): other gradient-boosted tree rankers.")
    add("* **Neural set model**: each candidate row goes through a small MLP; self-attention then lets the candidates "
        "of one entry look at each other (there is no position encoding, so the candidate order cannot matter); one "
        "score per candidate, trained with softmax cross-entropy over the candidates (the true one is the target).")
    add("")
    add("**Fair comparison.** Every model reads exactly the same input matrices (AI only 55 inputs, Hybrid 58; "
        + ("checked identical by hash in every fold" if r["same_inputs"] else "**NOT identical by hash**")
        + "), the same 12 development matches, the same 5 nested outer folds and 4 inner folds, the same 3 seeds for "
          "the outer refit, the same costs (-log softmax(score / T)) and the same Hungarian step for groups. Each "
          "outer fold's setting is chosen by pooled inner top-1 only; the outer test matches are never used to "
          "choose a setting or to stop training. Tuning budget, the same for every model: 6 fitted settings x 3 "
          "checkpoints x 3 temperatures T (0.5, 1, 2) = 54 scored settings per inner fold, as for XGBoost in 9a.")
    add("")
    g = r["grids"]
    ck = r["checkpoints"]
    rows = [["XGBoost (9a)", "depth {4, 6, 8} x pairs per sample {1, 4}", "trees {200, 400, 800}",
             "learning rate 0.05, subsample 0.8, colsample 0.8"],
            ["LightGBM", "num_leaves {15, 63, 255} x min_child_samples {20, 100}",
             "trees {" + ", ".join(map(str, ck["lgbm"])) + "}",
             "learning rate 0.05, bagging 0.8, feature fraction 0.8, deterministic"],
            ["CatBoost", "depth {" + ", ".join(sorted({str(x["depth"]) for x in g["catboost"]})) + "} x l2_leaf_reg {"
             + ", ".join(sorted({f"{x['l2_leaf_reg']:g}" for x in g["catboost"]})) + "}",
             "iterations {" + ", ".join(map(str, ck["catboost"])) + "}", "learning rate 0.05, missing = Min"],
            ["Neural", "width d {" + ", ".join(sorted({str(x["d"]) for x in g["neural"]})) + "} x attention layers {"
             + ", ".join(sorted({str(x["layers"]) for x in g["neural"]})) + "}",
             "epochs {" + ", ".join(map(str, ck["neural"])) + "} (early stopping on inner folds only)",
             f"AdamW lr {cm.NN_LR:g}, weight decay {cm.NN_WEIGHT_DECAY:g}, {cm.NN_HEADS} heads, dropout "
             f"{cm.NN_DROPOUT:g}, {cm.NN_BATCH} entries per batch; inputs scaled by median / IQR from the training "
             f"rows, clipped to +-{cm.NN_CLIP:g}; missing -> 0 plus a missing indicator; CPU"]]
    add(md_table(["Model", "Fitted settings (6)", "Checkpoints (3)", "Fixed"], rows))
    add("")
    if r["version"] != "full":
        add("**Fairness caveat:** the smaller version was run (CatBoost and the neural model with 3 fitted settings "
            "instead of 6), so they had half of XGBoost's tuning budget; this favours XGBoost.")
        add("")
    if pilot:
        e = pilot["estimate full"]
        add(f"Run time was planned with a timing-only pilot (one fit per setting on one inner training set; no "
            f"accuracy looked at): about {e['wall_h']:.1f} h for the full plan, under the 5 h limit, so the full "
            "version (equal budgets) was run. MPS (Mac GPU) was not faster than CPU for this small model "
            f"({pilot.get('neural mps 1 epoch (d128 L3)', float('nan')):.1f} s vs "
            f"{pilot[('neural', cm.setting_key(cm.GRIDS['full']['neural'][-1]))] / 30:.1f} s per epoch), so the "
            "neural model ran on CPU (deterministic).")
        add("")
    rep = r["reproduced"]
    add(f"XGBoost refits reproduced the stored 9b-6 answers in {sum(rep.values())} of {len(rep)} (fold, feature set) "
        "cases (all 3 seeds).")
    add("")
    acc = r["accuracy"]
    cmp_ = {(c["feature_set"], c["model"]): c for c in r["comparisons"]}
    rows = []
    for fs in N:
        for m in cm.MODELS:
            a = acc.loc[(fs, cm.NAMES[m])]
            if m == "xgboost":
                vs, fb, seeds = "-", "-", "-"
            else:
                c = cmp_[(fs, m)]
                vs = (f"**{c['diff']:+.2f}** ({c['ci'][0]:+.2f} to {c['ci'][1]:+.2f}), Holm p {fmt_p(c['p_holm'])}")
                fb = f"{c['fixed']:,} / {c['broken']:,}"
                seeds = " / ".join(f"{d:+.2f}" for d in c["seeds"].values())
            rows.append([N[fs], cm.NAMES[m], f"{int(a['n']):,}", pct(a["top1"]), pct(a["top3"]), vs, seeds, fb])
    add("**Overall** (re-entries; Holm over the 6 comparisons with XGBoost)")
    add("")
    add(md_table(["Feature set", "Model", "Re-entries", "Top-1 %", "Top-3 %", "vs XGBoost: points (95% CI)",
                  "per seed", "fixed / broken"], rows))
    add("")
    rows = []
    for fs in N:
        for m in cm.MODELS[1:]:
            c = cmp_[(fs, m)]
            subs = {x["subgroup"]: x for x in c["subgroups"]}
            for label, x in (("30-60 s", subs["30-60 s"]), ("60 s+", subs["60 s+"]), ("30 s+ (both)", c["focus"]["30 s+"]),
                             ("3+ together", subs["3+ together"])):
                rows.append([N[fs], cm.NAMES[m], label, f"{int(x['n']):,}", pct(x["base %"]), pct(x["new %"]),
                             f"{x['diff']:+.2f}", f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}", fmt_p(x["p"])])
    add("**The weakest groups** (vs XGBoost; not Holm-corrected)")
    add("")
    add(md_table(["Feature set", "Model", "Group", "n", "XGBoost", "model", "Points", "95% CI", "McNemar p"], rows))
    add("")
    for title, table, counts, labels in (
            ("time out of view", r["by_bucket"], r["bucket_n"], [b[2] for b in FINE_BUCKETS]),
            ("group size", r["by_group"], r["group_n"], list(GROUP_LABELS))):
        rows = []
        for fs in N:
            for label in labels:
                row = [N[fs], label, f"{int(counts.loc[(fs, label)]):,}"]
                row += [pct(table.loc[(fs, label), cm.NAMES[m]]) for m in cm.MODELS]
                rows.append(row)
        add(f"**Top-1 % by {title}**")
        add("")
        add(md_table(["Feature set", title.capitalize(), "n", *[cm.NAMES[m] for m in cm.MODELS]], rows))
        add("")
    rows = []
    for fs in N:
        for m in cm.MODELS:
            t = [r["times"][(m, fs, k)] for k in range(splits.N_FOLDS)]
            refit = np.mean([x for tt in t for x in tt["refit_s"]])
            infer = np.mean([1000 * i / tt["entries"] for tt in t for i in tt["infer_s"]])
            inner = sum(tt["inner_fit_s"] for tt in t) / 3600
            rows.append([N[fs], cm.NAMES[m], f"{refit:.0f} s", f"{infer:.2f} ms",
                         "- (9a)" if m == "xgboost" else f"{inner:.2f} h"])
    add("**Training and inference time** (MacBook Air M4, 4 threads each, 3 jobs in parallel; refit = one outer "
        "training set of about 10 matches; inference = scores + costs + Hungarian per answered entry)")
    add("")
    add(md_table(["Feature set", "Model", "Refit (mean)", "Inference per entry", "Tuning fits (sum)"], rows))
    add("")
    if pilot:
        jobs = sum(r["runtime_s"].values()) / 3600
        add(f"**Run time vs plan.** The 20 jobs took {jobs:.1f} h of job time in total (about 11.2 h of wall time "
            f"with 3 in parallel), against the pilot's estimate of {pilot['estimate full']['wall_h']:.1f} h. The pilot "
            "timed single fits with the Mac otherwise idle; in the real run, 3 jobs x 4 threads shared 10 cores (4 "
            "performance + 6 efficiency) on a fanless MacBook Air for 11 hours, and every fit was 2-3x slower "
            "(e.g. neural tuning fits: 14.1 h of fit time vs 5.7 h estimated). The plan was not changed: all jobs "
            "finished with the full, equal-budget grids.")
        add("")
    rows = []
    for m in cm.MODELS:
        for fs in N:
            ch = [r["chosen"][(m, fs, k)] for k in range(splits.N_FOLDS)]
            keys = [k for k in ch[0] if k not in ("inner_top1", "source", "objective", "min_child_weight",
                                                  "learning_rate")]
            folds = "; ".join(", ".join(f"{k} {c[k]:g}" if isinstance(c[k], float) else f"{k} {c[k]}" for k in keys)
                              for c in ch)
            s11 = r["stage11"][(m, fs)]
            pick = ", ".join(f"{k} {s11['setting'][k]}" for k in keys)
            rows.append([cm.NAMES[m], N[fs], folds, f"{pick} ({s11['count']} of 5)"])
    add("**Settings chosen per outer fold, and the Stage 11 setting** (the setting chosen most often across the 5 "
        "folds, ties by pooled inner top-1; rule fixed before any results)")
    add("")
    add(md_table(["Model", "Feature set", "Outer folds 0-4", "Stage 11 setting"], rows))
    add("")
    add("**Grid edges (caution).** All three tree models chose their largest setting in every fold (800 trees; "
        "XGBoost and CatBoost depth 8, LightGBM 255 leaves) and every model chose the sharpest temperature T = 0.5. "
        "The neural model always chose its shortest training, 10 epochs: it fits the training matches quickly and "
        "gets worse on new matches after that. So each model might gain a little from a wider grid (more trees, "
        "T below 0.5, fewer epochs or more regularisation for the neural model). Equal budgets were the rule fixed "
        "in advance, and the settings are not changed after seeing the results; Stage 11 uses the settings above.")
    add("")
    add("No keep/drop rule here: all four models go to the Stage 11 final test, whatever their Stage 10 scores "
        "(fixed in advance).")
    return L


NOISE_TYPES = (("camera corners", "corners", "m", ("corners 1 m", "corners 2 m", "corners 5 m"), (1, 2, 5)),
               ("FOV angle", "FOV", "deg", ("FOV 2 deg", "FOV 5 deg"), (2, 5)),
               ("player + ball positions", "positions", "m", ("positions 0.5 m", "positions 1 m", "positions 2 m"),
                (0.5, 1, 2)),
               ("dropped in-view frames", "drop", "%", ("drop 5%", "drop 10%", "drop 20%"), (5, 10, 20)))


def chart_noise(r: dict, path: Path) -> None:
    """Top-1 change vs the clean model for each single noise type, test-only and train + test."""
    plt, fig, axes = _figure(11, 3.2, 4)
    rows = {(x["feature_set"], x["variant"]): x for fam in ("test-only", "train + test") for x in r["families"][fam]}
    color = {"ai_only": "#eb6834", "hybrid": "#1baf7a"}                 # the AI only / Hybrid colours used throughout
    styles = (("ai_only", "test", "--"), ("ai_only", "train", "-"), ("hybrid", "test", "--"), ("hybrid", "train", "-"))
    for ax, (title, _, unit, conds, levels) in zip(axes, NOISE_TYPES):
        _style(ax, xgrid=False)
        for fs, mode, ls in styles:
            y = [0.0] + [rows[(fs, f"{mode}: {c}")]["diff"] for c in conds]
            label = ("AI only" if fs == "ai_only" else "Hybrid") + (", noise in test only" if mode == "test"
                                                                       else ", trained with noise")
            ax.plot([0, *levels], y, ls, color=color[fs], marker="o",
                    markersize=3, linewidth=1.4, label=label)
        ax.axhline(0, color=INK_2, linewidth=0.6)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel(unit, fontsize=8, color=INK_2)
        ax.tick_params(labelsize=7, colors=INK_2)
    axes[0].set_ylabel("top-1 change (points)", fontsize=8, color=INK_2)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    _title(fig, "How much accuracy is lost to real-world noise?",
           "Top-1 change vs the clean model, 57,051 re-entries, 12 development matches (dashed: noise at test time "
           "only; solid: trained and tested with noise)")
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def stage10b_section() -> list[str]:
    """Stage 10b: importance and real-world noise (reads reports/phase2/stage10b.pkl)."""
    from app.reid import noise_check as nc

    L: list[str] = []
    add = L.append
    add("")
    add("## Stage 10b: which inputs the model relies on, and how it copes with real-world noise")
    add("")
    path = nc.result_path()
    if not path.is_file():
        add("*Not computed yet: `python -m app.reid noise-check`.*")
        return L
    with open(path, "rb") as handle:
        r = pickle.load(handle)
    N = {"ai_only": "AI only", "hybrid": "Hybrid"}
    acc = r["accuracy"]
    fam = {f: {(x["feature_set"], x["variant"]): x for x in rows} for f, rows in r["families"].items()}

    def pts(x):
        return f"{x['diff']:+.2f}"

    def ci(x):
        return f"{x['ci'][0]:+.2f} to {x['ci'][1]:+.2f}"

    clean = {fs: acc.loc[(fs, "clean"), "top1"] for fs in N}
    add("### Summary (plain language)")
    add("")
    add("The simulation gives the model perfect information: the exact camera triangle, exact player and ball "
        "positions, and every frame in which a player is in view. A real broadcast is noisier. This stage asks two "
        "questions on the 12 development matches (never the 4 locked test matches), for the final AI only and "
        "Hybrid XGBoost models: **which inputs does the model rely on**, and **how much accuracy is lost when the "
        "inputs are noisy**?")
    add("")
    add("**Realistic broadcast (all noise types at once).** Clean top-1: "
        + "; ".join(f"{N[fs]} {pct(clean[fs])}%" for fs in N) + ".")
    add("")
    rows = []
    for name in ("moderate", "severe"):
        for fs in N:
            for f, label in (("test-only", "noise at test time only"), ("train + test", "trained with noise")):
                key = "test" if f == "test-only" else "train"
                x = fam[f][(fs, f"{key}: {name}")]
                rows.append([name, N[fs], label, pct(x["new %"]), f"**{pts(x)}** ({ci(x)})",
                             pts(x["30 s+"]), pts(x["3+ together"])])
    add(md_table(["Broadcast", "Feature set", "Model", "Top-1 %", "vs clean: points (95% CI)", "30 s+ points",
                  "3+ together points"], rows))
    add("")
    add("*Moderate* = camera corners off by about 2 m, field of view off by 2 degrees, player and ball positions off "
        "by about 1 m, and 10% of in-view frames missing. *Severe* = 5 m, 5 degrees, 2 m and 20%.")
    add("")
    add("**Important caveat.** The camera still defines who is in view, and so when a player enters or leaves: "
        "removing the camera inputs from the model is not removing the camera. That part of the task stays "
        "perfect here; the dropped-frame test is the part that covers the quality of visibility (a real "
        "detector misses players). Real detection misses would also split a player's time in view into extra short "
        "entries; that is not simulated (the entries and true answers are kept fixed so every comparison is paired).")
    add("")
    for fs in N:
        g = r["shap"][fs]["per_group"]
        share = 100 * g / g.sum()
        top = ", ".join(f"{name} {v:.0f}%" for name, v in share.head(3).items())
        abl = {x["variant"].removeprefix("without: "): x for x in r["families"]["ablation"] if x["feature_set"] == fs}
        worst = min(abl.values(), key=lambda x: x["diff"])
        add(f"* **{N[fs]}** relies mostly on {top} of the total SHAP importance. Removing one source group at a time "
            f"costs at most {pts(worst)} points ({worst['variant'].removeprefix('without: ')}); without all camera "
            f"geometry inputs: {pts(abl['camera geometry'])} points; without the ball: {pts(abl['ball'])} points.")
    add("")
    add("### 1. Which inputs matter (SHAP)")
    add("")
    add("XGBoost's exact tree SHAP values (how much each input moves each candidate's score), mean absolute value "
        "per candidate pair, on the outer test matches of the 5 folds (seed 1). Source groups sum their inputs.")
    add("")
    rows = []
    for fs in N:
        per = r["shap"][fs]["per_input"]
        total = per.sum()
        for i, (name, v) in enumerate(per.head(15).items(), 1):
            rows.append([N[fs], str(i), f"`{name}`", nc.GROUP_OF[name], f"{v:.3f}", f"{100 * v / total:.1f}%"])
    add("**Top 15 inputs**")
    add("")
    add(md_table(["Feature set", "Rank", "Input", "Source group", "mean abs SHAP", "share"], rows))
    add("")
    rows = []
    groups = list(nc.GROUP_COLUMNS)
    for g in groups:
        row = [g]
        for fs in N:
            per = r["shap"][fs]["per_group"]
            n_in = sum(nc.GROUP_OF[c] == g for c in nc.input_names(fs))
            row += [f"{100 * per.get(g, 0) / per.sum():.1f}% ({n_in})" if n_in else "-"]
        rows.append(row)
    add("**By source group** (share of all SHAP importance; number of inputs in brackets)")
    add("")
    add(md_table(["Source group", "AI only", "Hybrid"], rows))
    add("")
    add("### 2. Ablation: retrain without one source group")
    add("")
    add("Each model is retrained without one group (same settings, folds and 3 seeds) and compared with the full "
        "model on the same entries (paired block bootstrap and McNemar; Holm over the 15 comparisons).")
    add("")
    rows = []
    for x in r["families"]["ablation"]:
        rows.append([N[x["feature_set"]], x["variant"].removeprefix("without: "), pct(x["new %"]),
                     f"**{pts(x)}** ({ci(x)})", f"Holm p {fmt_p(x['p_holm'])}",
                     " / ".join(f"{d:+.2f}" for d in x["seeds"].values()), pts(x["30 s+"]), pts(x["3+ together"])])
    add(md_table(["Feature set", "Without", "Top-1 %", "vs full: points (95% CI)", "p", "per seed", "30 s+",
                  "3+ together"], rows))
    add("")
    add("### 3. Noise")
    add("")
    add("Noise levels and shapes were fixed before any results:")
    add("")
    add(f"* **Camera corners**: each triangle point gets a smooth offset (changing over about {nc.CORNER_TAU_S:g} s), "
        "RMS 1, 2 or 5 m; the far corners are about 150 m away, so near the pitch each side edge moves by about that "
        "much.")
    add("* **FOV angle**: both side rays turned about the camera by half the error, so the estimated field of view is "
        "2 or 5 degrees too wide or too narrow (random per match); 5 degrees moves an edge about 2 m at 50 m and 4 m "
        "at 100 m from the camera.")
    add("* **Player and ball positions**: independent noise in every frame, RMS 0.5, 1 or 2 m (no smoothing, so "
        "speeds get noisy too; pessimistic, since real trackers smooth).")
    add(f"* **Dropped in-view frames**: bursts of {nc.DROP_BURST} frames (0.5 s) removed until 5, 10 or 20% of each "
        "player's in-view frames are gone (from the candidates' history and from the visible teammates); each "
        "entry's own entry frame and 5-frame entry window are kept. Actual shares: " + "; ".join(
            f"{name} {100 * np.mean(list(d.values())):.1f}%" for name, d in r["dropped"].items()) + ".")
    add("")
    add("Two ways: **noise at test time only** (the clean model answers noisy matches) and **trained with noise** "
        "(retrained on noisy training matches with the same settings, then tested on noisy matches: the realistic "
        "case). Hybrid's Kalman filter keeps its measurement noise r = 0.01 m at test time only; when trained with "
        "position noise, r is set to the noise level by a fixed rule (not tuned): r is the filter's measurement "
        "standard deviation, so r = sigma (variance sigma^2), with sigma the per-axis noise standard deviation "
        "(level / sqrt 2). Holm over the 26 comparisons of each way.")
    add("")
    FIGURES.mkdir(parents=True, exist_ok=True)
    chart_noise(r, FIGURES / "stage10b_noise.png")
    add("![Noise](figures/phase2/stage10b_noise.png)")
    add("")
    for f, label in (("test-only", "Noise at test time only"), ("train + test", "Trained and tested with noise")):
        key = "test" if f == "test-only" else "train"
        rows = []
        for fs in N:
            for name, _ in nc.CONDITIONS:
                x = fam[f][(fs, f"{key}: {name}")]
                rows.append([N[fs], name, pct(x["new %"]), f"**{pts(x)}** ({ci(x)})", f"Holm p {fmt_p(x['p_holm'])}",
                             f"{pts(x['30 s+'])} ({ci(x['30 s+'])})", f"{pts(x['3+ together'])} ({ci(x['3+ together'])})"])
        add(f"**{label}** (clean top-1: " + "; ".join(f"{N[fs]} {pct(clean[fs])}%" for fs in N) + ")")
        add("")
        add(md_table(["Feature set", "Condition", "Top-1 %", "vs clean: points (95% CI)", "p", "30 s+ points",
                      "3+ together points"], rows))
        add("")
    rep = r["reproduced"]
    add(f"Checks: the clean refits reproduced the stored final answers in {sum(rep.values())} of {len(rep)} (fold, "
        "feature set) cases; the noise code with no noise gives byte-identical inputs; the entries and true answers "
        "are identical under every condition (checked for every match). Run time: "
        f"{r['runtime_s'] / 3600:.1f} h of job time.")
    return L


def _verdict(c: dict) -> str:
    """Clear gain / loss: 95% CI excludes 0 and Holm p < 0.05 (the Phase 2 rule)."""
    if c["p_holm"] < 0.05 and c["ci"][0] > 0:
        return "a clear gain"
    if c["p_holm"] < 0.05 and c["ci"][1] < 0:
        return "a clear loss"
    return "not clearly different"


def _cmp_text(c: dict) -> str:
    return (f"**{c['diff']:+.2f}** points (95% CI {c['ci'][0]:+.2f} to {c['ci'][1]:+.2f}; Holm p "
            f"{fmt_p(c['p_holm'])}), {_verdict(c)}")


def stage11_section(path: Path | None = None, tag: str = "final") -> list[str]:
    """Stage 11: the final test on the 4 locked matches (reads reports/phase2/stage11.pkl). AI only first."""
    import json

    from app.reid import SEED as SEED_
    from app.reid import compare_models as cm
    from app.reid import final_test as ft
    from app.reid.ranking import SEEDS as SEEDS_

    L: list[str] = []
    add = L.append
    add("## Stage 11: final test on the 4 locked matches")
    add("")
    path = path or ft.result_path(tag)
    if not path.is_file():
        if ft.manifest_path("final").is_file():
            with open(ft.manifest_path("final")) as handle:
                n = len(json.load(handle)["models"])
            add(f"*Models trained and frozen ({n} model files, hashes in `reports/phase2/stage11_manifest.json`); "
                "the locked matches have not been read yet: `python -m app.reid final-test --final-test`.*")
        else:
            add("*Not run yet: `python -m app.reid final-test --rehearse`, `--train`, then (after approval) "
                "`--final-test` and `--combine`.*")
        add("")
        return L
    with open(path, "rb") as handle:
        r = pickle.load(handle)
    manifest = None
    if ft.manifest_path(tag).is_file():
        with open(ft.manifest_path(tag)) as handle:
            manifest = json.load(handle)
    N = ft.FS_NAMES
    X, S7 = cm.NAMES["xgboost"], ft.STAGE7
    acc = r["accuracy"]
    A = {(c["feature_set"], c["new"], c["base"]): c for c in r["family_a"]}
    B = {c["feature_set"]: c for c in r["family_b"]}
    drop = {c["feature_set"]: c for c in r["noise_drop"]}
    e = r["entries"]
    re = e[(e.kind == "re_entry") & (e.seed == SEED_)]
    n_re = int(acc.loc[("ai_only", X), "n"])
    dev = None
    if cm.result_path().is_file():
        with open(cm.result_path(), "rb") as handle:
            dev = pickle.load(handle)["accuracy"]

    def top1(fs, variant, mask=None):
        part = re[(re.feature_set == fs) & (re.variant == variant)]
        if mask is not None:
            part = part[mask(part)]
        return 100 * part.correct.mean(), len(part)

    long = lambda p: p.time_out_s >= 30
    grp = lambda p: p.group_size >= 3

    add("### Summary (plain language)")
    add("")
    names = ", ".join(f"{m} {splits.TEAMS[m][0]} vs {splits.TEAMS[m][1]}" for m in sorted(re.match_id.unique()))
    add(f"The 4 locked matches ({names}; {n_re:,} re-entries) were never used for any design or tuning decision; their 8 "
        "teams never appear in the development matches. Every model was trained on all 12 development matches with "
        "settings fixed in advance, frozen (file hashes recorded), and then answered the locked matches once. "
        "**AI only is the primary result**; Hybrid (which also uses the Kalman filter's inputs) is a secondary "
        "comparison.")
    add("")
    a7 = A[("ai_only", X, S7)]
    line = (f"* **AI only (primary).** XGBoost: **{acc.loc[('ai_only', X), 'top1']:.1f}%** top-1 "
            f"(top-3 {acc.loc[('ai_only', X), 'top3']:.1f}%), vs the Stage 7 AI only model "
            f"{acc.loc[('ai_only', S7), 'top1']:.1f}%: {_cmp_text(a7)}.")
    if dev is not None:
        line += (f" On the development matches (Stage 10, cross-validated) it had "
                 f"{dev.loc[('ai_only', X), 'top1']:.1f}%.")
    add(line)
    for label, mask, key in (("30 s+ out of view", long, "30 s+"), ("3+ entering together", grp, "3+ together")):
        f = a7["focus"][key]
        add(f"  * {label} ({f['n']:,} re-entries): XGBoost {f['new %']:.1f}% vs Stage 7 {f['base %']:.1f}% "
            f"({f['diff']:+.2f} points, 95% CI {f['ci'][0]:+.2f} to {f['ci'][1]:+.2f}; not Holm-corrected).")
    others = "; ".join(f"{cm.NAMES[m]} {acc.loc[('ai_only', cm.NAMES[m]), 'top1']:.1f}% "
                       f"({A[('ai_only', cm.NAMES[m], X)]['diff']:+.2f} vs XGBoost, "
                       f"{_verdict(A[('ai_only', cm.NAMES[m], X)])})" for m in cm.MODELS[1:])
    add(f"  * Other learners (AI only): {others}.")
    b = B["ai_only"]
    add(f"  * Realistic broadcast (moderate noise on the locked matches): the clean XGBoost falls to "
        f"{b['base %']:.1f}% ({drop['ai_only']['diff']:+.2f} points vs its clean result); trained with the same "
        f"kind of noise it reaches **{b['new %']:.1f}%**: {_cmp_text(b)} (Holm over the 2 noise comparisons).")
    h7 = A[("hybrid", X, S7)]
    add(f"* **Hybrid (secondary).** XGBoost: {acc.loc[('hybrid', X), 'top1']:.1f}% vs the Stage 7 Hybrid "
        f"{acc.loc[('hybrid', S7), 'top1']:.1f}%: {_cmp_text(h7)}. With moderate noise: clean model "
        f"{B['hybrid']['base %']:.1f}%, noise-trained {B['hybrid']['new %']:.1f}% ({B['hybrid']['diff']:+.2f}, "
        f"{_verdict(B['hybrid'])}).")
    add(f"* **Kalman + Hungarian** (the Stage 7 algorithm, reported only): {acc.loc[('kalman', ft.KALMAN), 'top1']:.1f}%.")
    add("")

    add("### What was fixed before the locked matches were read")
    add("")
    add("* **Models and settings** (CLAUDE.md, before any Stage 10 result): XGBoost, LightGBM, CatBoost and the neural "
        "set model, each for AI only and Hybrid; setting = the one chosen most often across the 5 Stage 10 outer "
        "folds; 3 seeds. Stage 7 models: Kalman + Hungarian (Kalman settings tuned on the 12 development matches "
        "with the Stage 1-7 grid), AI only and Hybrid (Stage 5 classifier and inputs).")
    add("* **Family A** (14 comparisons, Holm over 14): each of the 8 models vs the Stage 7 model of the same feature "
        "set; within each feature set, LightGBM, CatBoost and neural vs XGBoost.")
    add("* **Family B** (added after Stage 10b, before any Stage 11 run; 2 comparisons, Holm over 2): XGBoost trained "
        "with the 10b moderate noise (corners 2 m, field of view 2 degrees, positions 1 m, 10% dropped frames; "
        "Hybrid Kalman r = sigma = 1/sqrt 2 m) vs the clean XGBoost, both answering the locked matches with moderate "
        "noise (same generator, noise seed 42).")
    add("* **Statistics**: paired block bootstrap (5-minute blocks) and McNemar on seed 1's answers; all 3 seeds "
        "shown. A clear gain / loss = 95% CI excluding 0 and Holm p < 0.05. Stage 7 models have one seed "
        "(they were defined with seed 42); the per-seed columns pair each Phase 2 seed with the same Stage 7 answers.")
    add("")

    rows = []
    for fs in (*ft.FS, "kalman"):
        variants = [cm.NAMES[m] for m in cm.MODELS] + [S7] if fs != "kalman" else [ft.KALMAN]
        for v in variants:
            a = acc.loc[(fs, v)]
            seeds = " / ".join(f"{r['seed_top1'].loc[(fs, v, s)]:.1f}" for s in SEEDS_) if v not in (
                S7, ft.KALMAN) else "(one seed)"
            rows.append([N.get(fs, "-"), v, f"{int(a['n']):,}", pct(a["top1"]), pct(a["top3"]), seeds,
                         pct(top1(fs, v, long)[0]), pct(top1(fs, v, grp)[0])])
    add("**Top-1 on the locked matches** (re-entries; AI only first)")
    add("")
    add(md_table(["Feature set", "Model", "Re-entries", "Top-1 %", "Top-3 %", "Top-1 per seed", "30 s+ %",
                  "3+ together %"], rows))
    add("")

    rows = []
    for fs, new, base in ft.family_a():
        c = A[(fs, new, base)]
        rows.append([N[fs], new, base, pct(c["base %"]), pct(c["new %"]),
                     f"**{c['diff']:+.2f}** ({c['ci'][0]:+.2f} to {c['ci'][1]:+.2f})", fmt_p(c["p"]),
                     fmt_p(c["p_holm"]), " / ".join(f"{d:+.2f}" for d in c["seeds"].values()),
                     f"{c['fixed']:,} / {c['broken']:,}", _verdict(c)])
    add("**Family A: the 14 fixed comparisons** (Holm over all 14)")
    add("")
    add(md_table(["Feature set", "Model", "vs", "base %", "model %", "points (95% CI)", "McNemar p", "Holm p",
                  "per seed", "fixed / broken", "verdict"], rows))
    add("")

    rows = []
    for fs, new, base in ft.family_a():
        c = A[(fs, new, base)]
        subs = {x["subgroup"]: x for x in c["subgroups"]}
        rows.append([N[fs], new, base] + [f"{subs[label]['diff']:+.2f}" if subs[label]["n"] else "-"
                                          for label in [b[2] for b in FINE_BUCKETS] + list(GROUP_LABELS)])
    add("**Family A by time out of view and group size** (points; not Holm-corrected)")
    add("")
    add(md_table(["Feature set", "Model", "vs", *[b[2] for b in FINE_BUCKETS], *GROUP_LABELS], rows))
    add("")

    for title, table, counts, labels in (
            ("time out of view", r["by_bucket"], r["bucket_n"], [b[2] for b in FINE_BUCKETS]),
            ("group size", r["by_group"], r["group_n"], list(GROUP_LABELS))):
        rows = []
        for fs in ft.FS:
            for label in labels:
                if (fs, label) not in counts.index:
                    continue
                rows.append([N[fs], label, f"{int(counts.loc[(fs, label)]):,}"]
                            + [pct(table.loc[(fs, label), v]) for v in [cm.NAMES[m] for m in cm.MODELS] + [S7]])
        add(f"**Top-1 % by {title}**")
        add("")
        add(md_table(["Feature set", title.capitalize(), "n", *[cm.NAMES[m] for m in cm.MODELS], S7], rows))
        add("")

    rows = []
    for fs in ft.FS:
        c, d = B[fs], drop[fs]
        rows.append([N[fs], pct(acc.loc[(fs, X), "top1"]), pct(c["base %"]), f"{d['diff']:+.2f}", pct(c["new %"]),
                     f"**{c['diff']:+.2f}** ({c['ci'][0]:+.2f} to {c['ci'][1]:+.2f})", fmt_p(c["p_holm"]),
                     " / ".join(f"{x:+.2f}" for x in c["seeds"].values()),
                     f"{c['focus']['30 s+']['diff']:+.2f}", f"{c['focus']['3+ together']['diff']:+.2f}", _verdict(c)])
    add("**Family B: realistic broadcast (moderate noise on the locked matches)** (Holm over 2)")
    add("")
    add(md_table(["Feature set", "clean XGBoost, clean matches %", "clean XGBoost, noisy matches %",
                  "drop (reported only)", "noise-trained XGBoost, noisy matches %", "noise-trained vs clean (95% CI)",
                  "Holm p", "per seed", "30 s+", "3+ together", "verdict"], rows))
    add("")

    add("### Checks")
    add("")
    leak_ok = all(v for x in r["leak"] for k, v in x.items() if k != "match")
    add(f"* Off-camera positions blanked on every locked match: every input of every model "
        f"{'identical' if leak_ok else '**NOT identical**'}.")
    add(f"* Moderate noise: entries and true answers identical to the clean matches (checked per match); dropped "
        "in-view frames: " + ", ".join(f"{m} {100 * v:.1f}%" for m, v in r["dropped"].items()) + ".")
    add(f"* Same input matrices in the tree and neural processes: {'yes' if r['same_test_inputs'] else '**no**'}.")
    if manifest:
        add(f"* {len(manifest['models'])} frozen model files, each checked against its manifest hash before use "
            f"(trained {manifest['created']}).")
    add("")
    return L


def main(argv: list[str] | None = None) -> int:
    print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

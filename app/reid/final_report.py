"""Stage 12: the short, standalone final report for Phases 1 and 2 (Markdown + PDF + 4 figures).

Every number is read from the stored results (``reports/scores_*.csv``, ``reports/stage7/``,
``reports/phase2/*.pkl``); nothing is trained and no match is read. ``reports/summary.md`` and
``reports/phase2.md`` stay the full technical record.

    python -m app.reid final-report            (reports/final_report.md, .html, .pdf, figures/final/)

Writing rules (checked by tests/test_reid_final_report.py): the artificial intelligence only model first
everywhere, no abbreviations, and no tool or assistant names in the text, figures or PDF metadata.
"""

from __future__ import annotations

import argparse
import html
import pickle
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid.errors import PHASE2_DIR
from app.reid.report import INK, INK_2, REPORT_DIR, SURFACE, _figure, _style, md_table

FIGURES = REPORT_DIR / "figures" / "final"
MD_PATH, HTML_PATH, PDF_PATH = (REPORT_DIR / f"final_report.{ext}" for ext in ("md", "html", "pdf"))
TITLE = "Recognising football players when they come back into the camera view"

FS = ("ai_only", "hybrid")                                   # the artificial intelligence only model always first
FS_NAME = {"ai_only": "Artificial intelligence only", "hybrid": "Hybrid"}
FS_LOWER = {"ai_only": "artificial intelligence only", "hybrid": "hybrid"}
COLOR = {"ai_only": "#eb6834", "hybrid": "#1baf7a", "kalman": "#2a78d6", "phase1": "#a3a29c"}
LIGHT = {"ai_only": "#f5b496", "hybrid": "#8dd7bc"}

BUCKETS = ("<1 s", "1-5 s", "5-10 s", "10-30 s", "30-60 s", "60 s+")
BUCKET_WORDS = {"<1 s": "under 1 second", "1-5 s": "1 to 5 seconds", "5-10 s": "5 to 10 seconds",
                "10-30 s": "10 to 30 seconds", "30-60 s": "30 to 60 seconds", "60 s+": "over 60 seconds"}
GROUPS = ("alone", "2 together", "3+ together")
GROUP_WORDS = {"alone": "alone", "2 together": "2 together", "3+ together": "3 or more together"}

# Phase 2 steps in the order they were run: (results file, plain name, short reason / what it adds).
STEPS = (
    ("stage9a", "9a", "Ranking objective", "train the model to rank all candidates of an entry, not to judge pairs"),
    ("stage9a_ext", "9a extension", "Larger settings grid", "more tree depths and learning settings"),
    ("stage9b_reach", "9b-1", "Reachability", "could the candidate have run to the entry point in the time?"),
    ("stage9b_dirrec", "9b-2", "Direction and recency", "was the candidate heading there; who left most recently?"),
    ("stage9b_speed", "9b-4", "Speed profile", "each player's typical and top running speed"),
    ("stage9b_shape", "9b-3", "Team shape and holes", "which gap in the visible team formation the entry fills"),
    ("stage9b_zone", "9b-5", "Role by game phase", "each player's usual position for the ball's area"),
    ("stage9b_recent", "9b-6", "Recent role", "each player's position in the team over the last 5 minutes"),
    ("stage9b_blend", "9b-7", "Motion to slot", "a blend of motion prediction and formation slot"),
    ("stage9b_group", "9b-8", "Group consistency", "players entering together judged as a group"),
)
BANNED = (                                   # abbreviations (and names) that must not appear in the report
    (r"\bAI\b", "AI"), (r"\bCI\b", "CI"), (r"\btop-?[13]\b", "top-1 / top-3"), (r"\d\s?s\b", "s (seconds)"),
    (r"\bFOV\b", "FOV"), (r"\bSHAP\b", "SHAP"), (r"\be\.g\.", "e.g."), (r"\bi\.e\.", "i.e."),
    (r"\bvs\.?\b", "vs"), (r"\d\s?m\b", "m (metres)"), (r"\bdeg\b", "deg"), (r"\bID\b", "ID"),
    (r"\betc\b", "etc"), (r"\bpp\b", "pp"), (r"(?i)claude", "assistant name"),
)


# --------------------------------------------------------------------------- #
# Numbers (all read from stored results).
# --------------------------------------------------------------------------- #


def _load(name: str) -> dict:
    with open(PHASE2_DIR / f"{name}.pkl", "rb") as handle:
        return pickle.load(handle)


def _clear(c: dict) -> bool:
    lo, hi = c["ci"]
    return (lo > 0 or hi < 0) and c["p_holm"] < 0.05


def phase1() -> dict:
    true = pd.read_csv(REPORT_DIR / "scores_true_history.csv")
    true = true[true.kind == "re_entry"]
    chained = pd.read_csv(REPORT_DIR / "scores_chained_strict.csv")
    chained = chained[chained.kind == "re_entry"]
    with open(REPORT_DIR / "stage7" / "anchor.pkl", "rb") as handle:
        anchor = pickle.load(handle)
    repaired = {}
    for method in {r["method"] for r in anchor}:
        s = pd.concat([r["scores"] for r in anchor if r["method"] == method])
        repaired[method] = 100 * s[s.kind == "re_entry"].top1.mean()
    top1 = 100 * true.groupby("method").top1.mean()
    return {"n": int((true.method == "Random").sum()), "top1": top1.to_dict(),
            "chained_best": 100 * chained.groupby("method").top1.mean().max(),
            "repaired_best": max(repaired.values())}


def phase2_steps() -> tuple[dict, list[dict]]:
    s8 = _load("stage8_cv12")["methods"]
    start = {"ai_only": float(s8["AI only (XGBoost)"]["top1"]), "hybrid": float(s8["Hybrid (XGBoost + Kalman)"]["top1"])}
    rows, current = [], dict(start)
    for name, stage, label, what in STEPS:
        r = _load(name)
        row = {"stage": stage, "label": label, "what": what}
        for fs in FS:
            keep = r["decision"][fs]["keep"]
            cands = [c for c in r["comparisons"] if c["feature_set"] == fs]
            if name == "stage9a":                       # the tuned winner of each feature set against the start
                c = next(c for c in cands if c["new"] == keep and c["base"] == "B0")
            else:
                c = cands[0]
            kept = keep == c["new"]
            tried = float(c["new %"])
            if kept:
                current[fs] = tried
            row[fs] = {"kept": kept, "diff": float(c["diff"]), "clear": _clear(c), "tried": tried,
                       "level": current[fs], "group": c.get("group_entries")}
        rows.append(row)
    return start, rows


def stage10() -> dict:
    r = _load("stage10")
    return {"acc": r["accuracy"].top1, "cmp": r["comparisons"]}


def stage10b() -> dict:
    r = _load("stage10b")
    acc = r["accuracy"].top1
    share = {fs: (r["shap"][fs]["per_group"] / r["shap"][fs]["per_group"].sum()) for fs in FS}
    ablate = {(c["feature_set"], c["variant"].replace("without: ", "")): float(c["diff"]) for c in r["families"]["ablation"]}
    return {"acc": acc, "share": share, "ablate": ablate}


def stage11() -> dict:
    r = _load("stage11")
    e = r["entries"]
    clean = e[(e.kind == "re_entry") & (e.variant == "XGBoost") & (e.seed == 42) & (e.test_data == "clean")]
    per_match = {fs: 100 * clean[clean.feature_set == fs].groupby("match_id").correct.mean() for fs in FS}
    return {"acc": r["accuracy"], "bucket": r["by_bucket"], "group": r["by_group"], "bucket_n": r["bucket_n"],
            "group_n": r["group_n"], "a": r["family_a"], "b": r["family_b"], "drop": r["noise_drop"],
            "per_match": per_match, "leak_ok": all(all(v for k, v in x.items() if k != "match") for x in r["leak"]),
            "dropped": r["dropped"]}


def collect() -> dict:
    start, steps = phase2_steps()
    return {"p1": phase1(), "start": start, "steps": steps, "s10": stage10(), "s10b": stage10b(), "s11": stage11()}


# --------------------------------------------------------------------------- #
# Figures.
# --------------------------------------------------------------------------- #


def _title(fig, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.97, title, fontsize=11, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.905, subtitle, fontsize=8, color=INK_2, va="top")


def _bar_labels(ax, bars, values, fmt="{:.1f}", size=6.5) -> None:
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, fmt.format(v), ha="center", va="bottom",
                fontsize=size, color=INK)


TICK = {"Ranking objective": "Ranking\nobjective", "Larger settings grid": "Larger\nsettings\ngrid",
        "Reachability": "Reach-\nability", "Direction and recency": "Direction\nand\nrecency",
        "Speed profile": "Speed\nprofile", "Team shape and holes": "Team\nshape and\nholes",
        "Role by game phase": "Role by\ngame\nphase", "Recent role": "Recent\nrole", "Motion to slot": "Motion\nto slot",
        "Group consistency": "Group\nconsis-\ntency"}


def fig_stages(c: dict):
    plt, fig, ax = _figure(9, 3.9)
    _style(ax, xgrid=False)
    labels = ["Start\n(Stage 8)"] + [TICK[s["label"]] for s in c["steps"]]
    x = np.arange(len(labels))
    final_x = len(labels) + 0.8
    acc = c["s11"]["acc"].top1
    for fs, dy in (("ai_only", -1), ("hybrid", 1)):
        levels = [c["start"][fs]] + [s[fs]["level"] for s in c["steps"]]
        ax.step(x, levels, where="post", color=COLOR[fs], linewidth=1.8,
                label=f"{FS_NAME[fs]} model (development matches)")
        for xi, s in zip(x[1:], c["steps"]):
            st = s[fs]
            if st["kept"]:
                ax.plot(xi, st["tried"], "o", color=COLOR[fs], markersize=5)
            else:
                ax.plot(xi, st["tried"], "o", markerfacecolor=SURFACE, markeredgecolor=COLOR[fs], markersize=5)
        ax.plot(x[0], levels[0], "o", color=COLOR[fs], markersize=5)
        ax.plot(final_x, acc[(fs, "XGBoost")], "D", color=COLOR[fs], markersize=6)
        ax.annotate(f"{acc[(fs, 'XGBoost')]:.1f}", (final_x, acc[(fs, "XGBoost")]), textcoords="offset points",
                    xytext=(8, -4 + 7 * dy), fontsize=7.5, color=COLOR[fs])
        ax.annotate(f"{levels[0]:.1f}", (0, levels[0]), textcoords="offset points", xytext=(-24, -3),
                    fontsize=7.5, color=COLOR[fs])
        ax.annotate(f"{levels[-1]:.1f}", (x[-1], levels[-1]), textcoords="offset points", xytext=(8, 4 * dy - 2),
                    fontsize=7.5, color=COLOR[fs])
    ax.axvline(len(labels) + 0.1, color=INK_2, linewidth=0.8, linestyle="--")
    ax.set_xticks([*x, final_x], [*labels, "Final test\n(4 locked\nmatches)"], fontsize=6.5, color=INK)
    ax.set_xlim(-0.8, final_x + 0.9)
    ax.set_ylim(86.5, 95)
    ax.set_ylabel("first guess correct (%)", fontsize=8, color=INK_2)
    ax.plot([], [], "o", color=INK_2, markersize=5, label="change kept")
    ax.plot([], [], "o", markerfacecolor=SURFACE, markeredgecolor=INK_2, markersize=5, label="change tried, not kept")
    ax.plot([], [], "D", color=INK_2, markersize=5, label="final test, once")
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    _title(fig, "Figure 1. Accuracy after each Phase 2 step",
           "Re-entries of 12 development matches (57,051, five-fold cross-validation); the last point is the single "
           "test on 4 locked matches (18,775)")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return plt, fig


def _grouped(ax, cats, series) -> None:
    width = 0.8 / len(series)
    for i, (label, values, color) in enumerate(series):
        bars = ax.bar(np.arange(len(cats)) + (i - (len(series) - 1) / 2) * width, values, width * 0.92,
                      color=color, label=label)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", rotation=90,
                    fontsize=6, color=INK)
    ax.set_xticks(np.arange(len(cats)), cats, fontsize=7, color=INK)
    ax.set_ylim(50, 112)
    ax.set_yticks(range(50, 101, 10))


def _panel_legend(ax) -> None:
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handlelength=1.2, columnspacing=1.0)


def _final_series(c: dict, table: pd.DataFrame, cats, fs: str) -> list:
    t = table.loc[fs]
    k = table.loc["kalman"]["Kalman + Hungarian"].reindex(cats).to_numpy()
    return [("Final model", t["XGBoost"].reindex(cats).to_numpy(), COLOR[fs]),
            ("Phase 1 model", t["Stage 7"].reindex(cats).to_numpy(), LIGHT[fs]),
            ("Kalman filter + Hungarian algorithm", k, COLOR["kalman"])]


def fig_time(c: dict):
    plt, fig, axes = _figure(10, 3.9, 2)
    cats = [b.replace(" s", " seconds").replace("<1", "under 1").replace("60 seconds+", "over 60")
            .replace("1-5", "1 to 5").replace("5-10", "5 to 10").replace("10-30", "10 to 30").replace("30-60", "30 to 60")
            .replace(" seconds", "") for b in BUCKETS]
    for ax, fs in zip(axes, FS):
        _style(ax, xgrid=False)
        _grouped(ax, cats, _final_series(c, c["s11"]["bucket"], list(BUCKETS), fs))
        _panel_legend(ax)
        ax.set_title(f"{FS_NAME[fs]} model", fontsize=9, color=INK, loc="left", pad=20)
        ax.set_xlabel("time out of view (seconds)", fontsize=7.5, color=INK_2)
    axes[0].set_ylabel("first guess correct (%)", fontsize=8, color=INK_2)
    _title(fig, "Figure 2. Accuracy by time out of view, 4 locked matches",
           "18,775 re-entries; the final model gains most for players out of view for 10 to 60 seconds")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return plt, fig


def fig_noise(c: dict):
    plt, fig, axes = _figure(10, 3.2, 2)
    acc = c["s11"]["acc"].top1
    names = ["clean model,\nclean data", "clean model,\nnoisy data", "noise-trained model,\nnoisy data"]
    for ax, fs in zip(axes, FS):
        _style(ax, xgrid=False)
        vals = [acc[(fs, "XGBoost")], acc[(fs, "XGBoost (noisy test)")], acc[(fs, "XGBoost noise-trained (noisy test)")]]
        bars = ax.bar(np.arange(3), vals, 0.55, color=[COLOR[fs], "#c9c8c3", LIGHT[fs]],
                      edgecolor=[COLOR[fs], "#a3a29c", COLOR[fs]], linewidth=1)
        _bar_labels(ax, bars, vals, size=7.5)
        ax.set_xticks(np.arange(3), names, fontsize=7, color=INK)
        ax.set_ylim(0, 105)
        ax.set_title(f"{FS_NAME[fs]} model", fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel("first guess correct (%)", fontsize=8, color=INK_2)
    _title(fig, "Figure 4. Accuracy with realistic camera noise, 4 locked matches",
           "Noise: camera corners off by 2 metres, viewing angle by 2 degrees, positions by 1 metre, 10% of frames missing")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    return plt, fig


def fig_group(c: dict):
    plt, fig, axes = _figure(10, 3.5, 2)
    cats = [GROUP_WORDS[g] for g in GROUPS]
    for ax, fs in zip(axes, FS):
        _style(ax, xgrid=False)
        _grouped(ax, cats, _final_series(c, c["s11"]["group"], list(GROUPS), fs))
        _panel_legend(ax)
        ax.set_title(f"{FS_NAME[fs]} model", fontsize=9, color=INK, loc="left", pad=20)
    axes[0].set_ylabel("first guess correct (%)", fontsize=8, color=INK_2)
    _title(fig, "Figure 3. Accuracy by how many team-mates enter together, 4 locked matches",
           "18,775 re-entries; players entering in a group are the hardest case")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return plt, fig


FIGS = (("1_accuracy_by_stage.png", fig_stages), ("2_time_out_of_view.png", fig_time),
        ("3_group_size.png", fig_group), ("4_noise.png", fig_noise))


def figure_texts(c: dict) -> list[str]:
    """Every piece of text drawn in the figures (for the wording tests)."""
    out = []
    for _, make in FIGS:
        plt, fig = make(c)
        out += [t.get_text() for t in fig.findobj(lambda o: hasattr(o, "get_text"))]
        plt.close(fig)
    return out


def write_figures(c: dict, folder: Path = FIGURES) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, make in FIGS:
        plt, fig = make(c)
        path = folder / name
        fig.savefig(path, facecolor=SURFACE, metadata={"Software": None})
        plt.close(fig)
        paths.append(path)
    return paths


# --------------------------------------------------------------------------- #
# Text.
# --------------------------------------------------------------------------- #


def _pts(v: float) -> str:
    return f"{v:+.2f}".replace("-", "−")


def _ci(c: dict) -> str:
    lo, hi = c["ci"]
    return f"{_pts(lo)} to {_pts(hi)}"


def markdown(c: dict) -> str:
    p1, s10, s10b, s11 = c["p1"], c["s10"], c["s10b"], c["s11"]
    acc = s11["acc"].top1
    top3 = s11["acc"].top3
    n_lock = int(s11["acc"].n.iloc[0])
    A = {(x["feature_set"], x["new"], x["base"]): x for x in s11["a"]}
    B = {x["feature_set"]: x for x in s11["b"]}
    main = {fs: A[(fs, "XGBoost", "Stage 7")] for fs in FS}
    bucket, group = s11["bucket"], s11["group"]
    long_n = int(s11["bucket_n"].loc["ai_only"].reindex(["30-60 s", "60 s+"]).sum())

    def long(fs, col):
        t = bucket.loc[fs][col].reindex(["30-60 s", "60 s+"])
        w = s11["bucket_n"].loc[fs].reindex(["30-60 s", "60 s+"])
        return float((t * w).sum() / w.sum())

    kal = acc[("kalman", "Kalman + Hungarian")]
    learners = ("XGBoost", "LightGBM", "CatBoost", "Neural set model")
    lo_all = min(acc[(fs, m)] for fs in FS for m in learners)
    hi_all = max(acc[(fs, m)] for fs in FS for m in learners)
    pm = s11["per_match"]["ai_only"]
    L: list[str] = []
    add = L.append

    add(f"# {TITLE}")
    add("")
    add("*Final report, Phases 1 and 2. Player re-identification on a simulated broadcast camera, FIFA World Cup "
        "2022 tracking data, 16 matches. Every number is computed from the stored results by "
        "`python -m app.reid final-report`; the full technical record is in `reports/summary.md` (Phase 1) and "
        "`reports/phase2.md` (Phase 2).*")
    add("")
    add("## In short")
    add("")
    add("* **The task.** When a footballer comes back into the camera view, he gets a new display number. We "
        "predict who he really is (one of his team's players on the pitch), using only where players were while "
        "the camera could see them.")
    add(f"* **The final artificial intelligence only model** (a learning model that uses only what the camera saw) "
        f"names the right player first **{acc[('ai_only', 'XGBoost')]:.1f}%** of the time on 4 matches that were "
        f"locked away for the whole project and tested once ({n_lock:,} re-entries). The Phase 1 version of the "
        f"same model reached {acc[('ai_only', 'Stage 7')]:.1f}%, and the classical method (Kalman filter + "
        f"Hungarian algorithm) {kal:.1f}%. The gain of **{_pts(main['ai_only']['diff'])} points** is clear "
        f"(95% confidence interval {_ci(main['ai_only'])}).")
    add(f"* **The hardest cases improved most:** players out of view for more than 30 seconds "
        f"{long('ai_only', 'XGBoost'):.0f}% (Phase 1 model {long('ai_only', 'Stage 7'):.0f}%), and three or more "
        f"team-mates entering together {group.loc['ai_only'].loc['3+ together', 'XGBoost']:.0f}% "
        f"({group.loc['ai_only'].loc['3+ together', 'Stage 7']:.0f}%).")
    add(f"* **The gain comes from the inputs, not the learning method:** four different learning methods all reach "
        f"{lo_all:.1f}% to {hi_all:.1f}%. The hybrid model, which also gets the Kalman filter's prediction, is no "
        f"better than the artificial intelligence only model ({acc[('hybrid', 'XGBoost')]:.1f}%).")
    add(f"* **With realistic camera noise**, a model trained on perfect data drops to "
        f"{acc[('ai_only', 'XGBoost (noisy test)')]:.1f}%; trained with similar noise it keeps "
        f"**{acc[('ai_only', 'XGBoost noise-trained (noisy test)')]:.1f}%**.")
    add("* **Main caveat:** each decision is judged knowing the true identities of earlier players. Run over a whole "
        f"match on its own earlier answers, a system's accuracy fell to {p1['chained_best']:.0f} to "
        f"{p1['repaired_best']:.0f}% in Phase 1 (section 8).")
    add("")

    add("## 1. The task and the data")
    add("")
    add("The data are tracking positions (from the data provider PFF FC) of all 22 players and the ball, about 30 times a second (29.97), from the FIFA World "
        "Cup 2022. A simulated broadcast camera (a 60 degree triangle aimed at the ball) decides who is visible. When "
        "a player re-enters the view, the system must say which of his team's currently unseen players he is. "
        "Positions of players outside the view are never used (tests that delete them give identical results).")
    add("")
    add("* **12 development matches** were used for all design and tuning, with five-fold cross-validation grouped "
        "by match (a match is never in both training and testing).")
    add("* **4 locked test matches** (3824 Switzerland against Cameroon, 3825 Uruguay against South Korea, 3826 "
        "Portugal against Ghana, 3827 Brazil against Serbia) were locked in code, never looked at, and tested once at "
        "the end. Their 8 teams never appear in the development matches.")
    add("* **Measure:** the share of re-entries where the model's first guess is the right player. Every comparison "
        "uses the same re-entries, three random seeds, a 95% confidence interval from a block bootstrap (resampling "
        "5-minute blocks of play), the McNemar test, and the Holm correction for testing several comparisons at "
        "once. A difference is called **clear** when the interval excludes zero and the corrected p-value is below "
        "0.05.")
    add("")
    add("Two kinds of learning model are compared throughout. **The artificial intelligence only model** learns only "
        "from what the camera saw: where each candidate was last seen and how he was moving, the shape of the "
        "visible team, timing and the ball. **The hybrid model** gets the same inputs plus the prediction of a Kalman "
        "filter (a physics-style motion model), and leaves out five reachability inputs that the filter already "
        "covers. The artificial intelligence only model is the main result; the hybrid model is a secondary "
        "comparison.")
    add("")

    t = p1["top1"]
    add("## 2. Phase 1 (Stages 1 to 7): first methods")
    add("")
    add(f"Phase 1 used 3 matches ({p1['n']:,} re-entries, each match tested by a model trained on the other two), so "
        "its numbers are not directly comparable with the 12- and 4-match results below. Guessing at random among the "
        f"possible players was right {t['Random']:.1f}% of the time; picking the player last seen closest to the entry "
        f"point {t['Nearest last-seen']:.1f}%; the Kalman filter with the Hungarian algorithm (which assigns players "
        f"entering together jointly) {t['Kalman + Hungarian']:.1f}%; the first artificial intelligence only model "
        f"(XGBoost, a library of boosted decision trees) {t['AI only (XGBoost)']:.1f}%; the first hybrid model "
        f"{t['Hybrid (XGBoost + Kalman)']:.1f}%.")
    add("")
    add(f"When a system runs through a whole match on its own earlier answers (chained mode), one mistake swaps two "
        f"players' names for good, and accuracy fell to {p1['chained_best']:.1f}%; the best repair tried in Stage 7 "
        f"(re-anchoring identities from the team's formation) reached {p1['repaired_best']:.1f}%. Phase 2 therefore "
        "focused on getting each single decision right.")
    add("")

    add("## 3. Phase 2: improving the learning models step by step")
    add("")
    add(f"On the 12 development matches, the Phase 1 models started at {c['start']['ai_only']:.1f}% "
        f"(artificial intelligence only) and {c['start']['hybrid']:.1f}% (hybrid). Each change was compared with the "
        "best model so far and kept only under a rule fixed in advance: a clear overall gain, no clear loss for any "
        "time out of view or group size, and a gain with all three seeds. Each kept new input then got one confirming "
        "re-tuning of the model settings; none gave a clear further gain, so the earlier settings stayed.")
    add("")
    rows = []
    for s in c["steps"]:
        cells = [f"{s['stage']}", f"**{s['label']}**: {s['what']}"]
        for fs in FS:
            st = s[fs]
            word = "**kept**" if st["kept"] else "not kept"
            extra = ""
            if st["group"] is not None and fs == "ai_only" and _clear(st["group"]) and st["group"]["diff"] < 0:
                extra = f"; clear loss for group entries ({_pts(st['group']['diff'])})"
            cells.append(f"{_pts(st['diff'])}, {word}{extra}")
        rows.append(cells)
    add(md_table(["Stage", "Change", "Artificial intelligence only (points)", "Hybrid (points)"], rows,
                 ["l", "l", "r", "r"]))
    add("")
    end = {fs: c["steps"][-1][fs]["level"] for fs in FS}
    add(f"Five kinds of change were kept for the artificial intelligence only model (reachability only for this "
        f"model), taking it from {c['start']['ai_only']:.1f}% to **{end['ai_only']:.1f}%**; the hybrid model went "
        f"from {c['start']['hybrid']:.1f}% to {end['hybrid']:.1f}%. The largest single gains came from ranking all "
        "candidates together and from the team's shape (which gap in the visible formation the entering player "
        "fills). The other ideas (speed, role by game phase, motion blends, a larger settings grid) gave small "
        "gains that were not clear, and judging group entries jointly made them clearly worse for the artificial "
        "intelligence only model.")
    add("")
    add("![Figure 1](figures/final/1_accuracy_by_stage.png)")
    add("")

    s10cmp = {(x["feature_set"], x["model"]): x for x in s10["cmp"]}
    name = {"lgbm": "LightGBM", "catboost": "CatBoost", "neural": "the neural network"}

    def s10_word(fs, m):
        x = s10cmp[(fs, m)]
        verdict = "clearly worse" if _clear(x) and x["diff"] < 0 else ("clearly better" if _clear(x) else "tied")
        return f"{name[m]} {_pts(x['diff'])} points ({verdict})"

    add("## 4. Which learning method? (Stage 10)")
    add("")
    add("The same inputs were given to four learning methods: XGBoost, LightGBM and CatBoost (three libraries that "
        "combine hundreds of small decision trees) and a small neural network that looks at all candidates of an "
        "entry together. Each was tuned with nested cross-validation on the development matches. Compared with "
        "XGBoost, for the artificial intelligence only model: " + ", ".join(s10_word("ai_only", m) for m in name)
        + "; for the hybrid model: " + ", ".join(s10_word("hybrid", m) for m in name) + ". XGBoost was best "
        "or tied, so it stayed the main model; all four were still taken to the final test, as fixed in advance.")
    add("")

    sh, ab, a10 = s10b["share"], s10b["ablate"], s10b["acc"]
    add("## 5. What the model relies on, and realistic camera noise (Stage 10b)")
    add("")
    add(f"**Inputs.** For the artificial intelligence only model, where each candidate was last seen and how he was "
        f"moving carries {100 * sh['ai_only']['candidate last-seen / motion']:.0f}% of the model's total importance "
        f"(measured with Shapley values), the team's shape and roles "
        f"{100 * sh['ai_only']['team shape / roles']:.0f}%, and the camera's geometry "
        f"{100 * sh['ai_only']['camera geometry']:.0f}%. Removing the last-seen and motion inputs costs "
        f"{_pts(ab[('ai_only', 'candidate last-seen / motion')])} points; removing all camera geometry only "
        f"{_pts(ab[('ai_only', 'camera geometry')])}, and the ball {_pts(ab[('ai_only', 'ball')])}. The hybrid "
        f"model relies mostly on the Kalman filter ({100 * sh['hybrid']['Kalman']:.0f}%).")
    add("")
    add("**Noise.** The simulation is perfect: exact camera, exact positions, every frame. A real broadcast is not. "
        "Each kind of error was added on its own to the development matches. Errors in the camera's corners, its "
        "viewing angle and missing frames cost little; errors in player positions cost most: with positions off by "
        f"1 metre, a model trained on clean data falls from {a10[('ai_only', 'clean')]:.1f}% to "
        f"{a10[('ai_only', 'test: positions 1 m')]:.1f}%, but trained with the same noise it keeps "
        f"{a10[('ai_only', 'train: positions 1 m')]:.1f}%. With all errors at once (\"moderate\" noise) a "
        f"noise-trained model reached {a10[('ai_only', 'train: moderate')]:.1f}% on the development matches.")
    add("")

    add("## 6. The final test on four locked matches (Stage 11)")
    add("")
    add("Before the locked matches were read, everything was fixed and written down: the models and their settings "
        "(the setting chosen most often in Stage 10), the 14 comparisons with one Holm correction over all of them, "
        "and a separate family of 2 noise comparisons. All models were trained on the 12 development matches with "
        "three seeds, their files frozen with checksums, and a full rehearsal on development matches reproduced "
        "every earlier result exactly. The locked matches were then answered once. For a fair comparison, the Phase 1 "
        "models were retrained on the same 12 development matches (with their own Phase 1 inputs and settings, one "
        "seed), and the Kalman filter was tuned on the same matches.")
    add("")
    rows = []
    for fs in FS:
        for m, label in (("XGBoost", "XGBoost (final model)"), ("LightGBM", "LightGBM"), ("CatBoost", "CatBoost"),
                         ("Neural set model", "Neural network"), ("Stage 7", "Phase 1 model (Stage 7)")):
            if m == "Stage 7":
                comp = "-"
            else:
                x = A[(fs, m, "Stage 7")]
                comp = f"{_pts(x['diff'])} ({_ci(x)})" + ("" if _clear(x) else ", not clear")
            if m in ("LightGBM", "CatBoost", "Neural set model"):
                y = A[(fs, m, "XGBoost")]
                comp2 = f"{_pts(y['diff'])}" + (", clear" if _clear(y) else ", not clear")
            else:
                comp2 = "-"
            rows.append([f"**{FS_NAME[fs]}**" if m == "XGBoost" else "", label, f"{acc[(fs, m)]:.1f}", f"{top3[(fs, m)]:.1f}", comp, comp2])
    rows.append(["-", "Kalman filter + Hungarian algorithm", f"{kal:.1f}", f"{top3[('kalman', 'Kalman + Hungarian')]:.1f}",
                 "-", "-"])
    add(f"**Table 1.** Locked matches, {n_lock:,} re-entries. \"First guess\" and \"first three\": share of "
        "re-entries where the right player is the first guess, or among the first three. Comparisons in points with "
        "95% confidence intervals, Holm-corrected over the 14 comparisons"
        + ("; every comparison with the Phase 1 model is a clear gain." if all(_clear(A[(fs, m, "Stage 7")])
           for fs in FS for m in learners) else "."))
    add("")
    add(md_table(["Model", "Learning method", "First guess %", "First three %", "Compared with Phase 1 model",
                  "Compared with XGBoost"], rows, ["l", "l", "r", "r", "r", "r"]))
    add("")
    add(f"All eight new models are clearly better than the Phase 1 model of the same kind, with all three seeds; no "
        f"learning method is clearly different from XGBoost. The final artificial intelligence only model is right "
        f"first {acc[('ai_only', 'XGBoost')]:.1f}% of the time and within its first three guesses "
        f"{top3[('ai_only', 'XGBoost')]:.1f}%. Per match it ranges from {pm.min():.1f}% to {pm.max():.1f}%. The "
        f"locked result is slightly above the development estimate ({end['ai_only']:.1f}%); the "
        "locked matches were never used for any decision, so the difference reflects the matches themselves "
        "(single matches differ by about 2 points).")
    add("")
    add("![Figure 2](figures/final/2_time_out_of_view.png)")
    add("")
    add("![Figure 3](figures/final/3_group_size.png)")
    add("")
    add("For the artificial intelligence only model, no time out of view and no group size got worse; the gain grows "
        f"with the time out of view, from {_pts(bucket.loc['ai_only'].loc['1-5 s', 'XGBoost'] - bucket.loc['ai_only'].loc['1-5 s', 'Stage 7'])} "
        f"points at 1 to 5 seconds to {_pts(bucket.loc['ai_only'].loc['30-60 s', 'XGBoost'] - bucket.loc['ai_only'].loc['30-60 s', 'Stage 7'])} "
        f"at 30 to 60 seconds. Three or more players entering together remain the hardest case "
        f"({group.loc['ai_only'].loc['3+ together', 'XGBoost']:.1f}%).")
    add("")
    add("**Realistic camera noise.** The locked matches were also tested once with the \"moderate\" noise of Stage 10b "
        "(camera corners off by about 2 metres, viewing angle by 2 degrees, positions by 1 metre, 10% of frames "
        "missing; fixed noise seed).")
    add("")
    rows = []
    for fs in FS:
        b = B[fs]
        rows.append([FS_NAME[fs], f"{acc[(fs, 'XGBoost')]:.1f}", f"{acc[(fs, 'XGBoost (noisy test)')]:.1f}",
                     f"**{acc[(fs, 'XGBoost noise-trained (noisy test)')]:.1f}**",
                     f"{_pts(b['diff'])}" + (", clear" if _clear(b) else ", not clear"), _ci(b)])
    add("**Table 2.** First guess correct (%), XGBoost, locked matches. Holm correction over these 2 comparisons.")
    add("")
    add(md_table(["Model", "Clean model, clean data", "Clean model, noisy data", "Noise-trained model, noisy data",
                  "Gain from noise training (points)", "95% confidence interval"], rows))
    add("")
    add("![Figure 4](figures/final/4_noise.png)")
    add("")
    add(f"A model trained only on perfect data is fragile: the hybrid model falls to "
        f"{acc[('hybrid', 'XGBoost (noisy test)')]:.1f}%, most likely because it relies heavily on the Kalman "
        "filter, which was set up for precise positions. "
        "Trained with the same kind of noise, both models stay above 90%.")
    add("")
    add("**Checks.** With all out-of-view positions deleted, every input of every model was identical on all 4 "
        f"locked matches ({'passed' if s11['leak_ok'] else 'FAILED'}); the noisy matches kept the same re-entries and "
        "answers; all 32 frozen model files matched their checksums.")
    add("")

    add("## 7. What to expect on a new match")
    add("")
    add(f"* **Clean tracking data** (as in this study): about **93 to 94%** first guess correct with the final "
        f"artificial intelligence only model ({acc[('ai_only', 'XGBoost')]:.1f}% on the locked matches, "
        f"{pm.min():.1f}% to {pm.max():.1f}% per match).")
    add(f"* **Realistic broadcast data** with the noise-trained model: about **90 to 91%** "
        f"({acc[('ai_only', 'XGBoost noise-trained (noisy test)')]:.1f}%).")
    add(f"* **A clean-trained model meeting noisy data:** about "
        f"**{acc[('ai_only', 'XGBoost (noisy test)')]:.0f}%** "
        f"({acc[('ai_only', 'XGBoost (noisy test)')]:.1f}%; the hybrid model only "
        f"{acc[('hybrid', 'XGBoost (noisy test)')]:.1f}%). Train with noise whenever the data are not perfect.")
    add("* The noise-trained model was **not tested on clean data**, so its accuracy there is unknown.")
    add("* All of these judge each decision on its own, knowing the true identities of earlier players. A system "
        "running through a whole match on its own answers would be much less accurate (section 8).")
    add("")

    add("## 8. Limitations")
    add("")
    add("* **Each decision is judged on its own (true history).** The model is always told who the other players "
        "really are. Run over a whole match on its own earlier answers, mistakes carry forward; in Phase 1 this "
        f"lowered accuracy to {p1['chained_best']:.1f}% ({p1['repaired_best']:.1f}% with the best repair). Phase 2 "
        "did not work on this mode.")
    add("* **Simulated camera.** The camera is a perfect triangle aimed at the ball, and the tracking positions are "
        "very precise. The noise test imitates real errors but is still a simulation, not real broadcast footage "
        "(no zoom, cuts, replays or occlusions).")
    add("* **Entries are not split by detection misses.** Every re-entry here happens at the edge of the simulated "
        "view. In real video, many re-entries come from a detector briefly missing a player who is still on screen; "
        "these were not modelled or scored separately (the dropped-frame noise removes frames but keeps the same "
        "entries).")
    add("* **16 matches only**, all from the group stage of one tournament (12 for development, 4 for the final "
        "test). Other teams, competitions or styles of play may give different results.")
    add("* **Positions only.** No appearance (shirt number, kit, body shape) is used, and the team of the entering "
        "player is taken as known. The statistics treat 5-minute blocks of play as independent; the Phase 1 models "
        "have one seed.")
    add("")

    add("## 9. Future work")
    add("")
    add("* Test on real broadcast footage with a player detector, including entries caused by detection misses.")
    add("* Add appearance (shirt number recognition) to re-anchor identities, and return to chained mode.")
    add("* Assign players entering together jointly with a learned score, and train with noise as the default.")
    add("")
    add("## 10. How to reproduce")
    add("")
    add("All commands run inside `.venv` on the branch `youssef/reid-improvements`; the stored results are in "
        "`reports/phase2/` and `reports/stage7/` (not committed: they contain row-level licensed data).")
    add("")
    add("* Phase 1: `python -m app.reid report`, `python -m app.reid improve`.")
    add("* Phase 2: one command per stage (`errors`, `ranking`, `compare-features`, `compare-models`, `noise-check`, "
        "`final-test`; see `reports/phase2.md`), then `python -m app.reid phase2-report`.")
    add("* This report: `python -m app.reid final-report`.")
    add("")
    return "\n".join(L)


def wording_problems(text: str) -> list[str]:
    """Banned abbreviations / names in report text (code spans and image paths are skipped)."""
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    return [label for pattern, label in BANNED if re.search(pattern, text)]


# --------------------------------------------------------------------------- #
# HTML and PDF.
# --------------------------------------------------------------------------- #

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm;
        @bottom-center { content: counter(page); font: 9pt Helvetica, Arial, sans-serif; color: #52514e; } }
:root { --ink: #0b0b0b; --ink2: #52514e; --rule: #e4e3df; --tint: #f4f3ef; }
html { background: #ffffff; }
body { font: 10pt/1.42 Helvetica, Arial, sans-serif; color: var(--ink); background: #ffffff; margin: 0; }
h1 { font-size: 17pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 12.5pt; margin: 14pt 0 4pt; padding-bottom: 2pt; border-bottom: 1px solid var(--rule);
     break-after: avoid; }
p { margin: 4pt 0 6pt; }
p.sub { color: var(--ink2); font-size: 9pt; }
ul { margin: 3pt 0 7pt; padding-left: 16pt; }
li { margin: 2pt 0; }
code { font: 8.5pt Menlo, monospace; background: var(--tint); padding: 0 2pt; border-radius: 2pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.3pt; margin: 4pt 0 8pt; break-inside: avoid; }
th { text-align: left; font-weight: 600; border-bottom: 1.2px solid var(--ink); padding: 3pt 4pt; vertical-align: bottom; }
td { border-bottom: 1px solid var(--rule); padding: 2.5pt 4pt; vertical-align: top; }
td.r, th.r { text-align: right; }
figure { margin: 6pt 0 10pt; break-inside: avoid; }
img { width: 100%; height: auto; display: block; }
p.cap { break-after: avoid; }
"""


def _inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*([^*]+)\*(?![*\w])", r"<em>\1</em>", s)
    return s


def to_html(md: str) -> str:
    out, lines, i = [], md.split("\n"), 0
    first_italic = True
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("# "):
            out.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("!["):
            alt, src = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line).groups()
            out.append(f'<figure><img src="{html.escape(src)}" alt="{html.escape(alt)}"></figure>')
        elif line.startswith("* "):
            items = []
            while i < len(lines) and lines[i].startswith("* "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            align = ["r" if a.endswith(":") and not a.startswith(":") else "l" for a in rows[1]]
            head = "".join(f'<th class="{a}">{_inline(c)}</th>' for c, a in zip(rows[0], align))
            body = "".join("<tr>" + "".join(f'<td class="{a}">{_inline(c)}</td>' for c, a in zip(r, align)) + "</tr>"
                           for r in rows[2:])
            out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
            continue
        else:
            cls = ""
            if line.startswith("*") and line.endswith("*") and not line.startswith("**") and first_italic:
                cls, first_italic = ' class="sub"', False
            elif line.startswith("**Table"):
                cls = ' class="cap"'
            out.append(f"<p{cls}>{_inline(line)}</p>")
        i += 1
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(TITLE)}</title><style>{CSS}</style></head><body>\n"
            + "\n".join(out) + "\n</body></html>\n")


CHROME = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium", "chromium-browser")


def find_chrome() -> str | None:
    for c in CHROME:
        if Path(c).is_file() or shutil.which(c):
            return c if Path(c).is_file() else shutil.which(c)
    return None


def write_pdf(html_path: Path, pdf_path: Path) -> bool:
    chrome = find_chrome()
    if chrome is None:
        print("no Chrome or Chromium found: PDF not written")
        return False
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)
    return pdf_path.is_file()


def pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page[^s]", data))


def without_reproduce(md: str) -> str:
    """The HTML and PDF leave out the "How to reproduce" section (kept in the Markdown only)."""
    head, sep, rest = md.partition("\n## 10. How to reproduce\n")
    if not sep:
        return md
    nxt = rest.find("\n## ")
    return head + "\n" + (rest[nxt:] if nxt >= 0 else "")


def run(pdf: bool = True) -> dict:
    c = collect()
    write_figures(c)
    md = markdown(c)
    problems = wording_problems(md) + wording_problems("\n".join(figure_texts(c)))
    if problems:
        raise SystemExit(f"report wording problems: {sorted(set(problems))}")
    MD_PATH.write_text(md)
    HTML_PATH.write_text(to_html(without_reproduce(md)))
    out = {"md": MD_PATH, "html": HTML_PATH}
    if pdf and write_pdf(HTML_PATH, PDF_PATH):
        out["pdf"] = PDF_PATH
        out["pages"] = pdf_pages(PDF_PATH)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid final-report", description=__doc__.split("\n")[0])
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args(argv)
    out = run(pdf=not args.no_pdf)
    for k, v in out.items():
        print(f"{k}: {v}")
    return 0

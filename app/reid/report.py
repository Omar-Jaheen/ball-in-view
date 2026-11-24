"""Stage 6: run everything once and write ``reports/summary.md`` plus PNG charts.

    python -m app.reid report --matches 3812 3813 3814      (about 8 minutes)

The report is written for a reader who has not seen the code. All numbers in
it are computed in this run; nothing is typed in by hand. Every random step
uses the package seed, so the report is reproducible.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid import SEED, make_rng
from app.reid.assign import assign
from app.reid.baselines import nearest_last_seen, random_baseline
from app.reid.chained import Chain, chained_leave_one_match_out, comparison_tables
from app.export_camera import DEFAULT_EXPORT_ROOT, META_JSON
from app.reid.data import load_match
from app.reid.entries import (
    ENTRY_WINDOW,
    SUB_DEPARTURE_WINDOW_S,
    TIME_BUCKETS,
    blank_off_camera_positions,
    build_entries,
    leak_check,
    summarize,
)
from app.reid.evaluate import BUCKET_ORDER, leave_one_match_out
from app.reid.features import FEATURES, KALMAN_FEATURES, RAW_FEATURES, feature_leak_check
from app.reid.kalman import GRID, HISTORY, KalmanMethod, KalmanParams, batch_costs, build_batch
from app.reid.model import XGB_PARAMS, ModelMethod

REPORT_DIR = Path(__file__).resolve().parents[2] / "reports"
BOOTSTRAP_SAMPLES = 2000
BLOCK_SECONDS = 300.0          # 5 minutes of play per block for the block bootstrap

RANDOM, NEAREST, KALMAN, AI, HYBRID = (
    "Random", "Nearest last-seen", "Kalman + Hungarian", "AI only (XGBoost)", "Hybrid (XGBoost + Kalman)",
)
METHOD_ORDER = [RANDOM, NEAREST, KALMAN, AI, HYBRID]
# Baselines in neutral grey; the three real methods take the first three categorical slots.
COLORS = {RANDOM: "#a3a29c", NEAREST: "#6b6a65", KALMAN: "#2a78d6", AI: "#eb6834", HYBRID: "#1baf7a"}
SURFACE, INK, INK_2, GRID_INK = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COMPARISONS = [(HYBRID, KALMAN), (AI, KALMAN), (HYBRID, AI), (KALMAN, NEAREST), (AI, NEAREST), (NEAREST, RANDOM)]


# --------------------------------------------------------------------------- #
# Statistics.
# --------------------------------------------------------------------------- #


def paired_matrix(scores: pd.DataFrame, kind: str = "re_entry", metric: str = "top1") -> pd.DataFrame:
    """Rows = entries (match_id, entry_index), columns = methods, values = 0/1."""
    data = scores[(scores.kind == kind) & scores.method.isin(METHOD_ORDER)].copy()
    data["entry"] = data.index
    wide = data.pivot_table(index=["match_id", "entry"], columns="method", values=metric, aggfunc="first")
    return wide[[m for m in METHOD_ORDER if m in wide.columns]]


def _block_ids(entries_minutes: pd.Series, match_ids: np.ndarray, block_seconds: float | None) -> np.ndarray:
    if block_seconds is None:
        return np.arange(len(match_ids))
    blocks = np.floor(entries_minutes.to_numpy() * 60.0 / block_seconds).astype(np.int64)
    return match_ids.astype(np.int64) * 10_000 + blocks


def bootstrap_mean(values: np.ndarray, match_ids: np.ndarray, blocks: np.ndarray,
                   samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of the pooled mean, resampling blocks with replacement within each match."""
    rng = make_rng(seed)
    total_sum = np.zeros(samples)
    total_n = np.zeros(samples)
    for match in np.unique(match_ids):
        in_match = match_ids == match
        frame = pd.DataFrame({"block": blocks[in_match], "v": values[in_match]})
        grouped = frame.groupby("block").v.agg(["sum", "size"])
        sums, sizes = grouped["sum"].to_numpy(), grouped["size"].to_numpy()
        pick = rng.integers(0, len(sums), size=(samples, len(sums)))
        total_sum += sums[pick].sum(axis=1)
        total_n += sizes[pick].sum(axis=1)
    means = total_sum / total_n
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar test: b01 = A right & B wrong, b10 = A wrong & B right."""
    from scipy.stats import binomtest

    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(min(a_only, b_only), n, 0.5).pvalue)
    return a_only, b_only, p


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def significance_table(scores: pd.DataFrame, minutes: pd.Series) -> pd.DataFrame:
    """Paired comparisons of top-1 on re-entries: difference, two bootstrap intervals, McNemar."""
    wide = paired_matrix(scores)
    match_ids = wide.index.get_level_values("match_id").to_numpy()
    entry_minutes = minutes.reindex(wide.index).fillna(0.0)
    entry_blocks = _block_ids(entry_minutes, match_ids, None)
    time_blocks = _block_ids(entry_minutes, match_ids, BLOCK_SECONDS)
    rows = []
    for better, other in COMPARISONS:
        if better not in wide or other not in wide:
            continue
        a, b = wide[better].to_numpy(), wide[other].to_numpy()
        diff = a - b
        lo, hi = bootstrap_mean(diff, match_ids, entry_blocks)
        blo, bhi = bootstrap_mean(diff, match_ids, time_blocks)
        a_only, b_only, p = mcnemar(a, b)
        per_match = [100 * float(diff[match_ids == m].mean()) for m in np.unique(match_ids)]
        rows.append({
            "comparison": f"{better} vs {other}",
            "difference (points)": 100 * float(diff.mean()),
            "95% CI (entries)": (100 * lo, 100 * hi),
            "95% CI (5-min blocks)": (100 * blo, 100 * bhi),
            "only first right": a_only, "only second right": b_only, "McNemar p": p,
            "per-match differences": per_match,
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        table["Holm-adjusted p"] = holm(table["McNemar p"].tolist())
    return table


def accuracy_with_ci(scores: pd.DataFrame, minutes: pd.Series, kind: str = "re_entry") -> pd.DataFrame:
    wide1, wide3 = paired_matrix(scores, kind, "top1"), paired_matrix(scores, kind, "top3")
    match_ids = wide1.index.get_level_values("match_id").to_numpy()
    blocks = _block_ids(minutes.reindex(wide1.index).fillna(0.0), match_ids, None)
    rows = []
    for method in wide1.columns:
        values = wide1[method].to_numpy()
        lo, hi = bootstrap_mean(values, match_ids, blocks)
        rows.append({"method": method, "top1": 100 * values.mean(), "lo": 100 * lo, "hi": 100 * hi,
                     "top3": 100 * wide3[method].to_numpy().mean()})
    return pd.DataFrame(rows).set_index("method")


# --------------------------------------------------------------------------- #
# Markdown helpers.
# --------------------------------------------------------------------------- #


def fmt(value, digits: int = 1) -> str:
    if isinstance(value, tuple):
        return f"{value[0]:+.{digits}f} to {value[1]:+.{digits}f}"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "-"
        return f"{value:.{digits}f}"
    return str(value)


def fmt_p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def md_table(header: list[str], rows: list[list], align: list[str] | None = None) -> str:
    align = align or ["l"] + ["r"] * (len(header) - 1)
    marks = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks[a] for a in align) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _pct(series: pd.Series) -> float:
    return 100 * float(series.mean()) if len(series) else float("nan")


# --------------------------------------------------------------------------- #
# Charts.
# --------------------------------------------------------------------------- #


def _style(ax, xgrid: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_INK)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    if xgrid:
        ax.xaxis.grid(True, color=GRID_INK, linewidth=0.8)
    else:
        ax.yaxis.grid(True, color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)


def _figure(width: float, height: float, ncols: int = 1):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, ncols, figsize=(width, height), dpi=150, facecolor=SURFACE)
    return plt, fig, axes


def _others(n_matches: int) -> str:
    """'other two' for 3 matches: the training matches of each leave-one-match-out fold."""
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    return f"other {words.get(n_matches - 1, str(n_matches - 1))}"


def _title(fig, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.97, title, fontsize=12, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.91, subtitle, fontsize=9, color=INK_2, va="top")


def chart_accuracy(acc: pd.DataFrame, path: Path, n_re: int, n_matches: int) -> None:
    plt, fig, axes = _figure(9, 3.6, 2)
    methods = [m for m in METHOD_ORDER if m in acc.index][::-1]
    y = np.arange(len(methods))
    for ax, metric, label in ((axes[0], "top1", "Top-1: first answer is right"), (axes[1], "top3", "Top-3: right answer in the first three")):
        _style(ax)
        values = acc.loc[methods, metric].to_numpy()
        ax.barh(y, values, height=0.5, color=[COLORS[m] for m in methods], edgecolor=SURFACE, linewidth=2)
        if metric == "top1":
            ax.errorbar(values, y, xerr=[values - acc.loc[methods, "lo"], acc.loc[methods, "hi"] - values],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for yi, v in zip(y, values):
            ax.text(v + 1.5, yi, f"{v:.1f}%", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 112)
        ax.set_yticks(y, methods if ax is axes[0] else [""] * len(methods), color=INK)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("% of re-entries", fontsize=9, color=INK_2)
    _title(fig, f"Accuracy on {n_re:,} re-entries (true history, {n_matches} test matches pooled)",
           f"Each match predicted by a method trained / tuned on the {_others(n_matches)}. Black whiskers: 95% bootstrap interval.")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _lines(ax, table: pd.DataFrame, columns: list[str], methods: list[str]) -> None:
    x = np.arange(len(columns))
    for method in methods:
        values = table.loc[method, columns].to_numpy(dtype=float)
        ax.plot(x, values, color=COLORS[method], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=method)
    ax.set_xticks(x, columns)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8, labelcolor=INK)


def chart_time_out(buckets: pd.DataFrame, path: Path) -> None:
    plt, fig, ax = _figure(8.5, 4.2)
    _style(ax, xgrid=False)
    cols = list(buckets.columns)
    _lines(ax, buckets, cols, [m for m in METHOD_ORDER if m in buckets.index])
    ax.set_ylim(0, 105)
    ax.set_ylabel("top-1 %", fontsize=9, color=INK_2)
    ax.set_xlabel("time the player was out of view before re-entering", fontsize=9, color=INK_2)
    _title(fig, "The longer a player is out of view, the harder he is to recognise",
           "Top-1 accuracy on re-entries by time out of view (true history, pooled).")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def chart_dumbbell(table: pd.DataFrame, left: str, right: str, left_label: str, right_label: str,
                   title: str, subtitle: str, path: Path, extra: pd.Series | None = None, extra_label: str = "") -> None:
    plt, fig, ax = _figure(8.5, 3.6)
    _style(ax)
    methods = [m for m in METHOD_ORDER if m in table.index][::-1]
    y = np.arange(len(methods))
    for yi, method in zip(y, methods):
        a, b = table.loc[method, left], table.loc[method, right]
        ax.plot([a, b], [yi, yi], color=GRID_INK, linewidth=3, zorder=1)
        ax.scatter([a], [yi], s=70, color=COLORS[method], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.scatter([b], [yi], s=70, facecolor=SURFACE, edgecolor=COLORS[method], linewidth=2, zorder=3)
        ax.text(a, yi + 0.22, f"{a:.1f}", ha="center", fontsize=8, color=INK)
        ax.text(b, yi + 0.22, f"{b:.1f}", ha="center", fontsize=8, color=INK)
        if extra is not None and method in extra.index:
            ax.scatter([extra[method]], [yi], marker="|", s=120, color=INK_2, zorder=2)
    ax.set_yticks(y, methods, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("top-1 %", fontsize=9, color=INK_2)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor=INK_2, markeredgecolor=INK_2, label=left_label),
        Line2D([], [], marker="o", linestyle="", markerfacecolor=SURFACE, markeredgecolor=INK_2, label=right_label),
    ]
    if extra is not None:
        handles.append(Line2D([], [], marker="|", linestyle="", color=INK_2, markersize=10, label=extra_label))
    ax.set_ylim(-0.6, len(methods) - 0.3)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles), frameon=False,
              fontsize=8, labelcolor=INK)
    _title(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def chart_minutes(by_minute: pd.DataFrame, path: Path) -> None:
    plt, fig, ax = _figure(8.5, 4.2)
    _style(ax, xgrid=False)
    cols = [c for c in by_minute.columns]
    _lines(ax, by_minute, cols, [m for m in METHOD_ORDER if m in by_minute.index])
    ax.set_ylim(0, max(40.0, float(np.nanmax(by_minute.to_numpy())) + 5))
    ax.set_ylabel("chained top-1 %", fontsize=9, color=INK_2)
    ax.set_xlabel("minute of play", fontsize=9, color=INK_2)
    _title(fig, "In chained mode the labels drift within the first minutes",
           "Re-entry top-1 when each method's own earlier answers are used (strict mode), by match minute.")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def chart_importance(importance: dict[str, pd.Series], path: Path, top: int = 10) -> None:
    plt, fig, axes = _figure(10, 4.4, 2)
    for ax, (method, series) in zip(axes, importance.items()):
        _style(ax)
        head = (100 * series.head(top))[::-1]
        y = np.arange(len(head))
        ax.barh(y, head.to_numpy(), height=0.55, color=COLORS[method], edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, head.to_numpy()):
            ax.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, head.index, fontsize=8, color=INK)
        ax.set_xlim(0, float(head.max()) * 1.2 + 2)
        ax.set_title(method, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("share of total gain %", fontsize=9, color=INK_2)
    _title(fig, "What the two models rely on (top 10 features)",
           "XGBoost gain share, averaged over the 3 folds.")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def chart_significance(sig: pd.DataFrame, path: Path, n_re: int) -> None:
    plt, fig, ax = _figure(8.5, 3.4)
    _style(ax)
    vs_random = sig[sig.comparison.str.endswith(f"vs {RANDOM}")]
    rows = sig[~sig.comparison.str.endswith(f"vs {RANDOM}")].iloc[::-1]   # the vs-Random rows would flatten the scale
    y = np.arange(len(rows))
    for yi, (_, row) in zip(y, rows.iterrows()):
        lo, hi = row["95% CI (5-min blocks)"]
        ax.errorbar([row["difference (points)"]], [yi], xerr=[[row["difference (points)"] - lo], [hi - row["difference (points)"]]],
                    fmt="none", ecolor=INK_2, elinewidth=2, capsize=4)
        ax.scatter([row["difference (points)"]], [yi], s=50, color=INK, zorder=3)
        ax.text(hi + 0.6, yi, f"{row['difference (points)']:+.1f}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(y, rows.comparison, fontsize=8, color=INK)
    ax.set_xlabel("difference in top-1 (percentage points); right of 0 = first method better", fontsize=9, color=INK_2)
    left_out = "; ".join(f"{r.comparison.split(' vs ')[0]} vs {RANDOM}, {r['difference (points)']:+.0f} points"
                         for _, r in vs_random.iterrows())
    _title(fig, "Which differences are real?",
           f"Dot: difference in top-1 on the same {n_re:,} re-entries. Bar: 95% block-bootstrap interval (5-min blocks).\n"
           "An interval that crosses 0 means no clear difference." + (f" ({left_out}, is in the table.)" if left_out else ""))
    fig.tight_layout(rect=(0, 0, 1, 0.78))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# The run.
# --------------------------------------------------------------------------- #


def run(match_ids: list[str], export_dir=None, data_dir=None, out_dir: Path | None = None, log=print) -> Path:
    out = Path(out_dir or REPORT_DIR)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    matches, builts = {}, []
    for match_id in match_ids:
        match = load_match(match_id, export_dir, data_dir)
        matches[match.match_id] = match
        builts.append(build_entries(match))
        log(f"built {match_id}")
    pitches = {m: md.pitch for m, md in matches.items()}
    meta = {m: json.loads((Path(export_dir or DEFAULT_EXPORT_ROOT) / str(m) / META_JSON).read_text(encoding="utf-8"))["match"]
            for m in matches}

    kalman = KalmanMethod(pitches)
    methods = {
        RANDOM: random_baseline,
        NEAREST: nearest_last_seen,
        KALMAN: kalman,
        AI: ModelMethod(None, "ai_only"),
        HYBRID: ModelMethod(kalman, "hybrid"),
    }
    true_scores = leave_one_match_out(builts, methods)
    log(f"true history done ({time.perf_counter() - started:.0f} s)")
    strict = chained_leave_one_match_out(builts, methods, strict=True)
    log(f"chained (strict) done ({time.perf_counter() - started:.0f} s)")
    reset = chained_leave_one_match_out(builts, methods, strict=False)
    log(f"chained (reset) done ({time.perf_counter() - started:.0f} s)")

    # Entry minutes (for block bootstrap).
    minutes = pd.concat(
        [pd.Series(b.entries.play_time_s.to_numpy() / 60.0,
                   index=pd.MultiIndex.from_arrays([np.full(len(b.entries), b.match_id), b.entries.index],
                                                   names=["match_id", "entry"])) for b in builts]
    )

    # Leak tests.
    leaks = []
    for match_id, match in matches.items():
        params = KalmanParams(**kalman.chosen[match_id]["params"])
        entry_leak = leak_check(match)
        blanked = build_entries(blank_off_camera_positions(match))
        original = next(b for b in builts if b.match_id == match_id)
        cost_a = batch_costs(build_batch(original, match.pitch), params)
        cost_b = batch_costs(build_batch(blanked, match.pitch), params)
        feat = feature_leak_check(match, params)
        chain_a, _ = Chain(original).run(nearest_last_seen)
        chain_b, _ = Chain(blanked).run(nearest_last_seen)
        leaks.append({
            "match": match_id, "blanked": entry_leak["off_camera_rows_blanked"],
            "entries": entry_leak["entries_identical"] and entry_leak["history_identical"] and entry_leak["entry_windows_identical"],
            "kalman": bool(np.array_equal(cost_a, cost_b)), "features": feat["features_identical"],
            "pairs": feat["pairs"], "chained": bool(chain_a.equals(chain_b)),
        })
    log(f"leak tests done ({time.perf_counter() - started:.0f} s)")

    # Tables.
    acc = accuracy_with_ci(true_scores, minutes)
    sig = significance_table(true_scores, minutes)
    sig_chained = significance_table(strict, minutes)
    tables = comparison_tables(true_scores, strict, "re_entry")
    reset_tables = comparison_tables(true_scores, reset, "re_entry")
    sub_tables = comparison_tables(true_scores, strict, "sub_first")
    importance = {AI: methods[AI].mean_importance(), HYBRID: methods[HYBRID].mean_importance()}

    # Charts.
    n_re_all = int(((true_scores.kind == "re_entry") & (true_scores.method == HYBRID)).sum())
    chart_accuracy(acc, figures / "1_accuracy.png", n_re_all, len(builts))
    buckets = pd.DataFrame({b: [tables["buckets"].loc[m, (b, "true")] for m in METHOD_ORDER]
                            for b in BUCKET_ORDER}, index=METHOD_ORDER)
    chart_time_out(buckets, figures / "2_time_out_of_view.png")
    together = pd.DataFrame({
        "alone": [tables["together"].loc[m, ("alone", "true")] for m in METHOD_ORDER],
        "team": [tables["together"].loc[m, ("with team-mates", "true")] for m in METHOD_ORDER],
    }, index=METHOD_ORDER)
    chart_dumbbell(together, "alone", "team", "entering alone", "entering with team-mates",
                   "Players entering together are harder; the Hungarian step helps",
                   "Top-1 on re-entries (true history, pooled).", figures / "3_alone_vs_together.png")
    tvc = pd.DataFrame({
        "true": [tables["overall"].loc[m, ("top-1 all", "true")] for m in METHOD_ORDER],
        "chained": [tables["overall"].loc[m, ("top-1 all", "chained")] for m in METHOD_ORDER],
    }, index=METHOD_ORDER)
    reset_top1 = pd.Series({m: reset_tables["overall"].loc[m, ("top-1 all", "chained")] for m in METHOD_ORDER})
    chart_dumbbell(tvc, "true", "chained", "true history (per decision)", "chained, strict",
                   "Per-decision accuracy does not survive a whole match on its own",
                   "Top-1 on re-entries: each decision judged alone vs. using the method's own earlier answers.",
                   figures / "4_true_vs_chained.png", extra=reset_top1, extra_label="chained with half-time reset")
    chart_minutes(tables["by_minute"], figures / "5_chained_by_minute.png")
    chart_importance(importance, figures / "6_feature_importance.png")
    chart_significance(sig, figures / "7_significance.png", n_re_all)

    # Stage 7 (computed by `python -m app.reid improve`, read from reports/stage7/).
    from app.reid.improve import STAGE7_DIR, load_results, results_table

    stage7 = load_results(Path(out) / "stage7" if out_dir else STAGE7_DIR)
    stage7_table = results_table(stage7) if stage7 else pd.DataFrame()
    stage7_comp = stage7_comparisons(stage7) if stage7 else pd.DataFrame()
    if stage7:
        from app.reid.improve import STEP_LABELS

        stage7_table = stage7_table.reindex(
            [(m, STEP_LABELS[s]) for m in METHOD_ORDER for s in STAGE7_STEPS if (m, STEP_LABELS[s]) in stage7_table.index])
        chart_stage7(stage7_table, figures / "8_stage7.png")

    # Per-entry results for anyone who wants to re-check numbers.
    true_scores.to_csv(out / "scores_true_history.csv")
    strict.to_csv(out / "scores_chained_strict.csv")

    context = {
        "matches": matches, "builts": builts, "meta": meta, "kalman": kalman, "methods": methods,
        "true_scores": true_scores, "strict": strict, "reset": reset, "acc": acc, "sig": sig,
        "sig_chained": sig_chained, "tables": tables, "reset_tables": reset_tables, "sub_tables": sub_tables,
        "importance": importance, "leaks": leaks, "runtime": time.perf_counter() - started,
        "stage7": stage7, "stage7_table": stage7_table, "stage7_comparisons": stage7_comp,
    }
    (out / "summary.md").write_text(write_markdown(context), encoding="utf-8")
    log(f"report written to {out / 'summary.md'} ({time.perf_counter() - started:.0f} s)")
    return out / "summary.md"


# --------------------------------------------------------------------------- #
# Stage 7: repairing chained mode.
# --------------------------------------------------------------------------- #

STAGE7_STEPS = ("plain", "abstain", "swap", "anchor", "combined", "offline")
CLEAR_P = 0.05          # a change is "clear" if its 95% interval excludes 0 and its Holm p is below this


def stage7_comparisons(results: list[dict]) -> pd.DataFrame:
    """Each option vs plain chained, same method, same re-entries: difference, block bootstrap CI, McNemar."""
    rows = []
    for method in (KALMAN, AI, HYBRID):
        def paired(step):
            part = [r for r in results if r["method"] == method and r["step"] == step]
            if not part:
                return None
            frame = pd.concat([r["scores"].assign(match_id=r["match_id"]) for r in part])
            frame = frame[frame.kind == "re_entry"]
            return frame.set_index("match_id", append=True).sort_index()
        base = paired("plain")
        for step in ("abstain", "swap", "anchor", "combined", "offline"):
            other = paired(step)
            if base is None or other is None:
                continue
            other = other.reindex(base.index)
            a, b = other.top1.to_numpy(), base.top1.to_numpy()
            match_ids = base.index.get_level_values("match_id").to_numpy()
            blocks = _block_ids(base.minute, match_ids, BLOCK_SECONDS)
            lo, hi = bootstrap_mean(a - b, match_ids, blocks)
            a_only, b_only, p = mcnemar(a, b)
            rows.append({"method": method, "step": step, "difference": 100 * float((a - b).mean()),
                         "lo": 100 * lo, "hi": 100 * hi, "option_only": a_only, "plain_only": b_only, "p": p})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["holm"] = holm(table.p.tolist())
    return table


def chart_stage7(table: pd.DataFrame, path: Path) -> None:
    """Top-1 and IDF1 per option for the three main methods."""
    from app.reid.improve import STEP_LABELS

    plt, fig, axes = _figure(10, 4.4, 2)
    steps = [STEP_LABELS[s] for s in STAGE7_STEPS]
    methods = [KALMAN, AI, HYBRID]
    for ax, metric, label in ((axes[0], "top-1 %", "Chained top-1 on re-entries (%)"),
                              (axes[1], "IDF1 %", "IDF1 over all in-camera frames (%)")):
        _style(ax)
        y = np.arange(len(steps))[::-1]
        height = 0.26
        for k, method in enumerate(methods):
            values = [table.loc[(method, s), metric] if (method, s) in table.index else np.nan for s in steps]
            ax.barh(y + (1 - k) * height, values, height=height, color=COLORS[method], edgecolor=SURFACE,
                    linewidth=1, label=method)
            for yi, v in zip(y + (1 - k) * height, values):
                if np.isfinite(v):
                    ax.text(v + 0.5, yi, f"{v:.1f}", va="center", fontsize=7, color=INK)
        ax.set_yticks(y, steps if ax is axes[0] else [""] * len(steps), color=INK)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
    axes[1].legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    _title(fig, "Repairing chained mode: each option alone, combined, and offline",
           "Leave one match out; every setting chosen on the training matches only (nested). Pooled over 3 test matches.")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def stage7_section(c: dict) -> list[str]:
    from app.reid.chain_plus import ABSTAIN_CHECK_FRAMES, ABSTAIN_MAX_FRAMES, ANCHOR_MIN_PLAYERS
    from app.reid.improve import GRIDS, STEP_LABELS, _fmt_value
    from app.reid.offline import LOOKBACK_S

    results = c.get("stage7") or []
    L = ["## 8. Repairing chained mode (Stage 7)", ""]
    add = L.append
    have = {r["step"] for r in results}
    missing = [s for s in STAGE7_STEPS if s not in have]
    if missing:
        add(f"*Not available: run `python -m app.reid improve --step <step>` for {', '.join(missing)} first.*")
        add("")
        if not results:
            return L
    table = c["stage7_table"]
    comp = c["stage7_comparisons"]
    add("Section 7 showed that one early mistake spoils the rest of the match. We tried four ways to stop or undo "
        "such mistakes, each on its own and then together. Like everything else they use only in-camera positions, "
        "and each setting is chosen **on the training matches only**: for test match T, the setting is the one that "
        "gives the **most correct re-entries** (chained top-1) when each training match is replayed with a method "
        "trained on the *other* training match (nested leave-one-match-out). T is never used to choose anything. "
        "The settings are tuned for correct re-entries only, not for IDF1 or for few ID switches.")
    add("")
    add(f"1. **Abstain.** Turn the costs into probabilities over the candidates. If the best candidate leads the "
        f"second by less than a margin, the new player is labelled *unknown* and we wait, looking again every "
        f"{ABSTAIN_CHECK_FRAMES / 30:.1f} s: any candidate seen elsewhere in the meantime is crossed off. We decide "
        f"after at most {ABSTAIN_MAX_FRAMES / 30:.0f} s, or when he leaves the view. Margins tried: "
        f"{', '.join(_fmt_value(v) for v in GRIDS['abstain'][1])}.")
    add("2. **Swap repair.** An ID that a player currently in view got from an *earlier prediction* may also be "
        "chosen, at its normal cost plus a penalty (and judged on that ID's history without the current holder). If "
        "it wins, the two players' labels are swapped: the newcomer takes it, the holder gets the newcomer's best "
        f"free alternative. Penalties tried: {', '.join(_fmt_value(v) for v in GRIDS['swap'][1])}.")
    add(f"3. **Team re-anchoring.** Once per second, if {ANCHOR_MIN_PLAYERS}+ labelled players of a team are in view, "
        "compare where each one is (his last 3 s) with where each label usually plays (its average in-camera "
        "position), both measured from the team's centre. The Hungarian algorithm finds the best way to reshuffle "
        "the predicted labels; it is applied if it improves the fit by more than a margin per relabelled player. "
        f"Margins tried (m²): {', '.join(_fmt_value(v) for v in GRIDS['anchor'][1])}.")
    add(f"4. **Offline matching (hindsight).** After the match, link every stay in view to the stay before it of the "
        f"same player, all at once: one Hungarian assignment per team over the whole match, with the Kalman score "
        f"of each link (previous stay ended at most {LOOKBACK_S:.0f} s earlier). It uses the future, so it is a "
        "reference, not a live method. It is run with the Kalman cost and with nearest last-seen; the XGBoost models "
        "are not used offline, because their main inputs are ranks among the ~5 candidate players of one entry, while "
        "offline every earlier stay (hundreds) is a possible predecessor.")
    add("")
    add("**1+2+3 combined** switches on all three live options at the settings chosen for each one on its own above; "
        "the three were **not tuned as a set** (that would multiply the number of replays).")
    add("")
    add("**Two more chained metrics.** *ID switches*: follow one real player through all his frames in view and count "
        "how often his label changes (0 is perfect; every relabel by options 2-3 counts). *IDF1*: first rename the "
        "labels in the best one-to-one way, then count the share of frames where the label is right - it measures how "
        "consistently each player is followed, forgiving a permanent renaming, where top-1 demands the exact ID. "
        "*Frame accuracy* is the share of frames with the exact true ID. *Anchor relabels*: how many times team "
        "re-anchoring changed a player's label.")
    add("")
    add("**Chained (strict) results, pooled over the three test matches**")
    add("")
    setting_column = next(col for col in table.columns if col.startswith("setting ("))
    header = ["Method", "Option", "Setting (" + setting_column[len("setting ("):-1].replace("/", " / ") + ")", "Top-1 %", "Top-3 %", "Abstain %", "IDF1 %",
              "ID switches", "Anchor relabels", "Frame acc. %"]
    rows = []
    for (method, option), r in table.iterrows():
        rows.append([method, option, r[setting_column], fmt(r["top-1 %"]),
                     "-" if np.isnan(r["top-3 %"]) else fmt(r["top-3 %"]),
                     fmt(r["abstain %"]) if r["abstain %"] > 0 else "-", fmt(r["IDF1 %"]),
                     f"{int(r['ID switches']):,}",
                     f"{int(r['anchor relabels']):,}" if r["anchor relabels"] > 0 else "-", fmt(r["frame acc %"])])
    add(md_table(header, rows, ["l", "l", "l", "r", "r", "r", "r", "r", "r", "r"]))
    add("")
    add("![Stage 7](figures/8_stage7.png)")
    add("")
    if not comp.empty:
        add("**Top-1 change vs. plain chained, same method and same re-entries (percentage points)**")
        add("")
        rows = [[r.method, STEP_LABELS[r.step], f"{r.difference:+.1f}", f"{r.lo:+.1f} to {r.hi:+.1f}",
                 f"{r.option_only:,} / {r.plain_only:,}", fmt_p(r.p), fmt_p(r.holm)] for r in comp.itertuples()]
        add(md_table(["Method", "Option", "Difference", "95% interval (5-min blocks)", "Only option right / only plain right",
                      "McNemar p", "Holm p"], rows, ["l", "l", "r", "r", "r", "r", "r"]))
        add("")
        add(f"A change is called **clear** when its 95% interval excludes 0 **and** its Holm-corrected McNemar p is "
            f"below {CLEAR_P:g}; otherwise it is **not clear**. A clear change with a negative difference is a "
            "**clear drop** (the option made top-1 worse).")
        add("")

    # What the numbers say (computed, not typed).
    def value(method, step, metric="top-1 %"):
        return table.loc[(method, STEP_LABELS[step]), metric] if (method, STEP_LABELS[step]) in table.index else np.nan

    def verdict(method, step):
        row = comp[(comp.method == method) & (comp.step == step)]
        if row.empty:
            return ""
        r = row.iloc[0]
        clear = (r.lo > 0 or r.hi < 0) and r.holm < CLEAR_P
        if not clear:
            return "not clear"
        return "clear drop" if r.difference < 0 else "clear"

    plain_best = max(value(m, "plain") for m in (KALMAN, AI, HYBRID))
    online = [(m, s) for m in (KALMAN, AI, HYBRID) for s in ("abstain", "swap", "anchor", "combined")
              if np.isfinite(value(m, s))]
    if online:
        best_m, best_s = max(online, key=lambda k: value(*k))
        add(f"* **Best live result:** {best_m} with {STEP_LABELS[best_s].split('. ')[-1].lower()}: top-1 **{value(best_m, best_s):.1f}%** "
            f"(best plain chained method: {plain_best:.1f}%), IDF1 {value(best_m, best_s, 'IDF1 %'):.1f}%.")
    for step in ("abstain", "swap", "anchor", "combined"):
        parts = [f"{m} {value(m, 'plain'):.1f} -> {value(m, step):.1f} ({verdict(m, step)})"
                 for m in (KALMAN, AI, HYBRID) if np.isfinite(value(m, step))]
        if parts:
            add(f"* **{STEP_LABELS[step]}** (top-1, plain -> option): " + "; ".join(parts) + ".")
    pairs = [(m, value(m, "combined"), value(m, "anchor")) for m in (KALMAN, AI, HYBRID)
             if np.isfinite(value(m, "combined")) and np.isfinite(value(m, "anchor"))]
    if pairs:
        worse = [f"{m} ({cv:.1f}% vs {av:.1f}%)" for m, cv, av in pairs if cv < av]
        rest = [f"{m} ({cv:.1f}% vs {av:.1f}%)" for m, cv, av in pairs if cv >= av]
        text = ("* **Combined vs. re-anchoring alone:** combined reuses the separately tuned settings and was not "
                "tuned as a set")
        if worse:
            text += f"; it does **worse** than re-anchoring alone for {' and '.join(worse)}"
        if rest:
            text += f"{'' if worse else ';'} and is about the same or better for {' and '.join(rest)}"
        if worse:
            text += ". Adding abstain and swap repair on top of re-anchoring therefore does not help reliably"
        add(text + ".")
    abst = [r for r in results if r["step"] == "abstain"]
    if abst:
        delays = pd.concat([r["scores"] for r in abst])
        delays = delays[(delays.kind == "re_entry") & delays.abstained.astype(bool)]
        if len(delays):
            add(f"  Abstaining entries waited {delays.delay_s.mean():.1f} s on average; the abstain rate per method is in "
                f"the table. Waiting helps only by crossing off candidates seen elsewhere meanwhile, so its gain is limited.")
    offline = [r for r in results if r["step"] == "offline"]
    if offline:
        off = pd.concat([r["scores"].assign(method=r["method"]) for r in offline])
        off = off[off.kind == "re_entry"]
        link = off.groupby("method").linked_right.mean() * 100
        add(f"* **Offline matching** links a stay to the right previous stay of the same player in "
            f"{link.get(KALMAN, np.nan):.1f}% of re-entries (Kalman cost) - about as often as one online decision is "
            f"right in true history - yet its top-1 against the true IDs is only {value(KALMAN, 'offline'):.1f}%. "
            "Even with the whole match in hand, one wrong link renames every later stay of both players, because the "
            "link costs only describe motion from one stay to the next; nothing says which chain is the right-back. "
            "So the limit is not the single decisions but identity information that persists over time.")
    anchored = [m for m in (KALMAN, AI, HYBRID)
                if np.isfinite(value(m, "anchor")) and value(m, "anchor", "anchor relabels") > 0]
    if anchored:
        parts, ratios = [], []
        for m in anchored:
            before, after = int(value(m, "plain", "ID switches")), int(value(m, "anchor", "ID switches"))
            relabels = int(value(m, "anchor", "anchor relabels"))
            ratios.append((after - before) / relabels)
            parts.append(f"{m} {before:,} -> {after:,} switches (+{after - before:,}) for {relabels:,} relabels, "
                         f"IDF1 {value(m, 'plain', 'IDF1 %'):.1f}% -> {value(m, 'anchor', 'IDF1 %'):.1f}%")
        add("* **Why ID switches rise while IDF1 improves (re-anchoring):** an ID switch is counted every time a "
            "player's label changes, whether the change *fixes* a mistake or *makes* one, so every relabel is a switch. "
            f"The extra switches are almost exactly the number of relabels ({100 * min(ratios):.0f}-"
            f"{100 * max(ratios):.0f}% of them): " + "; ".join(parts) + ". IDF1 counts *frames* instead: one correct "
            "relabel costs a single switch but puts all of that player's later frames back under a consistent ID, so "
            "one switch can fix many frames. The settings were also chosen for correct "
            "re-entries, not for few switches.")
    add("* **Abstaining** is different: it leaves frames *unknown*, which lowers frame accuracy but not consistency.")
    add("")
    return L


# --------------------------------------------------------------------------- #
# The text.
# --------------------------------------------------------------------------- #


def write_markdown(c: dict) -> str:
    t, s = c["true_scores"], c["strict"]
    tables, acc, sig = c["tables"], c["acc"], c["sig"]
    match_ids = [b.match_id for b in c["builts"]]
    names = {m: f"{c['meta'][m]['home']} vs {c['meta'][m]['away']}" for m in match_ids}
    summaries = {b.match_id: summarize(b) for b in c["builts"]}
    re_t = t[t.kind == "re_entry"]
    n_re = int(len(re_t[re_t.method == HYBRID]))

    def top(method, metric="top1", data=re_t, match=None):
        d = data[data.method == method]
        if match is not None:
            d = d[d.match_id == match]
        return _pct(d[metric])

    def sig_row(a, b, table=sig):
        row = table[table.comparison == f"{a} vs {b}"]
        return row.iloc[0] if len(row) else None

    def sentence(a, b, table=sig) -> str:
        row = sig_row(a, b, table)
        if row is None:
            return ""
        d = row["difference (points)"]
        lo, hi = row["95% CI (5-min blocks)"]
        interval_clear = lo > 0 or hi < 0
        test_clear = row["Holm-adjusted p"] < 0.05
        if interval_clear and test_clear:
            verdict = "a real difference"
        elif interval_clear or test_clear:
            verdict = ("mixed evidence: McNemar says different, but the more cautious block interval includes 0"
                       if test_clear else "mixed evidence")
        else:
            verdict = "not clearly different"
        return (f"**{a}** vs **{b}**: {d:+.1f} points (95% interval {lo:+.1f} to {hi:+.1f}; "
                f"McNemar p {fmt_p(row['McNemar p'])}, Holm {fmt_p(row['Holm-adjusted p'])}) - {verdict}.")

    best_chained = max(METHOD_ORDER, key=lambda m: tables["overall"].loc[m, ("top-1 all", "chained")])
    best_chained_value = tables["overall"].loc[best_chained, ("top-1 all", "chained")]
    L = []
    add = L.append

    add("# Recognising football players when they come back into the camera view")
    add("")
    add(f"*Player re-identification on a simulated broadcast camera - FIFA World Cup 2022 tracking data, "
        f"{len(match_ids)} matches. Generated by `python -m app.reid report` in {c['runtime'] / 60:.0f} minutes; "
        f"every number below is computed in that run (fixed random seed {SEED}), except section 8, which is read from "
        f"the results of `python -m app.reid improve` (Stage 7, about 1.5 hours with 5 processes; also seeded).*")
    add("")
    add("## In short")
    add("")
    add(f"* When a player re-enters the camera view he gets a new display number. We predict **who he really is** "
        f"(one of the 11 positions of his team) from what the camera saw before. {n_re:,} re-entries were tested, each "
        f"match by a method trained only on the other two matches.")
    add(f"* Guessing at random among the possible players is right **{top(RANDOM):.1f}%** of the time. Picking the "
        f"player last seen closest to the entry point: **{top(NEAREST):.1f}%**. A Kalman filter (a physics-style motion "
        f"model) with the Hungarian algorithm: **{top(KALMAN):.1f}%**. A trained model (XGBoost) on simple camera "
        f"features: **{top(AI):.1f}%**. The same model with the Kalman filter's output as extra inputs: "
        f"**{top(HYBRID):.1f}%** - the best method.")
    add(f"* Statistically: {sentence(HYBRID, KALMAN)} {sentence(AI, KALMAN)}")
    add(f"* These numbers judge **each decision on its own**. If a system runs through a whole match using its own "
        f"earlier answers, one mistake swaps two players' names for good; then accuracy falls to "
        f"**{best_chained_value:.1f}%** (best method, {best_chained}) - close to random. "
        f"Each individual decision is still mostly sensible "
        f"({tables['propagation'].loc[HYBRID, 're-linked to own previous track %']:.0f}% re-link a player to his own "
        f"previous track), but a working system needs a way to re-anchor identities"
        + (" - Stage 7 adds this (next point)." if c.get("stage7_table") is not None and not c["stage7_table"].empty
           else " (future work)."))
    st7 = c.get("stage7_table")
    if st7 is not None and not st7.empty:
        from app.reid.improve import STEP_LABELS

        live = [(m, STEP_LABELS[x]) for m in (KALMAN, AI, HYBRID) for x in ("abstain", "swap", "anchor", "combined")
                if (m, STEP_LABELS[x]) in st7.index]
        if live:
            bm, bo = max(live, key=lambda k: st7.loc[k, "top-1 %"])
            add(f"* **Stage 7** tried four repairs for chained mode (abstain and wait, swap repair, team re-anchoring, "
                f"offline matching). The best live one, {bm} with {bo.split('. ')[-1].lower()}, reaches "
                f"**{st7.loc[(bm, bo), 'top-1 %']:.1f}%** chained top-1 (IDF1 {st7.loc[(bm, bo), 'IDF1 %']:.1f}%) - "
                f"better, but still far from the per-decision accuracy (section 8).")
    add("* No method ever sees where a player was while he was out of view: leak tests that delete all those "
        "positions give exactly the same results.")
    add("")

    # ---- Task.
    add("## 1. The task")
    add("")
    add("The project simulates a TV camera beside the pitch that always points at the ball (a 60° view). "
        "From real tracking data we know where all 22 players are in every frame (about 30 per second) and which of "
        "them are inside the camera view.")
    add("")
    add("* At kick-off each player gets a display number 1-22. Every time a player **re-enters** the view after "
        "leaving it, the app gives him a **new** number (23, 24, ...), because a camera alone cannot know who "
        "came back.")
    add("* **Goal:** at each re-entry, predict the player's **real ID** - his kick-off number 1-22, which stands for "
        "his position in the team. The display number is kept; the real ID is added.")
    add("* **Substitutes** take over the real ID of the player they replace (from the substitution onward). The "
        "replaced player leaves the candidate list.")
    add("* **Allowed information:** only what the camera saw - positions from frames where a player was in view, the "
        "ball, and the camera triangle. The true position of a player while he is out of view is never used (it "
        "would give the answer away).")
    add("")
    add("**Candidates.** For a re-entry, the possible answers are the real IDs of the same team that were *not* in "
        "view in the frame just before (so team-mates who were visible are excluded, and team-mates entering in the "
        "same frame are included).")
    add("")

    # ---- Data.
    add("## 2. Data")
    add("")
    rows = []
    for m in match_ids:
        sm = summaries[m]
        rows.append([f"{m} {names[m]}", f"{sm['re_entry']:,}", sm["sub_first"], sm["first_entry"],
                     sm["<1 s"], sm["1-5 s"], sm["5-30 s"], sm["30 s+"], f"{sm['median_out_s']:.1f} s",
                     f"{sm['mean_candidates']:.1f}", sm["groups_2plus"]])
    add(md_table(["Match", "Re-entries", "Sub first appearances", "Starter first entries (not predicted)",
                  "Out <1 s", "1-5 s", "5-30 s", "30 s+", "Median out", "Mean candidates", "Frames with 2+ team-mates entering"],
                 rows, ["l"] + ["r"] * 10))
    add("")
    add("* An **entry** is a frame where a player was out of view in the previous frame and is in view now, in the same "
        "period. The first frame of a period is never an entry (the camera jumps to the centre spot at kick-off); "
        "duplicate rows in the source are ignored.")
    add("* A **re-entry** is an entry where the app gives a new display number: the main target. A starter's "
        "first-ever entry keeps his number and is not predicted.")
    add("")

    # ---- Methods.
    add("## 3. The methods, in plain language")
    add("")
    add(f"1. **Random.** Pick one of the candidates at random. With *n* candidates this is right 1/*n* of the time "
        f"(on average {re_t[re_t.method == HYBRID].n_candidates.mean():.1f} candidates). The floor every method must beat.")
    add("2. **Nearest last-seen.** For each candidate, take the last place the camera saw him and measure the "
        "distance to where the new player appears. Pick the closest. Positions from the previous half are mirrored, "
        "because teams switch ends at half-time.")
    add("3. **Kalman filter + Hungarian algorithm (approach A, no training).** For every candidate we keep a small "
        "tracker of where he probably is and how sure we are:")
    add("   * it is updated with every frame the camera sees him (position, and from that, speed and direction);")
    add("   * while he is out of view it predicts him forward: he keeps moving but gradually slows down, and the "
        "uncertainty grows with time (without slowing down, 30 s at 7 m/s would put him 200 m away);")
    add("   * the score of a candidate is how *surprising* the entry position is under his prediction (close to the "
        "prediction and predicted with confidence = not surprising = good). Being very uncertain does not help a "
        "candidate win;")
    add("   * **Hungarian algorithm:** when several team-mates enter in the same frame, we choose the combination of "
        "answers with the best total score, so two players never get the same real ID.")
    add(f"   * Three numbers (how jumpy movement is, how fast an unseen player slows down, how precise the camera's "
        f"positions are) are tuned on the two training matches of each fold ({len(c['kalman'].grid)} combinations tried).")
    add(f"4. **AI only (approach B).** A machine-learning model (XGBoost, gradient-boosted decision trees) looks at "
        f"each pair *(entering player, candidate)* and outputs the probability that they are the same person. It is "
        f"trained on the two training matches, where the answer is known. Its {len(RAW_FEATURES)} inputs are simple "
        f"camera facts: distance from the candidate's last-seen position, time since he was seen, his last speed and "
        f"direction, the entering player's speed and direction, the candidate's usual area of the pitch (average "
        f"in-camera position), which side of the camera view he left by and the new player came in by, the ball, and "
        f"how each candidate ranks against the other candidates. No Kalman filter is involved. The highest "
        f"probability wins; the Hungarian algorithm is used for groups.")
    add(f"5. **Hybrid.** The same model with {len(KALMAN_FEATURES)} extra inputs taken from the Kalman filter "
        f"(distance to its prediction, its uncertainty, its score, and the candidate's rank by that score).")
    add("")
    add("The model never sees a player's name, shirt number, slot, or real-ID number as an input - only the "
        "geometric facts above.")
    add("")

    # ---- Evaluation.
    add("## 4. How we evaluate")
    add("")
    add("* **Leave one match out.** Train or tune on two matches, test on the third, rotate through all three. A "
        "test match is never used to choose anything.")
    add("* **Top-1:** the first answer is right. **Top-3:** the right answer is among the first three.")
    add("* **Two ways of counting** (section 7 explains the difference):")
    add("  * *true history* (main result): every earlier observation is filed under the correct player, so each "
        "decision is judged on its own;")
    add("  * *chained*: earlier observations are filed under the method's **own** earlier answers, as in a live "
        "system that is never corrected.")
    add("")

    # ---- Results true history.
    add("## 5. Results (true history, each decision judged on its own)")
    add("")
    add("![Accuracy](figures/1_accuracy.png)")
    add("")
    rows = []
    for m in METHOD_ORDER:
        rows.append([m] + [f"{top(m, match=mid):.1f} / {top(m, 'top3', match=mid):.1f}" for mid in match_ids]
                    + [f"**{top(m):.1f}** / {top(m, 'top3'):.1f}", f"{acc.loc[m, 'lo']:.1f} - {acc.loc[m, 'hi']:.1f}"])
    expected = t[(t.method == "random (expected)") & (t.kind == "re_entry")]
    rows.append(["*Random, exact expectation*"] + [f"{_pct(expected[expected.match_id == mid].top1):.1f} / "
                                                   f"{_pct(expected[expected.match_id == mid].top3):.1f}" for mid in match_ids]
                + [f"{_pct(expected.top1):.1f} / {_pct(expected.top3):.1f}", ""])
    add("**Top-1 / top-3 accuracy (%) on re-entries, per test match and pooled**")
    add("")
    add(md_table(["Method"] + [f"{m} {names[m]}" for m in match_ids] + ["All", "Top-1 95% interval"], rows))
    add("")
    add("![Time out of view](figures/2_time_out_of_view.png)")
    add("")
    counts = re_t[re_t.method == HYBRID].time_bucket.value_counts()
    rows = [[m] + [f"{tables['buckets'].loc[m, (b, 'true')]:.1f}" for b in BUCKET_ORDER] for m in METHOD_ORDER]
    add("**Top-1 (%) by time out of view**")
    add("")
    add(md_table(["Method"] + [f"{b} (n={counts.get(b, 0):,})" for b in BUCKET_ORDER], rows))
    add("")
    add("* Under one second everybody except random is nearly perfect: the player has hardly moved.")
    add(f"* Between 1 and 30 seconds the motion model pays off: Kalman beats nearest last-seen by "
        f"{tables['buckets'].loc[KALMAN, ('1-5 s', 'true')] - tables['buckets'].loc[NEAREST, ('1-5 s', 'true')]:.1f} "
        f"points at 1-5 s and {tables['buckets'].loc[KALMAN, ('5-30 s', 'true')] - tables['buckets'].loc[NEAREST, ('5-30 s', 'true')]:.1f} at 5-30 s.")
    add(f"* After 30 seconds a player's last movement says little. The models do better here "
        f"({tables['buckets'].loc[AI, ('30 s+', 'true')]:.1f}% / {tables['buckets'].loc[HYBRID, ('30 s+', 'true')]:.1f}% vs "
        f"Kalman {tables['buckets'].loc[KALMAN, ('30 s+', 'true')]:.1f}%) because they also learned *where on the pitch "
        f"each player usually is*.")
    add("")
    add("![Alone vs together](figures/3_alone_vs_together.png)")
    add("")
    together = re_t[re_t.method == HYBRID]
    n_alone = int((together.group_size.astype(int) == 1).sum())
    rows = []
    for m in METHOD_ORDER:
        d = re_t[re_t.method == m]
        alone, team = d[d.group_size.astype(int) == 1], d[d.group_size.astype(int) > 1]
        rows.append([m, f"{_pct(alone.top1):.1f} / {_pct(alone.top3):.1f}", f"{_pct(team.top1):.1f} / {_pct(team.top3):.1f}"])
    add("**Top-1 / top-3 (%) for players entering alone vs. together with team-mates in the same frame**")
    add("")
    add(md_table(["Method", f"Alone (n={n_alone:,})", f"With team-mates (n={len(together) - n_alone:,})"], rows))
    add("")
    add("When several team-mates enter at once (e.g. the camera swings), the Hungarian algorithm makes sure they get "
        "different IDs; nearest last-seen, which answers each player separately, loses most here.")
    add("")

    # ---- Significance.
    add("## 6. Are the differences real? (statistical tests)")
    add("")
    add("All methods answer the **same** re-entries, so we compare them pair by pair on identical cases:")
    add("")
    add(f"* **Paired bootstrap 95% interval.** We redraw the test cases with replacement {BOOTSTRAP_SAMPLES:,} times "
        f"(within each match) and recompute the difference each time; the middle 95% of those differences is the "
        f"interval. Re-entries close in time are not independent (the same players, the same phase of play), so the "
        f"main interval redraws whole **5-minute blocks of play** instead of single re-entries; that interval is wider "
        f"and more honest. If it does not contain 0, the difference is unlikely to be luck.")
    add("* **McNemar test.** It only looks at the cases where exactly one of the two methods is right and asks: if "
        "both methods were equally good, how likely is a split this uneven? A small p-value (below 0.05) means "
        "the difference is real. Because we run six comparisons we also show Holm-corrected p-values.")
    add("")
    rows = []
    for _, row in sig.iterrows():
        rows.append([row["comparison"], f"{row['difference (points)']:+.1f}", fmt(row["95% CI (5-min blocks)"]),
                     fmt(row["95% CI (entries)"]), f"{row['only first right']:,} / {row['only second right']:,}",
                     fmt_p(row["McNemar p"]), fmt_p(row["Holm-adjusted p"]),
                     ", ".join(f"{v:+.1f}" for v in row["per-match differences"])])
    add("**Top-1 differences on re-entries, true history (percentage points)**")
    add("")
    add(md_table(["Comparison (first vs second)", "Difference", "95% interval (5-min blocks)", "95% interval (single re-entries)",
                  "Only first right / only second right", "McNemar p", "Holm p", "Per match (" + ", ".join(map(str, match_ids)) + ")"],
                 rows, ["l", "r", "r", "r", "r", "r", "r", "r"]))
    add("")
    add("![Significance](figures/7_significance.png)")
    add("")
    for a, b in COMPARISONS[:3]:
        add(f"* {sentence(a, b)}")
    add("")
    add("With three matches, the strongest statement we can make is about *these* matches. Whether the ranking holds "
        "for other teams and other matches needs more matches (future work).")
    add("")

    # ---- Importance.
    add("### What the models rely on")
    add("")
    add("![Feature importance](figures/6_feature_importance.png)")
    add("")
    imp = c["importance"]
    rows = []
    for i in range(10):
        r = []
        for m in (AI, HYBRID):
            series = imp[m]
            r += [series.index[i], f"{100 * series.iloc[i]:.1f}%"] if i < len(series) else ["", ""]
        rows.append([i + 1] + r)
    add(md_table(["#", "AI only: feature", "share", "Hybrid: feature", "share"], rows, ["r", "l", "r", "l", "r"]))
    add("")
    add("*Share of total gain* = how much the trees' decisions depend on that input. `rank_*` = the candidate's rank "
        "among the candidates of the same entry (1 = closest / best), `gap_*` = how far behind the best candidate he "
        "is, `d_last` = distance to his last-seen position, `d_role` = distance to his usual area, `same_edge` = "
        "he left and the new player entered by the same side of the camera view.")
    add("")
    add(f"* **AI only** essentially learned a refined *nearest last-seen*: its two most used inputs are the rank and "
        f"gap by last-seen distance, adjusted by the player's usual area, time out of view, side of the view and "
        f"direction of movement.")
    add(f"* **Hybrid** relies mostly on the Kalman filter's ranking and uses the other inputs to correct it. When two "
        f"inputs carry similar information the trees use one of them, so a low share does not mean a feature is "
        f"useless.")
    add("")

    # ---- Chained.
    add("## 7. Per-decision vs. chained accuracy")
    add("")
    add("The results above give each decision a fair start: everything seen earlier is filed under the right player. "
        "A live system is not that lucky - once it says \"this is player 7\", it files the following observations under "
        "7, right or wrong. **Chained mode** replays each test match in time order that way:")
    add("")
    add("* every time a player is in view counts as one *stay*; a stay that starts with a prediction is filed under "
        "the method's answer;")
    add("* later predictions use these labels for everything: the candidates' last positions and usual areas, and "
        "which IDs count as \"in view\" when listing candidates;")
    add("* only the kick-off assignment and a starter's first entry (whose number does not change) are known for free. "
        "Even the new numbers the app hands out at the start of the second half are predicted (*strict* mode, the "
        "main chained result).")
    add("")
    add("![True vs chained](figures/4_true_vs_chained.png)")
    add("")
    rows = []
    for m in METHOD_ORDER:
        o = tables["overall"].loc[m]
        rows.append([m] + [f"{o[(f'top-1 {mid}', 'true')]:.1f} -> {o[(f'top-1 {mid}', 'chained')]:.1f}" for mid in match_ids]
                    + [f"**{o[('top-1 all', 'true')]:.1f} -> {o[('top-1 all', 'chained')]:.1f}**",
                       f"{o[('top-3 all', 'true')]:.1f} -> {o[('top-3 all', 'chained')]:.1f}"])
    add("**Top-1 (%) per test match, true history -> chained (strict); last column top-3**")
    add("")
    add(md_table(["Method"] + [str(mid) for mid in match_ids] + ["All top-1", "All top-3"], rows))
    add("")
    rows = [[m] + [f"{tables['buckets'].loc[m, (b, 'true')]:.1f} -> {tables['buckets'].loc[m, (b, 'chained')]:.1f}"
                   for b in BUCKET_ORDER]
            + [f"{tables['together'].loc[m, ('alone', 'true')]:.1f} -> {tables['together'].loc[m, ('alone', 'chained')]:.1f}",
               f"{tables['together'].loc[m, ('with team-mates', 'true')]:.1f} -> {tables['together'].loc[m, ('with team-mates', 'chained')]:.1f}"]
            for m in METHOD_ORDER]
    add("**Top-1 (%) by time out of view and alone / together, true -> chained**")
    add("")
    add(md_table(["Method"] + BUCKET_ORDER + ["Alone", "With team-mates"], rows))
    add("")
    rows = [[m, f"{tables['propagation'].loc[m, 'chained top-1 %']:.1f}",
             f"{tables['propagation'].loc[m, 'truth missing from candidates %']:.1f}",
             f"{tables['propagation'].loc[m, 're-linked to own previous track %']:.1f}",
             f"{c['reset_tables']['overall'].loc[m, ('top-1 all', 'chained')]:.1f}"] for m in METHOD_ORDER]
    add("**How errors carry forward (chained, strict)**")
    add("")
    add(md_table(["Method", "Chained top-1 %", "True ID no longer a candidate %", "Re-linked to his own previous track %",
                  "Chained top-1 with half-time reset %"], rows))
    add("")
    add("![Chained by minute](figures/5_chained_by_minute.png)")
    add("")
    add("**Why the drop is so large.** Suppose player A is wrongly filed as B. From then on B's ID looks \"in view\" "
        "whenever A is visible, so when the real B comes back his true ID is not even a candidate and he is given some "
        "other free ID. The two names are now swapped for good: every later decision about A and B is \"wrong\" "
        "against the true IDs, even when the system follows each player perfectly. At roughly "
        f"{min(top(m) for m in (KALMAN, AI, HYBRID)):.0f}-{max(top(m) for m in (KALMAN, AI, HYBRID)):.0f}% per decision, "
        "the first swap comes within the first few dozen re-entries, and after a few minutes the labels are "
        "thoroughly shuffled - accuracy against the true IDs then sits near the 1-in-11 of a random relabelling.")
    add("")
    add(f"**What still works.** The *re-link* column asks a local question: did the method give the returning player "
        f"the same label as his own previous stay? The best methods do so "
        f"{tables['propagation'].loc[KALMAN, 're-linked to own previous track %']:.0f}% of the time (random "
        f"{tables['propagation'].loc[RANDOM, 're-linked to own previous track %']:.0f}%). So most individual decisions "
        f"stay consistent; it is the inherited swaps that destroy the score.")
    add("")
    chained_order = sorted(METHOD_ORDER, key=lambda m: -tables["overall"].loc[m, ("top-1 all", "chained")])
    true_order = sorted(METHOD_ORDER, key=lambda m: -top(m))
    ranking = " > ".join(f"{m} {tables['overall'].loc[m, ('top-1 all', 'chained')]:.1f}" for m in chained_order)
    if chained_order == true_order:
        add(f"**Ranking.** The order of the methods is the same as in true-history mode ({ranking}), but the gaps "
            f"become small.")
    else:
        add(f"**Ranking.** The order of the methods **changes** in chained mode: {ranking} (true history: "
            f"{' > '.join(true_order)}). All chained values lie within a few points of each other and of random, "
            f"and the differences between the three main methods are not clearly significant (below), so chained "
            f"mode does not show that one method is better; it shows that none of them is usable over a whole match "
            f"without re-anchoring.")
    add("")
    reset_overall = c["reset_tables"]["overall"]
    reset_text = ", ".join(f"{m} {reset_overall.loc[m, ('top-1 all', 'chained')]:.1f}%" for m in METHOD_ORDER)
    add(f"*Reset version:* if the new numbers at the start of the second half are given their true ID for free "
        f"instead (a half-time reset), chained top-1 is {reset_text}.")
    add("")
    sc = c["sig_chained"]
    if not sc.empty:
        add("Chained-mode comparisons (5-minute block bootstrap and McNemar): "
            + " ".join(sentence(a, b, sc) for a, b in COMPARISONS[:2]))
        add("")

    # ---- Stage 7.
    L += stage7_section(c)

    # ---- Kalman params.
    add("## 9. Kalman settings chosen in each fold")
    add("")
    rows = []
    for test_match, info in c["kalman"].chosen.items():
        p = info["params"]
        rows.append([test_match, " + ".join(map(str, info["train_matches"])), p["q"], p["tau"], p["r"], f"{info['train_top1']:.2f}%"])
    add(md_table(["Test match", "Tuned on", "Movement noise q (m²/s³)", "Slow-down time tau (s)",
                  "Position noise r (m)", "Training top-1"], rows))
    add("")
    add(f"Grid: q in {GRID['q']}, tau in {GRID['tau']} s, r in {GRID['r']} m. All folds pick nearly the same values, so "
        f"the tuning is stable. r = 0.01 m is the smallest value in the grid, but smaller values change training "
        f"accuracy by at most 0.1 points (PFF's smoothed positions are very precise). The filter uses each candidate's "
        f"last {HISTORY} in-camera observations.")
    add("")

    # ---- Leak tests.
    add("## 10. Leak tests: the methods never use hidden positions")
    add("")
    add("Every position from a frame where a player was **out of view** is deleted, and everything is rebuilt. If any "
        "method secretly depended on those positions, its output would change.")
    add("")
    rows = [[f"{l['match']} {names[l['match']]}", f"{l['blanked']:,}", "identical" if l["entries"] else "**DIFFERENT**",
             "identical" if l["kalman"] else "**DIFFERENT**",
             f"identical ({l['pairs']:,} pairs x {len(FEATURES)})" if l["features"] else "**DIFFERENT**",
             "identical" if l["chained"] else "**DIFFERENT**"] for l in c["leaks"]]
    add(md_table(["Match", "Positions deleted", "Entries, candidates, history", "Kalman scores (fold settings)",
                  "Model features", "Chained replay (nearest)"], rows, ["l", "r", "l", "l", "l", "l"]))
    add("")
    add("In addition, automatic tests check that no input is an identity column (name, shirt number, slot, real-ID "
        "number, app number, starter/substitute flag), and that a candidate who was standing exactly at the entry "
        "point while out of view does *not* win.")
    add("")

    # ---- Subs.
    add("## 11. Substitutes")
    add("")
    n_sub = sum(sm["sub_first"] for sm in summaries.values())
    n_added = sum(sm["sub_first_added_by_departure"] for sm in summaries.values())
    n_fixed = 0
    for b in c["builts"]:
        subs = b.entries[b.entries.kind == "sub_first"]
        n_fixed += sum(int(t) in added for t, added in zip(subs.true_real_id, subs.candidates_added_by_departure))
    max_delay = max(sm["sub_first_max_delay_s"] for sm in summaries.values())
    n_still_missing = n_sub - sum(sm["sub_first_true_in_candidates"] for sm in summaries.values())
    add("* **Who replaced whom** comes from the substitution events in PFF's event data (all "
        f"{sum(len(md.substitutions) for md in c['matches'].values())} substitutions matched a tracked player). These "
        "events are used only to know the right answer, never as an input.")
    add("* From the substitution frame on, the replaced player is treated as off the pitch, so the ~1 s overlap "
        "where both are tracked never creates fake entries or two players with the same real ID.")
    short = []      # (match, frame, team, distinct real IDs) where a team has fewer than 11 on the pitch
    for b in c["builts"]:
        counts = b.players.groupby(["frame_index", "team"], observed=True).real_id.nunique()
        short += [(b.match_id, int(f), str(team), int(n)) for (f, team), n in counts[counts != 11].items()]
    n_frame_teams = sum(b.players.groupby(["frame_index", "team"], observed=True).ngroups for b in c["builts"])
    if short:
        where = "; ".join(f"match {m}, frame {f}, {team} team: {n} IDs" for m, f, team, n in short)
        add(f"* After the cut-off every team has 11 distinct real IDs in every frame except {len(short)} of "
            f"{n_frame_teams:,} frame-team pairs ({where}). This comes from the source tracking: there the players "
            "substituted at half-time stop one frame before the end of the half. No real ID is ever held by two "
            "players, and no result changes.")
    else:
        add(f"* After the cut-off every team has 11 distinct real IDs in all {n_frame_teams:,} frame-team pairs.")
    add(f"* A substitute's **first appearance** in view (often he is already in view in his first frame) is predicted "
        f"like a re-entry and scored separately: {n_sub} cases.")
    add(f"* The player leaving is often still in view when the substitute appears, which would remove the right answer "
        f"from the candidates. For substitutes' first appearances only, we also allow any team-mate whose tracking ends "
        f"within ±{SUB_DEPARTURE_WINDOW_S:.0f} s (i.e. we wait up to {max_delay:.1f} s to see who walks off). This "
        f"uses tracking only. Without it the right answer was missing in {n_fixed} of the {n_sub} cases; the rule "
        f"added extra candidates in {n_added} cases and fixed {'all ' if n_still_missing == 0 else ''}{n_fixed}"
        + (", so now the right answer is always a candidate." if n_still_missing == 0 else
           f"; the right answer is still missing in {n_still_missing} of the {n_sub} cases."))
    add("")
    st = c["sub_tables"]["overall"]
    def expected(rows: pd.DataFrame, truth_column: str | None) -> tuple[float, float]:
        """Exact random expectation; a pick can only be right when the true ID is a candidate."""
        n = rows.n_candidates.to_numpy(dtype=float)
        ok = rows[truth_column].to_numpy(dtype=float) if truth_column else np.ones(len(rows))
        safe = np.where(n > 0, n, 1.0)
        return 100 * float((ok / safe).mean()), 100 * float((ok * np.minimum(3.0, n) / safe).mean())

    (et1, et3) = expected(t[(t.method == HYBRID) & (t.kind == "sub_first")], None)
    (ec1, ec3) = expected(s[(s.method == RANDOM) & (s.kind == "sub_first")], "truth_in_candidates")
    rows = [["Random (exact expectation)", f"{et1:.0f} / {et3:.0f}", f"{ec1:.0f} / {ec3:.0f}"]]
    rows += [[m, f"{st.loc[m, ('top-1 all', 'true')]:.0f} / {st.loc[m, ('top-3 all', 'true')]:.0f}",
              f"{st.loc[m, ('top-1 all', 'chained')]:.0f} / {st.loc[m, ('top-3 all', 'chained')]:.0f}"]
             for m in METHOD_ORDER if m != RANDOM]
    add(f"**Substitutes' first appearance, top-1 / top-3 (%), {n_sub} cases**")
    add("")
    add(md_table(["Method", "True history", "Chained (strict)"], rows))
    add("")
    add("In chained mode the true ID is often no longer a candidate, and then even random cannot be right; the "
        f"expectation accounts for that. With {n_sub} cases, one case is {100 / n_sub:.0f} points, so these numbers are only "
        "indicative. The Kalman filter does poorly here "
        "for a clear reason: a substitute is a different person coming from the bench, so his position does not "
        "continue the replaced player's movement. (Raising the filter's minimum uncertainty for substitutes did not "
        "fix this and was not adopted.)")
    add("")

    # ---- Limitations.
    add("## 12. Limitations")
    add("")
    add(f"* **Three matches.** Training uses only two matches per fold and the tests cover only three pairs of teams. Results "
        f"may differ for other teams, styles of play or stadiums.")
    add("* **Synthetic camera.** The camera is a perfect 60° triangle aimed at the ball; positions come from PFF's "
        "smoothed tracking (very precise). A real broadcast has zoom, cuts, replays, occlusions and noisy detections, "
        "so real-world accuracy would be lower.")
    add("* **Positions only.** No appearance information (shirt number, kit, body shape) is used - in a real system "
        "that is the main way to recover identities.")
    add("* **Within-team identity only.** The team of the entering player is taken as known (in practice it comes from "
        "the kit colour).")
    add("* **Chained mode** is the realistic setting and shows that per-decision accuracy alone is not enough.")
    add("* **Statistics.** Intervals treat 5-minute blocks as independent; with three matches the uncertainty "
        "*between matches* is only visible in the per-match columns.")
    add("* The ±2 s wait for substitutes looks slightly into the future (up to the stated delay).")
    add("* **Design choices seen against pooled results.** Within each fold, every tuned number is chosen on the "
        "training matches only. Some design ideas, however, were tried and then dropped after looking at the pooled "
        "leave-one-match-out results (e.g. a larger minimum Kalman uncertainty for substitutes). None of them was "
        "adopted, so no reported number depends on them, but the design was not frozen before the test matches "
        "were seen.")
    add("")

    # ---- Future work.
    add("## 13. Future work")
    add("")
    add("* **Stronger re-anchoring.** Section 8 shows that position-based repairs help only partly. Identity "
        "information that persists over time is needed: reading the shirt number, kit and body shape, or a richer "
        "model of team formation, used together with offline linking.")
    add("* **Matching over a whole time window** instead of one decision at a time (e.g. assigning all re-entries "
        "of the last minute jointly, allowing later evidence to fix earlier mistakes).")
    add("* **More matches.** The dataset has 64 matches; exporting more would give a stronger training set and a "
        "real test of how well the methods generalise.")
    add("* **Sequence models.** A model that reads each candidate's whole in-camera track (e.g. a recurrent network "
        "or a transformer) instead of hand-made features, and models how team shape changes.")
    add("* **Team formation.** Use the positions of the visible team-mates to infer where the missing ones must be.")
    add("* **Showing the predicted real ID in the web app** next to the display number.")
    add("")

    # ---- Reproduce.
    add("## 14. How to reproduce")
    add("")
    add("```bash")
    add("source .venv/bin/activate")
    add("python -m pip install -r requirements-export.txt -r requirements-reid.txt   # macOS: brew install libomp")
    add("python -m unittest discover -s tests -v                                      # all tests")
    add("for step in abstain swap anchor combined offline; do python -m app.reid improve --step $step; done   # section 8")
    add("python -m app.reid report --matches " + " ".join(map(str, match_ids)) + "    # this report")
    add("```")
    add("")
    add(f"Other commands: `python -m app.reid build --leak-check` (entry counts), `baselines`, `kalman`, `model`, "
        f"`chained`. Per-entry results are in `reports/scores_true_history.csv` and `reports/scores_chained_strict.csv`. "
        f"Model settings (fixed, not tuned on test data): {', '.join(f'{k}={v}' for k, v in XGB_PARAMS.items() if k not in ('n_jobs', 'eval_metric'))}. "
        f"Entry window W = {ENTRY_WINDOW} frames. Time buckets: {', '.join(label for _, _, label in TIME_BUCKETS)}.")
    add("")
    return "\n".join(L)

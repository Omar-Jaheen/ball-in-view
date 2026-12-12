"""Phase 3: chained-mode metrics (every stage reports all of them).

Simple picture
--------------
Inputs: the scored decisions of one replay (one row per decided entry, truth
joined after the replay) and the per-row label timeline (one row per player per
frame in view: true ID, the label the system showed at that frame).

* **Chained top-1**: share of re-entries whose decided label is the true ID.
  Substitutes' first entries, starters' later first entries and second-half
  restarts are reported separately (by kind).
* **IDF1**: best one-to-one renaming of labels to true IDs (Hungarian on row
  counts), then 2 * IDTP / (rows + labelled rows). Pooled over matches by summing
  IDTP, rows and labelled rows.
* **Identity switches**: follow each true player through his labelled rows in time
  order and count label changes; split into right->wrong, wrong->right, wrong->wrong.
* **Minutes until the first swap**: play minutes from kick-off to the first row in
  view with a wrong label (``None`` if the match never has one).
* **Time to recover**: per true player, an error episode runs from his first row with
  a wrong label to his first later row with the right one (play clock, time off
  screen included). Recovered episodes give the duration; the rest are "never recovered".
* **Relabels**: label changes on a stay after its first label (team re-anchoring,
  later the checker). A *wrong relabel* turns a correct label into a wrong one;
  a *fixing relabel* turns a wrong label into the correct one. Per minute of play.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

KINDS = ("re_entry", "sub_first", "first_entry", "period_start", "other")


def idf1_parts(rows: pd.DataFrame) -> dict:
    """IDTP, rows and labelled rows (to pool IDF1 over matches)."""
    labelled = rows[rows.label >= 0]
    truths = np.unique(rows.truth)
    hyps = np.unique(labelled.label)
    idtp = 0.0
    if len(hyps):
        counts = np.zeros((len(truths), len(hyps)))
        np.add.at(counts, (np.searchsorted(truths, labelled.truth), np.searchsorted(hyps, labelled.label)), 1)
        r, c = linear_sum_assignment(-counts)
        idtp = float(counts[r, c].sum())
    return {"idtp": idtp, "rows": int(len(rows)), "labelled": int(len(labelled)),
            "right_rows": int((rows.label == rows.truth).sum())}


def switches(rows: pd.DataFrame) -> dict:
    labelled = rows[rows.label >= 0].sort_values(["truth", "frame"], kind="stable")
    t, lab = labelled.truth.to_numpy(), labelled.label.to_numpy()
    same = t[1:] == t[:-1]
    changed = same & (lab[1:] != lab[:-1])
    prev_ok, next_ok = lab[:-1] == t[:-1], lab[1:] == t[1:]
    return {"switches": int(changed.sum()),
            "right_to_wrong": int((changed & prev_ok).sum()),
            "wrong_to_right": int((changed & next_ok).sum()),
            "wrong_to_wrong": int((changed & ~prev_ok & ~next_ok).sum())}


def first_swap_minutes(rows: pd.DataFrame) -> float | None:
    wrong = rows[(rows.label >= 0) & (rows.label != rows.truth)]
    if wrong.empty:
        return None
    return float(wrong.play_time_s.min() / 60.0)


def episodes(rows: pd.DataFrame) -> pd.DataFrame:
    """Error episodes per true player: start, end (NaN if never recovered), duration in seconds."""
    out = []
    labelled = rows[rows.label >= 0].sort_values(["truth", "frame"], kind="stable")
    for truth, g in labelled.groupby("truth", sort=True):
        ok = (g.label.to_numpy() == truth)
        t = g.play_time_s.to_numpy()
        start = None
        for k in range(len(ok)):
            if not ok[k] and start is None:
                start = t[k]
            elif ok[k] and start is not None:
                out.append((int(truth), start, t[k], t[k] - start))
                start = None
        if start is not None:
            out.append((int(truth), start, np.nan, np.nan))
    return pd.DataFrame(out, columns=["truth", "start_s", "end_s", "duration_s"])


def relabels(timelines, truth_of_stay: np.ndarray) -> dict:
    """Label changes after a stay's first label, split by correctness (from the timelines)."""
    wrong = fix = other = 0
    for stay, steps in enumerate(timelines):
        labels = [lab for _, lab in sorted(steps, key=lambda s: s[0])]
        known = [lab for lab in labels if lab >= 0]
        t = int(truth_of_stay[stay])
        for a, b in zip(known[:-1], known[1:]):
            if a == b:
                continue
            if a == t:
                wrong += 1
            elif b == t:
                fix += 1
            else:
                other += 1
    return {"wrong_relabels": wrong, "fixing_relabels": fix, "other_relabels": other}


def play_minutes(clock: pd.Series, players: pd.DataFrame) -> float:
    total = 0.0
    for _, g in players.groupby("period"):
        f = g.frame_index
        total += float(clock.at[int(f.max())] - clock.at[int(f.min())])
    return total / 60.0


def run_metrics(scored: pd.DataFrame, rows: pd.DataFrame, timelines, truth_of_stay, clock, players) -> dict:
    """All Stage 13 metrics for one replay of one match (``rows`` from ``id_metrics.row_labels`` + play time)."""
    by_kind = {}
    for kind in KINDS:
        s = scored[scored.kind == kind]
        by_kind[kind] = {"n": int(len(s)), "correct": int(s.correct.sum()), "top3": int(s.top3.sum()),
                         "truth_in_candidates": int(s.truth_in_candidates.sum())}
    ep = episodes(rows)
    return {
        "by_kind": by_kind, **idf1_parts(rows), **switches(rows),
        "first_swap_min": first_swap_minutes(rows),
        "episodes": int(len(ep)), "recovered": int(ep.duration_s.notna().sum()),
        "recover_s": ep.duration_s.dropna().to_numpy(),
        **relabels(timelines, truth_of_stay), "play_minutes": play_minutes(clock, players),
    }


def pooled(metrics: list[dict]) -> dict:
    """Pool per-match metric dicts (one replay setting) into report numbers."""
    def tot(key):
        return sum(m[key] for m in metrics)

    re = [m["by_kind"]["re_entry"] for m in metrics]
    n = sum(r["n"] for r in re)
    rec = np.concatenate([m["recover_s"] for m in metrics]) if metrics else np.empty(0)
    minutes = tot("play_minutes")
    firsts = [m["first_swap_min"] for m in metrics]
    out = {
        "re_n": n, "top1": 100.0 * sum(r["correct"] for r in re) / n if n else np.nan,
        "top3": 100.0 * sum(r["top3"] for r in re) / n if n else np.nan,
        "truth_in_candidates": 100.0 * sum(r["truth_in_candidates"] for r in re) / n if n else np.nan,
        "idf1": 100.0 * 2 * tot("idtp") / (tot("rows") + tot("labelled")),
        "frame_accuracy": 100.0 * tot("right_rows") / tot("rows"),
        "switches_per_match": tot("switches") / len(metrics),
        "right_to_wrong_per_match": tot("right_to_wrong") / len(metrics),
        "wrong_to_right_per_match": tot("wrong_to_right") / len(metrics),
        "wrong_to_wrong_per_match": tot("wrong_to_wrong") / len(metrics),
        "first_swap_median_min": float(np.median([f for f in firsts if f is not None])) if any(
            f is not None for f in firsts) else None,
        "matches_without_swap": sum(f is None for f in firsts),
        "episodes_per_match": tot("episodes") / len(metrics),
        "recovered_pct": 100.0 * tot("recovered") / tot("episodes") if tot("episodes") else np.nan,
        "recover_mean_s": float(rec.mean()) if rec.size else np.nan,
        "recover_median_s": float(np.median(rec)) if rec.size else np.nan,
        "wrong_relabels_per_min": tot("wrong_relabels") / minutes,
        "fixing_relabels_per_min": tot("fixing_relabels") / minutes,
    }
    for kind in KINDS[1:]:
        k = [m["by_kind"][kind] for m in metrics]
        kn = sum(r["n"] for r in k)
        out[f"{kind}_n"] = kn
        out[f"{kind}_top1"] = 100.0 * sum(r["correct"] for r in k) / kn if kn else np.nan
    return out

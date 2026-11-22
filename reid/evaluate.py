"""Run every method on every test re-entry and score them.

    python -m reid.evaluate            # writes reid/results/ and reid/plots/

Both team settings are run: (a) team known, (b) team unknown.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import DEFAULT_EXPORT_DIR, MatchExport, build_view, load_export, split_frame
from .model import (
    Grid,
    HeatmapModel,
    pipeline,
    predict_combined,
    predict_last_seen,
    predict_random,
    predict_reentry,
    quick_match_fits,
    train_heatmaps,
)
from .replay import Event, Result, replay

T_VALUES = (2.0, 3.0, 5.0)
CELL_VALUES = (3.0, 5.0, 10.0)
MAIN_T = 3.0
MAIN_CELL = 5.0
AWAY_BUCKETS = (("< 1 s", 0, 1), ("1-5 s", 1, 5), ("5-30 s", 5, 30), ("> 30 s", 30, math.inf))
SETTINGS = (("a", "team known"), ("b", "team unknown"))
RESULTS_DIR = Path("reid") / "results"
PLOTS_DIR = Path("reid") / "plots"

# Method keys at the main settings, in table order.
MAIN_METHODS = (
    ("random", "Random"),
    ("quick", "Quick match only"),
    ("last_seen", "Last seen"),
    ("heatmap", "Heatmap"),
    ("combined", "Combined"),
    ("pipe_heatmap", "Pipeline: quick match + heatmap"),
    ("pipe_combined", "Pipeline: quick match + combined"),
    ("pipe_last_seen", "Pipeline: quick match + last seen"),
)


# --------------------------------------------------------------------------- scoring


def topk_hit(ranking, truth: int, k: int) -> float:
    """Chance that ``truth`` is in the top k, sharing tied places fairly.

    For a ranking with no ties this is 1 or 0. For "random" (all tied) it is k/n.
    A ranking of [] or one without the truth scores 0.
    """
    probs = dict(ranking)
    if truth not in probs:
        return 0.0
    p = probs[truth]
    above = sum(1 for v in probs.values() if v > p + 1e-15)
    tied = sum(1 for v in probs.values() if abs(v - p) <= 1e-15)
    return float(min(max((k - above) / tied, 0.0), 1.0))


def make_predictor(models: dict[float, HeatmapModel]):
    """Everything each method says about one event. Uses only the Event (past data)."""

    def predict(ev: Event) -> dict:
        xy, t, cands = ev.entry_xy, ev.t, ev.candidates
        out: dict = {
            "random": predict_random(xy, t, cands),
            "last_seen": predict_last_seen(xy, t, cands),
        }
        for T in T_VALUES:
            fits = quick_match_fits(xy, t, cands, T)
            out[("qm_fits", T)] = [c.slot for c in fits]
            out[("quick", T)] = [(fits[0].slot, 1.0)] if len(fits) == 1 else []
            out[("pipe_last_seen", T)] = pipeline(xy, t, cands, None, T, step2=predict_last_seen)[0]
        for cell, model in models.items():
            out[("heatmap", cell)] = predict_reentry(xy, t, cands, model)
            out[("combined", cell)] = predict_combined(xy, t, cands, model)
            for T in T_VALUES:
                out[("pipe_heatmap", T, cell)] = pipeline(xy, t, cands, model, T, step2=predict_reentry)[0]
                out[("pipe_combined", T, cell)] = pipeline(xy, t, cands, model, T, step2=predict_combined)[0]
                out[("pipe_heatmap_restrict", T, cell)] = pipeline(
                    xy, t, cands, model, T, step2=predict_reentry, restrict=True
                )[0]
        return out

    return predict


def ranking_for(r: Result, method: str, T: float = MAIN_T, cell: float = MAIN_CELL):
    p = r.predictions
    if method in ("random", "last_seen"):
        return p[method]
    if method in ("quick", "pipe_last_seen"):
        return p[(method, T)]
    if method in ("heatmap", "combined"):
        return p[(method, cell)]
    return p[(method, T, cell)]


def is_hard(r: Result, T: float = MAIN_T) -> bool:
    return len(r.predictions[("qm_fits", T)]) != 1


def truth_candidate(r: Result):
    return next(c for c in r.event.candidates if c.slot == r.truth)


def time_away(r: Result) -> float:
    return truth_candidate(r).time_away(r.event.t)


def accuracy(results: list[Result], method: str, k: int, T=MAIN_T, cell=MAIN_CELL) -> float | None:
    if not results:
        return None
    return float(np.mean([topk_hit(ranking_for(r, method, T, cell), r.truth, k) for r in results]))


def guess(r: Result, method: str, T=MAIN_T, cell=MAIN_CELL) -> int | None:
    ranking = ranking_for(r, method, T, cell)
    return ranking[0][0] if ranking else None


# --------------------------------------------------------------------------- zones


def pitch_zone(x: float, y: float, length=105.0, width=68.0) -> str:
    """Simple pitch zones from the entry point."""
    box_x = length / 2 - 16.5
    box_y = 20.16
    if abs(x) > box_x:
        return "corner area" if abs(y) > box_y else "penalty box"
    if abs(y) > box_y:
        return "wing"
    return "centre"


def triangle_edge(xy, tri) -> str:
    """Which side of the camera triangle the entry point is closest to.

    tri = [tip, left, right]. "left/right side" = the two long edges from the
    camera; "far end" = the edge between the two far corners.
    """
    p = np.asarray(xy, dtype=float)

    def seg_dist(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        u = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        return float(np.linalg.norm(p - (a + u * ab)))

    d = {"left side": seg_dist(tri[0], tri[1]), "right side": seg_dist(tri[0], tri[2]), "far end": seg_dist(tri[1], tri[2])}
    return min(d, key=d.get)


# --------------------------------------------------------------------------- run


@dataclass
class Run:
    match: MatchExport
    split: int
    models: dict[float, HeatmapModel]
    results: dict[str, list[Result]]  # setting -> results
    duplicate_frames: set[int]


def load_duplicate_frames(export_dir: Path) -> set[int]:
    """Frames where the source listed players twice (duplicate bursts). For flags only."""
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(export_dir / "players.parquet", columns=["frame_index", "dup_rank"], filters=[("dup_rank", ">", 0)])
        return set(int(f) for f in np.unique(table.column("frame_index").to_numpy()))
    except Exception:  # pragma: no cover - optional
        return set()


def run(export_dir: Path = DEFAULT_EXPORT_DIR, log=print) -> Run:
    started = time.time()
    match = load_export(export_dir)
    view, key = build_view(match)
    split = split_frame(match.n_frames)
    log(f"frames {match.n_frames}, training frames [0, {split}), test frames [{split}, {match.n_frames})")
    models = {
        cell: train_heatmaps(view, key, match.n_slots, split, Grid(cell, match.pitch_length, match.pitch_width))
        for cell in CELL_VALUES
    }
    predict = make_predictor(models)
    teams = [s.team for s in match.slots]
    results = {
        "a": replay(view, key, teams, split, predict),
        "b": replay(view.without_team(), key, teams, split, predict),
    }
    log(f"events: {len(results['a'])} (a), {len(results['b'])} (b) in {time.time() - started:.1f} s")
    return Run(match, split, models, results, load_duplicate_frames(Path(export_dir)))


def pct(v):
    return None if v is None else round(100.0 * v, 1)


def summarise(run_: Run) -> dict:
    m = run_.match
    out: dict = {
        "match_id": m.match_id,
        "frames": m.n_frames,
        "split_frame": run_.split,
        "train_seconds": round(float(m.time_s[run_.split - 1] - m.time_s[0]), 1),
        "test_seconds": round(float(m.time_s[-1] - m.time_s[run_.split]), 1),
        "main": {"T": MAIN_T, "cell": MAIN_CELL},
        "settings": {},
    }
    for setting, _label in SETTINGS:
        res = run_.results[setting]
        hard = [r for r in res if is_hard(r)]
        s: dict = {
            "events": len(res),
            "avg_candidates": round(float(np.mean([len(r.event.candidates) for r in res])), 2),
            "hard_events": len(hard),
            "avg_candidates_hard": round(float(np.mean([len(r.event.candidates) for r in hard])), 2) if hard else None,
            "all": {k: {"top1": pct(accuracy(res, k, 1)), "top3": pct(accuracy(res, k, 3))} for k, _ in MAIN_METHODS},
            "hard": {k: {"top1": pct(accuracy(hard, k, 1)), "top3": pct(accuracy(hard, k, 3))} for k, _ in MAIN_METHODS},
        }
        # Quick match per T
        s["quick_match"] = {}
        for T in T_VALUES:
            n_fit = [len(r.predictions[("qm_fits", T)]) for r in res]
            decided = [r for r, n in zip(res, n_fit) if n == 1]
            s["quick_match"][str(T)] = {
                "decided": len(decided),
                "decided_pct": pct(len(decided) / len(res)),
                "zero_fit": int(sum(n == 0 for n in n_fit)),
                "two_plus_fit": int(sum(n >= 2 for n in n_fit)),
                "correct_when_decided_pct": pct(accuracy(decided, "quick", 1, T=T)),
                "wrong_when_decided": int(sum(guess(r, "quick", T=T) != r.truth for r in decided)),
            }
        # Sweep T x cell
        s["sweep"] = {}
        for T in T_VALUES:
            hard_T = [r for r in res if is_hard(r, T)]
            for cell in CELL_VALUES:
                s["sweep"][f"T={T:g},cell={cell:g}"] = {
                    "pipeline_heatmap_top1": pct(accuracy(res, "pipe_heatmap", 1, T, cell)),
                    "pipeline_combined_top1": pct(accuracy(res, "pipe_combined", 1, T, cell)),
                    "pipeline_heatmap_restrict_top1": pct(accuracy(res, "pipe_heatmap_restrict", 1, T, cell)),
                    "hard_n": len(hard_T),
                    "hard_heatmap_top1": pct(accuracy(hard_T, "heatmap", 1, T, cell)),
                    "hard_heatmap_top3": pct(accuracy(hard_T, "heatmap", 3, T, cell)),
                    "hard_combined_top1": pct(accuracy(hard_T, "combined", 1, T, cell)),
                    "hard_last_seen_top1": pct(accuracy(hard_T, "last_seen", 1, T, cell)),
                    "hard_random_top1": pct(accuracy(hard_T, "random", 1, T, cell)),
                }
        # Breakdowns
        def by(groups: dict[str, list[Result]], methods=("random", "quick", "last_seen", "heatmap", "combined", "pipe_heatmap", "pipe_combined")):
            return {
                name: {"n": len(g), **{k: pct(accuracy(g, k, 1)) for k in methods}}
                for name, g in groups.items()
            }

        away = np.array([time_away(r) for r in res])
        s["by_time_away"] = by({name: [r for r, a in zip(res, away) if lo <= a < hi] for name, lo, hi in AWAY_BUCKETS})
        s["by_time_away_hard"] = by(
            {name: [r for r, a in zip(res, away) if lo <= a < hi and is_hard(r)] for name, lo, hi in AWAY_BUCKETS}
        )
        s["by_camera_held"] = by({"camera held": [r for r in res if r.event.camera_held], "camera moving": [r for r in res if not r.event.camera_held]})
        s["by_camera_held_hard"] = by(
            {"camera held": [r for r in res if r.event.camera_held and is_hard(r)], "camera moving": [r for r in res if not r.event.camera_held and is_hard(r)]}
        )
        s["by_zone"] = by(_group(res, lambda r: pitch_zone(*r.event.entry_xy)))
        tri = run_.match.camera_triangle
        if tri is not None:
            s["by_triangle_edge"] = by(_group(res, lambda r: triangle_edge(r.event.entry_xy, tri[r.event.frame])))
        s["by_candidates"] = by(_group(res, lambda r: len(r.event.candidates)))
        s["edge_cases"] = edge_cases(run_, res)
        out["settings"][setting] = s
    return out


def _group(res, keyfn) -> dict:
    groups: dict = {}
    for r in res:
        groups.setdefault(keyfn(r), []).append(r)
    return dict(sorted(groups.items(), key=lambda kv: str(kv[0]) if not isinstance(kv[0], int) else f"{kv[0]:03d}"))


def edge_cases(run_: Run, res: list[Result]) -> dict:
    m = run_.match
    test = slice(run_.split, m.n_frames)
    in_cam_test = (m.in_cam[:, test] == 1).any(axis=1)
    away = np.array([time_away(r) for r in res])
    same = [r for r in res if r.event.same_frame_entries > 1]
    dup = [r for r in res if r.event.frame_index in run_.duplicate_frames]
    # Flicker: back within 0.5 s (about 15 frames) of leaving.
    flicker = [r for r, a in zip(res, away) if a < 0.5]
    # Swaps: quick match decided, but on the wrong teammate.
    qm_wrong = [r for r in res if not is_hard(r) and guess(r, "quick") != r.truth]
    # Last seen wrong although the truth was away < 2 s: someone else's exit point was closer.
    near_swap = [r for r, a in zip(res, away) if a < 2 and guess(r, "last_seen") != r.truth]
    # Track length after entry (frames until he leaves again) -- tiny tracks are edge flicker.
    view_len = _track_lengths(m)
    short_tracks = [r for r in res if view_len.get(r.event.track, 99) <= 3]
    repeated_ts = int(np.sum(np.diff(m.time_s) == 0))
    return {
        "same_frame_events": len(same),
        "same_frame_pipeline_top1": pct(accuracy(same, "pipe_heatmap", 1)),
        "players_never_in_camera_during_test": [m.slots[s].name for s in np.flatnonzero(~in_cam_test)],
        "flicker_events_lt_0_5s": len(flicker),
        "flicker_pipeline_top1": pct(accuracy(flicker, "pipe_heatmap", 1)),
        "events_with_track_of_3_frames_or_less": len(short_tracks),
        "camera_held_events": int(sum(r.event.camera_held for r in res)),
        "duplicate_burst_events": len(dup),
        "quick_match_wrong": len(qm_wrong),
        "last_seen_wrong_away_lt_2s": len(near_swap),
        "repeated_timestamp_frames_in_half": repeated_ts,
        "first_appearance_events": int(sum(truth_candidate(r).exit_t is None for r in res)),
    }


def _track_lengths(m: MatchExport) -> dict[int, int]:
    from .data import find_tracks

    view, key = build_view(m)
    lengths: dict[int, int] = {}
    starts = {}
    for slot, a, b in find_tracks(m.in_cam):
        starts[(slot, a)] = b - a + 1
    # Map track ids via the answer key and the view (first frame of each track).
    first = {}
    for tr, f in zip(view.det_track, view.det_frame):
        first.setdefault(int(tr), int(f))
    for tr, f in first.items():
        lengths[tr] = starts[(key.slot_of(tr), f)]
    return lengths


# --------------------------------------------------------------------------- markdown tables


def tables_markdown(summary: dict) -> str:
    lines = [f"# reid v1 results (match {summary['match_id']}, period 1)", ""]
    lines.append(
        f"Training: frames 0-{summary['split_frame'] - 1} ({summary['train_seconds']} s). "
        f"Test: frames {summary['split_frame']}-{summary['frames'] - 1} ({summary['test_seconds']} s). "
        f"Main settings: T = {MAIN_T:g} s, cell = {MAIN_CELL:g} m."
    )
    lines.append("")
    names = dict(MAIN_METHODS)
    for part, title in (("all", "All re-entries"), ("hard", "Hard re-entries (quick match did not decide)")):
        a, b = summary["settings"]["a"], summary["settings"]["b"]
        na = a["events"] if part == "all" else a["hard_events"]
        nb = b["events"] if part == "all" else b["hard_events"]
        lines += [f"## {title}", "", f"(a) team known: {na} events; (b) team unknown: {nb} events.", ""]
        lines += ["| Method | (a) top-1 | (a) top-3 | (b) top-1 | (b) top-3 |", "| --- | ---: | ---: | ---: | ---: |"]
        for k, label in MAIN_METHODS:
            ra, rb = a[part][k], b[part][k]
            lines.append(f"| {label} | {ra['top1']} | {ra['top3']} | {rb['top1']} | {rb['top3']} |")
        lines.append("")
    for setting, label in SETTINGS:
        s = summary["settings"][setting]
        lines += [f"## Setting ({setting}) {label}", ""]
        lines += [f"Events {s['events']}, average candidates {s['avg_candidates']}, hard events {s['hard_events']} (average candidates {s['avg_candidates_hard']}).", ""]
        lines += ["Quick match:", "", "| T | decided | decided % | 0 fit | 2+ fit | correct when decided % | wrong when decided |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for T, q in s["quick_match"].items():
            lines.append(f"| {float(T):g} s | {q['decided']} | {q['decided_pct']} | {q['zero_fit']} | {q['two_plus_fit']} | {q['correct_when_decided_pct']} | {q['wrong_when_decided']} |")
        lines += ["", "Sweep (top-1 %):", "", "| T, cell | pipeline heatmap | pipeline combined | pipeline heatmap (restricted) | hard n | hard: heatmap | hard: heatmap top-3 | hard: combined | hard: last seen | hard: random |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name, v in s["sweep"].items():
            lines.append(
                f"| {name} | {v['pipeline_heatmap_top1']} | {v['pipeline_combined_top1']} | {v['pipeline_heatmap_restrict_top1']} | {v['hard_n']} | {v['hard_heatmap_top1']} | {v['hard_heatmap_top3']} | {v['hard_combined_top1']} | {v['hard_last_seen_top1']} | {v['hard_random_top1']} |"
            )
        lines.append("")
        for block, title in (
            ("by_time_away", "By time away (all events), top-1 %"),
            ("by_time_away_hard", "By time away (hard events), top-1 %"),
            ("by_camera_held", "Camera held at entry (all events), top-1 %"),
            ("by_camera_held_hard", "Camera held at entry (hard events), top-1 %"),
            ("by_zone", "By pitch zone of the entry point, top-1 %"),
            ("by_triangle_edge", "By the triangle edge he came in through, top-1 %"),
            ("by_candidates", "By number of candidates, top-1 %"),
        ):
            if block not in s:
                continue
            groups = s[block]
            methods = [k for k in next(iter(groups.values())).keys() if k != "n"]
            lines += [f"{title}:", "", "| group | n | " + " | ".join(names.get(k, k) for k in methods) + " |", "| --- | ---: | " + " | ".join("---:" for _ in methods) + " |"]
            for g, v in groups.items():
                lines.append(f"| {g} | {v['n']} | " + " | ".join(str(v[k]) for k in methods) + " |")
            lines.append("")
        lines += ["Edge cases:", "", "```json", json.dumps(s["edge_cases"], indent=2, ensure_ascii=False), "```", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="reid v1: score re-entry prediction on match 3812 period 1")
    parser.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--plots-dir", default=str(PLOTS_DIR))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    run_ = run(Path(args.export_dir))
    summary = summarise(run_)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (results_dir / "tables.md").write_text(tables_markdown(summary), encoding="utf-8")
    print(f"wrote {results_dir / 'results.json'} and {results_dir / 'tables.md'}")
    if not args.no_plots:
        from .plots import make_all

        for path in make_all(run_, summary, Path(args.plots_dir)):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

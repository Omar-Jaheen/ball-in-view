"""V1 vs V2 on the same test events.

    python -m reid.v2.evaluate        # tunes on validation, runs the test once, writes results + plots

Steps:
1. Tune V2 on validation (heatmaps from frames [0, 60%), re-entries in [60%, 70%)).
2. Rebuild heatmaps on [0, 70%) like V1 and run every method on the test part once,
   in setting (a) team known and (b) team unknown, in independent and chained mode.
3. Re-run V1 with its own, unchanged code (reid.evaluate) and check the V2 runner gives
   V1 exactly the same answers.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import DEFAULT_EXPORT_DIR, MatchExport, build_view, load_export, split_frame
from ..evaluate import AWAY_BUCKETS, topk_hit
from ..evaluate import run as run_v1
from ..evaluate import ranking_for as v1_ranking_for
from ..model import QM_BASE_M, QM_CAP_M, QM_SPEED_MPS, Grid, train_heatmaps
from .model import V2Params
from .replay import METHODS, Context, RunLog, V2Result, replay_v2
from .tune import GRID, build_validation, grid_search

RESULTS_DIR = Path("reid") / "results"
PLOTS_DIR = Path("reid") / "plots" / "v2"
MAIN_ORDER = ("random", "last_seen", "v1", "fix1", "fix2", "fix3", "v2", "v2_no1", "v2_no2", "v2_no3")
LABELS = {k: METHODS[k].label for k in MAIN_ORDER}
MODES = ("independent", "chained")
SETTINGS = ("a", "b")


@dataclass
class V2Run:
    match: MatchExport
    split: int
    params: V2Params
    tuning_rows: list[dict]
    validation_baselines: dict
    validation_events: int
    ctx: Context
    logs: dict  # (setting, mode, method) -> RunLog
    v1_identical: bool
    v1_reference: dict  # V1's own numbers, from reid.evaluate


# --------------------------------------------------------------------------- helpers


def acc(results: list[V2Result], k: int = 1) -> float | None:
    if not results:
        return None
    return float(np.mean([topk_hit(r.ranking, r.truth, k) for r in results]))


def pct(v):
    return None if v is None else round(100.0 * v, 1)


def truth_away(r: V2Result) -> float:
    for c in r.event.candidates:
        if c.slot == r.truth:
            return c.time_away(r.event.t)
    return math.inf


def validation_baselines(vs) -> dict:
    """Last seen and V1's pipeline on the validation events (for the tuning plot)."""
    d, t, ok = vs.dist, vs.away, vs.valid
    last_seen = np.argmin(np.where(ok, d, np.inf), axis=1)
    with np.errstate(invalid="ignore"):
        fits = ok & (t <= 3.0) & (d <= np.minimum(QM_BASE_M + QM_SPEED_MPS * t, QM_CAP_M))
    one = fits.sum(axis=1) == 1
    v1 = np.where(one, np.argmax(fits, axis=1), np.argmax(np.where(ok, vs.log_heat[5.0], -np.inf), axis=1))
    random = float(np.mean(1.0 / ok.sum(axis=1)))
    return {
        "last_seen": float(np.mean(last_seen == vs.truth)),
        "v1": float(np.mean(v1 == vs.truth)),
        "random": random,
    }


# --------------------------------------------------------------------------- run


def run(export_dir: Path = DEFAULT_EXPORT_DIR, log=print) -> V2Run:
    started = time.time()
    match = load_export(export_dir)
    view, key = build_view(match)
    teams = [s.team for s in match.slots]
    split = split_frame(match.n_frames)

    # 1) tuning on validation only
    vs = build_validation(view, key, teams)
    params, rows = grid_search(vs)
    log(f"validation: {vs.n_events} re-entries in frames [{vs.build_end}, {vs.valid_end}); best {params}")

    # 2) final heatmaps on [0, 70%) and one test run per method/mode/setting
    cells = sorted({5.0, params.cell})
    models = {c: train_heatmaps(view, key, match.n_slots, split, Grid(c)) for c in cells}
    ctx = Context(models, params)
    logs = {}
    for setting in SETTINGS:
        v = view if setting == "a" else view.without_team()
        for mode in MODES:
            for k in MAIN_ORDER:
                logs[(setting, mode, k)] = replay_v2(v, key, teams, split, METHODS[k], ctx, mode=mode)
    log(f"test runs done in {time.time() - started:.1f} s")

    # 3) V1, unchanged code, same events
    v1run = run_v1(export_dir, log=lambda *_: None)
    identical = True
    ref = {}
    for setting in SETTINGS:
        mine = {r.event.track: r for r in logs[(setting, "independent", "v1")].results}
        theirs = v1run.results[setting]
        identical &= len(mine) == len(theirs)
        for r in theirs:
            m = mine.get(r.event.track)
            if m is None or [s for s, _ in m.ranking] != [s for s, _ in v1_ranking_for(r, "pipe_heatmap")]:
                identical = False
        ref[setting] = {
            "events": len(theirs),
            "v1_top1": pct(np.mean([topk_hit(v1_ranking_for(r, "pipe_heatmap"), r.truth, 1) for r in theirs])),
            "last_seen_top1": pct(np.mean([topk_hit(v1_ranking_for(r, "last_seen"), r.truth, 1) for r in theirs])),
        }
    log(f"V1 re-run: identical answers = {identical}; V1 top-1 (a) = {ref['a']['v1_top1']}")
    return V2Run(match, split, params, rows, validation_baselines(vs), vs.n_events, ctx, logs, identical, ref)


# --------------------------------------------------------------------------- summary


def chained_stats(log_: RunLog) -> dict:
    res = sorted(log_.results, key=lambda r: (r.event.frame, r.event.track))
    ok = np.array([r.correct for r in res], dtype=bool)
    runs, cur = [], 0
    for x in ok:
        if not x:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    after_wrong = [ok[i + 1] for i in range(len(ok) - 1) if not ok[i]]
    naming = np.array(log_.naming, dtype=float) if log_.naming else np.zeros((0, 3))
    share = naming[:, 2] / np.maximum(naming[:, 1], 1) if len(naming) else np.zeros(0)
    return {
        "top1": pct(acc(res, 1)),
        "top3": pct(acc(res, 3)),
        "truth_not_in_candidates_pct": pct(np.mean([not r.truth_in_candidates for r in res])),
        "wrong_runs": len(runs),
        "mean_wrong_run": round(float(np.mean(runs)), 2) if runs else 0.0,
        "longest_wrong_run": int(max(runs)) if runs else 0,
        "recovery_pct": pct(np.mean(after_wrong)) if after_wrong else None,
        "misnamed_on_screen_mean_pct": pct(float(np.mean(share))) if len(share) else None,
        "misnamed_on_screen_last_5min_pct": pct(float(np.mean(share[naming[:, 0] >= naming[-1, 0] - 300]))) if len(share) else None,
    }


def summarise(run_: V2Run) -> dict:
    p = run_.params
    out = {
        "match_id": run_.match.match_id,
        "test_frames": [run_.split, run_.match.n_frames - 1],
        "v1_reference": run_.v1_reference,
        "v1_identical_in_v2_runner": run_.v1_identical,
        "tuning": {
            "validation_events": run_.validation_events,
            "grid": {k: list(v) for k, v in GRID.items()},
            "settings_tried": len(run_.tuning_rows),
            "chosen": p.as_dict(),
            "chosen_validation_top1": pct(max(r["top1"] for r in run_.tuning_rows)),
            "validation_baselines_top1": {k: pct(v) for k, v in run_.validation_baselines.items()},
        },
        "settings": {},
    }
    for setting in SETTINGS:
        L = lambda mode, k: run_.logs[(setting, mode, k)].results  # noqa: E731
        ind = {k: L("independent", k) for k in MAIN_ORDER}
        v1_hard_tracks = {r.event.track for r in ind["v1"] if not r.decided}
        v2_hard_tracks = {r.event.track for r in ind["v2"] if not r.decided}
        group_tracks = {r.event.track for r in ind["v1"] if r.group_size >= 2}
        away = {r.event.track: truth_away(r) for r in ind["v1"]}

        def sub(res, tracks):
            return [r for r in res if r.event.track in tracks]

        s: dict = {
            "events": len(ind["v1"]),
            "avg_candidates": round(float(np.mean([len(r.event.candidates) for r in ind["v1"]])), 2),
            "all": {k: {"top1": pct(acc(ind[k], 1)), "top3": pct(acc(ind[k], 3))} for k in MAIN_ORDER},
            "hard_v1": {"n": len(v1_hard_tracks), **{k: {"top1": pct(acc(sub(ind[k], v1_hard_tracks), 1)), "top3": pct(acc(sub(ind[k], v1_hard_tracks), 3))} for k in MAIN_ORDER}},
            "hard_v2": {"n": len(v2_hard_tracks), **{k: {"top1": pct(acc(sub(ind[k], v2_hard_tracks), 1)), "top3": pct(acc(sub(ind[k], v2_hard_tracks), 3))} for k in MAIN_ORDER}},
            "group_entries": {"n": len(group_tracks), **{k: pct(acc(sub(ind[k], group_tracks), 1)) for k in MAIN_ORDER}},
            "single_entries": {k: pct(acc([r for r in ind[k] if r.event.track not in group_tracks], 1)) for k in MAIN_ORDER},
        }
        s["by_time_away"] = {}
        for name, lo, hi in AWAY_BUCKETS:
            tracks = {tr for tr, a in away.items() if lo <= a < hi}
            s["by_time_away"][name] = {"n": len(tracks), **{k: pct(acc(sub(ind[k], tracks), 1)) for k in MAIN_ORDER}}
        held = {r.event.track for r in ind["v1"] if r.event.camera_held}
        moving = {r.event.track for r in ind["v1"]} - held
        s["by_camera"] = {
            "camera held": {"n": len(held), **{k: pct(acc(sub(ind[k], held), 1)) for k in MAIN_ORDER}},
            "camera moving": {"n": len(moving), **{k: pct(acc(sub(ind[k], moving), 1)) for k in MAIN_ORDER}},
        }
        s["quick_match"] = {}
        for k, label in (("v1", "V1 (8 m/s, T = 3 s, exactly one fit)"), ("v2", f"V2 ({p.speed:g} m/s, T = {p.T:g} s, closest fit)")):
            dec = [r for r in ind[k] if r.decided]
            s["quick_match"][k] = {
                "rule": label,
                "decided": len(dec),
                "decided_pct": pct(len(dec) / len(ind[k])),
                "correct_when_decided_pct": pct(np.mean([r.correct for r in dec])) if dec else None,
                "wrong_when_decided": int(sum(not r.correct for r in dec)),
            }
        s["chained"] = {k: chained_stats(run_.logs[(setting, "chained", k)]) for k in MAIN_ORDER}
        out["settings"][setting] = s
    a = out["settings"]["a"]
    out["headline"] = {
        "v2_top1": a["all"]["v2"]["top1"],
        "v1_top1": a["all"]["v1"]["top1"],
        "last_seen_top1": a["all"]["last_seen"]["top1"],
        "v2_beats_last_seen": a["all"]["v2"]["top1"] > a["all"]["last_seen"]["top1"],
        "v2_beats_v1": a["all"]["v2"]["top1"] > a["all"]["v1"]["top1"],
        "over_30s": {k: a["by_time_away"]["> 30 s"][k] for k in ("v1", "v2", "last_seen")},
        "v2_beats_v1_over_30s": a["by_time_away"]["> 30 s"]["v2"] > a["by_time_away"]["> 30 s"]["v1"],
        "hard_v1_events_top1": {k: a["hard_v1"][k]["top1"] for k in ("v1", "v2", "last_seen")},
        "chained_top1": {k: a["chained"][k]["top1"] for k in ("v1", "v2", "last_seen")},
    }
    return out


# --------------------------------------------------------------------------- tables


def tables_markdown(s: dict) -> str:
    L = []
    t = s["tuning"]
    L += [f"# reid V1 vs V2 (match {s['match_id']}, period 1)", ""]
    L += [f"Test frames {s['test_frames'][0]}-{s['test_frames'][1]}. V1 re-run with its own code gives the same answers in the V2 runner: **{s['v1_identical_in_v2_runner']}**.", ""]
    L += ["## Chosen V2 settings (validation only)", "", f"{t['validation_events']} validation re-entries, {t['settings_tried']} settings tried.", ""]
    L += ["| setting | value |", "| --- | ---: |"] + [f"| {k} | {v:g} |" for k, v in t["chosen"].items()]
    L += ["", f"Validation top-1: V2 {t['chosen_validation_top1']}, last seen {t['validation_baselines_top1']['last_seen']}, V1 {t['validation_baselines_top1']['v1']}, random {t['validation_baselines_top1']['random']}.", ""]
    for setting, title in (("a", "Setting (a) team known"), ("b", "Appendix: setting (b) team unknown")):
        x = s["settings"][setting]
        L += [f"## {title}", "", f"{x['events']} test re-entries, {x['avg_candidates']} candidates on average.", ""]
        L += ["| Method | top-1 | top-3 | hard (V1) top-1 | hard (V1) top-3 | chained top-1 | chained top-3 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k in MAIN_ORDER:
            L.append(
                f"| {LABELS[k]} | {x['all'][k]['top1']} | {x['all'][k]['top3']} | {x['hard_v1'][k]['top1']} | {x['hard_v1'][k]['top3']} | {x['chained'][k]['top1']} | {x['chained'][k]['top3']} |"
            )
        L += ["", f"Hard (V1) = the {x['hard_v1']['n']} events V1's quick match does not decide. Hard (V2) = the {x['hard_v2']['n']} events V2's quick match does not decide:", ""]
        L += ["| Method | hard (V2) top-1 | hard (V2) top-3 |", "| --- | ---: | ---: |"]
        L += [f"| {LABELS[k]} | {x['hard_v2'][k]['top1']} | {x['hard_v2'][k]['top3']} |" for k in MAIN_ORDER]
        L += ["", "By time away, top-1 %:", "", "| time away | n | " + " | ".join(LABELS[k] for k in MAIN_ORDER) + " |", "| --- | ---: | " + " | ".join("---:" for _ in MAIN_ORDER) + " |"]
        for name, v in x["by_time_away"].items():
            L.append(f"| {name} | {v['n']} | " + " | ".join(str(v[k]) for k in MAIN_ORDER) + " |")
        L += ["", "Group entries (2+ same-team players entering on one frame) and camera, top-1 %:", "", "| events | n | " + " | ".join(LABELS[k] for k in MAIN_ORDER) + " |", "| --- | ---: | " + " | ".join("---:" for _ in MAIN_ORDER) + " |"]
        L.append(f"| group entries | {x['group_entries']['n']} | " + " | ".join(str(x["group_entries"][k]) for k in MAIN_ORDER) + " |")
        L.append(f"| single entries | {x['events'] - x['group_entries']['n']} | " + " | ".join(str(x["single_entries"][k]) for k in MAIN_ORDER) + " |")
        for name, v in x["by_camera"].items():
            L.append(f"| {name} | {v['n']} | " + " | ".join(str(v[k]) for k in MAIN_ORDER) + " |")
        L += ["", "Quick match:", "", "| | rule | decided | decided % | right when decided % | wrong when decided |", "| --- | --- | ---: | ---: | ---: | ---: |"]
        for k, q in x["quick_match"].items():
            L.append(f"| {k.upper()} | {q['rule']} | {q['decided']} | {q['decided_pct']} | {q['correct_when_decided_pct']} | {q['wrong_when_decided']} |")
        L += ["", "Chained mode (the system keeps its own names):", "", "| Method | top-1 | top-3 | truth believed in camera % | wrong runs | mean run | longest run | right after a wrong % | misnamed on screen % (mean) | last 5 min % |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k in MAIN_ORDER:
            c = x["chained"][k]
            L.append(
                f"| {LABELS[k]} | {c['top1']} | {c['top3']} | {c['truth_not_in_candidates_pct']} | {c['wrong_runs']} | {c['mean_wrong_run']} | {c['longest_wrong_run']} | {c['recovery_pct']} | {c['misnamed_on_screen_mean_pct']} | {c['misnamed_on_screen_last_5min_pct']} |"
            )
        L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="reid V2: tune on validation, compare with V1 on the test part")
    parser.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--plots-dir", default=str(PLOTS_DIR))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    run_ = run(Path(args.export_dir))
    summary = summarise(run_)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "v2_tables.md").write_text(tables_markdown(summary), encoding="utf-8")
    with open(out / "v2_tuning_grid.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(run_.tuning_rows[0]))
        writer.writeheader()
        writer.writerows(run_.tuning_rows)
    print(f"wrote {out / 'v2_summary.json'}, {out / 'v2_tables.md'}, {out / 'v2_tuning_grid.csv'}")
    if not args.no_plots:
        from .plots import make_all

        for path in make_all(run_, summary, Path(args.plots_dir)):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

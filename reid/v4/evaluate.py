"""Camera fix + V1-V3 re-run + V4 (partner model), on the fixed-camera export.

    python -m reid.v4.evaluate          # about 2-3 minutes; writes results + plots

1. V1, V2, V3 on the fixed-camera export with the SAME settings as before (no re-tuning), so the
   change comes only from the camera. Extra: V3 re-tuned on the new validation set.
2. V4 = V3 + partner clue, tuned on validation only; extra rows: teammates only, opponents only,
   validation's free pick.
3. V4 in chained mode (the system keeps its own names): the baseline for the re-check work.
"Before" numbers (frozen camera) are read from reid/results/v3_summary.json.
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

from ..data import MatchExport, build_view, load_export, split_frame
from ..evaluate import AWAY_BUCKETS
from ..evaluate import ranking_for as v1_ranking_for
from ..evaluate import run as run_v1
from ..model import Grid, train_heatmaps
from ..v2.evaluate import acc, chained_stats, pct, truth_away
from ..v2.model import V2Params
from ..v2.replay import METHODS as V2_METHODS
from ..v2.replay import Context, RunLog, replay_v2
from ..v2.tune import build_validation, grid_search
from ..v3.evaluate import PAIRS, mcnemar, mixups, slot_by_shirt
from ..v3.model import V3Params
from ..v3.replay import collect_groups, score_groups, train_models
from ..v3.tune import build_validation_v3, tune_v3
from .partner import PartnerModel, train_partners
from .replay import V4Params, replay_v4
from .tune import GRID_CFG, GRID_U, build_validation_v4, tune_v4

FIXED_EXPORT = Path("exports") / "3812"
FROZEN_EXPORT = Path("exports") / "3812_frozen"
RESULTS = Path("reid") / "results"
PLOTS_DIR = Path("reid") / "plots" / "v4"

ORDER = ("random", "last_seen", "v1", "v2", "v3", "v4", "v4_team", "v4_opp", "v4_free", "v3_retuned")
LABELS = {
    "random": "Random",
    "last_seen": "Last seen",
    "v1": "V1",
    "v2": "V2",
    "v3": "V3",
    "v4": "V4 (V3 + partners, both teams)",
    "v4_team": "Extra: V3 + partners, teammates only",
    "v4_opp": "Extra: V3 + partners, opponents only",
    "v4_free": "Extra: validation's free pick",
    "v3_retuned": "Extra: V3 re-tuned on the fixed camera",
}
BEFORE_KEYS = ("random", "last_seen", "v1", "v2", "v3")


@dataclass
class V4Run:
    match: MatchExport
    split: int
    gk: set
    p2: V2Params
    p3: V3Params
    p3_retuned: V3Params
    params: dict  # key -> V4Params
    tuning: dict
    validation_events: int
    models: dict
    partners: dict  # cell -> PartnerModel (trained on [0, 70%))
    results: dict  # key -> list[V2Result]
    chained: RunLog
    v1_identical: bool
    before: dict  # v3_summary.json (frozen camera)
    camera: dict


def _params_from_summary() -> tuple[V2Params, V3Params]:
    v2 = json.loads((RESULTS / "v2_summary.json").read_text(encoding="utf-8"))["tuning"]["chosen"]
    v3 = json.loads((RESULTS / "v3_summary.json").read_text(encoding="utf-8"))["tuning"]["chosen"]["v3"]
    return V2Params(**v2), V3Params(**v3)


def camera_stats(export_dir: Path) -> dict:
    m = load_export(export_dir)
    h = m.camera_held.astype(int)
    edges = np.diff(np.concatenate([[0], h, [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    dur = m.time_s[np.minimum(ends, m.n_frames - 1)] - m.time_s[starts]
    split = split_frame(m.n_frames)
    return {
        "held_pct": round(100 * float(h.mean()), 1),
        "held_pct_test_part": round(100 * float(h[split:].mean()), 1),
        "held_stretches": int(len(starts)),
        "held_stretches_over_5s": int((dur > 5).sum()),
        "held_stretches_over_30s": int((dur > 30).sum()),
        "longest_held_s": round(float(dur.max()), 1) if len(dur) else 0.0,
        "median_held_s": round(float(np.median(dur)), 1) if len(dur) else 0.0,
        "held_minutes_total": round(float(dur.sum()) / 60, 1),
    }


def run(export_dir: Path = FIXED_EXPORT, log=print) -> V4Run:
    started = time.time()
    m = load_export(export_dir)
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}
    split = split_frame(m.n_frames)
    p2, p3 = _params_from_summary()

    # 1) V1-V3 with the old settings
    cells = {5.0, p2.cell, p3.cell}
    abs_models = {c: train_heatmaps(view, key, m.n_slots, split, Grid(c)) for c in cells}
    models = train_models(view, key, teams, gk, split, {("abs", c) for c in cells} | {(p3.variant, p3.cell)}, abs_models)
    ctx = Context(abs_models, p2)
    results = {k: replay_v2(view, key, teams, split, V2_METHODS[k], ctx).results for k in ("random", "last_seen", "v1", "v2")}
    groups = collect_groups(view, key, teams, gk, split)
    results["v3"] = score_groups(groups, models, p3)
    v1run = run_v1(export_dir, log=lambda *_: None)
    mine = {r.event.track: r for r in results["v1"]}
    v1_identical = len(mine) == len(v1run.results["a"]) and all(
        r.event.track in mine and [s for s, _ in mine[r.event.track].ranking] == [s for s, _ in v1_ranking_for(r, "pipe_heatmap")]
        for r in v1run.results["a"]
    )
    log(f"V1-V3 re-run done ({time.time() - started:.0f} s); V1 runner identical: {v1_identical}")

    # extra: V3 re-tuned on the fixed camera's validation set
    p2r, _ = grid_search(build_validation(view, key, teams))
    t3 = tune_v3(build_validation_v3(view, key, teams, gk), p2r)
    p3r = t3["V3"]
    need = {(p3r.variant, p3r.cell), ("abs", p3r.cell)}
    models.update(train_models(view, key, teams, gk, split, need - set(models), {c: abs_models.get(c) or train_heatmaps(view, key, m.n_slots, split, Grid(c)) for c in {p3r.cell}}))
    results["v3_retuned"] = score_groups(groups, models, p3r)

    # 2) V4: tune on validation, then one test run per variant
    vs = build_validation_v4(view, key, teams, gk, p3)
    tuning = tune_v4(vs, p3)
    params = {"v4": tuning["v4"], "v4_team": tuning["team"], "v4_opp": tuning["opp"], "v4_free": tuning["free"]}
    log("V4 settings: " + "; ".join(f"{k}: {v.as_dict()}" for k, v in params.items()))
    partners = {c: train_partners(view, key, teams, split, c) for c in {p.partner.cell for p in params.values()}}
    for k, p in params.items():
        results[k] = replay_v4(view, key, teams, gk, split, models, partners[p.partner.cell], p).results

    # 3) V4 chained
    chained = replay_v4(view, key, teams, gk, split, models, partners[params["v4"].partner.cell], params["v4"], mode="chained")
    log(f"all runs done in {time.time() - started:.0f} s")
    before = json.loads((RESULTS / "v3_summary.json").read_text(encoding="utf-8"))
    camera = {"frozen": camera_stats(FROZEN_EXPORT) if (FROZEN_EXPORT / "arrays.npz").exists() else None, "fixed": camera_stats(export_dir)}
    return V4Run(m, split, gk, p2, p3, p3r, params, tuning, vs.n_events, models, partners, results, chained, v1_identical, before, camera)


# --------------------------------------------------------------------------- summary


def _sub(res, tracks):
    return [r for r in res if r.event.track in tracks]


def summarise(run_: V4Run) -> dict:
    m = run_.match
    R = run_.results
    tracks = {r.event.track for r in R["v1"]}
    hard = {r.event.track for r in R["v1"] if not r.decided}
    grp = {r.event.track for r in R["v1"] if r.group_size >= 2}
    held = {r.event.track for r in R["v1"] if r.event.camera_held}
    away = {r.event.track: truth_away(r) for r in R["v1"]}
    b = run_.before["settings"]["a"]
    s: dict = {
        "match_id": m.match_id,
        "export": str(FIXED_EXPORT),
        "test_frames": [run_.split, m.n_frames - 1],
        "camera": {**run_.camera, "test_reentries": {"frozen": b["events"], "fixed": len(tracks)},
                   "test_reentries_held": {"frozen": b["by_camera"]["camera held"]["n"], "fixed": len(held)}},
        "checks": {"v1_runner_identical_to_v1_code": run_.v1_identical},
        "settings_kept": {"v2": run_.p2.as_dict(), "v3": run_.p3.as_dict()},
        "v3_retuned": run_.p3_retuned.as_dict(),
        "tuning": {
            "validation_events": run_.validation_events,
            "grid": {**{k: [str(x) for x in v] for k, v in GRID_CFG.items()}, **{k: list(v) for k, v in GRID_U.items()}},
            "settings_tried": len(run_.tuning["rows"]),
            "chosen": {k: p.as_dict() for k, p in run_.params.items()},
            "validation_top1": {"v3": pct(run_.tuning["v3_top1"]), **{k: pct(run_.tuning[st + "_row"]["top1"]) for k, st in (("v4", "v4"), ("v4_team", "team"), ("v4_opp", "opp"), ("v4_free", "free"))}},
        },
        "events": len(tracks),
        "hard_n": len(hard),
        "all": {k: {"top1": pct(acc(R[k], 1)), "top3": pct(acc(R[k], 3))} for k in ORDER},
        "hard": {k: {"top1": pct(acc(_sub(R[k], hard), 1)), "top3": pct(acc(_sub(R[k], hard), 3))} for k in ORDER},
        "group_entries": {"n": len(grp), **{k: pct(acc(_sub(R[k], grp), 1)) for k in ORDER}},
        "by_camera": {
            "camera held": {"n": len(held), **{k: pct(acc(_sub(R[k], held), 1)) for k in ORDER}},
            "camera moving": {"n": len(tracks - held), **{k: pct(acc(_sub(R[k], tracks - held), 1)) for k in ORDER}},
        },
        "by_time_away": {},
        "pairs": [],
        "significance": {
            "v4_vs_v3": mcnemar(R["v4"], R["v3"]),
            "v4_vs_last_seen": mcnemar(R["v4"], R["last_seen"]),
            "v4_team_vs_v3": mcnemar(R["v4_team"], R["v3"]),
            "v4_opp_vs_v3": mcnemar(R["v4_opp"], R["v3"]),
        },
        "quick_match": {k: {"decided_pct": pct(np.mean([r.decided for r in R[k]])), "right_when_decided_pct": pct(np.mean([r.correct for r in R[k] if r.decided]))} for k in ("v1", "v2", "v3", "v4")},
    }
    for name, lo, hi in AWAY_BUCKETS:
        tr = {t for t, a in away.items() if lo <= a < hi}
        s["by_time_away"][name] = {"n": len(tr), **{k: pct(acc(_sub(R[k], tr), 1)) for k in ORDER}}
    for (ta, ja), (tb, jb), name in PAIRS:
        a_, b_ = slot_by_shirt(m, ta, ja), slot_by_shirt(m, tb, jb)
        s["pairs"].append({"pair": name, **{k: mixups(R[k], a_, b_) for k in ("v1", "v2", "v3", "v4")}})
    # before (frozen camera) vs after (fixed camera), same settings
    s["before_after"] = {}
    for k in BEFORE_KEYS:
        s["before_after"][k] = {
            "top1": [b["all"][k]["top1"], s["all"][k]["top1"]],
            "top3": [b["all"][k]["top3"], s["all"][k]["top3"]],
            "hard_top1": [b["hard_v1"][k]["top1"], s["hard"][k]["top1"]],
            "held_top1": [b["by_camera"]["camera held"][k], s["by_camera"]["camera held"][k]],
            "moving_top1": [b["by_camera"]["camera moving"][k], s["by_camera"]["camera moving"][k]],
            **{f"away {n}": [b["by_time_away"][n][k], s["by_time_away"][n][k]] for n, _, _ in AWAY_BUCKETS},
        }
    s["before_after_n"] = {"events": [b["events"], len(tracks)], "hard": [b["hard_v1"]["n"], len(hard)],
                           "held": [b["by_camera"]["camera held"]["n"], len(held)],
                           **{f"away {n}": [b["by_time_away"][n]["n"], s["by_time_away"][n]["n"]] for n, _, _ in AWAY_BUCKETS}}
    c = chained_stats(run_.chained)
    s["chained_v4"] = c
    sig = s["significance"]["v4_vs_v3"]
    s["headline"] = {
        "v4_top1": s["all"]["v4"]["top1"], "v3_top1": s["all"]["v3"]["top1"],
        "v4_beats_v3": s["all"]["v4"]["top1"] > s["all"]["v3"]["top1"],
        "v4_vs_v3_discordant": [sig["only_first_right"], sig["only_second_right"]], "v4_vs_v3_p": sig["p_value"],
        "v4_chained_top1": c["top1"],
    }
    return s


def fmt_p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}".rstrip("0").rstrip(".")


def tables_markdown(s: dict) -> str:
    L = [f"# reid V4 + camera fix (match {s['match_id']}, period 1)", ""]
    cf, cx = s["camera"]["frozen"], s["camera"]["fixed"]
    L += ["## Camera before vs after the fix", "", "| | frozen (before) | fixed (after) |", "| --- | ---: | ---: |"]
    for k in cf:
        L.append(f"| {k} | {cf[k]} | {cx[k]} |")
    L.append(f"| test re-entries | {s['camera']['test_reentries']['frozen']} | {s['camera']['test_reentries']['fixed']} |")
    L.append(f"| test re-entries while held | {s['camera']['test_reentries_held']['frozen']} | {s['camera']['test_reentries_held']['fixed']} |")
    L += ["", "## V1-V3 before vs after the fix (same settings, top-1 %)", ""]
    cols = ["top1", "top3", "hard_top1", "held_top1", "moving_top1"] + [f"away {n}" for n, _, _ in AWAY_BUCKETS]
    L += ["| method | " + " | ".join(cols) + " |", "| --- | " + " | ".join("---:" for _ in cols) + " |"]
    for k, v in s["before_after"].items():
        L.append(f"| {LABELS[k]} | " + " | ".join(f"{v[c][0]} → {v[c][1]}" for c in cols) + " |")
    n = s["before_after_n"]
    L.append(f"| events (n) | {n['events'][0]} → {n['events'][1]} | | {n['hard'][0]} → {n['hard'][1]} | {n['held'][0]} → {n['held'][1]} | | " + " | ".join(f"{n['away ' + a][0]} → {n['away ' + a][1]}" for a, _, _ in AWAY_BUCKETS) + " |")
    t = s["tuning"]
    L += ["", f"## V4 settings (validation only: {t['validation_events']} re-entries, {t['settings_tried']} settings)", "",
          "| method | partners | cell | dist | mix | u_max | u_half | validation top-1 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k, p in t["chosen"].items():
        L.append(f"| {LABELS[k]} | {p['partner_who']} | {p['partner_cell']} | {p['partner_dist']} | {p['partner_mix']} | {p['u_max']} | {p['u_half']} | {t['validation_top1'][k]} |")
    L.append(f"| V3 (u = 0) | | | | | 0 | | {t['validation_top1']['v3']} |")
    L += ["", f"## All methods on the fixed camera ({s['events']} test re-entries; hard = the {s['hard_n']} V1's quick match does not decide)", "",
          "| method | top-1 | top-3 | hard top-1 | hard top-3 | group | held | moving |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in ORDER:
        L.append(f"| {LABELS[k]} | {s['all'][k]['top1']} | {s['all'][k]['top3']} | {s['hard'][k]['top1']} | {s['hard'][k]['top3']} | {s['group_entries'][k]} | {s['by_camera']['camera held'][k]} | {s['by_camera']['camera moving'][k]} |")
    L += ["", "By time away, top-1 %:", "", "| time away | n | " + " | ".join(LABELS[k] for k in ORDER) + " |", "| --- | ---: | " + " | ".join("---:" for _ in ORDER) + " |"]
    for name, v in s["by_time_away"].items():
        L.append(f"| {name} | {v['n']} | " + " | ".join(str(v[k]) for k in ORDER) + " |")
    L += ["", "Same events, two methods:", "", "| comparison | only first right | only second right | p |", "| --- | ---: | ---: | ---: |"]
    for k, v in s["significance"].items():
        L.append(f"| {k} | {v['only_first_right']} | {v['only_second_right']} | {fmt_p(v['p_value'])} |")
    L += ["", "Neighbour-pair mix-ups:", "", "| pair | V1 | V2 | V3 | V4 |", "| --- | ---: | ---: | ---: | ---: |"]
    for p in s["pairs"]:
        L.append(f"| {p['pair']} | {p['v1']} | {p['v2']} | {p['v3']} | {p['v4']} |")
    c = s["chained_v4"]
    L += ["", "## V4 chained (the system keeps its own names)", "", "| measure | value |", "| --- | ---: |"]
    for k, v in c.items():
        L.append(f"| {k} | {v} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="reid V4: camera fix comparison, V4 partner model, V4 chained")
    ap.add_argument("--export-dir", default=str(FIXED_EXPORT))
    ap.add_argument("--plots-dir", default=str(PLOTS_DIR))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    run_ = run(Path(args.export_dir))
    s = summarise(run_)
    (RESULTS / "v4_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "v4_tables.md").write_text(tables_markdown(s), encoding="utf-8")
    with open(RESULTS / "v4_tuning_grid.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(run_.tuning["rows"][0]))
        w.writeheader()
        w.writerows(run_.tuning["rows"])
    print("wrote reid/results/v4_summary.json, v4_tables.md, v4_tuning_grid.csv")
    if not args.no_plots:
        from .plots import make_all

        for p in make_all(run_, s, Path(args.plots_dir)):
            print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

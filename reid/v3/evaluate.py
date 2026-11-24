"""V2 vs V3 on the same test events (independent scoring only).

    python -m reid.v3.evaluate        # tunes on validation, runs the test once, writes results + plots

Steps:
1. Re-run V2's own tuning (same settings as V2: speed 2, a 5, T 2, ...).
2. Tune V3's new settings on validation only (reid/v3/tune.py).
3. Rebuild the heatmaps on frames [0, 70%) and score every method once on the test part,
   in setting (a) team known and (b) team unknown.
4. Checks: V3's code with t_cap = 0 and absolute heatmaps gives V2's exact answers; V1 and V2
   (run with their own code) give the same numbers as before.
5. Diagnostic only: rough team centre vs the true centre from the answer key.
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
from ..evaluate import ranking_for as v1_ranking_for
from ..evaluate import run as run_v1
from ..model import Grid, HeatmapModel, train_heatmaps
from ..v2.evaluate import acc, pct, truth_away
from ..v2.model import V2Params
from ..v2.replay import METHODS as V2_METHODS
from ..v2.replay import Context, V2Result, replay_v2
from ..v2.tune import build_validation, grid_search
from .model import VARIANT_LABEL, V3Params
from .replay import Group, collect_groups, score_groups, train_models
from .state import walk
from .tune import GRID_A, GRID_B, build_validation_v3, tune_v3

RESULTS_DIR = Path("reid") / "results"
PLOTS_DIR = Path("reid") / "plots" / "v3"
V2_SUMMARY = RESULTS_DIR / "v2_summary.json"

ORDER = ("random", "last_seen", "v1", "v2", "v2_A", "v2_B", "v3", "v3_free")
LABELS = {
    "random": "Random",
    "last_seen": "Last seen",
    "v1": "V1",
    "v2": "V2",
    "v2_A": "V2 + fix A (exit direction)",
    "v2_B": "V2 + fix B (relative heatmaps)",
    "v3": "V3 (both fixes)",
    "v3_free": "Extra: validation's free pick",
}
SETTINGS = ("a", "b")
V3_KEYS = ("v2", "v2_A", "v2_B", "v3", "v3_free")  # scored by V3's code
STAGE_OF = {"v2_A": "A", "v2_B": "B", "v3": "V3", "v3_free": "free"}

# Neighbour pairs (fix B's target), by (team, shirt number).
PAIRS = (
    (("home", 21), ("home", 3), "Sabaly / Koulibaly"),
    (("home", 3), ("home", 4), "Koulibaly / Cissé"),
    (("home", 8), ("home", 6), "Kouyaté / N. Mendy (CM)"),
    (("away", 17), ("away", 21), "Blind / de Jong"),
    (("away", 8), ("away", 22), "Gakpo / Dumfries"),
)


@dataclass
class V3Run:
    match: MatchExport
    split: int
    gk_slots: set
    v2_params: V2Params
    params: dict  # method key -> V3Params
    tuning: dict
    validation_events: int
    models: dict  # (variant, cell) -> HeatmapModel, trained on [0, 70%)
    groups: dict  # setting -> list[Group]
    results: dict  # (setting, method) -> list[V2Result]
    v2_identical: bool
    v1_identical: bool
    v2_reference: dict | None
    diag: dict  # team-centre diagnostic arrays


def slot_by_shirt(match: MatchExport, team: str, jersey: int) -> int:
    return next(s.slot for s in match.slots if s.team == team and s.jersey == jersey)


# --------------------------------------------------------------------------- diagnostic


def centre_diagnostic(match: MatchExport, view, key, teams, gk, every: int = 15) -> dict:
    """Rough centre (team picture) vs true centre (all outfield players, from the answer key). Never used by the model."""
    outfield = {team: [s.slot for s in match.slots if s.team == team and s.slot not in gk] for team in set(teams)}
    rows = []
    for fr in walk(view, key, teams, gk):
        if fr.f % every:
            continue
        pic = fr.state.picture()
        for team, c in fr.centres.items():
            if c is None:
                continue
            true = np.nanmean(match.positions[outfield[team], fr.f, :], axis=0)
            if not np.all(np.isfinite(true)):
                continue
            on_screen = sum(1 for n in fr.state.active.values() if n is not None and teams[n] == team and n not in gk)
            rows.append((fr.t, 0 if team == "home" else 1, c[0], c[1], true[0], true[1], len(pic[team]), on_screen, fr.f))
    a = np.array(rows, dtype=float)
    return {
        "t": a[:, 0],
        "team": a[:, 1].astype(int),
        "rough": a[:, 2:4],
        "true": a[:, 4:6],
        "n_points": a[:, 6].astype(int),
        "on_screen": a[:, 7].astype(int),
        "frame": a[:, 8].astype(int),
    }


def heatmap_overlap(model: HeatmapModel, a: int, b: int) -> float:
    """How much two players' heatmaps overlap (Bhattacharyya coefficient): 1 = same map, 0 = no overlap."""
    return float(np.sum(np.sqrt(model.prob(a) * model.prob(b))))


# --------------------------------------------------------------------------- run


def run(export_dir: Path = DEFAULT_EXPORT_DIR, log=print) -> V3Run:
    started = time.time()
    match = load_export(export_dir)
    view, key = build_view(match)
    teams = [s.team for s in match.slots]
    gk = {s.slot for s in match.slots if s.position == "GK"}
    split = split_frame(match.n_frames)

    # 1) V2's tuning, unchanged
    v2_params, _ = grid_search(build_validation(view, key, teams))
    # 2) V3's new settings, validation only
    vs = build_validation_v3(view, key, teams, gk)
    tuning = tune_v3(vs, v2_params)
    params = {"v2": tuning["v2"], **{k: tuning[st] for k, st in STAGE_OF.items()}}
    log(f"validation: {vs.n_events} re-entries; " + "; ".join(f"{k}: {p}" for k, p in params.items()))

    # 3) final heatmaps on [0, 70%) and one test run
    cells = {p.cell for p in params.values()} | {5.0}
    abs_models = {c: train_heatmaps(view, key, match.n_slots, split, Grid(c)) for c in cells}
    wanted = {(p.variant, p.cell) for p in params.values()} | {("abs", 5.0), ("rel_xy", 5.0), ("rel_x", 5.0)}
    models = train_models(view, key, teams, gk, split, wanted, abs_models)
    groups, results = {}, {}
    for setting in SETTINGS:
        v = view if setting == "a" else view.without_team()
        groups[setting] = collect_groups(v, key, teams, gk, split)
        for k in V3_KEYS:
            results[(setting, k)] = score_groups(groups[setting], models, params[k])
        ctx = Context({5.0: abs_models[5.0], v2_params.cell: abs_models[v2_params.cell]}, v2_params)
        for k in ("random", "last_seen", "v1"):
            results[(setting, k)] = replay_v2(v, key, teams, split, V2_METHODS[k], ctx).results
        v2_own = replay_v2(v, key, teams, split, V2_METHODS["v2"], ctx).results
        results[(setting, "v2_own")] = v2_own
    log(f"test runs done in {time.time() - started:.1f} s")

    # 4) checks
    v2_identical = True
    for setting in SETTINGS:
        mine = {r.event.track: r for r in results[(setting, "v2")]}
        theirs = results[(setting, "v2_own")]
        v2_identical &= len(mine) == len(theirs)
        for r in theirs:
            m = mine.get(r.event.track)
            v2_identical &= m is not None and [s for s, _ in m.ranking] == [s for s, _ in r.ranking]
    v1run = run_v1(export_dir, log=lambda *_: None)
    v1_identical = True
    for setting in SETTINGS:
        mine = {r.event.track: r for r in results[(setting, "v1")]}
        for r in v1run.results[setting]:
            m = mine.get(r.event.track)
            v1_identical &= m is not None and [s for s, _ in m.ranking] == [s for s, _ in v1_ranking_for(r, "pipe_heatmap")]
    v2_ref = json.loads(V2_SUMMARY.read_text(encoding="utf-8")) if V2_SUMMARY.exists() else None
    log(f"V3 code at t_cap = 0 = V2: {v2_identical}; V1 re-run identical: {v1_identical}")

    # 5) diagnostic
    diag = centre_diagnostic(match, view, key, teams, gk)
    return V3Run(match, split, gk, v2_params, params, tuning, vs.n_events, models, groups, results, v2_identical, v1_identical, v2_ref, diag)


# --------------------------------------------------------------------------- summary


def mcnemar(a: list[V2Result], b: list[V2Result]) -> dict:
    """Same events, two methods: how often only A is right, only B is right, and the exact two-sided p."""
    from scipy.stats import binomtest

    bb = {r.event.track: r.correct for r in b}
    only_a = sum(1 for r in a if r.correct and not bb[r.event.track])
    only_b = sum(1 for r in a if not r.correct and bb[r.event.track])
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_first_right": only_a, "only_second_right": only_b, "p_value": float(f"{float(p):.2g}")}


def mixups(res: list[V2Result], a: int, b: int) -> int:
    return sum(1 for r in res if (r.truth == a and r.guess == b) or (r.truth == b and r.guess == a))


def summarise(run_: V3Run) -> dict:
    m = run_.match
    d = run_.diag
    err = np.hypot(*(d["rough"] - d["true"]).T)
    err_x = np.abs(d["rough"][:, 0] - d["true"][:, 0])
    t0 = float(m.time_s[run_.split])
    test = d["t"] >= t0
    rows = run_.tuning["rows"]
    out: dict = {
        "match_id": m.match_id,
        "test_frames": [run_.split, m.n_frames - 1],
        "checks": {
            "v3_code_with_t_cap_0_and_absolute_heatmap_equals_v2": run_.v2_identical,
            "v1_rerun_identical": run_.v1_identical,
            "v2_top1_before": (run_.v2_reference or {}).get("headline", {}).get("v2_top1"),
            "v1_top1_before": (run_.v2_reference or {}).get("headline", {}).get("v1_top1"),
        },
        "tuning": {
            "validation_events": run_.validation_events,
            "v2_settings": run_.v2_params.as_dict(),
            "grid_fix_A": {k: list(v) for k, v in GRID_A.items()},
            "grid_fix_B": {k: list(v) for k, v in GRID_B.items()},
            "chosen": {k: p.as_dict() for k, p in run_.params.items()},
            "validation_top1": {
                "v2": pct(run_.tuning["v2_top1"]),
                **{k: pct(max(r["top1"] for r in rows if r["stage"] == st)) for k, st in STAGE_OF.items()},
            },
            "validation_best_top1_by_variant": {
                v: pct(max(r["top1"] for r in rows if r["stage"] == "B_all" and r["variant"] == v)) for v in VARIANT_LABEL
            },
            "settings_tried": len(rows),
        },
        "team_centre_diagnostic": {
            "samples": int(len(err)),
            "median_error_m": round(float(np.median(err)), 1),
            "p90_error_m": round(float(np.percentile(err, 90)), 1),
            "median_error_x_m": round(float(np.median(err_x)), 1),
            "median_error_test_part_m": round(float(np.median(err[test])), 1),
            "mean_points_in_picture": round(float(np.mean(d["n_points"])), 1),
            "mean_outfield_on_screen": round(float(np.mean(d["on_screen"])), 1),
        },
        "settings": {},
    }
    for setting in SETTINGS:
        R = {k: run_.results[(setting, k)] for k in ORDER}
        tracks_all = {r.event.track for r in R["v1"]}
        hard = {r.event.track for r in R["v1"] if not r.decided}
        group_tracks = {r.event.track for r in R["v1"] if r.group_size >= 2}
        away = {r.event.track: truth_away(r) for r in R["v1"]}

        def sub(res, tracks):
            return [r for r in res if r.event.track in tracks]

        s: dict = {
            "events": len(tracks_all),
            "all": {k: {"top1": pct(acc(R[k], 1)), "top3": pct(acc(R[k], 3))} for k in ORDER},
            "hard_v1": {"n": len(hard), **{k: {"top1": pct(acc(sub(R[k], hard), 1)), "top3": pct(acc(sub(R[k], hard), 3))} for k in ORDER}},
            "by_time_away": {},
            "group_entries": {"n": len(group_tracks), **{k: pct(acc(sub(R[k], group_tracks), 1)) for k in ORDER}},
        }
        for name, lo, hi in AWAY_BUCKETS:
            tr = {t for t, a in away.items() if lo <= a < hi}
            s["by_time_away"][name] = {"n": len(tr), **{k: pct(acc(sub(R[k], tr), 1)) for k in ORDER}}
        held = {r.event.track for r in R["v1"] if r.event.camera_held}
        s["by_camera"] = {
            "camera held": {"n": len(held), **{k: pct(acc(sub(R[k], held), 1)) for k in ORDER}},
            "camera moving": {"n": len(tracks_all - held), **{k: pct(acc(sub(R[k], tracks_all - held), 1)) for k in ORDER}},
        }
        s["quick_match"] = {}
        for k in ("v2", "v2_A", "v3"):
            dec = [r for r in R[k] if r.decided]
            s["quick_match"][k] = {
                "decided": len(dec),
                "decided_pct": pct(len(dec) / len(R[k])),
                "correct_when_decided_pct": pct(np.mean([r.correct for r in dec])) if dec else None,
            }
        s["pairs"] = []
        for (ta, ja), (tb, jb), name in PAIRS:
            a, b = slot_by_shirt(m, ta, ja), slot_by_shirt(m, tb, jb)
            n = sum(1 for r in R["v2"] if r.truth in (a, b))
            s["pairs"].append({"pair": name, "events_of_either": n, **{k: mixups(R[k], a, b) for k in ("v1", "v2", "v2_A", "v2_B", "v3")}})
        s["significance"] = {
            "v3_vs_v2": mcnemar(R["v3"], R["v2"]),
            "v3_vs_v2A": mcnemar(R["v3"], R["v2_A"]),
            "v2A_vs_v2": mcnemar(R["v2_A"], R["v2"]),
            "v2B_vs_v2": mcnemar(R["v2_B"], R["v2"]),
            "v3_free_vs_v2": mcnemar(R["v3_free"], R["v2"]),
            "v3_vs_last_seen": mcnemar(R["v3"], R["last_seen"]),
        }
        out["settings"][setting] = s

    # Heatmap overlap of the neighbour pairs: absolute vs relative (5 m cells, test-time heatmaps).
    out["pair_overlap"] = []
    for (ta, ja), (tb, jb), name in PAIRS:
        a, b = slot_by_shirt(m, ta, ja), slot_by_shirt(m, tb, jb)
        out["pair_overlap"].append({"pair": name, **{v: round(heatmap_overlap(run_.models[(v, 5.0)], a, b), 3) for v in VARIANT_LABEL}})

    a = out["settings"]["a"]
    sig = a["significance"]["v3_vs_v2"]
    out["headline"] = {
        "v3_top1": a["all"]["v3"]["top1"],
        "v2_top1": a["all"]["v2"]["top1"],
        "v3_beats_v2": a["all"]["v3"]["top1"] > a["all"]["v2"]["top1"],
        "v3_vs_v2_discordant": [sig["only_first_right"], sig["only_second_right"]],
        "v3_vs_v2_p": sig["p_value"],
        "fix_A_gain": round(a["all"]["v2_A"]["top1"] - a["all"]["v2"]["top1"], 1),
        "fix_B_gain": round(a["all"]["v2_B"]["top1"] - a["all"]["v2"]["top1"], 1),
        "hard_v1_top1": {k: a["hard_v1"][k]["top1"] for k in ("v1", "v2", "v3", "last_seen")},
        "over_30s_top1": {k: a["by_time_away"]["> 30 s"][k] for k in ("v2", "v2_A", "v3", "last_seen")},
    }
    return out


# --------------------------------------------------------------------------- tables


SIG_NAMES = {
    "v3_vs_v2": "V3 vs V2",
    "v3_vs_v2A": "V3 vs V2 + A (does fix B add on top of fix A?)",
    "v2A_vs_v2": "V2 + A vs V2",
    "v2B_vs_v2": "V2 + B vs V2",
    "v3_free_vs_v2": "free pick vs V2",
    "v3_vs_last_seen": "V3 vs last seen",
}


def fmt_p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}".rstrip("0").rstrip(".")


def _p(v) -> str:
    return "—" if v is None else f"{v}"


def tables_markdown(s: dict) -> str:
    L = [f"# reid V2 vs V3 (match {s['match_id']}, period 1, independent scoring)", ""]
    c = s["checks"]
    L += [
        f"Checks: V3's code with t_cap = 0 and absolute heatmaps gives V2's answers: **{c['v3_code_with_t_cap_0_and_absolute_heatmap_equals_v2']}**. "
        f"V1 re-run gives the same answers: **{c['v1_rerun_identical']}**. V2 top-1 before: {c['v2_top1_before']}.",
        "",
    ]
    t = s["tuning"]
    L += ["## Chosen settings (validation only)", "", f"{t['validation_events']} validation re-entries, {t['settings_tried']} settings tried.", ""]
    keys = list(t["chosen"])
    fields = ("variant", "t_cap", "window", "cell", "w_max", "t_half", "speed", "a", "T")
    L += ["| method | " + " | ".join(fields) + " | validation top-1 |", "| --- | " + " | ".join("---" for _ in fields) + " | ---: |"]
    for k in keys:
        p = t["chosen"][k]
        L.append(f"| {LABELS[k]} | " + " | ".join(str(p[f]) for f in fields) + f" | {t['validation_top1'][k]} |")
    L += ["", "Best validation top-1 per heatmap variant (t_cap = 0): " + ", ".join(f"{VARIANT_LABEL[v]} {x}" for v, x in t["validation_best_top1_by_variant"].items()), ""]
    for setting, title in (("a", "Setting (a) team known"), ("b", "Appendix: setting (b) team unknown")):
        x = s["settings"][setting]
        L += [f"## {title}", "", f"{x['events']} test re-entries. Hard = the {x['hard_v1']['n']} events V1's quick match does not decide (same events for every method).", ""]
        L += ["| Method | top-1 | top-3 | hard top-1 | hard top-3 |", "| --- | ---: | ---: | ---: | ---: |"]
        for k in ORDER:
            L.append(f"| {LABELS[k]} | {x['all'][k]['top1']} | {x['all'][k]['top3']} | {x['hard_v1'][k]['top1']} | {x['hard_v1'][k]['top3']} |")
        L += ["", "Same events, two methods (only the first right / only the second right, exact p):", ""]
        L += ["| comparison | only first right | only second right | p |", "| --- | ---: | ---: | ---: |"]
        for k, v in x["significance"].items():
            L.append(f"| {SIG_NAMES[k]} | {v['only_first_right']} | {v['only_second_right']} | {fmt_p(v['p_value'])} |")
        L += ["", "By time away, top-1 %:", "", "| time away | n | " + " | ".join(LABELS[k] for k in ORDER) + " |", "| --- | ---: | " + " | ".join("---:" for _ in ORDER) + " |"]
        for name, v in x["by_time_away"].items():
            L.append(f"| {name} | {v['n']} | " + " | ".join(_p(v[k]) for k in ORDER) + " |")
        L += ["", "Group entries and camera, top-1 %:", "", "| events | n | " + " | ".join(LABELS[k] for k in ORDER) + " |", "| --- | ---: | " + " | ".join("---:" for _ in ORDER) + " |"]
        L.append(f"| group entries | {x['group_entries']['n']} | " + " | ".join(_p(x["group_entries"][k]) for k in ORDER) + " |")
        for name, v in x["by_camera"].items():
            L.append(f"| {name} | {v['n']} | " + " | ".join(_p(v[k]) for k in ORDER) + " |")
        L += ["", "Quick match:", "", "| method | decided | decided % | right when decided % |", "| --- | ---: | ---: | ---: |"]
        for k, q in x["quick_match"].items():
            L.append(f"| {LABELS[k]} | {q['decided']} | {q['decided_pct']} | {q['correct_when_decided_pct']} |")
        L += ["", "Neighbour-pair mix-ups (top-1 guesses that swap the two, both directions):", ""]
        L += ["| pair | events of either | V1 | V2 | V2 + A | V2 + B | V3 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for p in x["pairs"]:
            L.append(f"| {p['pair']} | {p['events_of_either']} | {p['v1']} | {p['v2']} | {p['v2_A']} | {p['v2_B']} | {p['v3']} |")
        L.append("")
    L += ["## Heatmap overlap of the neighbour pairs (1 = same map, 0 = no overlap; 5 m cells)", "", "| pair | absolute | relative x and y | relative x only |", "| --- | ---: | ---: | ---: |"]
    for p in s["pair_overlap"]:
        L.append(f"| {p['pair']} | {p['abs']} | {p['rel_xy']} | {p['rel_x']} |")
    d = s["team_centre_diagnostic"]
    L += ["", "## Team-centre diagnostic (never used by the model)", ""]
    L += [f"Rough centre vs true centre: median error {d['median_error_m']} m (90 % of the time under {d['p90_error_m']} m); along the pitch only {d['median_error_x_m']} m; test part {d['median_error_test_part_m']} m. "
          f"On average {d['mean_points_in_picture']} points in the picture, {d['mean_outfield_on_screen']} of them on screen.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="reid V3: tune on validation, compare with V2 on the test part")
    parser.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--plots-dir", default=str(PLOTS_DIR))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    run_ = run(Path(args.export_dir))
    summary = summarise(run_)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "v3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "v3_tables.md").write_text(tables_markdown(summary), encoding="utf-8")
    rows = run_.tuning["rows"]
    with open(out / "v3_tuning_grid.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out / 'v3_summary.json'}, {out / 'v3_tables.md'}, {out / 'v3_tuning_grid.csv'}")
    if not args.no_plots:
        from .plots import make_all

        for path in make_all(run_, summary, Path(args.plots_dir)):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

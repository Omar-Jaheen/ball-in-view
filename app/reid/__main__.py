"""Command line for the re-ID module.

    python -m app.reid build      --matches 3812 3813 3814 [--leak-check]
    python -m app.reid baselines  --matches 3812 3813 3814
    python -m app.reid kalman     --matches 3812 3813 3814   (baselines + Kalman/Hungarian)
    python -m app.reid model      --matches 3812 3813 3814 [--leak-check]   (+ XGBoost pair classifier)
    python -m app.reid chained    --matches 3812 3813 3814   (true history vs. chained, all methods)
    python -m app.reid report     --matches 3812 3813 3814   (reports/summary.md + charts)
    python -m app.reid improve    --step abstain|swap|anchor|combined|offline   (Stage 7, see improve.py)
    python -m app.reid overlay    --match 3812   (re-ID overlay for the web app, see overlay.py)
    python -m app.reid errors     --plan lomo3|cv12   (Phase 2, Stage 8 error analysis, see errors.py)
    python -m app.reid phase2-report                  (reports/phase2.md)
    python -m app.reid ranking    --outer 0-4 | --combine   (Phase 2, Stage 9a, see ranking.py)
    python -m app.reid ranking-ext --outer 0-4 | --combine  (Phase 2, Stage 9a-ext, see ranking_ext.py)
    python -m app.reid compare-features --check | --outer 0-4 | --combine  (Phase 2, Stage 9b, compare_features.py)
    python -m app.reid retune-reach --outer 0-4 | --combine  (Phase 2, Stage 9b-1 retune, retune_reach.py)
    python -m app.reid compare-models --pilot | --model M --outer 0-4 | --combine  (Phase 2, Stage 10)
    python -m app.reid noise-check --prep I | --clean K | --ablate K | --train I --outer K | --combine  (Stage 10b)
    python -m app.reid final-test --rehearse | --train | --final-test | --combine  (Phase 2, Stage 11, final_test.py)
    python -m app.reid final-report [--no-pdf]       (Stage 12: reports/final_report.md/.pdf, final_report.py)
    python -m app.reid locked3                       (Phase 3: write the new locked-set manifest, locked3.py)
    python -m app.reid chained-final ...             (Phase 3, Stage 13, chained_final.py)
    python -m app.reid checker ...                   (Phase 3, Stage 14, stage14.py / checker.py)
    python -m app.reid new14b                        (Phase 3, Stage 14b: write the new-match manifest, new14b.py)
    python -m app.reid confirm14b ...                (Phase 3, Stage 14b: C1 confirmation test, stage14b.py)
    python -m app.reid lineup15 ...                  (Phase 3, Stage 15: line-up roles, stage15.py)
    python -m app.reid new15b                        (Phase 3, Stage 15b: write the new-match manifest, new15b.py)
    python -m app.reid confirm15b ...                (Phase 3, Stage 15b: (b) confirmation test, stage15b.py)
    python -m app.reid defer16 ...                   (Phase 3, Stage 16: deferred decisions, stage16.py)
    python -m app.reid errors16 ...                  (Phase 3: error breakdown of the (b) baseline, errors16.py)
    python -m app.reid steady17 ...                  (Phase 3, Stage 17: steadier re-anchoring, stage17.py)
    python -m app.reid final19 ...                   (Phase 3, Stage 19: final locked test, run once, stage19.py)
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from app.reid import entries as entries_module
from app.reid.baselines import BASELINES
from app.reid.data import load_match
from app.reid.entries import build_entries
from app.reid.evaluate import accuracy_table, bucket_table, group_table, leave_one_match_out
from app.reid.kalman import GRID, KalmanMethod, KalmanParams
from app.reid.model import ModelMethod


def _build_all(args) -> tuple[list, dict]:
    builts, pitches = [], {}
    for match_id in args.matches:
        started = time.perf_counter()
        match = load_match(match_id, args.export_dir, args.data_dir)
        builts.append(build_entries(match))
        pitches[match.match_id] = match.pitch
        print(f"built match {match_id} in {time.perf_counter() - started:.1f} s")
    return builts, pitches


def print_kalman_params(method: KalmanMethod) -> None:
    print(f"\nKalman parameters tuned per fold (grid: q={GRID['q']}, tau={GRID['tau']}, r={GRID['r']}; "
          f"{len(method.grid)} combinations, chosen by re-entry top-1 on the training matches)")
    rows = []
    for test_match, info in method.chosen.items():
        p = info["params"]
        rows.append({"test match": test_match, "trained on": " + ".join(map(str, info["train_matches"])),
                     "q (m²/s³)": p["q"], "tau (s)": p["tau"], "r (m)": p["r"], "train top-1 %": info["train_top1"]})
    print(pd.DataFrame(rows).to_string(index=False))


def print_importances(method: ModelMethod, label: str, top: int = 10) -> None:
    mean = method.mean_importance()
    if mean.empty:
        print("\nFeature importances: not available for this backend.")
        return
    per_fold = pd.concat(method.importance, axis=1)
    table = pd.DataFrame({"mean gain share %": (100 * mean).round(1)})
    for fold in per_fold.columns:
        table[f"test {fold} %"] = (100 * per_fold[fold].reindex(mean.index)).round(1)
    print(f"\nTop {top} feature importances, {label} ({len(method.columns)} features; XGBoost gain, mean of 3 folds)")
    print(table.head(top).to_string())


def print_chained(builts: list, methods: dict, true_scores: pd.DataFrame) -> int:
    from app.reid.chained import chained_leave_one_match_out, comparison_tables

    started = time.perf_counter()
    chained_scores = chained_leave_one_match_out(builts, methods)
    print(f"chained replay in {time.perf_counter() - started:.1f} s")
    tables = comparison_tables(true_scores, chained_scores, "re_entry")
    subs = comparison_tables(true_scores, chained_scores, "sub_first")
    with pd.option_context("display.width", 240, "display.max_columns", 40):
        print("\nRe-entries: top-1 / top-3 (%), true history vs. chained")
        print(tables["overall"].to_string())
        print("\nRe-entries: top-1 (%) by time out of view, true vs. chained")
        print(tables["buckets"].to_string())
        print("\nRe-entries: top-1 (%) alone vs. with team-mates, true vs. chained")
        print(tables["together"].to_string())
        print("\nChained: how errors carry forward")
        print(tables["propagation"].to_string())
        print("\nChained: re-entry top-1 (%) by match minute (play time)")
        print(tables["by_minute"].to_string())
        print("\nSubstitutes' first appearance: true vs. chained")
        print(subs["overall"].to_string())
    return 0


def print_results(scores: pd.DataFrame) -> None:
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print("\nRe-entries: accuracy (%) per test match and pooled")
        print(accuracy_table(scores, "re_entry").to_string())
        print("\nRe-entries: top-1 (%) by time out of view (pooled)")
        print(bucket_table(scores, "re_entry", "top1").to_string())
        print("\nRe-entries: top-3 (%) by time out of view (pooled)")
        print(bucket_table(scores, "re_entry", "top3").to_string())
        print("\nRe-entries: accuracy (%) entering alone vs. with team-mates (pooled)")
        print(group_table(scores, "re_entry").to_string())
        print("\nSubstitutes' first appearance (scored apart)")
        print(accuracy_table(scores, "sub_first").to_string())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid", description="Player re-ID on camera re-entry.")
    if argv is None:
        import sys

        argv = sys.argv[1:]
    if argv and argv[0] == "improve":                 # Stage 7 has its own options
        from app.reid.improve import main as improve_main

        return improve_main(argv[1:])
    if argv and argv[0] == "overlay":                 # web app overlay has its own options
        from app.reid.overlay import main as overlay_main

        return overlay_main(argv[1:])
    if argv and argv[0] == "errors":                  # Phase 2, Stage 8
        from app.reid.errors import main as errors_main

        return errors_main(argv[1:])
    if argv and argv[0] == "locked3":                 # Phase 3: new locked set
        from app.reid.locked3 import main as locked3_main

        return locked3_main(argv[1:])
    if argv and argv[0] == "lineup15":                # Phase 3, Stage 15: line-up roles
        from app.reid.stage15 import main as lineup15_main

        return lineup15_main(argv[1:])
    if argv and argv[0] == "confirm14b":              # Phase 3, Stage 14b: confirmation test
        from app.reid.stage14b import main as stage14b_main

        return stage14b_main(argv[1:])
    if argv and argv[0] == "defer16":                 # Phase 3, Stage 16: deferred decisions
        from app.reid.stage16 import main as stage16_main

        return stage16_main(argv[1:])
    if argv and argv[0] == "steady17":                # Phase 3, Stage 17: steadier re-anchoring
        from app.reid.stage17 import main as stage17_main

        return stage17_main(argv[1:])
    if argv and argv[0] == "final19":                 # Phase 3, Stage 19: final locked test (run once)
        from app.reid.stage19 import main as stage19_main

        return stage19_main(argv[1:])
    if argv and argv[0] == "errors16":                # Phase 3: read-only error breakdown of the Stage 16 baseline
        from app.reid.errors16 import main as errors16_main

        return errors16_main(argv[1:])
    if argv and argv[0] == "new15b":                  # Phase 3, Stage 15b: new matches
        from app.reid.new15b import main as new15b_main

        return new15b_main(argv[1:])
    if argv and argv[0] == "confirm15b":              # Phase 3, Stage 15b: confirmation test
        from app.reid.stage15b import main as stage15b_main

        return stage15b_main(argv[1:])
    if argv and argv[0] == "new14b":                  # Phase 3, Stage 14b: new matches
        from app.reid.new14b import main as new14b_main

        return new14b_main(argv[1:])
    if argv and argv[0] == "checker":                 # Phase 3, Stage 14
        from app.reid.stage14 import main as stage14_main

        return stage14_main(argv[1:])
    if argv and argv[0] == "chained-final":           # Phase 3, Stage 13
        from app.reid.chained_final import main as chained_final_main

        return chained_final_main(argv[1:])
    if argv and argv[0] == "final-report":            # Phase 2, Stage 12
        from app.reid.final_report import main as final_report_main

        return final_report_main(argv[1:])
    if argv and argv[0] == "final-test":              # Phase 2, Stage 11
        from app.reid.final_test import main as final_main

        return final_main(argv[1:])
    if argv and argv[0] == "noise-check":             # Phase 2, Stage 10b
        from app.reid.noise_check import main as noise_main

        return noise_main(argv[1:])
    if argv and argv[0] == "compare-models":          # Phase 2, Stage 10
        from app.reid.compare_models import main as compare_models_main

        return compare_models_main(argv[1:])
    if argv and argv[0] == "retune-reach":            # Phase 2, Stage 9b-1 confirming retune
        from app.reid.retune_reach import main as retune_main

        return retune_main(argv[1:])
    if argv and argv[0] == "compare-features":        # Phase 2, Stage 9b
        from app.reid.compare_features import main as compare_main

        return compare_main(argv[1:])
    if argv and argv[0] == "ranking-ext":             # Phase 2, Stage 9a-ext
        from app.reid.ranking_ext import main as ranking_ext_main

        return ranking_ext_main(argv[1:])
    if argv and argv[0] == "ranking":                 # Phase 2, Stage 9a
        from app.reid.ranking import main as ranking_main

        return ranking_main(argv[1:])
    if argv and argv[0] == "phase2-report":
        from app.reid.phase2_report import main as phase2_main

        return phase2_main(argv[1:])
    parser.add_argument("command", choices=["build", "baselines", "kalman", "model", "chained", "report", "improve"])
    parser.add_argument("--matches", nargs="+", default=["3812", "3813", "3814"])
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    parser.add_argument("--leak-check", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "report":
        from app.reid.report import run

        run(args.matches, args.export_dir, args.data_dir)
        return 0
    if args.command == "build":
        extra = ["--leak-check"] if args.leak_check else []
        for option in ("export_dir", "data_dir"):
            if getattr(args, option):
                extra += [f"--{option.replace('_', '-')}", getattr(args, option)]
        return entries_module.main(["--matches", *args.matches, *extra])

    builts, pitches = _build_all(args)
    methods = dict(BASELINES)
    kalman = None
    models = {}
    if args.command in ("kalman", "model", "chained"):
        kalman = KalmanMethod(pitches)
        methods["kalman+hungarian"] = kalman
        if args.command == "kalman":
            methods["kalman (no hungarian)"] = kalman.without_hungarian()
    if args.command in ("model", "chained"):
        models = {"AI only": ModelMethod(None, "ai_only"), "Hybrid": ModelMethod(kalman, "hybrid")}
        methods["AI only (model+hungarian)"] = models["AI only"]
        methods["Hybrid (model+kalman feats+hungarian)"] = models["Hybrid"]
    started = time.perf_counter()
    scores = leave_one_match_out(builts, methods)
    print(f"evaluated in {time.perf_counter() - started:.1f} s")
    if args.command == "chained":
        return print_chained(builts, methods, scores)
    print_results(scores)
    if kalman is not None:
        print_kalman_params(kalman)
    for label, model in models.items():
        print_importances(model, label)
    if models:
        print(f"model backend: {next(iter(models['Hybrid'].fitted.values()))[1]}")
        if args.leak_check:
            from app.reid.features import feature_leak_check

            print("\nFeature leak check (every off-camera x/y blanked; features must be identical)")
            for match_id in args.matches:
                params = KalmanParams(**kalman.chosen[int(match_id)]["params"])
                print(feature_leak_check(load_match(match_id, args.export_dir, args.data_dir), params))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

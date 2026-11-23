"""Command line for the re-ID module.

    python -m app.reid build      --matches 3812 3813 3814 [--leak-check]
    python -m app.reid baselines  --matches 3812 3813 3814
    python -m app.reid kalman     --matches 3812 3813 3814   (baselines + Kalman/Hungarian)

Later stages add model, report and all.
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
from app.reid.kalman import GRID, KalmanMethod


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
    parser.add_argument("command", choices=["build", "baselines", "kalman"])
    parser.add_argument("--matches", nargs="+", default=["3812", "3813", "3814"])
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    parser.add_argument("--leak-check", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "build":
        extra = ["--leak-check"] if args.leak_check else []
        for option in ("export_dir", "data_dir"):
            if getattr(args, option):
                extra += [f"--{option.replace('_', '-')}", getattr(args, option)]
        return entries_module.main(["--matches", *args.matches, *extra])

    builts, pitches = _build_all(args)
    methods = dict(BASELINES)
    kalman = None
    if args.command == "kalman":
        kalman = KalmanMethod(pitches)
        methods["kalman+hungarian"] = kalman
        methods["kalman (no hungarian)"] = kalman.without_hungarian()
    started = time.perf_counter()
    scores = leave_one_match_out(builts, methods)
    print(f"evaluated in {time.perf_counter() - started:.1f} s")
    print_results(scores)
    if kalman is not None:
        print_kalman_params(kalman)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

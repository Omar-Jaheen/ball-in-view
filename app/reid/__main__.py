"""Command line for the re-ID module.

    python -m app.reid build      --matches 3812 3813 3814 [--leak-check]
    python -m app.reid baselines  --matches 3812 3813 3814

Later stages add kalman, model, report and all.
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


def _build_all(args) -> list:
    builts = []
    for match_id in args.matches:
        started = time.perf_counter()
        builts.append(build_entries(load_match(match_id, args.export_dir, args.data_dir)))
        print(f"built match {match_id} in {time.perf_counter() - started:.1f} s")
    return builts


def print_results(scores: pd.DataFrame) -> None:
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print("\nRe-entries: accuracy (%) per test match and pooled")
        print(accuracy_table(scores, "re_entry").to_string())
        print("\nRe-entries: top-1 (%) by time out of view (pooled)")
        print(bucket_table(scores, "re_entry", "top1").to_string())
        print("\nRe-entries: top-3 (%) by time out of view (pooled)")
        print(bucket_table(scores, "re_entry", "top3").to_string())
        print("\nRe-entries: top-1 (%) entering alone vs. with team-mates (pooled)")
        print(group_table(scores, "re_entry").to_string())
        print("\nSubstitutes' first appearance (scored apart)")
        print(accuracy_table(scores, "sub_first").to_string())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid", description="Player re-ID on camera re-entry.")
    parser.add_argument("command", choices=["build", "baselines"])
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

    builts = _build_all(args)
    scores = leave_one_match_out(builts, BASELINES)
    print_results(scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

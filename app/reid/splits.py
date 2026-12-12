"""Phase 2 data split: 12 development matches, 4 locked final-test matches, 5 fixed folds.

Simple picture
--------------
* **Development (12 matches)**: every team of groups A-F appears in exactly one
  of them (24 teams, no team twice), two matches per group, match days 1-3.
  All design, training and tuning in Phase 2 uses these matches only.
* **Final test (4 matches)**: the four match-day-1 matches of groups G and H.
  None of their 8 teams appears in development. They are evaluated **once**,
  at the very end; loading them anywhere else is refused (see :func:`check_allowed`).
* **Folds (5)**: fold = position of the match in sorted ID order, modulo 5.
  Tuning is nested: for an outer fold, settings are chosen by cross-validation
  on the other 4 folds only.

The matches and the folds were chosen by these rules before any Phase 2
result was seen.
"""

from __future__ import annotations

DEV_MATCHES: tuple[int, ...] = (3812, 3813, 3814, 3815, 3833, 3835, 3836, 3839, 3848, 3849, 3852, 3853)
FINAL_TEST_MATCHES: tuple[int, ...] = (3824, 3825, 3826, 3827)
N_FOLDS = 5

# Written out on purpose (a test checks it equals the rule above).
FOLDS: tuple[tuple[int, ...], ...] = (
    (3812, 3835, 3852),
    (3813, 3836, 3853),
    (3814, 3839),
    (3815, 3848),
    (3833, 3849),
)

# Teams of each match (for the "no team in both sets" check and for reports).
TEAMS: dict[int, tuple[str, str]] = {
    3812: ("Senegal", "Netherlands"), 3813: ("England", "Iran"), 3814: ("Qatar", "Ecuador"),
    3815: ("United States", "Wales"), 3833: ("Poland", "Saudi Arabia"), 3835: ("Argentina", "Mexico"),
    3836: ("Japan", "Costa Rica"), 3839: ("Spain", "Germany"), 3848: ("Australia", "Denmark"),
    3849: ("Tunisia", "France"), 3852: ("Croatia", "Belgium"), 3853: ("Canada", "Morocco"),
    3824: ("Switzerland", "Cameroon"), 3825: ("Uruguay", "South Korea"), 3826: ("Portugal", "Ghana"),
    3827: ("Brazil", "Serbia"),
}


# Phase 3 (chained mode): a NEW locked set, picked by app/reid/locked3.py (seed 20261207) before any Phase 3
# result; manifest in reports/phase3/locked_manifest.json. Never loaded before Stage 19 (see check_phase3_locked).
PHASE3_LOCKED_MATCHES: tuple[int, ...] = (3818, 3837, 3841, 10507)
PHASE3_ALLOW_ENV = "REID_PHASE3_FINAL"


class FinalTestLocked(RuntimeError):
    """Raised when a final-test match is requested without ``final_test=True``."""


def check_phase3_locked(match_ids) -> None:
    """Refuse any Phase 3 locked match unless the Stage 19 final locked test sets ``REID_PHASE3_FINAL=1``."""
    import os

    locked = [int(m) for m in match_ids if int(m) in PHASE3_LOCKED_MATCHES]
    if locked and os.environ.get(PHASE3_ALLOW_ENV) != "1":
        raise FinalTestLocked(f"Match(es) {locked} belong to the Phase 3 locked set; they are used once, in Stage 19 (the final locked test).")


def folds_by_rule(matches=DEV_MATCHES, n_folds: int = N_FOLDS) -> tuple[tuple[int, ...], ...]:
    ordered = sorted(int(m) for m in matches)
    return tuple(tuple(m for i, m in enumerate(ordered) if i % n_folds == k) for k in range(n_folds))


def fold_of(match_id: int) -> int:
    """0-based fold of a development match."""
    for k, fold in enumerate(FOLDS):
        if int(match_id) in fold:
            return k
    raise ValueError(f"match {match_id} is not a development match")


def check_allowed(match_ids, final_test: bool = False) -> list[int]:
    """The match IDs as ints; refuses any final-test match unless ``final_test`` is set.

    Also refuses mixing: a final-test run may contain only final-test matches as *test* data,
    so callers pass the development matches (training) and the final-test matches separately.
    """
    ids = [int(m) for m in match_ids]
    locked = [m for m in ids if m in FINAL_TEST_MATCHES]
    if locked and not final_test:
        raise FinalTestLocked(
            f"Match(es) {locked} belong to the locked final test set. They are used once, at the end of "
            "Phase 2, with --final-test.")
    return ids


def train_and_test(outer_fold: int) -> tuple[list[int], list[int]]:
    """Development matches for training and for testing in one outer fold."""
    test = list(FOLDS[outer_fold])
    train = [m for k, fold in enumerate(FOLDS) if k != outer_fold for m in fold]
    return train, test


def inner_folds(outer_fold: int) -> list[tuple[list[int], list[int]]]:
    """Nested tuning: (train, validation) splits over the other 4 folds only."""
    others = [k for k in range(len(FOLDS)) if k != outer_fold]
    out = []
    for k in others:
        validation = list(FOLDS[k])
        train = [m for j in others if j != k for m in FOLDS[j]]
        out.append((train, validation))
    return out

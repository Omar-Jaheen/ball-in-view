"""Stage 2: entry events, candidate sets and the in-camera history.

Simple picture
--------------
1. **Substitution cut-off.** From a substitution's ``sub_frame`` on, the
   replaced player is off the pitch: his rows from that frame are dropped. So
   the ~1 s overlap in the tracking data never creates fake entries, and one
   real ID is never held by two players at once.
2. **Entries.** An entry is a row where the player was out of view (0) in the
   previous frame and is in view (1) now, in the same period. Unknown (-1) in
   the previous frame is never an entry, nor is the first frame of a period.

   * ``re_entry``  - entry where ``app_player_id`` changes: the main target.
   * ``sub_first`` - a substitute's first time in view (his first 0->1, or his
     first frame if he appears already in view). Predicted, scored apart.
   * ``first_entry`` - a starter's first-ever entry: keeps his ID, not predicted.
3. **Candidates** for an entry at frame f: the team's real IDs (held by someone
   at f-1 or f) minus those whose player was in view at f-1. Entering players
   are therefore included, players already in view are not.

   For a **substitute's first appearance only**, we also add any same-team
   real ID whose player's *raw* tracking (before the cut-off) ends within
   +-2 s of f, even if he was in view. In the data the leaving player is still
   tracked ~1 s after the substitute appears, so this means waiting up to 2 s
   to see who walks off (``decision_delay_s``). It uses tracking only, never
   the SUB events (the cut-off rows are not used here, because the cut-off
   itself comes from the events).
4. **InCameraHistory** stores ONLY rows with ``in_synthetic_cam == 1``. All
   positions used later come from here, so off-camera x/y can never leak in.

Command line::

    python -m app.reid.entries --matches 3812 3813 3814 --leak-check
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.reid.data import MatchData, check_real_ids, load_match

ENTRY_WINDOW = 5                     # frames used for the entering player's position/velocity
SUB_DEPARTURE_WINDOW_S = 2.0         # sub first appearance: also allow players leaving within +-2 s
PREDICTED_KINDS = ("re_entry", "sub_first")
TIME_BUCKETS = [(0.0, 1.0, "<1 s"), (1.0, 5.0, "1-5 s"), (5.0, 30.0, "5-30 s"), (30.0, np.inf, "30 s+")]


# --------------------------------------------------------------------------- #
# 1. Substitution cut-off.
# --------------------------------------------------------------------------- #


def apply_substitution_cutoff(players: pd.DataFrame, substitutions: pd.DataFrame) -> pd.DataFrame:
    """Drop the replaced player's rows from ``sub_frame`` onward."""
    if substitutions is None or substitutions.empty:
        return players
    cutoff = substitutions.set_index("off_slot").sub_frame
    limit = players.player_slot.map(cutoff)
    keep = limit.isna() | (players.frame_index < limit)
    return players[keep.to_numpy()].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Play clock: seconds of play, with the half-time break removed.
# --------------------------------------------------------------------------- #


def play_clock(frames: pd.DataFrame) -> pd.Series:
    """Seconds since kick-off per frame_index, counting no time across a period change.

    Repeated timestamps add 0 s; the step into a new period counts as one
    normal frame step (the median step of the match).
    """
    frames = frames.sort_values("frame_index")
    time_s = frames.time_ms.to_numpy(dtype=np.float64) / 1000.0
    period = frames.period.to_numpy()
    step = np.diff(time_s, prepend=time_s[0])
    positive = step[step > 0]
    normal = float(np.median(positive)) if positive.size else 1 / 29.97
    new_period = np.r_[False, period[1:] != period[:-1]]
    step = np.where(new_period, normal, np.clip(step, 0.0, None))
    step[0] = 0.0
    return pd.Series(np.cumsum(step), index=frames.frame_index.to_numpy(), name="play_time_s")


def align_to_period(x, y, from_period, to_period):
    """Teams switch ends every period: mirror (x, y) -> (-x, -y) when the periods differ by an odd number."""
    flip = (np.asarray(to_period) - np.asarray(from_period)) % 2 == 1
    sign = np.where(flip, -1.0, 1.0)
    return np.asarray(x, dtype=np.float64) * sign, np.asarray(y, dtype=np.float64) * sign


def time_bucket(seconds: float) -> str:
    for low, high, label in TIME_BUCKETS:
        if low <= seconds < high:
            return label
    return "unknown"


# --------------------------------------------------------------------------- #
# 4. In-camera history (built before the entries, which use it for "last seen").
# --------------------------------------------------------------------------- #


class InCameraHistory:
    """Positions the camera actually saw: only rows with ``in_synthetic_cam == 1``.

    Look-ups are by real ID (``recent``, ``last_seen``) for candidates and by
    slot (``entry_window``) for the entering player.
    """

    COLUMNS = ("frame_index", "period", "play_time_s", "real_id", "player_slot", "x", "y")

    def __init__(self, players: pd.DataFrame, clock: pd.Series):
        seen = players[players.in_synthetic_cam == 1]
        table = pd.DataFrame(
            {
                "frame_index": seen.frame_index.to_numpy(np.int64),
                "period": seen.period.to_numpy(np.int64),
                "play_time_s": clock.reindex(seen.frame_index.to_numpy()).to_numpy(np.float64),
                "real_id": seen.real_id.to_numpy(np.int64),
                "player_slot": seen.player_slot.to_numpy(np.int64),
                "x": seen.x.to_numpy(np.float64),
                "y": seen.y.to_numpy(np.float64),
            }
        )
        self.by_real_id = self._index(table, "real_id")
        self.by_slot = self._index(table, "player_slot")
        self.n_rows = len(table)

    @staticmethod
    def _index(table: pd.DataFrame, key: str) -> dict[int, dict[str, np.ndarray]]:
        out = {}
        for value, group in table.sort_values([key, "frame_index"]).groupby(key):
            out[int(value)] = {col: group[col].to_numpy() for col in InCameraHistory.COLUMNS}
        return out

    @staticmethod
    def _slice(arrays: dict[str, np.ndarray] | None, start: int, stop: int) -> dict[str, np.ndarray]:
        if arrays is None:
            return {col: np.empty(0) for col in InCameraHistory.COLUMNS}
        return {col: values[start:stop] for col, values in arrays.items()}

    def recent(self, real_id: int, before_frame: int, n: int = ENTRY_WINDOW) -> dict[str, np.ndarray]:
        """The last ``n`` in-camera rows of ``real_id`` strictly before ``before_frame``."""
        arrays = self.by_real_id.get(int(real_id))
        if arrays is None:
            return self._slice(None, 0, 0)
        stop = int(np.searchsorted(arrays["frame_index"], before_frame, side="left"))
        return self._slice(arrays, max(0, stop - n), stop)

    def last_seen(self, real_id: int, before_frame: int) -> dict[str, float] | None:
        rows = self.recent(real_id, before_frame, n=1)
        if rows["frame_index"].size == 0:
            return None
        return {col: rows[col][0].item() for col in self.COLUMNS}

    def entry_window(self, slot: int, frame: int, window: int = ENTRY_WINDOW) -> dict[str, np.ndarray]:
        """The entering player's in-camera rows in ``[frame, frame + window)``.

        Stops at the first frame he is out of view again, so the window only
        ever covers this one display ID (this one stay in the camera).
        """
        arrays = self.by_slot.get(int(slot))
        if arrays is None:
            return self._slice(None, 0, 0)
        frames = arrays["frame_index"]
        start = int(np.searchsorted(frames, frame, side="left"))
        stop = int(np.searchsorted(frames, frame + window, side="left"))
        if stop > start:
            consecutive = frames[start:stop] == frame + np.arange(stop - start)
            stop = start + int(np.argmin(consecutive)) if not consecutive.all() else stop
        return self._slice(arrays, start, stop)

    def role_mean(self, real_id: int, before_frame: int) -> tuple[float, float, int]:
        """Average in-camera position of ``real_id`` before ``before_frame``, mirrored to odd periods.

        Returns (x, y, number of observations); (nan, nan, 0) if never seen.
        """
        if not hasattr(self, "_role_cumsum"):
            self._role_cumsum = {}
            for key, arrays in self.by_real_id.items():
                sign = np.where(arrays["period"] % 2 == 1, 1.0, -1.0)
                self._role_cumsum[key] = (np.cumsum(arrays["x"] * sign), np.cumsum(arrays["y"] * sign))
        arrays = self.by_real_id.get(int(real_id))
        if arrays is None:
            return np.nan, np.nan, 0
        count = int(np.searchsorted(arrays["frame_index"], before_frame, side="left"))
        if count == 0:
            return np.nan, np.nan, 0
        sx, sy = self._role_cumsum[int(real_id)]
        return float(sx[count - 1] / count), float(sy[count - 1] / count), count

    def arrays(self) -> dict[str, np.ndarray]:
        """Everything, concatenated by real ID (for checks and the leak test)."""
        keys = sorted(self.by_real_id)
        return {col: np.concatenate([self.by_real_id[k][col] for k in keys]) if keys else np.empty(0)
                for col in self.COLUMNS}


# --------------------------------------------------------------------------- #
# 2. Entries.
# --------------------------------------------------------------------------- #


def find_entries(players: pd.DataFrame, starters: set[int]) -> pd.DataFrame:
    """Rows that are entries, with their kind. ``players`` must be sorted by (slot, frame)."""
    p = players
    same_slot = p.player_slot.eq(p.player_slot.shift())
    prev_cam = p.in_synthetic_cam.shift().where(same_slot)
    prev_period = p.period.shift().where(same_slot)
    prev_id = p.app_player_id.shift().where(same_slot)
    prev_frame = p.frame_index.shift().where(same_slot)

    transition = (
        same_slot & (prev_frame == p.frame_index - 1) & (prev_cam == 0)
        & (p.in_synthetic_cam == 1) & (prev_period == p.period)
    )
    id_change = prev_id.notna() & (p.app_player_id != prev_id)
    is_starter = p.player_slot.isin(starters)

    # A substitute's first time in view: his first in-camera row, however he got there.
    in_view = p.in_synthetic_cam == 1
    first_in_view = in_view & ~in_view.groupby(p.player_slot).shift(fill_value=False).groupby(p.player_slot).cummax()
    sub_first = first_in_view & ~is_starter

    kind = pd.Series(pd.NA, index=p.index, dtype="string")
    kind[transition & id_change & ~sub_first] = "re_entry"
    kind[transition & ~id_change & is_starter] = "first_entry"
    kind[sub_first] = "sub_first"
    entries = p.loc[kind.notna(), ["frame_index", "period", "team", "player_slot", "app_player_id", "real_id"]].copy()
    entries["kind"] = kind[kind.notna()].astype(str)
    return entries.rename(columns={"real_id": "true_real_id"})


def candidate_sets(players: pd.DataFrame, entries: pd.DataFrame) -> pd.Series:
    """For each entry: the team's real IDs (present at f-1 or f) not in view at f-1."""
    frames = np.unique(np.r_[entries.frame_index.to_numpy(), entries.frame_index.to_numpy() - 1])
    near = players[players.frame_index.isin(frames)]
    present: dict[tuple[int, str], set[int]] = {}
    in_view: dict[tuple[int, str], set[int]] = {}
    for (frame, team), group in near.groupby(["frame_index", "team"], observed=True):
        present[(int(frame), str(team))] = set(group.real_id.astype(int))
        in_view[(int(frame), str(team))] = set(group.real_id[group.in_synthetic_cam == 1].astype(int))
    result = []
    for frame, team in zip(entries.frame_index.astype(int), entries.team.astype(str)):
        ids = present.get((frame - 1, team), set()) | present.get((frame, team), set())
        result.append(tuple(sorted(ids - in_view.get((frame - 1, team), set()))))
    return pd.Series(result, index=entries.index, name="candidates")


def sub_departure_candidates(
    raw_players: pd.DataFrame,
    entries: pd.DataFrame,
    clock: pd.Series,
    window_s: float = SUB_DEPARTURE_WINDOW_S,
) -> tuple[pd.Series, pd.Series]:
    """Extra candidates for sub first appearances: same-team players whose raw tracking ends within +-window_s.

    ``raw_players`` are the rows BEFORE the substitution cut-off. A player still
    listed in the last frame of the match has not "left". Returns the added real
    IDs per entry and how long after the entry the latest one left (the wait).
    """
    last_frame_of_match = int(raw_players.frame_index.max())
    ends = raw_players.groupby("player_slot", observed=True).agg(
        last_frame=("frame_index", "max"), team=("team", "first"), real_id=("real_id", "first")
    )
    ends = ends[ends.last_frame < last_frame_of_match]
    ends["end_time_s"] = clock.reindex(ends.last_frame.to_numpy()).to_numpy()
    added, delay = [], []
    for row in entries.itertuples():
        if row.kind != "sub_first":
            added.append(())
            delay.append(0.0)
            continue
        now = clock.at[row.frame_index]
        near = ends[
            (ends.team.astype(str) == str(row.team))
            & (ends.index != row.player_slot)
            & ((ends.end_time_s - now).abs() <= window_s)
        ]
        added.append(tuple(sorted(int(v) for v in near.real_id)))
        delay.append(float(max(0.0, (near.end_time_s - now).max())) if len(near) else 0.0)
    return pd.Series(added, index=entries.index), pd.Series(delay, index=entries.index)


@dataclass
class MatchEntries:
    match_id: int
    entries: pd.DataFrame          # all entries (predicted and not), one row each
    history: InCameraHistory
    players: pd.DataFrame          # after the substitution cut-off
    clock: pd.Series
    frames: pd.DataFrame | None = None     # ball and camera triangle per frame (allowed inputs)
    pitch: dict | None = None
    raw_slot_end: pd.Series | None = None  # last raw tracking frame per slot (before the cut-off)


def build_entries(match: MatchData) -> MatchEntries:
    players = apply_substitution_cutoff(match.players, match.substitutions)
    players = players.sort_values(["player_slot", "frame_index"]).reset_index(drop=True)
    clock = play_clock(match.frames)
    history = InCameraHistory(players, clock)
    starters = set(match.slots.slot[match.slots.starter].astype(int))
    entries = find_entries(players, starters)
    entries = entries.sort_values(["frame_index", "team", "player_slot"]).reset_index(drop=True)
    entries.insert(0, "match_id", match.match_id)
    entries["play_time_s"] = clock.reindex(entries.frame_index.to_numpy()).to_numpy()

    last_frame, time_out = [], []
    for frame, real_id, now in zip(entries.frame_index, entries.true_real_id, entries.play_time_s):
        seen = history.last_seen(int(real_id), int(frame))
        last_frame.append(seen["frame_index"] if seen else pd.NA)
        time_out.append(now - seen["play_time_s"] if seen else np.nan)
    entries["last_seen_frame"] = pd.array(last_frame, dtype="Int64")
    entries["time_out_s"] = time_out
    entries["time_bucket"] = [time_bucket(t) if np.isfinite(t) else "never seen" for t in entries.time_out_s]

    predicted = entries.kind.isin(PREDICTED_KINDS)
    entries["predicted"] = predicted
    groups = entries[predicted].groupby(["frame_index", "team"], observed=True, sort=True).ngroup()
    entries["group_id"] = pd.array([pd.NA] * len(entries), dtype="Int64")
    entries.loc[predicted, "group_id"] = groups.to_numpy()
    sizes = entries[predicted].groupby("group_id").size()
    entries["group_size"] = entries.group_id.map(sizes).astype("Int64")

    base = candidate_sets(players, entries)
    departed, delay = sub_departure_candidates(match.players, entries, clock)
    entries["candidates"] = [tuple(sorted(set(b) | set(d))) for b, d in zip(base, departed)]
    entries["candidates_added_by_departure"] = [tuple(sorted(set(d) - set(b))) for b, d in zip(base, departed)]
    entries["decision_delay_s"] = delay
    entries["n_candidates"] = entries.candidates.map(len)
    entries["true_in_candidates"] = [
        int(real_id) in candidates for real_id, candidates in zip(entries.true_real_id, entries.candidates)
    ]
    raw_end = match.players.groupby("player_slot", observed=True).frame_index.max()
    return MatchEntries(match.match_id, entries, history, players, clock, match.frames, match.pitch, raw_end)


# --------------------------------------------------------------------------- #
# Summary and leak check.
# --------------------------------------------------------------------------- #


def summarize(built: MatchEntries) -> dict:
    e = built.entries
    re_entries = e[e.kind == "re_entry"]
    buckets = re_entries.time_bucket.value_counts()
    groups = re_entries.groupby("group_id").size() if not re_entries.empty else pd.Series(dtype=int)
    all_groups = e[e.predicted].groupby("group_id").size()
    return {
        "match": built.match_id,
        "re_entry": len(re_entries),
        "sub_first": int((e.kind == "sub_first").sum()),
        "first_entry": int((e.kind == "first_entry").sum()),
        **{bucket: int(buckets.get(bucket, 0)) for _, _, bucket in TIME_BUCKETS},
        "median_out_s": round(float(re_entries.time_out_s.median()), 2),
        "max_out_s": round(float(re_entries.time_out_s.max()), 1),
        "groups_1": int((all_groups == 1).sum()),
        "groups_2plus": int((all_groups > 1).sum()),
        "max_group": int(all_groups.max()) if len(all_groups) else 0,
        "mean_candidates": round(float(re_entries.n_candidates.mean()), 2),
        "re_entry_true_in_candidates_pct": round(100 * float(re_entries.true_in_candidates.mean()), 2),
        "sub_first_true_in_candidates": int(e[e.kind == "sub_first"].true_in_candidates.sum()),
        "sub_first_added_by_departure": int((e[e.kind == "sub_first"].candidates_added_by_departure.map(len) > 0).sum()),
        "sub_first_max_delay_s": round(float(e[e.kind == "sub_first"].decision_delay_s.max()), 2) if (e.kind == "sub_first").any() else 0.0,
        "history_rows": built.history.n_rows,
    }


def blank_off_camera_positions(match: MatchData) -> MatchData:
    """A copy of the match where every x/y outside the camera view is NaN."""
    players = match.players.copy()
    off = players.in_synthetic_cam != 1
    players.loc[off, ["x", "y"]] = np.nan
    return MatchData(match.match_id, players, match.frames, match.slots, match.substitutions, match.pitch, match.warnings)


def leak_check(match: MatchData) -> dict:
    """Build everything twice, once with off-camera x/y removed; the outputs must be identical."""
    original = build_entries(match)
    blanked = build_entries(blank_off_camera_positions(match))
    entries_equal = original.entries.equals(blanked.entries)
    a, b = original.history.arrays(), blanked.history.arrays()
    history_equal = all(np.array_equal(a[col], b[col], equal_nan=True) for col in InCameraHistory.COLUMNS)
    windows_equal = True
    for row in original.entries[original.entries.predicted].itertuples():
        wa = original.history.entry_window(row.player_slot, row.frame_index)
        wb = blanked.history.entry_window(row.player_slot, row.frame_index)
        if not all(np.array_equal(wa[c], wb[c], equal_nan=True) for c in InCameraHistory.COLUMNS):
            windows_equal = False
            break
    off_rows = int((match.players.in_synthetic_cam != 1).sum())
    return {
        "match": match.match_id,
        "off_camera_rows_blanked": off_rows,
        "entries_identical": entries_equal,
        "history_identical": history_equal,
        "entry_windows_identical": windows_equal,
        "history_has_nan_xy": bool(np.isnan(a["x"]).any() or np.isnan(a["y"]).any()),
        "passed": entries_equal and history_equal and windows_equal,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build re-ID entries and candidate sets; print counts.")
    parser.add_argument("--matches", nargs="+", default=["3812", "3813", "3814"])
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    parser.add_argument("--leak-check", action="store_true", help="Also run the off-camera leak test.")
    args = parser.parse_args(argv)
    summaries, leaks = [], []
    for match_id in args.matches:
        match = load_match(match_id, args.export_dir, args.data_dir)
        built = build_entries(match)
        summary = summarize(built)
        trimmed = len(match.players) - len(built.players)
        summary["rows_cut_after_sub"] = trimmed
        summary.update({f"after_cutoff_{k}": v for k, v in check_real_ids(built.players).items()})
        summaries.append(summary)
        if args.leak_check:
            leaks.append(leak_check(match))
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(pd.DataFrame(summaries).set_index("match").T.to_string())
        if leaks:
            print()
            print(pd.DataFrame(leaks).set_index("match").T.to_string())
    return 0 if all(leak["passed"] for leak in leaks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

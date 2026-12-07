"""Stage 1: load one match's export and give every player a real ID.

Real ID = one of the 22 on-pitch positions.

* Starters: ``real_id = initial_app_player_id`` (1-22, assigned by the app at kick-off).
* Substitutes: the ``real_id`` of the player they replaced, valid from the
  substitute's first tracking frame (which equals the SUB event time to within
  one frame in all three matches). Who replaced whom comes from the Event Data
  ``SUB`` events (``playerOffId`` / ``playerOnId``). If a substitute has no
  usable event, the fallback is the same-team player whose tracking ends
  closest to the substitute's first frame; ties are reported as warnings.

A substitute's rows only exist from his first frame, so a slot's real ID is
constant over all of its rows. The substitution events are only used to build
this ground-truth label, never as model input.

Command line (prints the substitution table)::

    python -m app.reid.data --matches 3812 3813 3814
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.data_source import Dataset
from app.export_camera import DEFAULT_EXPORT_ROOT, FRAMES_PARQUET, META_JSON, PLAYERS_PARQUET

# Columns of players.parquet the re-ID module needs. Identity columns such as
# player_name / jersey are kept only for reports and checks, never as features.
PLAYER_COLUMNS = [
    "frame_index", "period", "time_ms", "player_slot", "dup_rank", "team",
    "x", "y", "in_synthetic_cam", "app_player_id", "initial_app_player_id",
]
FRAME_COLUMNS = [
    "frame_index", "period", "time_ms", "ball_x", "ball_y", "camera_ball_x", "camera_ball_y",
    "cam_tip_x", "cam_tip_y", "cam_left_x", "cam_left_y", "cam_right_x", "cam_right_y",
]
UNKNOWN = -1  # in_synthetic_cam code for "unknown" after loading


@dataclass
class MatchData:
    match_id: int
    players: pd.DataFrame          # dup_rank == 0 rows, with real_id
    frames: pd.DataFrame
    slots: pd.DataFrame            # one row per slot, with real_id and on-pitch interval
    substitutions: pd.DataFrame    # who replaced whom
    pitch: dict[str, float]
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Pure functions (tested on small synthetic inputs).
# --------------------------------------------------------------------------- #

SUB_COLUMNS = [
    "team", "off_slot", "off_name", "on_slot", "on_name", "real_id",
    "sub_frame", "off_last_frame", "event_time_s", "period", "source",
]


def slot_table(export_slots: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per slot from ``export.json['slots']``."""
    rows = []
    for info in export_slots:
        initial = info.get("initial") or {}
        rows.append(
            {
                "slot": int(info["slot"]),
                "team": info["team"],
                "jersey": str(info.get("jersey_str", info["jersey"])),
                "player_name": info["player_name"],
                "starter": bool(info["starter"]),
                "initial_app_player_id": initial.get("app_player_id"),
                "first_frame": info.get("first_frame_index"),
                "last_frame": info.get("last_frame_index"),
            }
        )
    # Indexed by slot (unnamed index, so "slot" stays an unambiguous column).
    return pd.DataFrame(rows).set_index("slot", drop=False).rename_axis(None).sort_index()


def substitutions_from_events(
    events: list[dict[str, Any]],
    roster: list[dict[str, Any]],
    home_team_id: str,
    slots: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read SUB events and map player ids -> (team side, jersey) -> slot."""
    warnings: list[str] = []
    by_player_id: dict[str, tuple[str, str]] = {}
    for entry in roster:
        if not isinstance(entry, dict):
            continue
        player, team = entry.get("player") or {}, entry.get("team") or {}
        if player.get("id") is None:
            continue
        side = "home" if str(team.get("id")) == str(home_team_id) else "away"
        by_player_id[str(player["id"])] = (side, str(entry.get("shirtNumber", "")))
    slot_by_key = {(row.team, row.jersey): int(row.slot) for row in slots.itertuples()}

    subs: list[dict[str, Any]] = []
    for event in events:
        game = (event or {}).get("gameEvents") or {}
        if game.get("gameEventType") != "SUB":
            continue
        off_key = by_player_id.get(str(game.get("playerOffId")))
        on_key = by_player_id.get(str(game.get("playerOnId")))
        off_slot = slot_by_key.get(off_key) if off_key else None
        on_slot = slot_by_key.get(on_key) if on_key else None
        if off_slot is None or on_slot is None:
            warnings.append(
                f"SUB event at {event.get('startTime')} s ({game.get('playerOffName')} -> "
                f"{game.get('playerOnName')}) could not be matched to tracking slots; ignored."
            )
            continue
        if off_key[0] != on_key[0]:
            warnings.append(f"SUB event at {event.get('startTime')} s swaps players of different teams; ignored.")
            continue
        subs.append(
            {
                "team": on_key[0],
                "off_slot": off_slot,
                "on_slot": on_slot,
                "event_time_s": event.get("startTime"),
                "period": game.get("period"),
                "source": "event",
            }
        )
    return subs, warnings


def fallback_substitutions(
    slots: pd.DataFrame,
    matched_on_slots: set[int],
    used_off_slots: set[int] = frozenset(),
) -> tuple[list[dict[str, Any]], list[str]]:
    """For substitutes without an event: the same-team player whose tracking ends closest to their start.

    ``used_off_slots`` are players already replaced (by an event), who cannot be replaced again.
    """
    warnings: list[str] = []
    subs: list[dict[str, Any]] = []
    used_off: set[int] = set(used_off_slots)
    pending = slots[(~slots.starter) & (~slots.slot.isin(matched_on_slots)) & slots.first_frame.notna()]
    for sub in pending.sort_values("first_frame").itertuples():
        others = slots[
            (slots.team == sub.team) & (slots.slot != sub.slot) & slots.last_frame.notna()
            & (slots.first_frame < sub.first_frame) & (~slots.slot.isin(used_off))
        ]
        if others.empty:
            warnings.append(f"Substitute slot {sub.slot} ({sub.player_name}) has no possible replaced player.")
            continue
        gap = (others.last_frame - sub.first_frame).abs()
        best = gap.min()
        tied = others[gap == best]
        choice = tied.sort_values("slot").iloc[0]
        if len(tied) > 1:
            warnings.append(
                f"Fallback tie for substitute slot {sub.slot} ({sub.player_name}): slots "
                f"{sorted(int(s) for s in tied.slot)} all end {int(best)} frames from his start; chose slot {int(choice.slot)}."
            )
        used_off.add(int(choice.slot))
        subs.append(
            {"team": sub.team, "off_slot": int(choice.slot), "on_slot": int(sub.slot),
             "event_time_s": None, "period": None, "source": "fallback"}
        )
    return subs, warnings


def assign_real_ids(slots: pd.DataFrame, subs: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Add ``real_id`` and ``replaced_slot`` to the slot table and return the substitution table.

    Substitutions are applied in time order so a substitute who is himself
    replaced later passes the real ID on.
    """
    warnings: list[str] = []
    slots = slots.copy()
    slots["real_id"] = pd.array([pd.NA] * len(slots), dtype="Int16")
    slots["replaced_slot"] = pd.array([pd.NA] * len(slots), dtype="Int16")
    starters = slots.starter
    slots.loc[starters, "real_id"] = slots.loc[starters, "initial_app_player_id"].astype("Int16")
    starter_ids = sorted(int(v) for v in slots.loc[starters, "real_id"].dropna())
    if starter_ids != list(range(1, 23)):
        warnings.append(f"Starter initial IDs are {starter_ids}, expected 1..22.")

    table = []
    for sub in sorted(subs, key=lambda s: slots.at[s["on_slot"], "first_frame"]):
        off, on = sub["off_slot"], sub["on_slot"]
        real_id = slots.at[off, "real_id"]
        if pd.isna(real_id):
            warnings.append(f"Slot {off} is replaced by slot {on} but has no real ID yet; substitute left without one.")
            continue
        if not pd.isna(slots.at[on, "real_id"]):
            warnings.append(f"Slot {on} already has real ID {slots.at[on, 'real_id']}; second substitution ignored.")
            continue
        slots.at[on, "real_id"] = real_id
        slots.at[on, "replaced_slot"] = off
        table.append(
            {
                **sub,
                "off_name": slots.at[off, "player_name"],
                "on_name": slots.at[on, "player_name"],
                "real_id": int(real_id),
                "sub_frame": int(slots.at[on, "first_frame"]),
                "off_last_frame": int(slots.at[off, "last_frame"]),
            }
        )
    for row in slots[slots.real_id.isna()].itertuples():
        warnings.append(f"Slot {row.slot} ({row.player_name}) has no real ID.")
    return slots, pd.DataFrame(table, columns=SUB_COLUMNS), warnings


def add_real_id(players: pd.DataFrame, slots: pd.DataFrame) -> pd.DataFrame:
    """Add a ``real_id`` column to player rows (constant per slot, see module docstring)."""
    players = players.copy()
    mapping = slots.real_id.astype("Int16")
    players["real_id"] = players.player_slot.map(mapping).astype("Int16")
    return players


def check_real_ids(players: pd.DataFrame) -> dict[str, Any]:
    """Per team and frame, how many distinct real IDs are on the pitch (should be 11)."""
    counts = players.groupby(["frame_index", "team"], observed=True).real_id.agg(["nunique", "size"])
    return {
        "frames_team_not_11_ids": int((counts["nunique"] != 11).sum()),
        "frames_team_with_shared_id": int((counts["size"] > counts["nunique"]).sum()),
        "missing_real_id_rows": int(players.real_id.isna().sum()),
    }


# --------------------------------------------------------------------------- #
# Loading from disk.
# --------------------------------------------------------------------------- #


def read_substitution_sources(match_id: int, data_dir: str | Path | None = None) -> tuple[list, list, str]:
    """Event Data, roster and home-team id, read from the dataset (ZIPs are read without extracting)."""
    dataset = Dataset(data_dir)
    try:
        events = dataset._read_json(f"Event Data/{match_id}.json")
        roster = dataset._read_json(f"Rosters/{match_id}.json")
        metadata = Dataset._metadata_object(dataset._read_json(f"Metadata/{match_id}.json"), str(match_id))
    finally:
        dataset.close()
    return events, roster, str((metadata.get("homeTeam") or {}).get("id"))


def build_slots(match_id: int, export_meta: dict[str, Any], data_dir: str | Path | None = None):
    slots = slot_table(export_meta["slots"])
    warnings: list[str] = []
    try:
        events, roster, home_id = read_substitution_sources(match_id, data_dir)
        subs, event_warnings = substitutions_from_events(events, roster, home_id, slots)
        warnings += event_warnings
    except Exception as exc:  # missing/unreadable Event Data -> fallback only
        subs = []
        warnings.append(f"Event Data unavailable ({exc}); using the tracking fallback for all substitutes.")
    fallback, fallback_warnings = fallback_substitutions(
        slots, {s["on_slot"] for s in subs}, {s["off_slot"] for s in subs}
    )
    warnings += fallback_warnings
    slots, sub_table, assign_warnings = assign_real_ids(slots, subs + fallback)
    return slots, sub_table, warnings + assign_warnings


def load_players(match_dir: Path) -> pd.DataFrame:
    """dup_rank == 0 rows, sorted by (slot, frame). ``in_synthetic_cam`` becomes int8 with -1 = unknown."""
    players = pd.read_parquet(match_dir / PLAYERS_PARQUET, columns=PLAYER_COLUMNS, dtype_backend="numpy_nullable")
    players = players[players.dup_rank == 0].drop(columns="dup_rank")
    players["in_synthetic_cam"] = players.in_synthetic_cam.fillna(UNKNOWN).astype(np.int8)
    for column in ("frame_index", "app_player_id"):
        players[column] = players[column].astype(np.int32)
    players["player_slot"] = players.player_slot.astype(np.int16)
    players["period"] = players.period.astype(np.int8)
    for column in ("time_ms",):
        players[column] = players[column].astype(np.float64)
    for column in ("x", "y"):
        players[column] = players[column].astype("float32").to_numpy(dtype=np.float32, na_value=np.nan)
    players["team"] = players.team.astype(str).astype("category")
    return players.sort_values(["player_slot", "frame_index"]).reset_index(drop=True)


def load_match(match_id: int | str, export_root: str | Path | None = None, data_dir: str | Path | None = None) -> MatchData:
    match_id = int(match_id)
    from app.reid.splits import check_phase3_locked

    check_phase3_locked([match_id])                 # Phase 3 locked set: Stage 18 only
    match_dir = Path(export_root or DEFAULT_EXPORT_ROOT) / str(match_id)
    meta = json.loads((match_dir / META_JSON).read_text(encoding="utf-8"))
    slots, subs, warnings = build_slots(match_id, meta, data_dir)
    players = add_real_id(load_players(match_dir), slots)
    frames = pd.read_parquet(match_dir / FRAMES_PARQUET, columns=FRAME_COLUMNS)
    pitch = {"length": float(meta["pitch"]["length_m"]), "width": float(meta["pitch"]["width_m"])}
    return MatchData(match_id, players, frames, slots, subs, pitch, warnings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show substitutions and real-ID checks for exported matches.")
    parser.add_argument("--matches", nargs="+", default=["3812", "3813", "3814"])
    parser.add_argument("--export-dir", help="Export root (default: exports/).")
    parser.add_argument("--data-dir", help="Dataset folder (default: SOCCER_DATA_DIR or World Cup 2022 Data/).")
    args = parser.parse_args(argv)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for match_id in args.matches:
            match = load_match(match_id, args.export_dir, args.data_dir)
            print(f"\n=== Match {match.match_id} ===")
            print(match.substitutions[["team", "real_id", "off_slot", "off_name", "on_slot", "on_name",
                                       "sub_frame", "off_last_frame", "period", "source"]].to_string(index=False))
            print("checks:", check_real_ids(match.players))
            for warning in match.warnings:
                print("warning:", warning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

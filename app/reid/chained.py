"""Stage 5b: chained evaluation - our own earlier predictions feed later ones.

Simple picture
--------------
In the main ("true history") evaluation, every earlier in-camera row carries
its true real ID, so each re-entry is judged on its own. A live system does not
know the truth: after it answers "this is real ID 7", the camera's following
observations of that player are filed under 7, right or wrong.

Chained mode replays each test match in time order:

* A **stay** is one continuous time in view of one player (one display ID).
* A stay that starts with a predicted entry (re-entry or substitute's first
  appearance) is labelled with **our prediction**.
* **Strict mode (the main result)**: the stays that start at a period-start ID
  change (the app gives new IDs on the first frame of a period) are predicted
  too, so there is no free reset at half-time. They are not scored as
  re-entries (kind ``period_start``). With ``strict=False`` they keep their true
  ID (the "reset" version).
* A **continuation** (a stay that starts inside a period without an entry,
  because the in-view run was broken only by an unknown or missing frame)
  takes the current label of the same player's previous stay when it starts:
  it never gets the true ID for free.
* All other stays keep their known ID: the kick-off stays and a starter's
  first entry (his ID does not change there).
* Everything a later prediction uses is read through these labels: the
  candidates' tracks and roles (``ChainedHistory``) and which real IDs count as
  "in view" when building the candidate set. So one mistake can make the true
  answer disappear from a later candidate set (reported as "truth missing").

Training is unchanged (true labels of the training matches); only the test
match is chained. Positions still come only from in-camera rows.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import replace

import numpy as np
import pandas as pd

from app.reid import SEED, make_rng
from app.reid.baselines import _result, nearest_last_seen, random_baseline
from app.reid.entries import SUB_DEPARTURE_WINDOW_S, InCameraHistory, MatchEntries, candidate_sets
from app.reid.evaluate import score
from app.reid.kalman import KalmanMethod
from app.reid.model import ModelMethod

EXTRA_STAYS_TO_SCAN = 5  # look this many stays further back when stays of one label overlap in time


# --------------------------------------------------------------------------- #
# Stays.
# --------------------------------------------------------------------------- #


def build_stays(built: MatchEntries) -> pd.DataFrame:
    """One row per continuous in-camera run of one slot (indices into ``history.by_slot``)."""
    team_of_slot = built.players.groupby("player_slot", observed=True).team.first().astype(str)
    rows = []
    for slot, arrays in built.history.by_slot.items():
        frames = arrays["frame_index"]
        breaks = np.flatnonzero(np.diff(frames) != 1) + 1
        starts = np.r_[0, breaks]
        stops = np.r_[breaks, len(frames)]
        for lo, hi in zip(starts, stops):
            rows.append(
                {
                    "slot": int(slot), "team": team_of_slot[slot],
                    "start_frame": int(frames[lo]), "end_frame": int(frames[hi - 1]),
                    "start_idx": int(lo), "end_idx": int(hi),
                    "true_real_id": int(arrays["real_id"][lo]),
                }
            )
    stays = pd.DataFrame(rows).sort_values(["start_frame", "slot"]).reset_index(drop=True)
    return stays


# --------------------------------------------------------------------------- #
# History read through (possibly predicted) labels.
# --------------------------------------------------------------------------- #


class ChainedHistory:
    """Same look-ups as ``InCameraHistory`` (recent, last_seen, role_mean, entry_window),
    but each stay is filed under its current label instead of its true real ID."""

    COLUMNS = InCameraHistory.COLUMNS

    def __init__(self, base: InCameraHistory, stays: pd.DataFrame, labels: np.ndarray):
        self.base = base
        self.slot = stays.slot.to_numpy()
        self.start = stays.start_frame.to_numpy()
        self.end = stays.end_frame.to_numpy()
        self.lo = stays.start_idx.to_numpy()
        self.hi = stays.end_idx.to_numpy()
        self.labels = np.asarray(labels, dtype=np.int64).copy()
        self.by_label: dict[int, list[tuple[int, int]]] = {}   # label -> sorted [(start_frame, stay)]
        for stay in np.flatnonzero(self.labels >= 0):
            self._file(int(stay))
        self.cumsum = {}
        for slot, arrays in base.by_slot.items():
            sign = np.where(arrays["period"] % 2 == 1, 1.0, -1.0)
            self.cumsum[slot] = (np.cumsum(arrays["x"] * sign), np.cumsum(arrays["y"] * sign))
        self._role_cache: dict[int, list] = {}

    def _file(self, stay: int) -> None:
        insort(self.by_label.setdefault(int(self.labels[stay]), []), (int(self.start[stay]), stay))

    def set_label(self, stay: int, label: int) -> None:
        if self.labels[stay] >= 0:
            raise ValueError(f"stay {stay} already has a label")
        self.labels[stay] = int(label)
        self._file(stay)

    def _stays_before(self, real_id: int, before_frame: int) -> list[tuple[int, int]]:
        entries = self.by_label.get(int(real_id), [])
        return entries[: bisect_left(entries, (before_frame, -1))]

    def recent(self, real_id: int, before_frame: int, n: int = 5) -> dict[str, np.ndarray]:
        pieces, total, oldest, extra = [], 0, np.inf, 0
        for _, stay in reversed(self._stays_before(real_id, before_frame)):
            if total >= n:
                if self.end[stay] < oldest:
                    extra += 1
                    if extra > EXTRA_STAYS_TO_SCAN:
                        break
                    continue
            arrays = self.base.by_slot[int(self.slot[stay])]
            hi = min(int(self.hi[stay]), int(np.searchsorted(arrays["frame_index"], before_frame, side="left")))
            lo = max(int(self.lo[stay]), hi - n)
            if hi > lo:
                pieces.append({col: arrays[col][lo:hi] for col in self.COLUMNS})
                total += hi - lo
                oldest = min(oldest, int(arrays["frame_index"][lo]))
        if not pieces:
            return {col: np.empty(0) for col in self.COLUMNS}
        merged = {col: np.concatenate([piece[col] for piece in pieces]) for col in self.COLUMNS}
        order = np.argsort(merged["frame_index"], kind="stable")[-n:]
        out = {col: values[order] for col, values in merged.items()}
        out["real_id"] = np.full(len(order), int(real_id))
        return out

    def last_seen(self, real_id: int, before_frame: int) -> dict[str, float] | None:
        rows = self.recent(real_id, before_frame, n=1)
        if rows["frame_index"].size == 0:
            return None
        return {col: rows[col][0].item() for col in self.COLUMNS}

    def entry_window(self, slot: int, frame: int, window: int = 5) -> dict[str, np.ndarray]:
        return self.base.entry_window(slot, frame, window)   # the entering player's own track: no labels involved

    def _partial(self, stay: int, before_frame: int) -> tuple[float, float, int]:
        slot = int(self.slot[stay])
        frames = self.base.by_slot[slot]["frame_index"]
        lo = int(self.lo[stay])
        hi = min(int(self.hi[stay]), int(np.searchsorted(frames, before_frame, side="left")))
        if hi <= lo:
            return 0.0, 0.0, 0
        sx, sy = self.cumsum[slot]
        return (float(sx[hi - 1] - (sx[lo - 1] if lo else 0.0)), float(sy[hi - 1] - (sy[lo - 1] if lo else 0.0)), hi - lo)

    def role_mean(self, real_id: int, before_frame: int) -> tuple[float, float, int]:
        """Running mean over this label's stays; stays that ended are summed once (queries go forward in time)."""
        stays = self._stays_before(real_id, before_frame)
        cache = self._role_cache.get(int(real_id))
        if cache is None or before_frame < cache[0]:
            cache = [before_frame, 0, 0.0, 0.0, 0]          # last query frame, pointer, sum x, sum y, count
        cache[0] = before_frame
        while cache[1] < len(stays) and self.end[stays[cache[1]][1]] < before_frame:
            px, py, pn = self._partial(stays[cache[1]][1], before_frame)
            cache[2], cache[3], cache[4] = cache[2] + px, cache[3] + py, cache[4] + pn
            cache[1] += 1
        self._role_cache[int(real_id)] = cache
        sx, sy, count = cache[2], cache[3], cache[4]
        for _, stay in stays[cache[1]:]:
            px, py, pn = self._partial(stay, before_frame)
            sx, sy, count = sx + px, sy + py, count + pn
        if count == 0:
            return np.nan, np.nan, 0
        return sx / count, sy / count, count


# --------------------------------------------------------------------------- #
# Replaying one match.
# --------------------------------------------------------------------------- #


class Chain:
    """State of one chained replay of one test match."""

    def __init__(self, built: MatchEntries, strict: bool = True):
        self.built = built
        self.strict = strict
        self.stays = build_stays(built)
        self.entries = built.entries[built.entries.predicted].copy()
        if strict:
            self.entries = self._with_period_starts(self.entries)
        key_to_stay = {(s, f): i for i, (s, f) in enumerate(zip(self.stays.slot, self.stays.start_frame))}
        self.entry_stay = {
            index: key_to_stay[(int(slot), int(frame))]
            for index, slot, frame in zip(self.entries.index, self.entries.player_slot, self.entries.frame_index)
        }
        labels = self.stays.true_real_id.to_numpy().copy()
        labels[list(self.entry_stay.values())] = -1              # filled in by our predictions
        self.continues = self._find_continuations()
        labels[list(self.continues)] = -1                        # filled in from the previous stay
        self._pending = sorted(self.continues, key=lambda stay: (int(self.stays.start_frame.iat[stay]), stay))
        self.history = ChainedHistory(built.history, self.stays, labels)
        self._prepare_candidates()

    def _find_continuations(self) -> dict[int, int]:
        """``{stay: previous stay of the same slot}`` for stays that start inside a period with no entry.

        Such a break comes only from unknown (-1) or missing frames. Free labels stay free only for the slot's
        first stay (kick-off, a starter's first entry) and, in reset mode, for period starts.
        """
        stays = self.stays
        predicted = set(self.entry_stay.values())
        period_firsts = set(self.built.players.groupby("period").frame_index.min().astype(int))
        out = {}
        for _, group in stays.groupby("slot", sort=False):
            order = group.sort_values("start_frame").index.to_numpy()
            for previous, stay in zip(order[:-1], order[1:]):
                if int(stay) not in predicted and int(stays.start_frame.iat[stay]) not in period_firsts:
                    out[int(stay)] = int(previous)
        return out

    def _inherit_until(self, frame: float) -> None:
        """Give every continuation that started at or before ``frame`` its previous stay's current label."""
        while self._pending and self.stays.start_frame.iat[self._pending[0]] <= frame:
            stay = self._pending.pop(0)
            label = int(self.history.labels[self.continues[stay]])
            if label >= 0:
                self._give_continuation(stay, label)

    def _give_continuation(self, stay: int, label: int) -> None:
        self.history.set_label(stay, label)

    def _with_period_starts(self, entries: pd.DataFrame) -> pd.DataFrame:
        """Add the period-start stays (out of view at the end of a period, in view on the next one's first frame)."""
        built, stays = self.built, self.stays
        frames = built.frames if built.frames is not None else built.clock.to_frame().reset_index()
        periods = built.players.groupby("period").frame_index.min().sort_index()
        firsts = [int(f) for f in periods.iloc[1:]]
        linked = set(zip(entries.player_slot.astype(int), entries.frame_index.astype(int)))
        rows = []
        for first in firsts:
            before = set(built.players.player_slot[built.players.frame_index == first - 1].astype(int))
            starting = stays[(stays.start_frame == first) & stays.slot.isin(before)]
            for stay in starting.itertuples():
                if (int(stay.slot), first) in linked:
                    continue
                rows.append({
                    "match_id": built.match_id, "frame_index": first, "period": int(periods[periods == first].index[0]),
                    "team": stay.team, "player_slot": int(stay.slot), "app_player_id": -1,
                    "true_real_id": int(stay.true_real_id), "kind": "period_start",
                    "play_time_s": float(built.clock.at[first]), "last_seen_frame": pd.NA, "time_out_s": np.nan,
                    "time_bucket": "period start", "predicted": True, "candidates_added_by_departure": (),
                    "decision_delay_s": 0.0,
                })
        if not rows:
            return entries
        extra = pd.DataFrame(rows, index=pd.RangeIndex(int(built.entries.index.max()) + 1,
                                                       int(built.entries.index.max()) + 1 + len(rows)))
        extra["candidates"] = candidate_sets(built.players, extra)
        combined = pd.concat([entries, extra])
        combined = combined.sort_values(["frame_index", "team", "player_slot"], kind="stable")
        combined["group_id"] = combined.groupby(["frame_index", "team"], sort=True).ngroup().to_numpy()
        combined["group_size"] = combined.group_id.map(combined.groupby("group_id").size()).to_numpy()
        combined["n_candidates"] = combined.candidates.map(len)
        combined["true_in_candidates"] = [int(t) in c for t, c in zip(combined.true_real_id, combined.candidates)]
        return combined

    def _prepare_candidates(self) -> None:
        """Label-independent parts: which stays cover f-1, who is present, who is leaving (subs)."""
        stays = self.stays
        clock = self.built.clock
        self.covering, self.present, self.departing = {}, {}, {}
        team_stays = {team: np.flatnonzero(stays.team.to_numpy() == team) for team in stays.team.unique()}
        slot_team = stays.groupby("slot").team.first()
        raw_end = self.built.raw_slot_end
        last_frame = int(raw_end.max()) if raw_end is not None else None
        for index, row in self.entries.iterrows():
            f, team = int(row.frame_index), str(row.team)
            ids = team_stays.get(team, np.empty(0, dtype=int))
            cover = ids[(stays.start_frame.to_numpy()[ids] <= f - 1) & (stays.end_frame.to_numpy()[ids] >= f - 1)]
            self.covering[index] = cover
            base = set(row.candidates) - set(row.candidates_added_by_departure)
            self.present[index] = base | set(stays.true_real_id.to_numpy()[cover].tolist())
            leaving = []
            if row.kind == "sub_first" and raw_end is not None:
                now = clock.at[f]
                for slot, end in raw_end.items():
                    if slot == row.player_slot or slot_team.get(slot) != team or end >= last_frame:
                        continue
                    if abs(clock.at[int(end)] - now) <= SUB_DEPARTURE_WINDOW_S:
                        leaving.append(int(slot))
            self.departing[index] = leaving

    def _slot_label(self, slot: int, before_frame: int) -> int:
        """Current label of a player's latest *labelled* stay that started before ``before_frame``.

        Only the system's own labels are used; with none, the answer is -1 (unknown), never the true ID.
        """
        mask = (self.stays.slot.to_numpy() == slot) & (self.stays.start_frame.to_numpy() < before_frame)
        labels = self.history.labels[np.flatnonzero(mask)]
        labels = labels[labels >= 0]
        return int(labels[-1]) if labels.size else -1

    def candidates(self, index: int) -> tuple[int, ...]:
        in_view = {int(self.history.labels[s]) for s in self.covering[index]}
        ids = self.present[index] - in_view
        f = int(self.entries.at[index, "frame_index"])
        ids |= {self._slot_label(slot, f) for slot in self.departing[index]}
        return tuple(sorted(i for i in ids if i >= 0))

    def run(self, scorer) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Predict group by group in time order, filing each answer before the next group."""
        predictions, chained_rows = [], []
        for _, rows in self.entries.groupby("group_id", sort=True):
            self._inherit_until(int(rows.frame_index.iloc[0]))
            view_entries = rows.copy()
            cands = [self.candidates(i) for i in rows.index]
            view_entries["candidates"] = cands
            view_entries["n_candidates"] = [len(c) for c in cands]
            view_entries["true_in_candidates"] = [int(t) in c for t, c in zip(rows.true_real_id, cands)]
            # Label of the same player's previous stay (re-entries only): "did we re-link him to his own track?"
            view_entries["previous_label"] = [
                self._slot_label(int(slot), int(frame)) if kind == "re_entry" else -1
                for slot, frame, kind in zip(rows.player_slot, rows.frame_index, rows.kind)
            ]
            view = replace(self.built, entries=view_entries, history=self.history)
            result = scorer(view)
            for index, answer in zip(result.entry_index, result.predicted_real_id):
                self.history.set_label(self.entry_stay[int(index)], int(answer))
            predictions.append(result)
            chained_rows.append(view_entries)
        self._inherit_until(np.inf)
        return pd.concat(predictions, ignore_index=True), pd.concat(chained_rows)


# --------------------------------------------------------------------------- #
# Scorers and the leave-one-match-out driver.
# --------------------------------------------------------------------------- #


def make_scorer(method, test: MatchEntries, train: list[MatchEntries]):
    """A function view -> predictions for one method, trained / tuned on ``train`` exactly as in true-history mode."""
    if method is random_baseline:
        rng = make_rng(SEED + int(test.match_id))

        def random_scorer(view: MatchEntries) -> pd.DataFrame:
            entries = view.entries
            rankings = [tuple(int(c) for c in rng.permutation(list(c))) for c in entries.candidates]
            return _result(entries, rankings)

        return random_scorer
    if method is nearest_last_seen:
        return nearest_last_seen
    if isinstance(method, KalmanMethod):
        if test.match_id not in method.chosen:
            method(test, train)
        return method.scorer(test.match_id, test.pitch)
    if isinstance(method, ModelMethod):
        return method.scorer(test, train)
    raise TypeError(f"no chained scorer for {method!r}")


def chained_leave_one_match_out(builts: list[MatchEntries], methods: dict, strict: bool = True) -> pd.DataFrame:
    """Per-entry chained scores of every method (same folds as true-history mode).

    ``strict=True`` (main result): period-start stays are predicted too.
    Rows of kind ``period_start`` are in the output but are not re-entries.
    """
    scored = []
    for test in builts:
        train = [b for b in builts if b.match_id != test.match_id]
        for name, method in methods.items():
            predictions, chained_entries = Chain(test, strict=strict).run(make_scorer(method, test, train))
            result = score(chained_entries, predictions)
            rows = chained_entries.loc[result.index]
            answer = predictions.set_index("entry_index").loc[result.index, "predicted_real_id"].to_numpy()
            result["truth_in_candidates"] = rows.true_in_candidates.to_numpy()
            result["relinked"] = np.where(rows.kind.to_numpy() == "re_entry",
                                          (answer == rows.previous_label.to_numpy()).astype(float), np.nan)
            result["minute"] = rows.play_time_s.to_numpy() / 60.0
            result.insert(0, "method", name)
            scored.append(result)
    return pd.concat(scored)


# --------------------------------------------------------------------------- #
# Side-by-side tables: true history vs. chained.
# --------------------------------------------------------------------------- #

MINUTE_BINS = [0, 15, 30, 45, 60, 75, 90, np.inf]
MINUTE_LABELS = ["0-15", "15-30", "30-45", "45-60", "60-75", "75-90", "90+"]


def _pct(series: pd.Series) -> float:
    return round(100 * float(series.mean()), 1) if len(series) else float("nan")


def comparison_tables(true_scores: pd.DataFrame, chained_scores: pd.DataFrame, kind: str = "re_entry") -> dict:
    """Tables with a 'true' and a 'chained' column per metric, rows = methods."""
    methods = [m for m in chained_scores.method.unique()]
    t = true_scores[true_scores.kind == kind]
    c = chained_scores[chained_scores.kind == kind]
    matches = sorted(t.match_id.unique())

    overall = []
    for m in methods:
        tm, cm = t[t.method == m], c[c.method == m]
        row = {"method": m}
        for match in matches:
            row[(f"top-1 {match}", "true")] = _pct(tm[tm.match_id == match].top1)
            row[(f"top-1 {match}", "chained")] = _pct(cm[cm.match_id == match].top1)
        row[("top-1 all", "true")], row[("top-1 all", "chained")] = _pct(tm.top1), _pct(cm.top1)
        row[("top-3 all", "true")], row[("top-3 all", "chained")] = _pct(tm.top3), _pct(cm.top3)
        overall.append(row)
    overall = pd.DataFrame(overall).set_index("method")
    overall.columns = pd.MultiIndex.from_tuples(overall.columns)

    def split(column: str, order: list[str], labels_of) -> pd.DataFrame:
        rows = []
        for m in methods:
            tm, cm = t[t.method == m], c[c.method == m]
            row = {"method": m}
            for label in order:
                row[(label, "true")] = _pct(tm[labels_of(tm) == label].top1)
                row[(label, "chained")] = _pct(cm[labels_of(cm) == label].top1)
            rows.append(row)
        table = pd.DataFrame(rows).set_index("method")
        table.columns = pd.MultiIndex.from_tuples(table.columns)
        return table

    from app.reid.evaluate import BUCKET_ORDER

    buckets = split("time_bucket", [b for b in BUCKET_ORDER if b in set(t.time_bucket)], lambda d: d.time_bucket)
    together = split("group", ["alone", "with team-mates"],
                     lambda d: pd.Series(np.where(d.group_size.astype(int) > 1, "with team-mates", "alone"), index=d.index))

    propagation = []
    for m in methods:
        cm = c[c.method == m]
        propagation.append({
            "method": m,
            "chained top-1 %": _pct(cm.top1),
            "truth missing from candidates %": round(100 * (1 - float(cm.truth_in_candidates.mean())), 1),
            "re-linked to own previous track %": _pct(cm.relinked.dropna()),
            "true-history top-1 %": _pct(t[t.method == m].top1),
        })
    propagation = pd.DataFrame(propagation).set_index("method")

    minutes = c.assign(segment=pd.cut(c.minute, MINUTE_BINS, labels=MINUTE_LABELS, right=False))
    by_minute = minutes.pivot_table(index="method", columns="segment", values="top1", aggfunc="mean", observed=False)
    by_minute = (100 * by_minute).round(1).reindex(methods)
    return {"overall": overall, "buckets": buckets, "together": together,
            "propagation": propagation, "by_minute": by_minute}

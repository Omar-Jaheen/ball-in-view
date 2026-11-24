"""Stage 4 - Approach A: Kalman filter + Hungarian algorithm (no training, 3 tuned numbers).

Simple picture
--------------
For every real ID we keep a small "tracker" of where the player probably is:

* **State**: position (x, y) and velocity (vx, vy), plus how unsure we are.
* **Update** with every in-camera observation (the camera saw him there).
* **Predict** forward while he is out of view: he keeps moving but slows down
  (velocity decays with time constant ``tau``), and the uncertainty grows
  with time (``q``). Without the slow-down, 30 s at 7 m/s would put him
  200 m away. The prediction is clipped to the pitch (+2 m).
* **Half-time**: teams switch ends, so at a period change the position is
  mirrored (x, y -> -x, -y), the velocity set to 0 and the uncertainty reset
  to large (10 m).
* **Score** of a candidate for an entry = how surprising the entry position is
  under his prediction: the negative log-likelihood
  ``0.5 * d^2 / S + log S`` (d = distance, S = predicted variance). The
  ``log S`` part stops a long-absent, very uncertain player from winning
  just because he "could be anywhere".
* Then ``assign.py``: lowest cost wins; Hungarian when team-mates enter together.

Model details: per axis, the velocity follows an Ornstein-Uhlenbeck process
(``dv = -v/tau dt + sqrt(q) dW``); position integrates velocity. x and y use
the same model, so one 2x2 covariance serves both axes. We run the filter on
each candidate's last ``history`` (10) in-camera observations before the entry;
at 30 observations per second older ones no longer change the estimate (checked
in the tests and in the report).

Tuning: ``q`` (how jumpy the motion is), ``tau`` and ``r`` (measurement noise)
are chosen by grid search on the TRAINING matches of each fold only (best
top-1 after Hungarian). Only in-camera rows are ever used.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from app.reid.assign import assign, pairs_frame
from app.reid.baselines import entry_position
from app.reid.entries import MatchEntries

PITCH_MARGIN = 2.0


@dataclass(frozen=True)
class KalmanParams:
    q: float = 2.0            # acceleration noise intensity, m^2/s^3
    tau: float = 2.0          # velocity decay time, s
    r: float = 0.5            # measurement noise, m (standard deviation)
    reset_sd: float = 10.0    # position uncertainty after a period change, m
    speed_sd: float = 3.0     # initial velocity uncertainty, m/s
    unseen_sd: float = 30.0   # candidate the camera has never seen: centre of pitch, +-30 m


GRID = {
    "q": (0.5, 2.0, 8.0, 32.0),
    "tau": (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0),
    "r": (0.01, 0.02, 0.05, 0.1, 0.5, 2.0),   # first grid stopped at 0.1, which was chosen at the edge
}
HISTORY = 10


def grid_params() -> list[KalmanParams]:
    return [KalmanParams(q=q, tau=tau, r=r) for q, tau, r in itertools.product(GRID["q"], GRID["tau"], GRID["r"])]


# --------------------------------------------------------------------------- #
# Vectorised filter over many (entry, candidate) pairs at once.
# --------------------------------------------------------------------------- #


def predict(state: dict[str, np.ndarray], dt: np.ndarray, params: KalmanParams) -> None:
    """Move the state forward by ``dt`` seconds (in place)."""
    dt = np.maximum(dt, 0.0)
    tau, q = params.tau, params.q
    a = np.exp(-dt / tau)
    b = tau * (1.0 - a)                                   # distance per unit of initial velocity
    qvv = q * tau / 2.0 * (1.0 - a * a)
    qxv = q * tau * tau / 2.0 * (1.0 - a) ** 2
    qxx = q * tau ** 3 / 2.0 * (2.0 * dt / tau - 3.0 + 4.0 * a - a * a)
    pxx, pxv, pvv = state["pxx"], state["pxv"], state["pvv"]
    state["pxx"] = pxx + 2.0 * b * pxv + b * b * pvv + qxx
    state["pxv"] = a * pxv + a * b * pvv + qxv
    state["pvv"] = a * a * pvv + qvv
    for axis in ("x", "y"):
        state[axis] = state[axis] + b * state["v" + axis]
        state["v" + axis] = a * state["v" + axis]


def update(state: dict[str, np.ndarray], zx: np.ndarray, zy: np.ndarray, params: KalmanParams) -> None:
    """Correct the state with an observed position (in place)."""
    s = state["pxx"] + params.r ** 2
    kx, kv = state["pxx"] / s, state["pxv"] / s
    for axis, z in (("x", zx), ("y", zy)):
        innovation = z - state[axis]
        state[axis] = state[axis] + kx * innovation
        state["v" + axis] = state["v" + axis] + kv * innovation
    pxx, pxv, pvv = state["pxx"], state["pxv"], state["pvv"]
    state["pxx"] = pxx - pxx * pxx / s
    state["pxv"] = pxv - pxx * pxv / s
    state["pvv"] = pvv - pxv * pxv / s


def period_change(state: dict[str, np.ndarray], mask: np.ndarray, params: KalmanParams) -> None:
    """Teams switched ends: mirror position, velocity 0, large uncertainty (in place, where ``mask``)."""
    for axis in ("x", "y"):
        state[axis] = np.where(mask, -state[axis], state[axis])
        state["v" + axis] = np.where(mask, 0.0, state["v" + axis])
    state["pxx"] = np.where(mask, params.reset_sd ** 2, state["pxx"])
    state["pxv"] = np.where(mask, 0.0, state["pxv"])
    state["pvv"] = np.where(mask, params.speed_sd ** 2, state["pvv"])


def _blend(old: dict[str, np.ndarray], new: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {key: np.where(mask, new[key], old[key]) for key in old}


def run_filter(obs: dict[str, np.ndarray], target: dict[str, np.ndarray], params: KalmanParams,
               pitch: dict[str, float]) -> dict[str, np.ndarray]:
    """Filter each pair's observations and predict to the entry time.

    ``obs``: arrays ``[P, K]`` (t, period, x, y), right-aligned, NaN where missing.
    ``target``: arrays ``[P]`` (t, period) of the entry. Returns the predicted
    position and variance per pair.
    """
    n_pairs, k_max = obs["t"].shape
    state = {
        "x": np.zeros(n_pairs), "y": np.zeros(n_pairs), "vx": np.zeros(n_pairs), "vy": np.zeros(n_pairs),
        "pxx": np.full(n_pairs, params.unseen_sd ** 2), "pxv": np.zeros(n_pairs),
        "pvv": np.full(n_pairs, params.speed_sd ** 2),
    }
    started = np.zeros(n_pairs, dtype=bool)
    t_state = np.full(n_pairs, np.nan)
    period_state = np.zeros(n_pairs)
    for k in range(k_max):
        valid = ~np.isnan(obs["t"][:, k])
        # First observation of a pair: start the track there.
        init = valid & ~started
        fresh = {
            "x": obs["x"][:, k], "y": obs["y"][:, k], "vx": np.zeros(n_pairs), "vy": np.zeros(n_pairs),
            "pxx": np.full(n_pairs, params.r ** 2), "pxv": np.zeros(n_pairs), "pvv": np.full(n_pairs, params.speed_sd ** 2),
        }
        state = _blend(state, {key: np.nan_to_num(value) for key, value in fresh.items()}, init)
        # Later observations: period change if any, predict, then update.
        go = valid & started
        moved = {key: value.copy() for key, value in state.items()}
        period_change(moved, go & (obs["period"][:, k] != period_state), params)
        predict(moved, np.where(go, obs["t"][:, k] - t_state, 0.0), params)
        update(moved, np.nan_to_num(obs["x"][:, k]), np.nan_to_num(obs["y"][:, k]), params)
        state = _blend(state, moved, go)
        t_state = np.where(valid, obs["t"][:, k], t_state)
        period_state = np.where(valid, obs["period"][:, k], period_state)
        started |= valid
    # Predict to the entry.
    period_change(state, started & (target["period"] != period_state), params)
    predict(state, np.where(started, target["t"] - t_state, 0.0), params)
    half_x, half_y = pitch["length"] / 2 + PITCH_MARGIN, pitch["width"] / 2 + PITCH_MARGIN
    return {
        "x": np.clip(state["x"], -half_x, half_x),
        "y": np.clip(state["y"], -half_y, half_y),
        "var": state["pxx"],
        "seen": started,
    }


def nll_cost(pred: dict[str, np.ndarray], ex: np.ndarray, ey: np.ndarray, params: KalmanParams) -> np.ndarray:
    """Negative log-likelihood of the entry position (2-D isotropic Gaussian, constants dropped)."""
    s = pred["var"] + params.r ** 2
    d2 = (ex - pred["x"]) ** 2 + (ey - pred["y"]) ** 2
    return 0.5 * d2 / s + np.log(s)


# --------------------------------------------------------------------------- #
# Gathering the inputs for one match (only from InCameraHistory).
# --------------------------------------------------------------------------- #


@dataclass
class PairBatch:
    match_id: int
    pairs: pd.DataFrame
    obs: dict[str, np.ndarray]
    target: dict[str, np.ndarray]
    entry_xy: tuple[np.ndarray, np.ndarray]
    pitch: dict[str, float]


def build_batch(built: MatchEntries, pitch: dict[str, float], history: int = HISTORY) -> PairBatch:
    entries = built.entries
    pairs = pairs_frame(entries)
    n = len(pairs)
    obs = {key: np.full((n, history), np.nan) for key in ("t", "period", "x", "y")}
    target = {"t": np.empty(n), "period": np.empty(n)}
    ex, ey = np.empty(n), np.empty(n)
    entry_cache: dict[int, tuple[float, float]] = {}
    rows = entries.loc[pairs.entry_index.to_numpy()]
    for i, (entry_index, candidate, frame, slot, period, now) in enumerate(
        zip(pairs.entry_index, pairs.candidate, rows.frame_index, rows.player_slot, rows.period, rows.play_time_s)
    ):
        if entry_index not in entry_cache:
            entry_cache[entry_index] = entry_position(built, int(slot), int(frame))
        ex[i], ey[i] = entry_cache[entry_index]
        target["t"][i], target["period"][i] = now, period
        seen = built.history.recent(int(candidate), int(frame), n=history)
        m = seen["frame_index"].size
        if m:
            obs["t"][i, history - m:] = seen["play_time_s"]
            obs["period"][i, history - m:] = seen["period"]
            obs["x"][i, history - m:] = seen["x"]
            obs["y"][i, history - m:] = seen["y"]
    return PairBatch(built.match_id, pairs, obs, target, (ex, ey), pitch)


def batch_costs(batch: PairBatch, params: KalmanParams) -> np.ndarray:
    pred = run_filter(batch.obs, batch.target, params, batch.pitch)
    return nll_cost(pred, batch.entry_xy[0], batch.entry_xy[1], params)


def top1_on(batch: PairBatch, entries: pd.DataFrame, params: KalmanParams) -> tuple[int, int]:
    """Correct re-entry answers (after Hungarian) and number of re-entries: the tuning objective."""
    predictions = assign(batch.pairs, batch_costs(batch, params), batch.match_id)
    rows = entries.loc[predictions.entry_index]
    keep = (rows.kind == "re_entry").to_numpy()
    truth = rows.true_real_id.astype(int).to_numpy()
    correct = predictions.predicted_real_id.to_numpy() == truth
    return int(correct[keep].sum()), int(keep.sum())


# --------------------------------------------------------------------------- #
# The method used by evaluate.leave_one_match_out.
# --------------------------------------------------------------------------- #


class KalmanMethod:
    """Kalman + Hungarian. Tunes (q, tau, r) on the training matches of each fold.

    ``chosen[test_match]`` records the parameters and their training accuracy.
    ``hungarian=False`` gives the same filter with per-entry answers (for comparison).
    """

    def __init__(self, pitches: dict[int, dict[str, float]], grid: list[KalmanParams] | None = None,
                 hungarian: bool = True, history: int = HISTORY, shared_cache: dict | None = None):
        self.pitches = pitches
        self.grid = grid or grid_params()
        self.hungarian = hungarian
        self.history = history
        self.batches: dict[int, PairBatch] = {} if shared_cache is None else shared_cache
        self.chosen: dict[int, dict] = {}

    def without_hungarian(self) -> "KalmanMethod":
        """Same filter and the SAME tuned parameters per fold, but each entry answered on its own."""
        twin = KalmanMethod(self.pitches, self.grid, hungarian=False, history=self.history, shared_cache=self.batches)
        twin.chosen = self.chosen
        return twin

    def _batch(self, built: MatchEntries) -> PairBatch:
        if built.match_id not in self.batches:
            self.batches[built.match_id] = build_batch(built, self.pitches[built.match_id], self.history)
        return self.batches[built.match_id]

    def tune(self, train: list[MatchEntries]) -> tuple[KalmanParams, float]:
        best, best_acc = self.grid[0], -1.0
        for params in self.grid:              # fixed order: ties keep the earlier grid point
            correct = total = 0
            for built in train:
                c, t = top1_on(self._batch(built), built.entries, params)
                correct, total = correct + c, total + t
            accuracy = correct / total if total else 0.0
            if accuracy > best_acc:
                best, best_acc = params, accuracy
        return best, best_acc

    def scorer(self, test_match_id: int, pitch: dict[str, float]):
        """Answer any (partial) MatchEntries with this fold's tuned parameters, without caching.

        Used by the chained evaluation, where the history changes after every prediction.
        Call the method on the fold first so the parameters are tuned.
        """
        params = KalmanParams(**self.chosen[test_match_id]["params"])

        def score(view: MatchEntries) -> pd.DataFrame:
            batch = build_batch(view, pitch, self.history)
            return assign(batch.pairs, batch_costs(batch, params), view.match_id, hungarian=self.hungarian)

        return score

    def __call__(self, test: MatchEntries, train: list[MatchEntries]) -> pd.DataFrame:
        if test.match_id in self.chosen:
            params = KalmanParams(**self.chosen[test.match_id]["params"])
        else:
            params, train_acc = self.tune(train) if train else (KalmanParams(), float("nan"))
            self.chosen[test.match_id] = {
                "params": asdict(params),
                "train_matches": [b.match_id for b in train],
                "train_top1": round(100 * train_acc, 2),
            }
        batch = self._batch(test)
        return assign(batch.pairs, batch_costs(batch, params), test.match_id, hungarian=self.hungarian)

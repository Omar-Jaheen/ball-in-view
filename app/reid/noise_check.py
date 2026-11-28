"""Phase 2, Stage 10b: which inputs the final models rely on, and how they cope with real-world noise.

Simple picture
--------------
The camera here is simulated: its triangle, the player and ball positions and
the in-view frames are perfect. A real broadcast is noisier. On the 12
development matches only (5 outer folds, 3 seeds; never the locked test), for
the final XGBoost models (AI only and Hybrid, carried-over settings):

1. SHAP: how much each input (and each source group) moves the scores.
2. Ablation: retrain without one source group at a time.
3. Noise: perturb the inputs at fixed levels (13 conditions, fixed in
   advance) and measure top-1, (a) noise at test time only (the clean model
   answers noisy matches) and (b) noise in training and test (retrained on
   noisy matches; the realistic case).

The entries and the true answers never change: who is in view, and so when a
player enters, still comes from the (simulated) camera. Only the inputs
change, so every comparison is paired on the same entries.

    python -m app.reid noise-check --prep I        (noisy caches of condition I, all 12 matches)
    python -m app.reid noise-check --clean K       (clean refits, SHAP, test-only noise; outer K)
    python -m app.reid noise-check --ablate K
    python -m app.reid noise-check --train I --outer K
    python -m app.reid noise-check --combine
"""

from __future__ import annotations

import argparse
import dataclasses
import pickle
import time

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid import compare_features as cf
from app.reid import compare_models as cm
from app.reid.errors import PHASE2_DIR, add_tables, build_caches, cache_from_built
from app.reid.features import FEATURE_SETS
from app.reid.kalman import KalmanParams
from app.reid.ranking import SEEDS, compare, paired, subgroups

BLOCK = "recent"                  # the final 9b models
FPS = 29.97
CORNER_TAU_S = 2.0                # camera-corner offsets: AR(1) with this time constant
DROP_BURST = 15                   # dropped in-view frames come in bursts of 0.5 s

# 13 noise conditions, fixed before any results. Levels: corners / positions = RMS displacement (m);
# fov = degrees (sign random per match: estimated FOV wider or narrower); drop = share of in-view frames.
CONDITIONS = [
    ("moderate", {"corners": 2.0, "fov": 2.0, "pos": 1.0, "drop": 0.10}),
    ("severe", {"corners": 5.0, "fov": 5.0, "pos": 2.0, "drop": 0.20}),
    ("corners 1 m", {"corners": 1.0}), ("corners 2 m", {"corners": 2.0}), ("corners 5 m", {"corners": 5.0}),
    ("FOV 2 deg", {"fov": 2.0}), ("FOV 5 deg", {"fov": 5.0}),
    ("positions 0.5 m", {"pos": 0.5}), ("positions 1 m", {"pos": 1.0}), ("positions 2 m", {"pos": 2.0}),
    ("drop 5%", {"drop": 0.05}), ("drop 10%", {"drop": 0.10}), ("drop 20%", {"drop": 0.20}),
]
COMPONENT_SEED = {"corners": 1, "fov": 2, "pos": 3, "drop": 4}

GROUP_COLUMNS = {
    "camera geometry": ["entry_edge", "exit_edge", "same_edge", "entry_edge_dist", "exit_edge_dist", "slot_in_view",
                        "slot_to_edge"],
    "ball": ["ball_x", "ball_y", "d_entry_ball", "ball_moved"],
    "entering player": ["entry_x", "entry_y", "entry_speed", "entry_window_frames"],
    "candidate last-seen / motion": ["d_last", "rank_d_last", "gap_d_last", "last_speed", "cos_last_velocity_to_entry",
                                     "cos_entry_vs_last_velocity", "rank_cos_dir", "gap_cos_dir", "req_speed",
                                     "rank_req_speed", "gap_req_speed", "reachable", "n_reachable"],
    "timing": ["time_out_s", "seen_before", "rank_time_out", "gap_time_out"],
    "team shape / roles": ["d_role", "role_obs", "rank_d_role", "gap_d_role", "d_shape", "rank_d_shape", "gap_d_shape",
                           "slot_open", "rank_slot_open", "hole_score", "rank_hole_score", "gap_hole_score", "shape_n",
                           "d_rrole", "rank_d_rrole", "gap_d_rrole", "d_rshape", "rank_d_rshape", "gap_d_rshape",
                           "recent_n", "recent_move"],
    "Kalman": ["d_kalman", "mahalanobis", "kalman_cost", "kalman_sd", "rank_kalman_cost", "gap_kalman_cost",
               "rank_mahalanobis", "gap_mahalanobis"],
    "context": ["n_candidates", "group_size"],
}
GROUP_OF = {c: g for g, cols in GROUP_COLUMNS.items() for c in cols}


def input_names(fs: str) -> list[str]:
    """Column order of the final model's matrix (BlockArrays: base inputs, kept blocks, recent role)."""
    base = cf.base_blocks(fs, BLOCK)
    return list(FEATURE_SETS[fs]) + [c for b in base for c in cf.BLOCK_INPUTS[b][fs]] + list(cf.BLOCK_INPUTS[BLOCK][fs])


def groups_for(fs: str) -> list[str]:
    names = input_names(fs)
    return [g for g in GROUP_COLUMNS if any(GROUP_OF[c] == g for c in names)]


def prep_path(i: int):
    return PHASE2_DIR / f"stage10b_cond{i}.pkl"


def job_path(kind: str, outer: int, cond: int | None = None):
    return PHASE2_DIR / (f"stage10b_{kind}_outer{outer}.pkl" if cond is None else
                         f"stage10b_{kind}_cond{cond}_outer{outer}.pkl")


def result_path():
    return PHASE2_DIR / "stage10b.pkl"


# --------------------------------------------------------------------------- #
# Noise (each component has its own seeded stream: the combined conditions use exactly
# the same noise as the single ones at the same level).
# --------------------------------------------------------------------------- #


def rng_for(component: str, level: float, match_id: int) -> np.random.Generator:
    return np.random.default_rng([SEED, COMPONENT_SEED[component], int(round(level * 100)), int(match_id)])


def ar1(n: int, sd: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) series with standard deviation ``sd`` and time constant CORNER_TAU_S at FPS."""
    from scipy.signal import lfilter

    phi = np.exp(-1.0 / (FPS * CORNER_TAU_S))
    e = rng.normal(0.0, sd * np.sqrt(1 - phi ** 2), n)
    x0 = rng.normal(0.0, sd)
    return lfilter([1.0], [1.0, -phi], e, zi=[phi * x0])[0]


def shift_corners(frames: pd.DataFrame, level: float, rng) -> pd.DataFrame:
    """Each triangle point gets a smooth 2-D offset with RMS displacement ``level`` (per axis level / sqrt 2)."""
    f = frames.sort_values("frame_index").copy()
    sd = level / np.sqrt(2)
    for p in ("tip", "left", "right"):
        for ax in ("x", "y"):
            f[f"cam_{p}_{ax}"] = f[f"cam_{p}_{ax}"].to_numpy(float) + ar1(len(f), sd, rng)
    return f


def rotate_fov(frames: pd.DataFrame, degrees: float, sign: int) -> pd.DataFrame:
    """Both side rays rotated about the tip by degrees / 2: the estimated FOV is wider (sign +1) or narrower."""
    f = frames.copy()
    tx, ty = f.cam_tip_x.to_numpy(float), f.cam_tip_y.to_numpy(float)
    lx, ly = f.cam_left_x.to_numpy(float) - tx, f.cam_left_y.to_numpy(float) - ty
    rx, ry = f.cam_right_x.to_numpy(float) - tx, f.cam_right_y.to_numpy(float) - ty
    al, ar = np.arctan2(ly, lx), np.arctan2(ry, rx)
    mid = np.arctan2(np.sin(al) + np.sin(ar), np.cos(al) + np.cos(ar))
    half = np.deg2rad(degrees) / 2 * sign
    out = []
    for a, dx, dy in ((al, lx, ly), (ar, rx, ry)):
        side = np.sign(np.angle(np.exp(1j * (a - mid))))           # +1 / -1: which side of the centre line
        new = a + side * half
        length = np.hypot(dx, dy)
        out.append((tx + length * np.cos(new), ty + length * np.sin(new)))
    (f["cam_left_x"], f["cam_left_y"]), (f["cam_right_x"], f["cam_right_y"]) = out
    return f


def fov_sign(match_id: int) -> int:
    return int(np.random.default_rng([SEED, 99, int(match_id)]).choice([-1, 1]))


def jitter(players: pd.DataFrame, frames: pd.DataFrame, level: float, rng):
    """Independent Gaussian noise per frame on player and ball positions, RMS displacement ``level``."""
    sd = level / np.sqrt(2)
    p, f = players.copy(), frames.copy()
    p["x"] = p.x.to_numpy(float) + rng.normal(0, sd, len(p))
    p["y"] = p.y.to_numpy(float) + rng.normal(0, sd, len(p))
    f["ball_x"] = f.ball_x.to_numpy(float) + rng.normal(0, sd, len(f))
    f["ball_y"] = f.ball_y.to_numpy(float) + rng.normal(0, sd, len(f))
    return p, f


def drop_mask(players: pd.DataFrame, entries: pd.DataFrame, share: float, rng) -> np.ndarray:
    """Rows to drop: per slot, its in-view rows cut into 15-row bursts, ``share`` of the bursts dropped at random.
    Each entry's entry frame and 5-frame entry window are always kept."""
    from app.reid.entries import ENTRY_WINDOW

    keep = set()
    for f, s in zip(entries.frame_index.to_numpy(np.int64), entries.player_slot.to_numpy(np.int64)):
        keep.update((int(s), int(f) + k) for k in range(ENTRY_WINDOW))
    drop = np.zeros(len(players), bool)
    seen = players.in_synthetic_cam.to_numpy() == 1
    for slot, idx in players[seen].groupby("player_slot", observed=True).indices.items():
        rows = players.index[seen][idx]
        rows = rows[np.argsort(players.loc[rows, "frame_index"].to_numpy())]
        offset = int(rng.integers(DROP_BURST))
        cuts = np.arange(offset, len(rows), DROP_BURST)
        bursts = np.split(np.arange(len(rows)), cuts)
        bursts = [b for b in bursts if len(b)]
        k = int(round(share * len(bursts)))
        for j in rng.choice(len(bursts), size=k, replace=False):
            drop[players.index.get_indexer(rows[bursts[j]])] = True
    idx = np.flatnonzero(drop)                          # entry windows are never dropped
    frames = players.frame_index.to_numpy(np.int64)[idx]
    slots = players.player_slot.to_numpy(np.int64)[idx]
    drop[idx[[(int(s), int(f)) in keep for s, f in zip(slots, frames)]]] = False
    return drop


def apply_drops(built, share: float, rng):
    """Dropped rows leave the in-camera history and the visible-teammate rows; entries are unchanged."""
    from app.reid.entries import InCameraHistory

    players = built.players.reset_index(drop=True)
    mask = drop_mask(players, built.entries, share, rng)
    players = players.copy()
    players.loc[mask, "in_synthetic_cam"] = 0
    seen = int((built.players.in_synthetic_cam == 1).sum())
    return dataclasses.replace(built, players=players, history=InCameraHistory(players, built.clock)), \
        float(mask.sum() / max(seen, 1))


def noisy_built(match_id: int, noise: dict, export_dir=None, data_dir=None):
    """The match with one condition's noise; entries and truth come from the clean match."""
    from app.reid.data import load_match
    from app.reid.entries import build_entries

    match = load_match(match_id, export_dir, data_dir)
    clean_entries = build_entries(match).entries
    players, frames = match.players, match.frames
    if "pos" in noise:
        players, frames = jitter(players, frames, noise["pos"], rng_for("pos", noise["pos"], match_id))
    if "corners" in noise:
        frames = shift_corners(frames, noise["corners"], rng_for("corners", noise["corners"], match_id))
    if "fov" in noise:
        frames = rotate_fov(frames, noise["fov"], fov_sign(match_id))
    match = dataclasses.replace(match, players=players, frames=frames)
    built = build_entries(match)
    pd.testing.assert_frame_equal(built.entries, clean_entries)     # positions/camera never change the entries
    dropped = 0.0
    if "drop" in noise:
        built, dropped = apply_drops(built, noise["drop"], rng_for("drop", noise["drop"], match_id))
    return built, dropped


def kalman_for(noise: dict, mode: str) -> KalmanParams:
    """Hybrid's Kalman settings: the 9a ones; in train + test with position noise, r = sigma (variance sigma^2),
    sigma = per-axis noise SD = level / sqrt 2 (fixed rule, not tuned). Test-only keeps r = 0.01."""
    k = cf.hybrid_kalman()
    if mode == "train" and "pos" in noise:
        return dataclasses.replace(k, r=float(noise["pos"] / np.sqrt(2)))
    return k


def prep(i: int, export_dir=None, data_dir=None, log=print) -> dict:
    name, noise = CONDITIONS[i]
    caches, dropped = {}, {}
    keys = {kalman_for(noise, "test"), kalman_for(noise, "train")}
    for m in splits.DEV_MATCHES:
        started = time.perf_counter()
        built, dropped[m] = noisy_built(m, noise, export_dir, data_dir)
        cache = cache_from_built(built)
        add_tables(cache, built, keys)
        blocks = {BLOCK, *(b for fs in FEATURE_SETS for b in cf.base_blocks(fs, BLOCK))}
        cf.attach_profiles({m: cache}, lambda _m, b=built: b, blocks, log=lambda *_: None)
        cache.batch = None
        caches[m] = cache
        log(f"  {name}: match {m} ({time.perf_counter() - started:.0f} s, dropped {100 * dropped[m]:.1f}%)")
    return {"condition": name, "noise": noise, "caches": caches, "dropped": dropped, "keys": keys}


def load_prep(i: int) -> dict:
    with open(prep_path(i), "rb") as handle:
        return pickle.load(handle)


# --------------------------------------------------------------------------- #
# Fitting, scoring, SHAP.
# --------------------------------------------------------------------------- #


def arrays(caches, ids, key):
    base = {fs: cf.base_blocks(fs, BLOCK) for fs in FEATURE_SETS}
    return [cf.BlockArrays(caches[m], key, BLOCK, base) for m in ids]


def without(arr, fs: str, cols: list[int]):
    """Shallow copies with the given columns of feature set ``fs`` removed."""
    out = []
    keep = None
    for a in arr:
        b = copy_arrays(a)
        keep = np.setdiff1d(np.arange(a.X[fs].shape[1]), cols)
        b.X = {**a.X, fs: a.X[fs][:, keep]}
        out.append(b)
    return out


def copy_arrays(a):
    import copy

    b = copy.copy(a)
    b.X = dict(a.X)
    return b


def fit_score(train, test, fs, s, caches, label, seeds=SEEDS, model_out=None):
    X, y, qid = cm.stack(train, fs)
    rows = []
    for seed in seeds:
        model = cf.fit_winner(X, y, qid, s, seed)
        e, _, _ = cm.score("xgboost", model, s, test, fs, caches, {"feature_set": fs, "variant": label, "seed": seed})
        rows.append(e)
        if model_out is not None:
            model_out[seed] = model
    return pd.concat(rows, ignore_index=True)


def shap_sums(model, s, test, fs) -> pd.Series:
    """Sum of |SHAP| per input over the test pairs (bias left out), and the pair count."""
    import xgboost as xgb

    booster = model.get_booster()
    total = np.zeros(test[0].X[fs].shape[1])
    n = 0
    for a in test:
        c = booster.predict(xgb.DMatrix(a.X[fs]), pred_contribs=True, iteration_range=(0, int(s["trees"])))
        total += np.abs(c[:, :-1]).sum(axis=0)
        n += len(c)
    return pd.Series(total, index=input_names(fs)), n


def run_clean(k: int, caches, rebuild, log=print) -> dict:
    """Clean refits (must reproduce the stored answers), SHAP, then test-only noise for all conditions."""
    started = time.perf_counter()
    train_ids, test_ids = splits.train_and_test(k)
    hk = cf.hybrid_kalman()
    cm.ensure_tables(caches, rebuild, train_ids + test_ids, {hk})
    blocks = {BLOCK, *(b for fs in FEATURE_SETS for b in cf.base_blocks(fs, BLOCK))}
    cf.attach_profiles(caches, rebuild, blocks, log)
    out = {"outer": k, "entries": [], "shap": {}, "reproduced": {}}
    models = {}
    for fs in FEATURE_SETS:
        key = hk if fs == "hybrid" else KalmanParams()
        s = cf.winner_setting(fs, k)
        train, test = arrays(caches, train_ids, key), arrays(caches, test_ids, key)
        models[fs] = {}
        e = fit_score(train, test, fs, s, caches, "clean", model_out=models[fs])
        ref = cm.stored_xgboost(fs)
        ref = ref[ref.match_id.isin(test_ids)].sort_values(["seed", "match_id", "entry_index"])
        mine = e.sort_values(["seed", "match_id", "entry_index"])
        out["reproduced"][fs] = bool(np.array_equal(ref.correct.to_numpy(), mine.correct.to_numpy()))
        out["entries"].append(e)
        out["shap"][fs] = shap_sums(models[fs][SEED], s, test, fs)
        log(f"outer {k}: {fs} clean reproduced={out['reproduced'][fs]}, {time.perf_counter() - started:.0f} s")
    for i, (name, noise) in enumerate(CONDITIONS):
        p = load_prep(i)
        for fs in FEATURE_SETS:
            key = kalman_for(noise, "test") if fs == "hybrid" else KalmanParams()
            s = cf.winner_setting(fs, k)
            test = arrays(p["caches"], test_ids, key)
            for seed, model in models[fs].items():
                e, _, _ = cm.score("xgboost", model, s, test, fs, p["caches"],
                                   {"feature_set": fs, "variant": f"test: {name}", "seed": seed})
                out["entries"].append(e)
        log(f"outer {k}: test-only {name} done, {time.perf_counter() - started:.0f} s")
        del p
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


def run_ablate(k: int, caches, rebuild, log=print) -> dict:
    started = time.perf_counter()
    train_ids, test_ids = splits.train_and_test(k)
    hk = cf.hybrid_kalman()
    cm.ensure_tables(caches, rebuild, train_ids + test_ids, {hk})
    blocks = {BLOCK, *(b for fs in FEATURE_SETS for b in cf.base_blocks(fs, BLOCK))}
    cf.attach_profiles(caches, rebuild, blocks, log)
    out = {"outer": k, "entries": []}
    for fs in FEATURE_SETS:
        key = hk if fs == "hybrid" else KalmanParams()
        s = cf.winner_setting(fs, k)
        train, test = arrays(caches, train_ids, key), arrays(caches, test_ids, key)
        names = input_names(fs)
        for g in groups_for(fs):
            cols = [j for j, c in enumerate(names) if GROUP_OF[c] == g]
            out["entries"].append(fit_score(without(train, fs, cols), without(test, fs, cols), fs, s, caches,
                                            f"without: {g}"))
            log(f"outer {k}: {fs} without {g} done, {time.perf_counter() - started:.0f} s")
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


def run_train(i: int, k: int, log=print) -> dict:
    started = time.perf_counter()
    name, noise = CONDITIONS[i]
    train_ids, test_ids = splits.train_and_test(k)
    p = load_prep(i)
    out = {"outer": k, "condition": name, "entries": []}
    for fs in FEATURE_SETS:
        key = kalman_for(noise, "train") if fs == "hybrid" else KalmanParams()
        s = cf.winner_setting(fs, k)
        train, test = arrays(p["caches"], train_ids, key), arrays(p["caches"], test_ids, key)
        out["entries"].append(fit_score(train, test, fs, s, p["caches"], f"train: {name}"))
        log(f"cond {name} outer {k}: {fs} done, {time.perf_counter() - started:.0f} s")
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


# --------------------------------------------------------------------------- #
# Combine.
# --------------------------------------------------------------------------- #


def combine(clean: list, ablate: list, train: list, dropped: dict) -> dict:
    from app.reid.report import holm

    entries = pd.concat([o["entries"] for o in clean + ablate + train], ignore_index=True)
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    res = {"conditions": CONDITIONS, "dropped": dropped,
           "reproduced": {(o["outer"], fs): v for o in clean for fs, v in o["reproduced"].items()},
           "accuracy": re.groupby(["feature_set", "variant"]).agg(n=("correct", "size"), top1=("correct", "mean"),
                                                                  top3=("top3", "mean")).mul([1, 100, 100]),
           "runtime_s": sum(o["runtime_s"] for o in clean + ablate + train)}
    shap = {}
    for fs in FEATURE_SETS:
        total = sum(o["shap"][fs][0] for o in clean)
        n = sum(o["shap"][fs][1] for o in clean)
        per = (total / n).sort_values(ascending=False)
        shap[fs] = {"per_input": per, "per_group": per.groupby(per.index.map(GROUP_OF)).sum().sort_values(
            ascending=False), "pairs": n}
    res["shap"] = shap
    families = {"ablation": [f"without: {g}" for g in GROUP_COLUMNS],
                "test-only": [f"test: {c}" for c, _ in CONDITIONS],
                "train + test": [f"train: {c}" for c, _ in CONDITIONS]}
    res["families"] = {}
    for fam, variants in families.items():
        rows = []
        for fs in FEATURE_SETS:
            for v in variants:
                if not (entries.variant == v).any() or v.removeprefix("without: ") not in groups_for(fs) and \
                        fam == "ablation":
                    continue
                both = paired(entries, fs, v, "clean")
                row = {"feature_set": fs, "variant": v, **compare(both)}
                subs = {x["subgroup"]: x for x in subgroups(both)}
                long = both[both.time_out_s >= 30]
                row["30 s+"] = {**compare(long), "n": len(long)}
                row["3+ together"] = subs["3+ together"]
                row["seeds"] = {seed: 100 * (lambda q: q.new.mean() - q.base.mean())(paired(entries, fs, v, "clean",
                                                                                           seed)) for seed in SEEDS}
                rows.append(row)
        for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = adjusted
        res["families"][fam] = rows
    res["entries"] = entries
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid noise-check", description="Stage 10b.")
    parser.add_argument("--prep", type=int, choices=range(len(CONDITIONS)))
    parser.add_argument("--clean", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--ablate", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--train", type=int, choices=range(len(CONDITIONS)))
    parser.add_argument("--outer", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    splits.check_allowed(splits.DEV_MATCHES)
    if args.prep is not None:
        p = prep(args.prep, args.export_dir, args.data_dir)
        with open(prep_path(args.prep), "wb") as handle:
            pickle.dump(p, handle)
        print(f"saved {prep_path(args.prep)}")
    if args.clean is not None or args.ablate is not None:
        caches, rebuild = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        if args.clean is not None:
            out = run_clean(args.clean, caches, rebuild)
            path = job_path("clean", args.clean)
        else:
            out = run_ablate(args.ablate, caches, rebuild)
            path = job_path("ablate", args.ablate)
        with open(path, "wb") as handle:
            pickle.dump(out, handle)
        print(f"saved {path} ({out['runtime_s']:.0f} s)")
    if args.train is not None:
        out = run_train(args.train, args.outer)
        with open(job_path("train", args.outer, args.train), "wb") as handle:
            pickle.dump(out, handle)
        print(f"saved {job_path('train', args.outer, args.train)} ({out['runtime_s']:.0f} s)")
    if args.combine:
        load = lambda p: pickle.load(open(p, "rb"))
        clean = [load(job_path("clean", k)) for k in range(splits.N_FOLDS)]
        ablate = [load(job_path("ablate", k)) for k in range(splits.N_FOLDS)]
        train = [load(job_path("train", k, i)) for i in range(len(CONDITIONS)) for k in range(splits.N_FOLDS)]
        dropped = {CONDITIONS[i][0]: load_prep(i)["dropped"] for i in range(len(CONDITIONS))
                   if "drop" in CONDITIONS[i][1]}
        res = combine(clean, ablate, train, dropped)
        with open(result_path(), "wb") as handle:
            pickle.dump(res, handle)
        res["entries"].to_csv(PHASE2_DIR / "stage10b_entries.csv", index=False)
        from app.reid.phase2_report import write_report

        print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

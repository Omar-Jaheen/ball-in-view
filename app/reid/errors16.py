"""Read-only error breakdown of the Stage 16 baseline: (b) re-anchoring to roster zones (margin 100, w = 1), seed 42.

Re-runs the (b) replay of each of the 36 development matches with its Stage 16 outer-fold ranker (seed 42 only) and
records the label of every in-view row (the saved Stage 16 results keep entry-level answers only). Each match's
chained top-1 must equal the saved Stage 16 ``off`` arm (seed 42) exactly. Nothing here changes a result or a rule;
truth is joined only after the replay.

    python -m app.reid errors16 --fold K      # replay the fold's matches, save per-row labels (git-ignored)
    python -m app.reid errors16 --analyse     # tables (markdown on stdout)
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time

import numpy as np
import pandas as pd

from app.reid import chained_final as F
from app.reid import stage16 as G
from app.reid.chain_plus import ANCHOR_EVERY_FRAMES, ANCHOR_MIN_PLAYERS
from app.reid.stage13 import log

SEED = 42
LINE = {"GK": "GK", "LB": "DEF", "RB": "DEF", "LWB": "DEF", "RWB": "DEF", "LCB": "DEF", "MCB": "DEF", "RCB": "DEF",
        "CB": "DEF", "DM": "MID", "CM": "MID", "AM": "MID", "LM": "MID", "RM": "MID", "LW": "FWD", "RW": "FWD",
        "CF": "FWD"}
CATS = ("swap of two on screen", "owner on screen, longer cycle", "owner off screen", "shared on screen")


def path(m):
    return G.PHASE3_DIR / f"errors16_match{int(m)}.pkl"


class Recording(G.DF.DeferChain):
    """(b) exactly (tau = 0), plus a log of the re-anchoring relabels (stay, frame)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.anchor_log = []

    def _anchor(self, frame, opts):
        before = [len(t) for t in self.timelines]
        super()._anchor(frame, opts)
        for s, (n, t) in enumerate(zip(before, self.timelines)):
            if len(t) > n:
                self.anchor_log.append((s, int(frame)))


def rows_of(obs, chain) -> pd.DataFrame:
    """Per in-view row: frame, stay, team, x, y, period, play time, truth, label."""
    st = chain.stays.copy()
    st["true_real_id"] = F.truth_of_stays(obs, st)
    by = obs.built.history.by_slot
    parts = []
    for stay, r in enumerate(st.itertuples()):
        a = by[int(r.slot)]
        lo, hi = int(r.start_idx), int(r.end_idx)
        f = a["frame_index"][lo:hi]
        steps = sorted(chain.timelines[stay], key=lambda s: s[0])
        starts = np.array([s for s, _ in steps])
        vals = np.array([v for _, v in steps], dtype=np.int64)
        pos = np.searchsorted(starts, f, side="right") - 1
        lab = np.where(pos >= 0, vals[np.maximum(pos, 0)], -1)
        parts.append(pd.DataFrame({"frame": f.astype(np.int64), "stay": stay, "team": str(r.team),
                                   "x": a["x"][lo:hi], "y": a["y"][lo:hi], "period": a["period"][lo:hi],
                                   "truth": int(r.true_real_id), "label": lab}))
    out = pd.concat(parts, ignore_index=True)
    return out.assign(t=obs.built.clock.reindex(out.frame.to_numpy()).to_numpy())


def fold(k: int) -> None:
    D = G.Data()
    blocks = F.final_blocks()
    train_ids, test = G.outer_split(k)
    saved = {r["match"]: r for r in G.load(f"outer{k}")["runs"] if r["seed"] == SEED and r["variant"] == "off"}
    t0 = time.perf_counter()
    tr = G.fit_fold(D, train_ids, (SEED,))
    log(f"  errors16 fold {k}: fitted ({time.perf_counter() - t0:.0f} s)")
    for m in test:
        built = D.rebuild(m)
        obs = F.observe(built)
        lu = D.lineup(m, built)
        chain = Recording(obs, lu, tr["anchor_zones"], G.W)
        cost = F.label_cost_fn(tr["models"][SEED], tr["setting"], chain, blocks, None)
        result = chain.run_plus(cost, chain.options(G.MARGIN))
        r = G.hits_rows(obs, chain, result)
        old = saved[m]["metrics"]["by_kind"]["re_entry"]
        if (r["hits"], r["n"]) != (int(old["correct"]), int(old["n"])):
            raise SystemExit(f"match {m}: replay {r['hits']}/{r['n']} differs from saved {old['correct']}/{old['n']}")
        rows = rows_of(obs, chain)
        with open(path(m), "wb") as h:
            pickle.dump({"match": m, "fold": k, "rows": rows, "anchor_log": chain.anchor_log,
                         "stay_start": chain.s_start.copy(), "predicted_stays": sorted(chain.predicted_stays),
                         "groups": dict(lu.groups), "side": dict(lu.side), "attack": dict(lu.attack),
                         "zones": tr["anchor_zones"], "hits": r}, h)
        log(f"  errors16 {m}: {r['hits']}/{r['n']} matches saved; {len(rows):,} rows")
        del built, obs, chain
    log(f"errors16 fold {k} done")


# --------------------------------------------------------------------------- #
# Analysis (truth used only here).
# --------------------------------------------------------------------------- #


def classify(rows: pd.DataFrame) -> np.ndarray:
    """Category per row: -2 right, -1 unknown, 0..3 = CATS for wrong labelled rows."""
    cat = np.full(len(rows), -2, dtype=np.int8)
    lab, tru = rows.label.to_numpy(), rows.truth.to_numpy()
    cat[lab < 0] = -1
    wrong = (lab >= 0) & (lab != tru)
    # per (frame, team): who holds which label, who truly owns which label
    key = rows.frame.to_numpy() * 2 + (rows.team.to_numpy() == rows.team.iat[0])
    df = pd.DataFrame({"k": key, "lab": lab, "tru": tru})
    labelled = df[df.lab >= 0]
    dup = labelled.duplicated(["k", "lab"], keep=False)
    is_dup = pd.Series(False, index=df.index)
    is_dup[labelled.index[dup.to_numpy()]] = True
    owner = df[["k", "tru", "lab"]].drop_duplicates(["k", "tru"]).rename(columns={"tru": "lab", "lab": "owner_holds"})
    j = df[["k", "lab"]].merge(owner, on=["k", "lab"], how="left")
    holds = j.owner_holds.to_numpy()                           # label held by the true owner of this row's label
    on = ~np.isnan(holds)
    cat[wrong & is_dup.to_numpy()] = 3
    rest = wrong & ~is_dup.to_numpy()
    cat[rest & on & (np.nan_to_num(holds, nan=-9) == tru)] = 0
    cat[rest & on & (np.nan_to_num(holds, nan=-9) != tru)] = 1
    cat[rest & ~on] = 2
    return cat


def own_name_busy(rows: pd.DataFrame, cat: np.ndarray) -> np.ndarray:
    """For 'owner off screen' rows: is the player's own true name held by someone on screen?"""
    key = rows.frame.to_numpy() * 2 + (rows.team.to_numpy() == rows.team.iat[0])
    lab = rows.label.to_numpy()
    held = pd.MultiIndex.from_arrays([key[lab >= 0], lab[lab >= 0]])
    i = np.flatnonzero(cat == 2)
    return pd.MultiIndex.from_arrays([key[i], rows.truth.to_numpy()[i]]).isin(held)


def zone_distances(d: dict, rows: pd.DataFrame, cat: np.ndarray) -> pd.DataFrame:
    """Once per second: distance (spread units and metres) of each labelled player to his label's expected point and
    to his true label's expected point (zone + the team's median shift over its labelled players, as (b))."""
    z, groups, attack = d["zones"], d["groups"], d["attack"]
    sel = (rows.frame.to_numpy() % ANCHOR_EVERY_FRAMES == 0) & (rows.label.to_numpy() >= 0)
    r = rows[sel].assign(cat=cat[sel])
    out = []
    for (frame, team), g in r.groupby(["frame", "team"], sort=False):
        if len(g) < ANCHOR_MIN_PLAYERS:
            continue
        period = int(g.period.iat[0])
        fac = attack[str(team)] * (1.0 if period % 2 == 1 else -1.0)
        lab = g.label.to_numpy()
        tru = g.truth.to_numpy()
        if not all(int(x) in groups for x in np.r_[lab, tru]):
            continue
        zl, sl = z.arrays([groups[int(x)] for x in lab])
        zt, st = z.arrays([groups[int(x)] for x in tru])
        p = g[["x", "y"]].to_numpy()
        shift = np.median(p - zl * fac, axis=0)
        el, et = zl * fac + shift, zt * fac + shift
        out.append(pd.DataFrame({
            "cat": g.cat.to_numpy(), "same_group": [groups[int(a)] == groups[int(b)] for a, b in zip(lab, tru)],
            "d_label": np.sqrt((((p - el) / sl) ** 2).sum(1)), "d_true": np.sqrt((((p - et) / st) ** 2).sum(1)),
            "m_label": np.sqrt(((p - el) ** 2).sum(1)), "m_true": np.sqrt(((p - et) ** 2).sum(1))}))
    return pd.concat(out, ignore_index=True)


def episodes(d: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Wrong-name episodes per person: a run of his in-view rows with a wrong (non-empty) name, carried across his
    times off screen; ends at his next right row (cause: re-anchoring if the name changed inside the same time on
    screen at a re-anchoring check, else a re-entry), at an unknown row, or never (end of the match)."""
    anchor = set(map(tuple, d["anchor_log"]))
    out = []
    for (team, t), g in rows.groupby(["team", "truth"], sort=False):
        g = g.sort_values("frame", kind="stable")
        lab, fr, stay, clk = g.label.to_numpy(), g.frame.to_numpy(), g.stay.to_numpy(), g.t.to_numpy()
        state = np.where(lab == t, 0, np.where(lab < 0, 2, 1))      # 0 right, 1 wrong, 2 unknown
        starts = np.flatnonzero((state == 1) & np.r_[True, state[:-1] != 1])
        for s in starts:
            e = s
            while e + 1 < len(state) and state[e + 1] == 1:
                e += 1
            nxt = e + 1
            if nxt >= len(state):
                how, end_t = "never (end of match)", clk[e]
            elif state[nxt] == 2:
                how, end_t = "became unknown", clk[nxt]
            elif stay[nxt] == stay[e] and (int(stay[nxt]), int(fr[nxt])) in anchor:
                how, end_t = "re-anchoring", clk[nxt]
            elif stay[nxt] != stay[e]:
                how, end_t = "re-entry", clk[nxt]
            else:
                how, end_t = "other relabel", clk[nxt]
            out.append({"match": d["match"], "truth": int(t), "start_t": float(clk[s]), "length_s": float(end_t - clk[s]),
                        "in_view_rows": int(e - s + 1), "how": how, "half": int(g.period.iat[s])})
    return pd.DataFrame(out)


HOLD_S = 120.0


def relabels(rows: pd.DataFrame, anchor_log) -> dict:
    """Re-anchoring moves per person: fix (wrong -> right), break (right -> wrong), swap (wrong -> wrong); a fix
    holds if the person shows no wrong name for HOLD_S seconds after it (fixes with less match left are not
    counted)."""
    anchor = set(map(tuple, anchor_log))
    out = {"fix": 0, "break": 0, "swap": 0, "fix_checked": 0, "fix_held": 0}
    end_t = float(rows.t.max())
    for (team, t), g in rows.groupby(["team", "truth"], sort=False):
        g = g.sort_values("frame", kind="stable")
        lab, fr, st, clk = g.label.to_numpy(), g.frame.to_numpy(), g.stay.to_numpy(), g.t.to_numpy()
        ok = lab == t
        wrong_t = clk[(lab >= 0) & ~ok]
        for i in np.flatnonzero((st[1:] == st[:-1]) & (lab[1:] != lab[:-1])) + 1:
            if (int(st[i]), int(fr[i])) not in anchor:
                continue
            if ok[i] and not ok[i - 1]:
                out["fix"] += 1
                if clk[i] + HOLD_S <= end_t:
                    out["fix_checked"] += 1
                    j = np.searchsorted(wrong_t, clk[i], side="left")
                    out["fix_held"] += int(j >= len(wrong_t) or wrong_t[j] > clk[i] + HOLD_S)
            elif ok[i - 1] and not ok[i]:
                out["break"] += 1
            else:
                out["swap"] += 1
    return out


def compact(m: int, rows: pd.DataFrame, anchor_log) -> dict:
    """Small per-match summary of the breakdown (stored by the Stage 17 outer jobs)."""
    cat = classify(rows)
    cnt = np.array([int((cat == c).sum()) for c in (-2, -1, 0, 1, 2, 3)], dtype=np.int64)
    b = own_name_busy(rows, cat)
    return {"cnt": cnt, "busy": np.array([int(b.sum()), int((~b).sum())]),
            "eps": episodes({"match": m, "anchor_log": anchor_log}, rows), "relabels": relabels(rows, anchor_log)}


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def analyse() -> None:
    cnt = np.zeros(6, dtype=np.int64)        # right, unknown, 4 cats
    busy = np.zeros(2, dtype=np.int64)
    pair = {}
    timebin = {}
    dist, eps = [], []
    for k in range(G.N):
        for m in G.FOLDS36[k]:
            with open(path(m), "rb") as h:
                d = pickle.load(h)
            rows = d["rows"]
            cat = classify(rows)
            for c, i in ((-2, 0), (-1, 1), (0, 2), (1, 3), (2, 4), (3, 5)):
                cnt[i] += int((cat == c).sum())
            b = own_name_busy(rows, cat)
            busy += [int(b.sum()), int((~b).sum())]
            g = d["groups"]
            w = cat >= 0
            lab, tru = rows.label.to_numpy()[w], rows.truth.to_numpy()[w]
            ga, gb = pd.Series(lab).map(g), pd.Series(tru).map(g)
            rel = np.where(ga.to_numpy() == gb.to_numpy(), "same group",
                           np.where(ga.map(LINE).to_numpy() == gb.map(LINE).to_numpy(), "same line", "different line"))
            for r_, c_ in zip(*np.unique(np.c_[rel, cat[w].astype(str)], axis=0, return_counts=True)):
                pair[tuple(r_)] = pair.get(tuple(r_), 0) + int(c_)
            per = rows.period.to_numpy()
            t0 = {p: rows.t[per == p].min() for p in np.unique(per)}
            minute = (rows.t.to_numpy() - np.array([t0[p] for p in per])) / 60.0
            tb = np.minimum(minute // 15, 3).astype(int)
            df = pd.DataFrame({"half": per, "bin": tb, "cat": cat})
            for key, n in df.groupby(["half", "bin", "cat"]).size().items():
                timebin[key] = timebin.get(key, 0) + int(n)
            dist.append(zone_distances(d, rows, cat))
            eps.append(episodes(d, rows))
            log(f"  analysed {m}")
    with open(G.PHASE3_DIR / "errors16_summary.pkl", "wb") as h:
        pickle.dump({"cnt": cnt, "busy": busy, "pair": pair, "timebin": timebin,
                     "dist": pd.concat(dist, ignore_index=True), "eps": pd.concat(eps, ignore_index=True)}, h)
    report()


def report() -> None:
    with open(G.PHASE3_DIR / "errors16_summary.pkl", "rb") as h:
        s = pickle.load(h)
    cnt, busy, pair, timebin, dist, eps = s["cnt"], s["busy"], s["pair"], s["timebin"], s["dist"], s["eps"]
    total, wrong, notright = cnt.sum(), cnt[2:].sum(), cnt[1:].sum()
    P = print
    P(f"rows {total:,}; right {pct(cnt[0], total):.1f}%; unknown {pct(cnt[1], total):.1f}%; wrong {pct(wrong, total):.1f}%\n")
    P("| Category | Rows | % of wrong labelled | % of all not-right |\n| :--- | ---: | ---: | ---: |")
    for i, name in enumerate(CATS):
        P(f"| {name} | {cnt[2 + i]:,} | {pct(cnt[2 + i], wrong):.1f} | {pct(cnt[2 + i], notright):.1f} |")
    P(f"| unknown | {cnt[1]:,} | - | {pct(cnt[1], notright):.1f} |")
    P(f"\nowner off screen: own true name held by someone on screen {pct(busy[0], busy.sum()):.1f}%, free {pct(busy[1], busy.sum()):.1f}%\n")
    P("| Label vs true position | " + " | ".join(CATS) + " | all wrong |\n| :--- |" + " ---: |" * 5)
    for rel in ("same group", "same line", "different line"):
        v = [pair.get((rel, str(c)), 0) for c in range(4)]
        P(f"| {rel} | " + " | ".join(f"{pct(x, cnt[2 + c]):.1f}" for c, x in enumerate(v)) + f" | {pct(sum(v), wrong):.1f} |")
    P("\n| Half, minute | right % | unknown % | wrong % | of wrong: swap / cycle / off screen / shared % |\n| :--- | ---: | ---: | ---: | :--- |")
    for half in (1, 2):
        for b in range(4):
            v = {c: timebin.get((half, b, c), 0) for c in (-2, -1, 0, 1, 2, 3)}
            n, wv = sum(v.values()), sum(v[c] for c in range(4))
            if not n:
                continue
            lab = f"{15 * b}-{15 * b + 15}" if b < 3 else "45+"
            P(f"| {half}, {lab} | {pct(v[-2], n):.1f} | {pct(v[-1], n):.1f} | {pct(wv, n):.1f} | "
              + " / ".join(f"{pct(v[c], wv):.0f}" for c in range(4)) + " |")
    P("\nZone distances (once per second; spread units; metres in brackets):\n")
    P("| Rows | n | to label's zone, median | to true label's zone, median | true zone closer % | same group % |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
    for name, sel in [("right names", dist.cat == -2)] + [(CATS[c], dist.cat == c) for c in range(3)]:
        x = dist[sel]
        P(f"| {name} | {len(x):,} | {x.d_label.median():.2f} ({x.m_label.median():.1f} m) | "
          f"{x.d_true.median():.2f} ({x.m_true.median():.1f} m) | {pct((x.d_true < x.d_label).sum(), len(x)):.1f} | "
          f"{pct(x.same_group.sum(), len(x)):.1f} |")
    for c in range(3):
        x = dist[(dist.cat == c) & ~dist.same_group]
        P(f"| {CATS[c]}, different group only | {len(x):,} | {x.d_label.median():.2f} ({x.m_label.median():.1f} m) | "
          f"{x.d_true.median():.2f} ({x.m_true.median():.1f} m) | {pct((x.d_true < x.d_label).sum(), len(x)):.1f} | 0 |")
    P(f"\nright names: 90th pct distance to own zone {dist[dist.cat == -2].d_label.quantile(0.9):.2f}")
    for c in range(3):
        x = dist[dist.cat == c]
        P(f"{CATS[c]}: share beyond the right names' 90th pct {pct((x.d_label > dist[dist.cat == -2].d_label.quantile(0.9)).sum(), len(x)):.1f}%")
    P(f"\nEpisodes: {len(eps):,} ({len(eps) / 36:.0f} per match)\n")
    P("| Ended by | Episodes % | Median length s | Mean length s | 90th pct s | share of wrong time % |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
    tot = eps.length_s.sum()
    for how, g in eps.groupby("how"):
        P(f"| {how} | {pct(len(g), len(eps)):.1f} | {g.length_s.median():.1f} | {g.length_s.mean():.1f} | "
          f"{g.length_s.quantile(0.9):.1f} | {pct(g.length_s.sum(), tot):.1f} |")
    P(f"| all | 100 | {eps.length_s.median():.1f} | {eps.length_s.mean():.1f} | {eps.length_s.quantile(0.9):.1f} | 100 |")
    lb = pd.cut(eps.length_s, [-1, 5, 30, 120, 600, 1e9], labels=["<5 s", "5-30 s", "30 s-2 min", "2-10 min", "10 min+"])
    P("\n| Length | Episodes % | share of wrong time % |\n| :--- | ---: | ---: |")
    for b, g in eps.groupby(lb, observed=True):
        P(f"| {b} | {pct(len(g), len(eps)):.1f} | {pct(g.length_s.sum(), tot):.1f} |")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="errors16")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if a.fold is not None:
        fold(a.fold)
    elif a.analyse:
        analyse()
    elif a.report:
        report()


if __name__ == "__main__":
    main(sys.argv[1:])

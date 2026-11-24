"""Precompute the web app's re-ID overlay for one match.

Simple picture
--------------
The replay app shows each player's display ID (``app_player_id``). For the
overlay we replay one test match exactly as the live system would (chained
mode: our own earlier answers feed later ones) with the best live setup from
Stage 7: **Hybrid (XGBoost + Kalman) with team re-anchoring**. The model and
the Kalman settings are trained / tuned on the *other* matches only, and the
re-anchoring margin is the one Stage 7 chose for this test match on the
training matches only (nested), read from ``reports/stage7/``.

For every stay (one continuous time in view of one player) the file lists the
display ID, the true real ID (to colour the answer ✓ / ✗) and the label
timeline: the predicted real ID from each frame on (re-anchoring can change a
label in the middle of a stay). The web server only reads this file.

    python -m app.reid overlay --match 3812 [--anchor-margin 100]

Writes ``exports/<match>/reid_overlay.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid.chain_plus import ChainOptions, ChainPlus, cost_function
from app.reid.evaluate import score
from app.reid.id_metrics import id_metrics, row_labels

from app.export_store import REID_OVERLAY_JSON as OVERLAY_JSON   # the file the web server reads
OVERLAY_VERSION = 1
METHOD = "Hybrid (XGBoost + Kalman)"
DEFAULT_MATCHES = ("3812", "3813", "3814")


def tuned_anchor_margin(test_id: int, method: str = METHOD) -> float | None:
    """The re-anchoring margin Stage 7 chose for this test match (on its training matches only), if computed."""
    from app.reid.improve import load_results

    for result in load_results():
        if result["step"] == "anchor" and result["method"] == method and int(result["match_id"]) == int(test_id):
            return float(result["value"])
    return None


def stored_anchor_top1(test_id: int, method: str = METHOD) -> float | None:
    """Re-entry top-1 (%) of the same run as stored by Stage 7, to check the overlay reproduces it."""
    from app.reid.improve import load_results

    for result in load_results():
        if result["step"] == "anchor" and result["method"] == method and int(result["match_id"]) == int(test_id):
            s = result["scores"]
            return 100.0 * float(s.top1[s.kind == "re_entry"].mean())
    return None


def clean_steps(steps: list[tuple[int, int]]) -> list[list[int]]:
    """Timeline steps sorted by frame; at one frame the later change wins; repeats of the same label dropped."""
    by_frame: dict[int, int] = {}
    for frame, label in sorted(steps, key=lambda step: step[0]):      # stable: later changes at one frame win
        by_frame[int(frame)] = int(label)
    out: list[list[int]] = []
    for frame in sorted(by_frame):
        if not out or out[-1][1] != by_frame[frame]:
            out.append([frame, by_frame[frame]])
    return out


def stay_segments(chain: ChainPlus, players: pd.DataFrame) -> list[list[tuple[int, int, int]]]:
    """Per stay: ``[(start, end, display ID)]``, one piece per display ID.

    The app can hand out a new display ID while the export still counts the player as in view (the app's own
    camera can differ from the export's for a frame or two), so one stay may show several display IDs.
    """
    seen = players[players.in_synthetic_cam == 1].sort_values(["player_slot", "frame_index"])
    by_slot = {int(slot): (g.frame_index.to_numpy(np.int64), g.app_player_id.to_numpy())
               for slot, g in seen.groupby("player_slot", observed=True)}
    out = []
    for slot, start, end in zip(chain.s_slot, chain.s_start, chain.s_end):
        frames, ids = by_slot[int(slot)]
        lo, hi = np.searchsorted(frames, int(start)), np.searchsorted(frames, int(end), side="right")
        f, pid = frames[lo:hi], ids[lo:hi]
        if len(f) != int(end) - int(start) + 1 or pd.isna(pid).any():
            raise ValueError(f"slot {slot}: stay {start}-{end} does not match the in-view rows")
        cuts = np.flatnonzero(pid[1:] != pid[:-1]) + 1
        starts, stops = np.r_[0, cuts], np.r_[cuts, len(f)]
        out.append([(int(f[a]), int(f[b - 1]), int(pid[a])) for a, b in zip(starts, stops)])
    return out


def overlay_payload(built, chain: ChainPlus, result, *, train_ids, anchor_margin: float, segments) -> dict:
    """The JSON written for the web app (pure function of one finished replay)."""
    scores = score(result.entries, result.predictions)
    re = scores[scores.kind == "re_entry"]
    ids = id_metrics(row_labels(chain.stays, chain.history.base.by_slot, result.timelines))
    stays = []
    for s in range(len(chain.stays)):
        steps = clean_steps(result.timelines[s])
        for start, end, player_id in segments[s]:            # one record per display ID shown during the stay
            stays.append({
                "playerId": player_id,
                "slot": int(chain.s_slot[s]),
                "team": str(chain.s_team[s]),
                "start": start,
                "end": end,
                "truth": int(chain.stays.true_real_id.iat[s]),
                "given": s not in chain.predicted_stays,     # kick-off / starter's first entry: known for free
                "steps": steps,
            })
    return {
        "version": OVERLAY_VERSION,
        "matchId": str(built.match_id),
        "method": METHOD,
        "mode": "chained (live): own earlier answers feed later ones",
        "option": f"team re-anchoring, margin {anchor_margin:g} m² (chosen on the training matches only)",
        "trainMatches": [int(m) for m in train_ids],
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": {
            "reEntries": int(len(re)),
            "top1Pct": round(100.0 * float(re.top1.mean()), 2),
            "top3Pct": round(100.0 * float(re.top3.mean()), 2),
            "idf1Pct": round(ids["idf1_pct"], 2),
            "frameAccuracyPct": round(ids["frame_accuracy_pct"], 2),
            "idSwitches": int(ids["id_switches"]),
            "anchorRelabels": int(result.counters.get("anchor_relabels", 0)),
        },
        "staysSplitByDisplayId": int(sum(len(pieces) > 1 for pieces in segments)),
        "stays": stays,
    }


def build_overlay(test_id, match_ids=DEFAULT_MATCHES, anchor_margin: float | None = None,
                  export_dir=None, data_dir=None, log=print) -> dict:
    from app.reid import improve

    match_ids = [int(m) for m in match_ids]
    test_id = int(test_id)
    if test_id not in match_ids:
        raise SystemExit(f"--match {test_id} must be one of --matches {match_ids}")
    if anchor_margin is None:
        anchor_margin = tuned_anchor_margin(test_id)
        if anchor_margin is None:
            raise SystemExit("No Stage 7 result for this match: run `python -m app.reid improve --step anchor` "
                             "or pass --anchor-margin.")
    started = time.perf_counter()
    improve._load(match_ids, export_dir, data_dir)
    builts = {m: improve._BUILTS[m] for m in match_ids}
    test = builts[test_id]
    train_ids = [m for m in match_ids if m != test_id]
    method = improve.make_method(METHOD, {m: b.pitch for m, b in builts.items()})
    cost = cost_function(method, test, [builts[m] for m in train_ids])          # trained on the other matches
    log(f"trained {METHOD} on {train_ids} ({time.perf_counter() - started:.0f} s)")
    chain = ChainPlus(test, strict=True)
    result = chain.run_plus(cost, ChainOptions(anchor_margin=anchor_margin))
    payload = overlay_payload(test, chain, result, train_ids=train_ids, anchor_margin=anchor_margin,
                              segments=stay_segments(chain, test.players))
    log(f"replayed match {test_id} in chained mode ({time.perf_counter() - started:.0f} s)")
    return payload


def write_overlay(payload: dict, export_dir=None) -> Path:
    from app.export_camera import DEFAULT_EXPORT_ROOT

    folder = Path(export_dir) if export_dir else DEFAULT_EXPORT_ROOT
    path = folder / payload["matchId"] / OVERLAY_JSON
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid overlay",
                                     description="Precompute the re-ID overlay for the web app.")
    parser.add_argument("--match", default="3812")
    parser.add_argument("--matches", nargs="+", default=list(DEFAULT_MATCHES))
    parser.add_argument("--anchor-margin", type=float, help="default: the value Stage 7 tuned for this match")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    payload = build_overlay(args.match, args.matches, args.anchor_margin, args.export_dir, args.data_dir)
    path = write_overlay(payload, args.export_dir)
    s = payload["summary"]
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(payload['stays']):,} records; "
          f"{payload['staysSplitByDisplayId']} stays show more than one display ID)")
    print(f"re-entry top-1 {s['top1Pct']:.2f}% on {s['reEntries']:,} re-entries, IDF1 {s['idf1Pct']:.2f}%")
    stored = stored_anchor_top1(int(args.match))
    if stored is not None and args.anchor_margin is None:
        same = math.isclose(stored, s["top1Pct"], abs_tol=0.005)
        print(f"Stage 7 stored result for the same run: {stored:.2f}% -> {'reproduced' if same else 'DIFFERENT'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

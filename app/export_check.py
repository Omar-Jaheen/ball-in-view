"""Check a camera export against the running app on random source frames.

For each sampled frame this starts ``app.server``'s HTTP service (with its own
``FrameStream``), requests the frame by source index through the public
``/api/matches/{id}/frames`` route, and compares every player with the export:

* position (x, y) and the app's playerId;
* inside/outside of the synthetic camera, classified two ways from the APP's
  data: the backend's ``_camera_triangle``/``_point_in_triangle`` (using the
  stream's held ball), and the frontend's own ``services/web/src/geometry.ts``
  run under Node (skipped with --no-node).

Usage::

    python -m app.export_check --match 3812 --samples 250
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

from app.data_source import ROOT, Dataset, _camera_triangle, _point_in_triangle
from app.export_camera import ARRAYS_NPZ, DEFAULT_EXPORT_ROOT, META_JSON
from app.server import RequestHandler, SimulatorServer

GEOMETRY_TS = ROOT / "services" / "web" / "src" / "geometry.ts"
POSITION_TOLERANCE_M = 1e-4  # float32 storage of 3-decimal source values

_NODE_CLASSIFIER = r"""
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const geometry = await import(pathToFileURL(process.argv[1]).href);
const input = JSON.parse(readFileSync(0, "utf8"));
const out = input.cases.map(({ ball, point }) => {
  const direction = geometry.cameraDirectionToBall(ball, input.pitch);
  const triangle = direction ? geometry.cameraTriangleForBall(ball, direction, input.pitch) : null;
  return triangle ? (geometry.pointInTriangle(point, triangle) ? 1 : 0) : -1;
});
process.stdout.write(JSON.stringify(out));
"""


class _QuietHandler(RequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - BaseHTTPRequestHandler signature
        pass


def _classify_with_frontend(cases: list[dict[str, Any]], pitch: dict[str, float]) -> list[int]:
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is not on PATH; rerun with --no-node.")
    result = subprocess.run(
        [node, "--input-type=module", "-e", _NODE_CLASSIFIER, str(GEOMETRY_TS)],
        input=json.dumps({"cases": cases, "pitch": pitch}),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Node classifier failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def check_export(
    match_id: str,
    *,
    samples: int = 250,
    seed: int = 20221121,
    data_dir: str | None = None,
    export_root: str | Path | None = None,
    use_node: bool = True,
    duplicate_samples: int = 10,
    log: Any = print,
) -> dict[str, Any]:
    import numpy as np

    export_dir = Path(export_root or DEFAULT_EXPORT_ROOT) / str(match_id)
    meta = json.loads((export_dir / META_JSON).read_text(encoding="utf-8"))
    with np.load(export_dir / ARRAYS_NPZ) as data:
        arrays = {key: data[key] for key in data.files}
    frame_index = arrays["frame_index"]
    slot_by_key = {(info["team"], info["jersey_str"]): info["slot"] for info in meta["slots"]}
    pitch = {"length": meta["pitch"]["length_m"], "width": meta["pitch"]["width_m"]}

    rng = random.Random(seed)
    picked_set = set(rng.sample(range(len(frame_index)), min(samples, len(frame_index))))
    # Always include a few frames where the source lists every jersey twice.
    try:
        import pandas as pd

        frames_table = pd.read_parquet(export_dir / "frames.parquet", columns=["n_players_home", "n_players_away"])
        dup_columns = list(np.flatnonzero((frames_table.n_players_home.values > 11) | (frames_table.n_players_away.values > 11)))
        picked_set.update(rng.sample(dup_columns, min(duplicate_samples, len(dup_columns))))
    except ImportError:
        pass
    picked = sorted(picked_set)

    dataset = Dataset(data_dir if data_dir is not None else meta.get("data_dir"))
    server = SimulatorServer(("127.0.0.1", 0), dataset)
    server.RequestHandlerClass = _QuietHandler
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    counts = {
        "frames": 0, "player_rows": 0, "position_mismatch": 0, "app_id_mismatch": 0,
        "incam_mismatch_backend": 0, "incam_mismatch_frontend": 0, "missing_in_export": 0,
        "inside": 0, "outside": 0, "unknown": 0, "held_frames": 0, "duplicate_entries": 0,
        "duplicate_mismatch": 0,
    }
    duplicate_checks: list[tuple[int, int, dict[str, Any], Any]] = []
    examples: list[str] = []
    cases: list[dict[str, Any]] = []
    case_expect: list[tuple[int, str]] = []
    try:
        for done, column in enumerate(picked, 1):
            source_index = int(frame_index[column])
            url = f"{base}/api/matches/{match_id}/frames?atIndex={source_index}&limit=1"
            with urllib.request.urlopen(url, timeout=600) as response:
                payload = json.load(response)
            frame = payload["frames"][0]
            if frame["frameIndex"] != source_index:
                raise RuntimeError(f"App returned frame {frame['frameIndex']} for index {source_index}.")
            with server.frame_lock:
                held_ball = server.frame_stream.latest_ball  # the stream stopped exactly at this frame
            counts["frames"] += 1
            if frame["ball"] is None and held_ball is not None:
                counts["held_frames"] += 1
            triangle = _camera_triangle(held_ball, pitch) if held_ball is not None else None
            seen: set[tuple[str, str]] = set()
            for side in ("home", "away"):
                for player in frame[f"{side}Players"]:
                    counts["player_rows"] += 1
                    slot = slot_by_key.get((side, player["jersey"]))
                    if slot is None:
                        counts["missing_in_export"] += 1
                        continue
                    if (side, player["jersey"]) in seen:
                        # Source lists this jersey twice; the npz holds the first copy
                        # (players.parquet keeps both, dup_rank > 0). Checked via parquet below.
                        counts["duplicate_entries"] += 1
                        duplicate_checks.append((source_index, slot, player, held_ball))
                        continue
                    seen.add((side, player["jersey"]))
                    ex_x, ex_y = (float(v) for v in arrays["positions"][slot, column])
                    ex_cam = int(arrays["in_synthetic_cam"][slot, column])
                    ex_pid = int(arrays["app_player_id"][slot, column])
                    position = player["position"]
                    label = f"frame {source_index} {side} #{player['jersey']} (slot {slot})"
                    if position is None:
                        same_pos = np.isnan(ex_x) and np.isnan(ex_y)
                    else:
                        same_pos = abs(ex_x - position["x"]) <= POSITION_TOLERANCE_M and abs(ex_y - position["y"]) <= POSITION_TOLERANCE_M
                    if not same_pos:
                        counts["position_mismatch"] += 1
                        examples.append(f"{label}: position app={position} export=({ex_x}, {ex_y})")
                    if ex_pid != player["playerId"]:
                        counts["app_id_mismatch"] += 1
                        examples.append(f"{label}: playerId app={player['playerId']} export={ex_pid}")
                    app_cam = -1 if position is None or triangle is None else int(_point_in_triangle(position, triangle))
                    counts[{1: "inside", 0: "outside", -1: "unknown"}[app_cam]] += 1
                    if app_cam != ex_cam:
                        counts["incam_mismatch_backend"] += 1
                        examples.append(f"{label}: in_synthetic_cam app={app_cam} export={ex_cam}")
                    if use_node:
                        if position is None or held_ball is None:
                            if ex_cam != -1:
                                counts["incam_mismatch_frontend"] += 1
                        else:
                            cases.append({"ball": held_ball, "point": position})
                            case_expect.append((ex_cam, label))
            if done % 50 == 0 or done == len(picked):
                log(f"  checked {done}/{len(picked)} frames (source index {source_index})")
        if duplicate_checks:
            import pandas as pd

            wanted = sorted({index for index, *_ in duplicate_checks})
            table = pd.read_parquet(
                export_dir / "players.parquet",
                columns=["frame_index", "player_slot", "dup_rank", "x", "y", "in_synthetic_cam", "app_player_id"],
                filters=[("frame_index", "in", wanted), ("dup_rank", ">", 0)],
            )
            lookup = {(int(r.frame_index), int(r.player_slot)): r for r in table.itertuples()}
            for index, slot, player, ball in duplicate_checks:
                row = lookup.get((index, slot))
                position = player["position"]
                tri = _camera_triangle(ball, pitch) if ball is not None else None
                app_cam = -1 if position is None or tri is None else int(_point_in_triangle(position, tri))
                ex_cam = -1 if row is None or pd.isna(row.in_synthetic_cam) else int(row.in_synthetic_cam)
                ok = (
                    row is not None and position is not None
                    and abs(row.x - position["x"]) <= POSITION_TOLERANCE_M and abs(row.y - position["y"]) <= POSITION_TOLERANCE_M
                    and app_cam == ex_cam and int(row.app_player_id) == player["playerId"]
                )
                if not ok:
                    counts["duplicate_mismatch"] += 1
                    examples.append(f"frame {index} slot {slot}: duplicate entry differs from players.parquet")
        if use_node and cases:
            results = _classify_with_frontend(cases, pitch)
            for value, (expected, label) in zip(results, case_expect):
                if value != expected:
                    counts["incam_mismatch_frontend"] += 1
                    examples.append(f"{label}: geometry.ts={value} export={expected}")
    finally:
        server.shutdown()
        server.server_close()

    counts["frontend_checked"] = use_node
    counts["examples"] = examples[:20]
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare a camera export with the app on random frames.")
    parser.add_argument("--match", required=True)
    parser.add_argument("--samples", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20221121)
    parser.add_argument("--data-dir")
    parser.add_argument("--export-dir", help="Export root (default: exports/).")
    parser.add_argument("--no-node", action="store_true", help="Skip the frontend geometry.ts classification.")
    args = parser.parse_args(argv)
    result = check_export(
        args.match, samples=args.samples, seed=args.seed, data_dir=args.data_dir,
        export_root=args.export_dir, use_node=not args.no_node,
    )
    print(json.dumps(result, indent=2))
    failures = sum(result[key] for key in ("position_mismatch", "app_id_mismatch", "incam_mismatch_backend", "incam_mismatch_frontend", "missing_in_export", "duplicate_mismatch"))
    print("PASS: 0 mismatches" if failures == 0 else f"FAIL: {failures} mismatches")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

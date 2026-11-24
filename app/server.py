"""Small loopback-only HTTP service for the match simulator."""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from app.data_source import DataError, Dataset, FrameStream
from app.export_store import ExportStore


ROOT = Path(__file__).resolve().parents[1]
WEB_DIST = ROOT / "services" / "web" / "dist"


class SimulatorServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], dataset: Dataset, export_root: str | Path | None = None):
        super().__init__(address, RequestHandler)
        self.dataset = dataset
        self.export_store = ExportStore(export_root)
        self.frame_stream = FrameStream(dataset)
        self.frame_lock = threading.Lock()

    def server_close(self) -> None:
        self.frame_stream.close()
        self.dataset.close()
        super().server_close()


class RequestHandler(BaseHTTPRequestHandler):
    server: SimulatorServer

    def _send_json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, error: DataError) -> None:
        payload = {
            "code": error.code,
            "message": str(error),
            "action": "Check the selected match and the local data path, then retry.",
        }
        command = getattr(error, "command", None)
        if command:
            payload["command"] = command
        self._send_json({"error": payload}, error.status)

    def _serve_static(self, request_path: str) -> None:
        if request_path == "/":
            index = WEB_DIST / "index.html"
            if not index.is_file():
                body = (
                    "<!doctype html><meta charset='utf-8'><title>Ball in View · Match Replay</title>"
                    "<p>Build the frontend with <code>npm --prefix services/web run build</code>, "
                    "or start its development server with <code>npm --prefix services/web run dev</code>.</p>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            target = index
        else:
            relative = unquote(request_path).lstrip("/")
            target = (WEB_DIST / relative).resolve()
            try:
                target.relative_to(WEB_DIST.resolve())
            except ValueError:
                self.send_error(404)
                return
            if not target.is_file():
                self.send_error(404)
                return
        body = target.read_bytes()
        content_type, _ = mimetypes.guess_type(str(target))
        self.send_response(200)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        try:
            if path == "/api/health":
                self._send_json({"ok": True})
                return
            if path == "/api/matches":
                self._send_json({"matches": self.server.dataset.list_matches()})
                return
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "matches":
                self._send_json(self.server.dataset.match_detail(parts[2]))
                return
            if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "events":
                match_id = parts[2]
                markers = self.server.dataset.event_markers(match_id)
                self._send_json({"matchId": match_id, "events": markers})
                return
            if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "export":
                self._send_json(self.server.export_store.summary(parts[2]))
                return
            if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "reid":
                self._send_json(self.server.export_store.reid_overlay(parts[2]))
                return
            if len(parts) == 5 and parts[:2] == ["api", "matches"] and parts[3:] == ["export", "frames"]:
                query = parse_qs(parsed.query)
                try:
                    slot = int(query["slot"][0])
                    if "frameIndex" in query:
                        from_index, count = int(query["frameIndex"][0]), 1
                    else:
                        from_index = int(query.get("fromIndex", ["0"])[0])
                        count = int(query.get("count", ["1"])[0])
                except (KeyError, ValueError) as exc:
                    raise DataError("Use numeric slot plus frameIndex, or fromIndex and count.", status=400, code="invalid_query") from exc
                self._send_json(self.server.export_store.frames(parts[2], slot, from_index, count))
                return
            if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "frames":
                query = parse_qs(parsed.query)
                try:
                    at_ms = float(query.get("atMs", ["0"])[0])
                    limit = int(query.get("limit", ["600"])[0])
                    at_index = int(query["atIndex"][0]) if "atIndex" in query else None
                except ValueError as exc:
                    raise DataError("Use numeric atMs, atIndex, and limit query parameters.", status=400, code="invalid_query") from exc
                with self.server.frame_lock:
                    response = self.server.frame_stream.read_at(parts[2], at_ms, limit, at_index)
                self._send_json(response)
                return
            if path.startswith("/api/"):
                self._send_json(
                    {"error": {"code": "not_found", "message": "API route not found.", "action": "Check the local app URL."}},
                    404,
                )
                return
            self._serve_static(path)
        except DataError as exc:
            self._send_error(exc)
        except (OSError, EOFError, ValueError) as exc:
            self._send_error(DataError(f"Local data request failed: {exc}", status=500, code="local_io_error"))

    def log_message(self, format: str, *args: object) -> None:
        print(f"[simulator] {self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local match tracking data service.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: loopback only).")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000).")
    parser.add_argument("--data-dir", help="Dataset folder or its parent. Also configurable with SOCCER_DATA_DIR.")
    parser.add_argument("--export-dir", help="Camera export root read by the Export check panel (default: exports/).")
    args = parser.parse_args()
    dataset = Dataset(args.data_dir)
    server = SimulatorServer((args.host, args.port), dataset, args.export_dir)
    print(f"Match data service listening at http://{args.host}:{args.port}")
    print(f"Dataset lookup: {dataset.data_dir} and split ZIP archives in {', '.join(map(str, dataset.archive_dirs))}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local match data service.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

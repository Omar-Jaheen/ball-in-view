"""Start the presentation + simulator on this laptop only.

    python -m reid.site.serve              # builds the data if needed, serves, opens the browser
    python -m reid.site.serve --rebuild    # rebuild the data first (about 1 minute)
    python -m reid.site.serve --no-browser --port 8765

The server listens on 127.0.0.1 only (not reachable from other machines) and serves the
reid/ folder, so the site can show the existing plots in reid/plots/. Stop it with Ctrl+C.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import webbrowser
from pathlib import Path

REID = Path(__file__).resolve().parent.parent
DATA = REID / "site" / "data"


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Serve the reid presentation and simulator locally")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--rebuild", action="store_true", help="rebuild reid/site/data first")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    if args.rebuild or not (DATA / "sim_data.js").exists() or not (DATA / "summaries.js").exists():
        print("Building the site data (about 1 minute)...")
        from .build_data import main as build_main

        build_main()

    handler = functools.partial(Handler, directory=str(REID))
    httpd = None
    for port in range(args.port, args.port + 20):
        try:
            httpd = Server(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    if httpd is None:
        raise SystemExit(f"no free port between {args.port} and {args.port + 19}")
    url = f"http://127.0.0.1:{port}/site/index.html"
    print(f"Presentation: {url}")
    print(f"Simulator:    http://127.0.0.1:{port}/site/sim.html")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

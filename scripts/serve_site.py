"""Serve site/ locally with the SAME headers render.yaml sends in production.

    python scripts/serve_site.py [--port 8765]

So a Content-Security-Policy mistake (an inline style, a third-party font) breaks the
page here, not after deploying.
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import http.server
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_headers() -> list[tuple[str, str, str]]:
    blueprint = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    site = next(s for s in blueprint["services"] if s.get("runtime") == "static")
    return [(h["path"], h["name"], str(h["value"])) for h in site.get("headers", [])]


class Handler(http.server.SimpleHTTPRequestHandler):
    headers_cfg: list = []
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".json": "application/json", ".woff2": "font/woff2",
                      ".svg": "image/svg+xml", ".mp4": "video/mp4", ".css": "text/css"}

    def end_headers(self):
        path = self.path.split("?", 1)[0]
        for pattern, name, value in self.headers_cfg:
            if fnmatch.fnmatchcase(path, pattern):
                self.send_header(name, value)
        super().end_headers()

    def log_message(self, fmt, *args):  # quieter
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    Handler.headers_cfg = load_headers()
    handler = functools.partial(Handler, directory=str(ROOT / "site"))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"serving site/ with {len(Handler.headers_cfg)} render.yaml headers on http://127.0.0.1:{args.port}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()

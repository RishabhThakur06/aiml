"""Lightweight HTTP server exposing lab programs at short endpoints (e.g. /1a)."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parent
PROGRAM_PATTERN = re.compile(r"^program_([a-z0-9]+)_.*\.py$", re.IGNORECASE)


def load_routes() -> dict[str, Path]:
    """Map endpoint slugs (e.g. '1a') to their corresponding Python files."""
    routes: dict[str, Path] = {}
    for path in sorted(BASE_DIR.glob("program_*.py")):
        match = PROGRAM_PATTERN.match(path.name)
        if match:
            routes[match.group(1).lower()] = path
    return routes


ROUTES = load_routes()


class ProgramHandler(BaseHTTPRequestHandler):
    """Serve raw lab program source files as plain text."""

    def do_GET(self) -> None:
        slug = self.path.split("?", 1)[0].strip("/").lower()

        if slug == "":
            lines = ["Available endpoints:", ""]
            lines.extend(f"  /{key} -> {path.name}" for key, path in ROUTES.items())
            self._send_text(200, "\n".join(lines) + "\n")
            return

        target = ROUTES.get(slug)
        if target is None or not target.is_file():
            self._send_text(404, f"Not found: /{slug}\n")
            return

        self._send_text(200, target.read_text(encoding="utf-8"))

    def _send_text(self, status: int, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), ProgramHandler)
    print(f"Serving {len(ROUTES)} programs on http://0.0.0.0:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

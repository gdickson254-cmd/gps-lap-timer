"""A tiny local web server that streams video files to the app's player.

Streamlit's own video element loads the whole file into memory, which doesn't
work for multi-gigabyte GoPro files. This serves them in pieces (HTTP Range
requests, which is how browsers seek in a video) instead.

Safety: it listens on 127.0.0.1 only (this computer), and serves only files
that the app has registered, by random token. No other file can be requested.
"""

from __future__ import annotations

import mimetypes
import os
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CHUNK = 1024 * 1024


class _Registry:
    def __init__(self) -> None:
        self._by_token: dict[str, Path] = {}
        self._by_path: dict[Path, str] = {}
        self._lock = threading.Lock()

    def token_for(self, path: Path) -> str:
        path = Path(path).resolve()
        with self._lock:
            if path not in self._by_path:
                tok = secrets.token_urlsafe(16)
                self._by_path[path] = tok
                self._by_token[tok] = path
            return self._by_path[path]

    def path_for(self, token: str) -> Path | None:
        with self._lock:
            return self._by_token.get(token)


class VideoServer:
    def __init__(self) -> None:
        self.registry = _Registry()
        registry = self.registry

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:  # keep the console quiet
                pass

            def do_GET(self) -> None:
                m = re.fullmatch(r"/v/([A-Za-z0-9_-]+)", self.path.split("?")[0])
                path = registry.path_for(m.group(1)) if m else None
                if path is None or not path.is_file():
                    self.send_error(404)
                    return
                size = path.stat().st_size
                start, end = 0, size - 1
                rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
                status = 200
                if rng:
                    status = 206
                    if rng.group(1):
                        start = int(rng.group(1))
                        if rng.group(2):
                            end = min(int(rng.group(2)), size - 1)
                    elif rng.group(2):  # last N bytes
                        start = max(0, size - int(rng.group(2)))
                    if start > end:
                        self.send_error(416)
                        return
                self.send_response(status)
                self.send_header(
                    "Content-Type", mimetypes.guess_type(path.name)[0] or "video/mp4"
                )
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                try:
                    with open(path, "rb") as f:
                        f.seek(start)
                        left = end - start + 1
                        while left > 0:
                            buf = f.read(min(CHUNK, left))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            left -= len(buf)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the browser stopped this request (e.g. it seeked)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def url_for(self, path: Path) -> str:
        return f"http://127.0.0.1:{self.port}/v/{self.registry.token_for(path)}"


def default_video_folders() -> list[Path]:
    env = os.environ.get("GPS_LAP_TIMER_VIDEOS")
    if env:
        return [Path(p) for p in env.split(os.pathsep) if p]
    project_videos = Path(__file__).resolve().parents[2] / "videos"
    return [project_videos, Path.home() / "Downloads", Path.home() / "Videos"]

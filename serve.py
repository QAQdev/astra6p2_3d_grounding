#!/usr/bin/env python3
"""
Static HTTP server with:
- HTTP 206 Partial Content (Range) support for frame-accurate HTML5 <video> seeking
- Transparent gzip compression for JSON / JS / CSS / HTML / SVG
- Sensible Cache-Control headers & WebP MIME registration
"""
import gzip
import http.server
import io
import mimetypes
import os
import re
import socketserver
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765

mimetypes.add_type("image/webp", ".webp")
COMPRESSIBLE_EXTS = {".html", ".css", ".js", ".json", ".svg", ".md", ".txt", ".csv"}


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _cache_header(self, req_path: str) -> str:
        clean = req_path.split("?", 1)[0]
        if clean.startswith("/assets/"):
            return "public, max-age=604800"
        if clean.startswith("/data/"):
            return "public, max-age=60, must-revalidate"
        return "no-cache"

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None

        fs = os.fstat(f.fileno())
        size = fs.st_size
        range_header = self.headers.get("Range")
        ext = os.path.splitext(path)[1].lower()
        accept_enc = self.headers.get("Accept-Encoding", "")

        if range_header:
            m = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if m:
                start_s, end_s = m.groups()
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else size - 1
                if start >= size:
                    self.send_error(416, "Requested Range Not Satisfiable")
                    f.close()
                    return None
                end = min(end, size - 1)
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", self._cache_header(self.path))
                self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
                self.end_headers()
                f.seek(start)
                self._range_remaining = length
                return f

        # Transparent gzip for compressible text/vector assets (>= 512 bytes)
        if ext in COMPRESSIBLE_EXTS and "gzip" in accept_enc and size >= 512:
            raw = f.read()
            f.close()
            gz = gzip.compress(raw, compresslevel=6)
            self._range_remaining = None
            self.send_response(200)
            self.send_header("Content-type", ctype)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(gz)))
            self.send_header("Cache-Control", self._cache_header(self.path))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()
            return io.BytesIO(gz)

        self._range_remaining = None
        self.send_response(200)
        self.send_header("Content-type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", self._cache_header(self.path))
        self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
        self.end_headers()
        return f

    def copyfile(self, source, outputfile):
        rem = getattr(self, "_range_remaining", None)
        if rem is None:
            try:
                return super().copyfile(source, outputfile)
            except (BrokenPipeError, ConnectionResetError):
                return
        bufsize = 64 * 1024
        while rem > 0:
            chunk = source.read(min(bufsize, rem))
            if not chunk:
                break
            try:
                outputfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                break
            rem -= len(chunk)


class ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    with ThreadingServer(("0.0.0.0", PORT), RangeHTTPRequestHandler) as httpd:
        print(f"Serving Astra 3D Showcase (Range/206 + Gzip) at http://localhost:{PORT}/")
        httpd.serve_forever()

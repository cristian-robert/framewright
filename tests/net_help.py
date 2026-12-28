"""Two servers for the tests of the network: one that serves the page, one that must not be reached. Both write down everything that comes."""

from __future__ import annotations

import http.server
import socket
import ssl
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PAGES = Path(__file__).parent / "pages"
SERVICE = """const to = new URL(location).searchParams.get('to'); fetch(to + '/service-fetch', {method: 'POST', mode: 'no-cors', body: 'x'}).catch(() => {});"""


class Site:
    """got: 'POST /path' for every request; touched: how many connections were made at all."""

    def __init__(self, tls: ssl.SSLContext | None = None, pages: dict[str, str] | None = None):
        site = self
        self.got: list[str] = []
        self.bodies: list[bytes] = []
        self.touched = 0

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def setup(self):
                site.touched += 1
                super().setup()

            def any(self):
                u = urlsplit(self.path)
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                site.bodies.append(body)
                site.got.append(f"{'SOCKET' if self.headers.get('upgrade') else self.command} {u.path}")
                f = PAGES / u.path.lstrip("/")
                if u.path == "/go":
                    self.send_response(307)
                    self.send_header("location", parse_qs(u.query)["to"][0])
                    data = b""
                else:
                    data = (pages or {}).get(u.path, SERVICE if u.path == "/service.js" else "").encode() or (f.read_bytes() if f.is_file() else b"{}")
                    self.send_response(200)
                    self.send_header("content-type", "text/html" if u.path.endswith(".html") else "text/javascript" if u.path.endswith(".js") else "application/json")
                    self.send_header("access-control-allow-origin", self.headers.get("origin") or "*")
                    self.send_header("access-control-allow-methods", "*, DELETE, PUT, PATCH")
                    self.send_header("access-control-allow-headers", "content-type")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = do_PATCH = any

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):  # a browser that hangs up is no news
                pass

        self.server = Server(("127.0.0.1", 0), Handler)
        if tls:
            self.server.socket = tls.wrap_socket(self.server.socket, server_side=True)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Datagrams:
    """Counts what comes over UDP: calls between browsers and HTTP/3."""

    def __init__(self):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("127.0.0.1", 0))
        self.port, self.n = self.s.getsockname()[1], 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                self.s.recvfrom(4096)
            except OSError:
                return
            self.n += 1

    def close(self):
        self.s.close()

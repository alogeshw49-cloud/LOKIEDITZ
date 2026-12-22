"""The app window: a small server on this computer only, opened in a browser app window."""
import fcntl
import hmac
import json
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse
from urllib.request import urlopen

from . import __version__, curves, enhance, flow, shake, system
from .gui_edit import Edit
from .gui_enhance import Meter
from .system import DATA

HERE = Path(__file__).parent
TYPES = {".mp4": "video/mp4", ".mov": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mkv": "video/webm", ".jpg": "image/jpeg", ".mp3": "audio/mpeg",
         ".m4a": "audio/mp4", ".aac": "audio/aac", ".wav": "audio/wav", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".flac": "audio/flac"}


def videos_dir():
    try:
        d = subprocess.run(["xdg-user-dir", "VIDEOS"], capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        d = ""
    base = Path(d) if d and Path(d) != Path.home() else Path.home() / "Videos"
    return base / "LOKIEDITZ"


class App:
    def __init__(self):
        self.token = secrets.token_urlsafe(24)
        self.tmp = Path(tempfile.mkdtemp(prefix="lokieditz-"))
        self.out = videos_dir()
        self.job = {"state": "idle"}
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.seen = time.time()
        self.files, self.first = {}, None
        self.session = 0                # counts windows; only the newest one may save
        self.meter = Meter()
        self.edit = Edit(self)

    def keys(self, q):
        dur = float(q.get("duration") or 4)
        num = {k: float(q[k]) for k in ("slow", "fast", "focus", "hold", "ramp") if q.get(k) is not None}
        return curves.preset(q["preset"], dur, beats=int(q.get("beats", 4)), **num)


def handler(app, port):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def allowed(self):
            # Other web pages can reach localhost too. Only this window holds the token,
            # and the Host check stops a page that points its own domain name here.
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return False
            c = re.search(r"loki_%d=([\w-]+)" % port, self.headers.get("Cookie", ""))
            return bool(c) and hmac.compare_digest(c.group(1), app.token)

        def reply(self, data, code=200, kind="application/json", extra=()):
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/ping":
                return self.reply(b"LOKIEDITZ", kind="text/plain")
            key = parse_qs(u.query).get("k", [""])[0]
            if u.path == "/" and hmac.compare_digest(key.encode(), app.token.encode()):
                first = parse_qs(u.query).get("open", [""])[0]
                if first:
                    app.first = first
                return self.reply(b"", 303, "text/plain", [("Location", "/"), (
                    "Set-Cookie", f"loki_{port}={app.token}; HttpOnly; SameSite=Strict; Path=/")])
            if not self.allowed():
                return self.reply(b"Open LOKIEDITZ from the app launcher.", 403, "text/plain")
            app.seen = time.time()
            if u.path == "/":
                return self.reply((HERE / "web/edit.html").read_bytes(), kind="text/html; charset=utf-8")
            if u.path == "/api/stats":
                return self.reply(app.meter.read())
            if u.path.startswith("/api/cut/"):
                try:
                    data, kind = app.edit.get(u.path[9:], {k: v[0] for k, v in parse_qs(u.query).items()})
                except (RuntimeError, ValueError, KeyError, OSError) as e:
                    return self.reply({"error": str(e)}, 400)
                if data is not None:
                    return self.reply(data, kind=kind or "application/json")
            if u.path == "/api/setup":
                app.session += 1
                app.edit.lib.mp4 = "mp4=0" not in u.query
                first, app.first = app.first, None
                thumbs = {k: {"label": v[0], "about": v[1], "focus": v[2], "keys": curves.preset(k, 4.0, focus=2.0)}
                          for k, v in curves.PRESETS.items()}
                return self.reply({"presets": thumbs, "shakes": shake.STYLES, "profiles": enhance.PROFILES, "shakeEdge": shake.EDGE, "shakeNoise": [shake.PHASE, shake.RATE], "folder": str(app.out), "open": first, "session": app.session, "version": __version__})
            if u.path == "/api/ai":           # the first check takes a few seconds, so it is asked for on its own
                return self.reply(flow.probe_ai())
            if u.path == "/api/job":
                return self.reply(app.job)
            if u.path.startswith("/media/"):
                return self.send_media(app.files.get(u.path[7:]))
            self.reply({"error": "not found"}, 404)

        def send_media(self, path):
            if not path or not Path(path).exists():
                return self.reply({"error": "not found"}, 404)
            size = os.path.getsize(path)
            a, b, code = 0, size - 1, 200
            m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
            if m and (m[1] or m[2]):
                a = int(m[1]) if m[1] else max(0, size - int(m[2]))
                b = min(int(m[2]), size - 1) if m[1] and m[2] else size - 1
                code = 206
                if a > b:
                    return self.reply(b"", 416, "text/plain", [("Content-Range", f"bytes */{size}")])
            self.send_response(code)
            self.send_header("Content-Type", TYPES.get(Path(path).suffix.lower(), "application/octet-stream"))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "private, max-age=3600")
            self.send_header("Content-Length", str(b - a + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.end_headers()
            try:
                with open(path, "rb") as f:
                    f.seek(a)
                    left = b - a + 1
                    while left > 0:
                        d = f.read(min(left, 1 << 18))
                        if not d:
                            break
                        self.wfile.write(d)
                        left -= len(d)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if not self.allowed():
                self.close_connection = True
                return self.reply({"error": "not allowed"}, 403)
            app.seen = time.time()
            u = urlparse(self.path)
            try:
                if u.path == "/api/upload":
                    name = Path(unquote(parse_qs(u.query)["name"][0])).name or "clip.mp4"
                    return self.reply(app.edit.upload(name, self.rfile, n))
                q = json.loads(self.rfile.read(n) or b"{}")
                if u.path.startswith("/api/cut/"):
                    data = app.edit.post(u.path[9:], q)
                    if data is not None:
                        return self.reply(data)
                if u.path == "/api/bye":            # the window was closed; leave a little time for a reload
                    if q.get("session") == app.session:
                        app.seen = time.time() - 165
                    return self.reply({"ok": True})
                if u.path == "/api/log":
                    system.log.error("window: %s", str(q.get("text", ""))[:2000])
                    return self.reply({"ok": True})
                if u.path == "/api/curve":
                    return self.reply({"keys": app.keys(q)})
                if u.path == "/api/hits":
                    return self.reply({"hits": shake.auto_hits([(float(t), float(s)) for t, s in q["keys"]])})
                if u.path == "/api/cancel":
                    app.cancel.set()
                    return self.reply({"ok": True})
                if u.path == "/api/folder":
                    app.out.mkdir(parents=True, exist_ok=True)
                    system.spawn(["xdg-open", str(app.out)])
                    return self.reply({"ok": True})
                self.reply({"error": "not found"}, 404)
            except ConnectionError:
                self.close_connection = True
            except KeyError as e:
                self.reply({"error": f"{e.args[0] if e.args else 'something'} is not known any more. Reload the window."}, 400)
            except (RuntimeError, ValueError, TypeError, OSError) as e:
                if not isinstance(e, (RuntimeError, ValueError)):
                    system.log.exception("POST %s", self.path)
                self.reply({"error": str(e)}, 400)
    return H


def _lock():
    """One editor at a time for each user, so two windows never overwrite each other's project."""
    DATA.mkdir(parents=True, exist_ok=True)
    f = open(DATA / "running.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def _running():
    """The address of the editor that is open already."""
    for _ in range(20):
        try:
            j = json.loads((DATA / "running.json").read_text())
            with urlopen(f"http://127.0.0.1:{j['port']}/ping", timeout=2) as r:
                if r.read() == b"LOKIEDITZ":
                    return f"http://127.0.0.1:{j['port']}/?k={j['token']}"
        except (OSError, ValueError, KeyError):
            time.sleep(.25)
    return None


def open_window(url, was_seen):
    """Try each browser until one of them really shows the page."""
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("No desktop found. Open the address above in a browser on this computer.", file=sys.stderr)
        return
    ways = system.windows(url)
    for name, cmd in ways:
        try:
            p = system.spawn(cmd)
        except OSError as e:
            system.log.warning("%s could not be started: %s", name, e)
            continue
        end = time.time() + 25
        while time.time() < end:
            if was_seen():
                system.log.info("window opened with %s", name)
                return
            if p.poll() not in (None, 0):
                break
            time.sleep(.2)
        system.log.warning("%s did not show the window (exit code %s)", name, p.poll())
        if p.poll() is None:            # still starting on a slow computer: do not open a second window over it
            return
    print("Could not open a window by itself. Open the address above in Chrome, Chromium or Firefox.", file=sys.stderr)


def main(path=None, browser=True):
    system.start_log()
    if path:
        path = str(Path(path).expanduser().resolve())
        if not Path(path).is_file():
            print(f"error: {path} was not found", file=sys.stderr)
            return 1
    lock = _lock()
    if lock is None:
        url = _running()
        if not url:
            print("LOKIEDITZ is already starting. Give it a moment.", file=sys.stderr)
            return 1
        if path:
            url += "&open=" + quote(path)
        print(f"LOKIEDITZ is already open at {url}", flush=True)
        if browser:
            ways = system.windows(url)
            if ways:
                system.spawn(ways[0][1])
        return 0
    app = App()
    app.first = path

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):
            if not isinstance(sys.exc_info()[1], ConnectionError):     # a closed window is not an error
                system.log.exception("request failed")
    srv = Server(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = srv.server_address[1]
    srv.RequestHandlerClass = handler(app, port)
    url = f"http://127.0.0.1:{port}/?k={app.token}"
    fd = os.open(DATA / "running.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"port": port, "token": app.token, "pid": os.getpid()}, f)
    print(f"LOKIEDITZ {__version__} is running at {url}\nCtrl+C to stop.", flush=True)
    system.log.info("LOKIEDITZ %s started on %s, %s, %d cores, %.1f GB", __version__, system.distro()[0], platform.machine(), system.cores(), system.memory()[0])
    if browser:
        threading.Thread(target=open_window, args=(url, lambda: app.session > 0), daemon=True).start()

    def watch():      # quit by itself once the window has been closed for a while
        while True:
            time.sleep(3)
            busy = app.job["state"] == "running" or any(j["state"] in ("queued", "running") for j in app.edit.renders.list()["jobs"])
            if browser and time.time() - app.seen > 180 and not busy:
                srv.shutdown()
                return
    threading.Thread(target=watch, daemon=True).start()

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.cancel.set()
        app.edit.renders.cancel()
        (DATA / "running.json").unlink(missing_ok=True)
        shutil.rmtree(app.tmp, ignore_errors=True)
        system.log.info("closed")
    return 0

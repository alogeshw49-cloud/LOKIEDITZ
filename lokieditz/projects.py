"""Projects on disk. The open project is saved a moment after every change, so a crash or a power cut costs nothing.

projects/last.json    the project that is open
projects/saved/       projects with a name, one file each
projects/backups/     older states, one every few minutes of work, the newest twenty
Files are written next to the old one, flushed to the disk, and then swapped in, so a half-written project cannot exist.
"""
import json
import os
import re
import threading
import time

from .system import DATA, log

KEEP, EVERY = 20, 180


def _write(f, p):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.part")
    try:
        with open(tmp, "w", encoding="utf-8") as h:
            json.dump(p, h)
            h.flush()
            os.fsync(h.fileno())
        os.replace(tmp, f)
    finally:
        tmp.unlink(missing_ok=True)


def _read(f):
    try:
        p = json.loads(f.read_text(encoding="utf-8"))
        return p if isinstance(p, dict) and isinstance(p.get("clips"), list) else None
    except (OSError, ValueError):
        return None


def _name(x):
    """A name that is also a safe file name on every Linux file system."""
    x = re.sub(r"[/\\\x00-\x1f]+", " ", str(x or "")).strip(" .")
    while len(x.encode()) > 180:
        x = x[:-1]
    return x


class Projects:
    def __init__(self, root=None):
        self.root = root or DATA / "projects"
        self.saved, self.backups = self.root / "saved", self.root / "backups"
        self.lock, self.when = threading.Lock(), 0.0

    def last(self):
        f = self.root / "last.json"
        p = _read(f)
        if p is None and f.exists():
            log.error("the open project was damaged; using the newest backup")
            p = next((q for q in map(_read, sorted(self.backups.glob("*.json"), reverse=True)) if q), None)
        return p

    def save(self, p):
        with self.lock:
            last = self.root / "last.json"
            if (time.time() - self.when > EVERY or not p["clips"]) and last.exists():
                old = _read(last)
                if old and old["clips"] and (old["clips"] != p["clips"] or old.get("music") != p.get("music")):
                    self._backup(old)
                self.when = time.time()
            _write(last, p)
            if _name(p.get("name")):
                _write(self.saved / f"{_name(p['name'])}.json", p)

    def _backup(self, p):
        _write(self.backups / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1000:03d}.json", p)
        for f in sorted(self.backups.glob("*.json"), reverse=True)[KEEP:]:
            f.unlink(missing_ok=True)

    def list(self):
        out = []
        for f in self.saved.glob("*.json"):
            p = _read(f)
            if p:
                out.append({"name": f.stem, "when": f.stat().st_mtime, "clips": len(p["clips"])})
        return sorted(out, key=lambda x: -x["when"])

    def open(self, name):
        p = _read(self.saved / f"{_name(name)}.json")
        if p is None:
            raise ValueError(f"the project {name} could not be read")
        return {**p, "name": _name(name)}

    def free(self, name, was=None):
        """The name as it will be saved. Another project's name is never taken over; the one saved under the old name stays."""
        n = _name(name)
        if not n:
            raise ValueError("give the project a name")
        with self.lock:
            new = self.saved / f"{n}.json"
            if n != _name(was):
                if new.exists():
                    raise ValueError(f"there is a project called {n} already")
        return n

    def forget(self, name):
        """Off the list, but kept with the backups. The videos in it are not touched."""
        with self.lock:
            f = self.saved / f"{_name(name)}.json"
            p = _read(f)
            if p:
                self._backup(p)
            f.unlink(missing_ok=True)
        return {"ok": True}

    def keep(self, p):
        """A project whose files are missing right now stays complete under a name of its own."""
        base = _name(p.get("name") or "Project") + " (files missing)"
        same = _read(self.saved / f"{base}.json")
        if same is None or same["clips"] != p["clips"]:
            _write(self.saved / f"{base}.json", {**p, "name": base})
        return base

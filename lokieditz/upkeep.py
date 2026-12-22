"""lokieditz update | uninstall | add-to-menu, for every way the app can be installed.

The internet is only used by `update`, when you run it. A download is only kept if it matches the
SHA-256 checksum published with the release.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from . import __version__, system
from .system import BUNDLE, CACHE, DATA, STATE

CERTS = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem", "/etc/ssl/cert.pem")
APPS = DATA.parent / "applications"
ICON = DATA.parent / "icons/hicolor/scalable/apps/lokieditz.svg"
BIN = Path.home() / ".local/bin"


class Stop(Exception):
    pass


def _get(url, to=None):
    u = urlparse(url)
    if u.scheme != "https" and u.hostname != "127.0.0.1":
        raise Stop(f"refusing to download over an unprotected address: {url}")
    ctx = ssl.create_default_context()
    if not ctx.cert_store_stats()["x509_ca"]:
        f = next((c for c in CERTS if os.path.exists(c)), None)
        if f:
            ctx.load_verify_locations(f)
    with urlopen(Request(url, headers={"User-Agent": f"LOKIEDITZ/{__version__}"}), timeout=30, context=ctx if u.scheme == "https" else None) as r:
        if to is None:
            return r.read()
        size, got = int(r.headers.get("Content-Length") or 0), 0
        with open(to, "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
                got += len(b)
                if size and sys.stderr.isatty():
                    sys.stderr.write(f"\r  {got * 100 // size}% of {size / 1e6:.0f} MB")
        if sys.stderr.isatty():
            sys.stderr.write("\n")


def _version(x):
    return tuple(int(n) for n in re.findall(r"\d+", x)[:3])


def latest(repo):
    base = os.environ.get("LOKIEDITZ_RELEASES") or f"https://api.github.com/repos/{repo}/releases/latest"
    j = json.loads(_get(base))
    return j["tag_name"].lstrip("v"), {a["name"]: a["browser_download_url"] for a in j["assets"]}


def _asset(files, kind):
    m = platform.machine()
    end = {"appimage": f"-{m}.AppImage", "deb": f"_{ {'x86_64': 'amd64', 'aarch64': 'arm64'}.get(m, m)}.deb", "rpm": f".{m}.rpm", "portable": f"-{m}.tar.xz"}[kind]
    n = next((n for n in files if n.endswith(end)), None)
    if not n or "SHA256SUMS" not in files:
        raise Stop(f"the newest release has no {kind} package for {m}")
    return n


def _fetch(files, name, folder):
    sums = dict(reversed(x.split(None, 1)) for x in _get(files["SHA256SUMS"]).decode().splitlines() if x.strip())
    want = next((v for k, v in sums.items() if k.strip().lstrip("*") == name), None)
    to = Path(folder) / name
    print(f"Downloading {name}")
    _get(files[name], to)
    h = hashlib.sha256()
    with open(to, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    if want is None or h.hexdigest() != want:
        to.unlink(missing_ok=True)
        raise Stop("the download does not match its checksum, so it was thrown away. Try again.")
    return to


def _root(cmd):
    if os.geteuid() == 0:
        return cmd
    if not shutil.which("sudo"):
        raise Stop("run this as root: " + " ".join(map(str, cmd)))
    return ["sudo", *cmd]


def _run(cmd):
    print("Running:", " ".join(map(str, cmd)))
    r = subprocess.run([str(c) for c in cmd], env=system.child_env()).returncode
    if r:
        raise Stop(f"that did not work (exit code {r}). The version you had is still installed.")


def _package(kind, f):
    if kind == "deb":
        return _root(["apt-get", "install", "-y", str(f)])
    for tool, cmd in (("dnf", ["install", "-y"]), ("zypper", ["--non-interactive", "install", "--allow-unsigned-rpm"]), ("yum", ["install", "-y"]), ("rpm", ["-U"])):
        if shutil.which(tool):
            return _root([tool, *cmd, str(f)])
    raise Stop("no tool to install an RPM package was found")


def update(check=False):
    r = system.release()
    kind, repo = r["kind"], r["repo"]
    if kind == "flatpak":
        print("This copy came as a Flatpak. Update it with: flatpak update io.github.lokieditz.LOKIEDITZ")
        return 0
    src = Path(r.get("source") or "/nonexistent")
    if kind == "source" and (src / ".git").exists() and not check:
        _run(["git", "-C", src, "pull", "--ff-only"])
        _run(["bash", src / "install.sh", *(r.get("options") or [])])
        return 0
    if not repo and not os.environ.get("LOKIEDITZ_RELEASES"):
        raise Stop("this copy does not know where its releases are. Download the newest one, or set LOKIEDITZ_REPO=owner/name and run this again.")
    new, files = latest(repo)
    if _version(new) <= _version(__version__):
        print(f"LOKIEDITZ {__version__} is the newest version.")
        return 0
    print(f"LOKIEDITZ {new} is out. You have {__version__}.")
    if check:
        return 0
    if kind == "source":
        raise Stop(f"the folder this was installed from is gone. Get it again: git clone https://github.com/{repo}.git && cd {repo.split('/')[-1]} && ./install.sh")
    if kind == "appimage":
        old = Path(os.environ["APPIMAGE"]).resolve()
        if not os.access(old.parent, os.W_OK):
            raise Stop(f"{old.parent} cannot be written to")
        with tempfile.TemporaryDirectory(dir=old.parent, prefix=".lokieditz-") as d:
            f = _fetch(files, _asset(files, kind), d)
            f.chmod(0o755)
            os.replace(f, old)
    elif kind == "portable":
        with tempfile.TemporaryDirectory(dir=BUNDLE.parent, prefix=".lokieditz-") as d:
            f = _fetch(files, _asset(files, kind), d)
            _run(["tar", "-xf", f, "-C", d])
            new_dir = next(x for x in Path(d).iterdir() if x.is_dir())
            old = Path(d) / "old"
            os.replace(BUNDLE, old)
            os.replace(new_dir, BUNDLE)
    else:
        with tempfile.TemporaryDirectory(prefix="lokieditz-") as d:
            os.chmod(d, 0o755)
            _run(_package(kind, _fetch(files, _asset(files, kind), d)))
    print(f"Updated to {new}. Your projects and settings are as they were.")
    return 0


def add_to_menu():
    """AppImage and portable copies: an entry in the app menu, and the lokieditz command."""
    app = os.environ.get("APPIMAGE") or str(BUNDLE / "lokieditz.sh")
    if not os.path.exists(app):
        raise Stop("only needed for the AppImage and the portable folder; the other packages do this themselves")
    for d in (APPS, ICON.parent, BIN):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(next(f for f in (BUNDLE / "share/lokieditz.svg", BUNDLE / "packaging/icon.svg") if f.exists()), ICON)
    q = '"' + re.sub(r'(["\\`$])', r"\\\1", app) + '"'
    (APPS / "lokieditz.desktop").write_text((BUNDLE / "share/lokieditz.desktop").read_text().replace("Exec=lokieditz", f"Exec={q}").replace("Icon=lokieditz", f"Icon={ICON}"))
    link = BIN / "lokieditz"
    link.unlink(missing_ok=True)
    link.symlink_to(app)
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", str(APPS)], capture_output=True)
    print("LOKIEDITZ is in your app menu now. The lokieditz command works too, once ~/.local/bin is in your PATH.")
    return 0


def _drop(p):
    if p.is_symlink() or p.is_file():
        p.unlink(missing_ok=True)
    elif p.is_dir():
        shutil.rmtree(p, ignore_errors=True)


def uninstall(purge=False, yes=False):
    """Removes the app and what it made for itself. Videos are never touched; projects only go with --purge."""
    kind = system.release()["kind"]
    print("This removes LOKIEDITZ and its preview cache." + (" Your saved projects go too." if purge else " Your saved projects stay (add --purge to remove them).") + " Your videos are not touched.")
    if not yes:
        try:
            if input("Go on? [y/N] ").strip().lower() not in ("y", "yes"):
                print("Nothing was removed.")
                return 1
        except EOFError:
            raise Stop("add --yes to remove it without being asked") from None
    if kind in ("deb", "rpm"):
        tools = [("apt-get", ["remove", "-y"])] if kind == "deb" else [("dnf", ["remove", "-y"]), ("zypper", ["--non-interactive", "remove"]), ("yum", ["remove", "-y"]), ("rpm", ["-e"])]
        t = next((t for t in tools if shutil.which(t[0])), None)
        if t:
            _run(_root([t[0], *t[1], "lokieditz"]))
    _drop(CACHE)
    _drop(STATE)
    for n in ("app", "venv", "models", "ffmpeg", "icon.svg", "release.json", "running.lock", "running.json"):
        _drop(DATA / n)
    if purge:
        _drop(DATA / "projects")
    try:
        DATA.rmdir()
    except OSError:
        pass
    if kind not in ("deb", "rpm"):
        for f in (APPS / "lokieditz.desktop", ICON, BIN / "lokieditz"):
            _drop(f)
    snap = Path.home() / "snap/chromium/common/lokieditz"
    if snap.is_dir():
        _drop(snap)
    if kind == "appimage":
        print(f"Last step: delete {os.environ['APPIMAGE']}")
    elif kind == "portable":
        print(f"Last step: delete {BUNDLE}")
    elif kind == "flatpak":
        print("Last step: flatpak uninstall io.github.lokieditz.LOKIEDITZ")
    print("LOKIEDITZ was removed." if kind in ("deb", "rpm", "source") else "Its files in your home folder were removed.")
    return 0


def main(argv):
    p = argparse.ArgumentParser(prog="lokieditz")
    s = p.add_subparsers(dest="do", required=True)
    u = s.add_parser("update", help="get the newest release")
    u.add_argument("--check", action="store_true", help="only say whether there is one")
    r = s.add_parser("uninstall", help="remove LOKIEDITZ")
    r.add_argument("--purge", action="store_true", help="also remove saved projects")
    r.add_argument("--yes", action="store_true", help="do not ask")
    s.add_parser("add-to-menu", help="AppImage and portable copies: add an entry to the app menu")
    a = p.parse_args(argv)
    try:
        return update(a.check) if a.do == "update" else uninstall(a.purge, a.yes) if a.do == "uninstall" else add_to_menu()
    except Stop as e:
        print(f"error: {e}", file=sys.stderr)
    except (URLError, TimeoutError) as e:
        print(f"error: could not reach the release page ({getattr(e, 'reason', e)}). Check your connection and try again.", file=sys.stderr)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
    return 1

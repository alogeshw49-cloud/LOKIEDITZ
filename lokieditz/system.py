"""What this computer has: folders, ffmpeg, bundled libraries and models, browsers, and the log.

Nothing here assumes a distribution. Every tool is looked up when it is needed, and what is missing
is reported in words that say what to install.
"""
import ctypes
import json
import logging
import logging.handlers
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# On a busy computer, AI threads that spin while they wait make everything many times slower. Let them sleep.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent                    # packages put bin/, lib/ and models/ next to the code


def _base(var, default):
    v = os.environ.get(var, "")
    return Path(v) if v.startswith("/") else Path.home() / default


DATA = _base("XDG_DATA_HOME", ".local/share") / "lokieditz"
CACHE = _base("XDG_CACHE_HOME", ".cache") / "lokieditz"
STATE = _base("XDG_STATE_HOME", ".local/state") / "lokieditz"
LOG = STATE / "lokieditz.log"


# ---------- ffmpeg ----------
def _tool(name):
    """The first copy that is there: one you chose, the one in this package, one the installer fetched, the system's."""
    chosen = os.environ.get("LOKIEDITZ_FFMPEG")
    for d in ([Path(chosen)] if chosen else []) + [BUNDLE / "bin", DATA / "ffmpeg"]:
        if os.access(d / name, os.X_OK):
            return str(d / name)
    return shutil.which(name) or name


FFMPEG, FFPROBE = _tool("ffmpeg"), _tool("ffprobe")
if not FFMPEG.startswith(("/usr/", "/bin/")):
    # an ffmpeg of our own does not know where this distribution keeps its video drivers
    os.environ.setdefault("LIBVA_DRIVERS_PATH", ":".join(str(d) for d in (
        *(Path(f"/usr/lib/{platform.machine()}-linux-gnu") / d for d in ("dri", "nvidia/vdpau")), Path("/usr/lib64/dri"), Path("/usr/lib64/dri-nonfree"),
        Path("/usr/lib64/dri-freeworld"), Path("/usr/lib/dri"), Path("/usr/lib/x86_64-linux-gnu/GL/lib/dri"), Path("/run/opengl-driver/lib/dri")) if d.is_dir()) or "/usr/lib/dri")

_encoders = None


def has_encoder(name):
    global _encoders
    if _encoders is None:
        try:
            o = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.TimeoutExpired):
            o = ""
        _encoders = set(re.findall(r"^ [VAS][A-Z.]{5} (\S+)", o, re.M))
    return name in _encoders


# ---------- libraries and models that came with the package ----------
def preload(names=("libgomp.so.1", "libvulkan.so.1")):
    """Take the system's library, which knows its drivers, and the one in this package only where there is none."""
    for name in names:
        try:
            ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            f = BUNDLE / "lib" / name
            if f.exists():
                try:
                    ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


if (BUNDLE / "lib").is_dir():
    preload(("libgcc_s.so.1", "libstdc++.so.6"))


def models(name):
    for d in (DATA / "models", BUNDLE / "models"):
        if (d / name / "flownet.bin").exists():
            return d / name
    return None


def release():
    """How this copy was installed, and where its updates come from."""
    r = {"kind": "source", "repo": ""}
    for f in (BUNDLE / "release.json", DATA / "release.json"):
        try:
            r.update(json.loads(f.read_text()))
            break
        except (OSError, ValueError):
            continue
    r["repo"] = os.environ.get("LOKIEDITZ_REPO") or r["repo"]
    if os.environ.get("FLATPAK_ID"):
        r["kind"] = "flatpak"
    elif os.environ.get("APPIMAGE"):
        r["kind"] = "appimage"
    return r


# ---------- the system ----------
def distro():
    try:
        d = dict(re.findall(r'^(\w+)="?([^"\n]*)', Path("/etc/os-release").read_text(), re.M))
    except OSError:
        d = {}
    return d.get("PRETTY_NAME", "Linux"), {d.get("ID", "")} | set(d.get("ID_LIKE", "").split())


def how_to_install(**names):
    """The install command for this distribution, for messages. how_to_install(apt="ffmpeg", dnf="ffmpeg-free", ...)"""
    for tool, cmd in (("apt", "sudo apt install"), ("dnf", "sudo dnf install"), ("pacman", "sudo pacman -S"), ("zypper", "sudo zypper install")):
        if shutil.which(tool) and names.get(tool):
            return f"{cmd} {names[tool]}"
    return "install " + next(iter(names.values()))


def memory():
    """Total and free memory in GB."""
    try:
        m = {x.split(":")[0]: int(x.split()[1]) / 1048576 for x in open("/proc/meminfo") if x.startswith(("MemTotal", "MemAvailable"))}
        return m["MemTotal"], m["MemAvailable"]
    except (OSError, KeyError, ValueError):
        return 4.0, 2.0


def cores():
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def room(folder, need=300e6):
    """Refuse early, in plain words, instead of failing half way through a render."""
    d = Path(folder)
    while not d.exists():
        d = d.parent
    free = shutil.disk_usage(d).free
    if free < need:
        raise ValueError(f"the disk with {d} is almost full: {free / 1e6:.0f} MB left. Free some space and try again.")


def fingerprint():
    """Changes when the app, the processor or the graphics hardware does, so old speed tests are not trusted."""
    import hashlib
    from . import __version__
    try:
        cpu = next((x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.lower().startswith(("model name", "cpu part"))), "")
    except OSError:
        cpu = ""
    gpus = []
    for d in sorted(Path("/sys/class/drm").glob("card[0-9]")):
        try:
            gpus.append((d / "device/vendor").read_text().strip() + (d / "device/device").read_text().strip())
        except OSError:
            pass
    return hashlib.sha1(repr((__version__, cpu, gpus, platform.machine())).encode()).hexdigest()[:10]


def child_env():
    """For programs that are not ours: without anything this package set for itself."""
    e = dict(os.environ)
    for k in ("PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE", "LD_LIBRARY_PATH", "LIBVA_DRIVERS_PATH", "APPDIR", "APPIMAGE", "ARGV0", "OWD"):
        e.pop(k, None)
    if e.get("LOKIEDITZ_LD"):
        e["LD_LIBRARY_PATH"] = e["LOKIEDITZ_LD"]
    return e


def spawn(cmd):
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, env=child_env())


# ---------- the window ----------
CHROMES = ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser", "brave-browser", "brave", "microsoft-edge-stable", "microsoft-edge", "vivaldi-stable", "vivaldi", "ungoogled-chromium")
FLATPAKS = ("com.google.Chrome", "org.chromium.Chromium", "com.brave.Browser", "com.microsoft.Edge", "com.vivaldi.Vivaldi", "io.github.ungoogled_software.ungoogled_chromium")


def _snap(path):
    """The snap behind a command, if any. Ubuntu's chromium-browser is a small script that starts one."""
    p = str(path)
    if p.startswith("/snap/") or os.path.realpath(p) == "/usr/bin/snap":
        return Path(p).name.split(".")[0]
    try:
        with open(p, "rb") as f:
            head = f.read(4096)
        if head.startswith(b"#!") and b"/snap/bin/" in head:
            return head.split(b"/snap/bin/", 1)[1].split()[0].split(b'"')[0].split(b".")[0].decode() if os.path.exists("/snap/bin") else "missing"
    except (OSError, UnicodeDecodeError):
        pass
    return None


def windows(url):
    """Ways to open the editor, best first, as (name, command)."""
    if os.environ.get("FLATPAK_ID"):
        return [("the default browser", ["xdg-open", url])]
    out = []
    flags = [f"--app={url}", "--window-size=1400,920", "--class=LOKIEDITZ", "--no-first-run", "--no-default-browser-check", "--autoplay-policy=no-user-gesture-required",
             "--enable-features=AcceleratedVideoDecodeLinuxGL,VaapiVideoDecodeLinuxGL"]
    chosen = os.environ.get("LOKIEDITZ_BROWSER")
    for c in ([chosen] if chosen else []) + list(CHROMES):
        p = shutil.which(c)
        if not p:
            continue
        if c == chosen and not any(x in Path(p).name for x in ("chrom", "brave", "edge", "vivaldi")):
            out.append((c, [p, url]))
            continue
        snap = _snap(p)
        if snap == "missing":
            continue
        # A snap may only write inside its own folder; everyone else gets a profile of ours, so your own browser is left alone
        prof = Path.home() / "snap" / snap / "common" / "lokieditz" if snap else CACHE / "window"
        out.append((c, [p, f"--user-data-dir={prof}", *flags]))
    if shutil.which("flatpak"):
        for i in FLATPAKS:
            if any((d / i).is_dir() for d in (Path("/var/lib/flatpak/app"), DATA.parent / "flatpak/app")):
                out.append((i, ["flatpak", "run", i, f"--user-data-dir={Path.home() / '.var/app' / i / 'data/lokieditz'}", *flags]))
    for c in ("firefox", "firefox-esr", "librewolf"):
        if shutil.which(c):
            out.append((c, [shutil.which(c), "--new-window", url]))
            break
    if shutil.which("xdg-open"):
        out.append(("the default browser", ["xdg-open", url]))
    return out


# ---------- log ----------
log = logging.getLogger("lokieditz")


def start_log():
    """Problems go to a small file on this computer. Nothing is ever sent anywhere."""
    if log.handlers:
        return
    log.setLevel(logging.INFO)
    try:
        STATE.mkdir(parents=True, exist_ok=True)
        h = logging.handlers.RotatingFileHandler(LOG, maxBytes=500_000, backupCount=2, encoding="utf-8")
        os.chmod(LOG, 0o600)
    except OSError:
        h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    import threading
    sys.excepthook = lambda *a: (log.critical("stopped by an error", exc_info=a), sys.__excepthook__(*a)) if not issubclass(a[0], KeyboardInterrupt) else None
    threading.excepthook = lambda a: log.error("error in the background", exc_info=(a.exc_type, a.exc_value, a.exc_traceback)) if a.exc_type is not SystemExit else None

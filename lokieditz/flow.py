"""Frame interpolation engines. Pictures are planar YUV 4:2:0 (I420) from decoder to encoder,
half the data of RGB and no colour conversions on the way.

Each engine offers pair(a, b) -> object with .prepare() and .at(t), t in (0, 1).
  FlowEngine: bidirectional DIS optical flow with occlusion handling. CPU, very fast (fast.c).
  AiEngine: RIFE through ncnn/Vulkan makes key in-between frames, optical flow fills the rest.
"""
import ctypes
import json
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from . import system
from .system import CACHE

PAD = 8


def _native():
    """The compiled hot path: the bundled build, or one made on this machine."""
    here = Path(__file__).resolve().parent
    source = here / "fast.c"            # comes with the source, not with the packages
    built = CACHE / f"libfast-{platform.machine()}-{int(source.stat().st_mtime) if source.exists() else 0}.so"
    tries = [built] if built.exists() else []
    if platform.machine() in ("aarch64", "arm64"):
        tries.append(here / "libfast-arm64.so")
    if platform.machine() == "x86_64":
        flags = set()
        try:
            flags = set(next(x for x in open("/proc/cpuinfo") if x.startswith("flags")).split())
        except (OSError, StopIteration):
            pass
        tries.append(here / ("libfast-avx2.so" if {"avx2", "fma"} <= flags else "libfast-sse4.so" if "sse4_1" in flags else "libfast-any.so"))
    for f in tries:
        try:
            return ctypes.CDLL(str(f))
        except OSError:
            continue
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = built.with_suffix(f".{os.getpid()}")
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp-simd", "-shared", "-fPIC", str(source), "-o", str(tmp), "-lm"],
                       check=True, capture_output=True)
        os.replace(tmp, built)
        return ctypes.CDLL(str(built))
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError("the fast engine has to be built once on this kind of processor, and that needs a C compiler: " + system.how_to_install(apt="gcc libc6-dev", dnf="gcc", pacman="gcc", zypper="gcc")) from e


_lib = None


def lib():
    global _lib
    if _lib is None:
        c = _native()
        p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        c.sm_motion.argtypes = [p, i, i, f, p, p]
        c.sm_visible.argtypes = [p, p, i, i, f, p]
        c.sm_pad.argtypes = [p, i, i, p]
        c.sm_warp.argtypes = [p, p, i, i, p, i, i, f, f, f, p]
        c.sm_average.argtypes = [p, i, ctypes.c_long, p]
        c.sm_shake.argtypes = [p, i, i, p, i, p]
        c.sm_split.argtypes = [p, i, i, i, p]
        c.sm_grade.argtypes = [p, i, i, p, p, p, p, p]
        c.sm_carry.argtypes = [p, p, i, i, p, p, p, p, i, i, p]
        c.sm_grade.restype = None
        c.sm_motion.restype = c.sm_visible.restype = c.sm_pad.restype = None
        _lib = c
    return _lib


def shrink(img, size):
    """Quick clean downscale: exact halvings (very fast) and then one bilinear step."""
    w, h = size
    while img.shape[1] >= 2 * w and img.shape[0] >= 2 * h:
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return img if img.shape[1::-1] == (w, h) else cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


class Picture:
    """One I420 frame. `buf` is what the decoder gave and what the encoder takes."""
    __slots__ = ("w", "h", "buf", "_pad", "_gray", "_lock")

    def __init__(self, buf, w, h):
        self.buf, self.w, self.h = buf, w, h
        self._pad, self._gray, self._lock = None, None, threading.Lock()

    @property
    def y(self):
        return self.buf[: self.w * self.h].reshape(self.h, self.w)

    def planes(self):
        w, h, n = self.w, self.h, self.w * self.h
        q = n // 4
        return (0, w, h), (n, w // 2, h // 2), (n + q, w // 2, h // 2)

    def padded(self):
        with self._lock:
            if self._pad is None:
                out = []
                for o, w, h in self.planes():
                    d = np.empty((h + 2 * PAD) * (w + 2 * PAD) + 64, np.uint8)
                    lib().sm_pad(self.buf.ctypes.data + o, w, h, d.ctypes.data)
                    out.append(d)
                self._pad = out
            return self._pad

    def gray(self, size, field):
        """Brightness at flow size and at field size."""
        with self._lock:
            if self._gray is None or self._gray[0] != (size, field):
                g = shrink(self.y, size)
                self._gray = (size, field), g, shrink(g, field)
            return self._gray[1:]

    def bgr(self):
        return cv2.cvtColor(self.buf.reshape(self.h * 3 // 2, self.w), cv2.COLOR_YUV2BGR_I420)

    @staticmethod
    def from_bgr(img):
        h, w = img.shape[:2]
        return Picture(cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420).reshape(-1), w, h)


def average(pics):
    a = pics[0]
    out = np.empty_like(a.buf)
    ptr = (ctypes.c_void_p * len(pics))(*[p.buf.ctypes.data for p in pics])
    lib().sm_average(ptr, len(pics), out.size, out.ctypes.data)
    return Picture(out, a.w, a.h)


class HardCut:
    """Two frames from different shots: never morph between them."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def prepare(self):
        pass

    def at(self, t):
        return self.a if t < 0.5 else self.b


class FlowEngine:
    name = "flow"
    # longest side for motion analysis, and how much coarser the motion field is
    SIZES = {"fast": (640, 3), "balanced": (800, 2), "best": (1280, 2)}

    def __init__(self, quality="balanced"):
        lib()
        self.side, self.coarse = self.SIZES[quality]
        self.preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM if quality == "best" else cv2.DISOPTICAL_FLOW_PRESET_FAST
        self.local = threading.local()
        self.workers = max(2, system.cores())

    def dis(self):
        if not hasattr(self.local, "dis"):
            self.local.dis = cv2.DISOpticalFlow_create(self.preset)
        return self.local.dis

    def scratch(self, n):
        if getattr(self.local, "n", 0) < n:
            self.local.buf, self.local.n = np.empty(n, np.float32), n
        return self.local.buf

    def pair(self, a, b):
        return _FlowPair(self, a, b)


class _FlowPair:
    def __init__(self, eng, a, b):
        self.eng, self.a, self.b = eng, a, b
        self.lock, self.field = threading.Lock(), None

    def prepare(self):
        with self.lock:
            if self.field is None:
                self._prepare()

    def _prepare(self):
        w, h = self.a.w, self.a.h
        k = min(1.0, self.eng.side / max(w, h))
        size = max(32, round(w * k)), max(32, round(h * k))
        c = self.eng.coarse
        fw, fh = max(16, round(size[0] / c)), max(16, round(size[1] / c))
        (a, a2), (b, b2) = self.a.gray(size, (fw, fh)), self.b.gray(size, (fw, fh))
        dis = self.eng.dis()
        f01, f10 = dis.calc(a, b, None), dis.calc(b, a, None)
        n = (fw + 1) * (fh + 1)
        d = np.empty((9, fh + 1, fw + 1), np.float32)
        for i, f in ((0, f01), (2, f10)):
            f = shrink(f, (fw, fh))
            d[i, :-1, :-1] = f[..., 0] * (fw / size[0])
            d[i + 1, :-1, :-1] = f[..., 1] * (fh / size[1])
        d[4, :-1, :-1], d[5, :-1, :-1] = a2, b2
        d[8, :-1, :-1] = cv2.boxFilter(cv2.absdiff(a2, b2), cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_REPLICATE)
        self._edge(d)
        at = d.ctypes.data
        unit = (size[0] / fw) ** 2
        lib().sm_visible(at, at + 2 * n * 4, fw, fh, unit, at + 6 * n * 4)
        lib().sm_visible(at + 2 * n * 4, at, fw, fh, unit, at + 7 * n * 4)
        for i in (6, 7):
            d[i, :-1, :-1] = cv2.GaussianBlur(d[i, :-1, :-1], (3, 3), 0)
        self._edge(d[6:8])
        self.size, self.field = (fw, fh), d

    @staticmethod
    def _edge(d):
        d[:, -1, :-1] = d[:, -2, :-1]
        d[:, :, -1] = d[:, :, -2]

    def at(self, t):
        self.prepare()
        fw, fh = self.size
        m = fw * fh
        buf = self.eng.scratch(11 * m)
        mo = buf.ctypes.data
        lib().sm_motion(self.field.ctypes.data, fw, fh, t, mo, mo + 3 * m * 4)
        out = np.empty_like(self.a.buf)
        pa, pb = self.a.padded(), self.b.padded()
        for (o, w, h), p, q in zip(self.a.planes(), pa, pb):
            lib().sm_warp(p.ctypes.data, q.ctypes.data, w, h, mo, fw, fh, t, w / fw, h / fh, out.ctypes.data + o)
        return Picture(out, self.a.w, self.a.h)


class AiEngine:
    name = "ai"
    MODELS = {"fast": "rife-v4.6", "balanced": "rife-v4.6", "best": "rife-v4.26"}
    # RIFE makes this many steps per source gap; flow covers the short hops between them.
    STEPS = {"fast": 2, "balanced": 2, "best": 4}

    def __init__(self, quality="balanced", gpu=0, uhd=False):
        model = system.models(self.MODELS[quality]) or system.models("rife-v4.6")
        if model is None:
            raise RuntimeError("the slow-motion AI is not installed. Run install.sh again to add it, or choose optical flow.")
        system.preload()
        from rife_ncnn_vulkan_python import Rife
        self.gpu, self.steps = gpu, self.STEPS[quality]
        self.flow = FlowEngine("fast" if quality == "fast" else "balanced")
        self.workers = self.flow.workers
        self.gate = threading.Semaphore(2 if gpu >= 0 else 1)
        self.rife = Rife(gpuid=gpu, model=str(model), num_threads=2 if gpu >= 0 else (system.cores()), uhd_mode=uhd)

    def pair(self, a, b):
        return _AiPair(self, a, b)

    def raw(self, a, b, t):
        """One network call on BGR images."""
        # The binding's own helper keeps its buffers on the shared object, which is not
        # safe with two threads, so build the buffers here.
        from rife_ncnn_vulkan_python import rife_ncnn_vulkan as rv
        h, w = a.shape[:2]
        x, y, out = bytearray(a.tobytes()), bytearray(b.tobytes()), bytearray(w * h * 3)
        im = [rv.wrapped.Image(z, w, h, 3) for z in (x, y, out)]
        with self.gate:
            self.rife._rife_object.process(im[0], im[1], float(t), im[2])
        return np.frombuffer(out, np.uint8).reshape(h, w, 3)


class _AiPair:
    def __init__(self, eng, a, b):
        n = eng.steps
        self.eng, self.a, self.b, self.n = eng, a, b, n
        self.keys, self.hops = {0: a, n: b}, {}
        self.locks = [threading.Lock() for _ in range(n + 1)]
        self.lock, self.rgb = threading.Lock(), None

    def prepare(self):
        self._key(self.n // 2)

    def _key(self, i):
        with self.locks[i]:
            if i not in self.keys:
                with self.lock:
                    if self.rgb is None:
                        self.rgb = self.a.bgr(), self.b.bgr()
                self.keys[i] = Picture.from_bgr(self.eng.raw(*self.rgb, i / self.n))
            return self.keys[i]

    def at(self, t):
        i = min(self.n - 1, int(t * self.n))
        k = t * self.n - i
        a, b = self._key(i), self._key(i + 1)
        if k < 0.004:
            return a
        if k > 0.996:
            return b
        with self.lock:
            hop = self.hops.setdefault(i, self.eng.flow.pair(a, b))
        return hop.at(k)


_PROBE = """
import sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
from lokieditz.flow import AiEngine
e = AiEngine('fast', gpu=int(sys.argv[2]))
y, x = np.mgrid[0:720, 0:1280]
mk = lambda s: np.dstack([(np.sin((x + s) / 23.) * np.cos(y / 17.) * 90 + 128).astype('uint8')] * 3).copy()
a, b = mk(0), mk(8)
e.raw(a, b, .5)
t = time.time(); r = e.raw(a, b, .4); r2 = e.raw(a, b, .6)
ok = np.abs(r.astype(int) - mk(3.2)).mean() < 12
print('RESULT', (time.time() - t) / 2 if ok else -1, flush=True)
"""


def probe_ai(refresh=False):
    """Try the AI engine in a separate process, because a bad GPU driver crashes rather than raises.

    Returns {"installed", "gpu", "sec_720p"}; cached until refresh.
    """
    f = CACHE / f"ai-probe-{system.fingerprint()}.json"
    if not refresh:
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            pass
    res = {"installed": False, "gpu": None, "sec_720p": None}
    try:
        import importlib.util
        res["installed"] = importlib.util.find_spec("rife_ncnn_vulkan_python") is not None \
            and system.models("rife-v4.6") is not None
    except ImportError:
        pass
    if res["installed"]:
        best = None
        for gpu in (0, 1):       # laptops with two GPUs: use the quicker one
            try:
                p = subprocess.run([sys.executable, "-c", _PROBE, str(Path(__file__).parents[1]), str(gpu)],
                                   capture_output=True, text=True, timeout=60)
                line = [x for x in p.stdout.splitlines() if x.startswith("RESULT")]
                sec = float(line[0].split()[1]) if line else -1
            except (subprocess.TimeoutExpired, ValueError):
                sec = -1
            if sec > 0 and (best is None or sec < best[1]):
                best = (gpu, sec)
        # A software Vulkan driver also answers as a "GPU"; it is too slow to count.
        if best and best[1] < 0.6:
            res["gpu"], res["sec_720p"] = best[0], round(best[1], 4)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res


def make_engine(kind="auto", quality="balanced", size=(1920, 1080)):
    """kind: auto | ai | flow. Auto is optical flow, except best quality on a GPU that runs AI well."""
    if kind == "flow" or (kind == "auto" and quality != "best"):
        return FlowEngine(quality)
    info = probe_ai()
    if kind == "auto" and (info["gpu"] is None or info["sec_720p"] > 0.12):
        return FlowEngine(quality)
    if not info["installed"]:
        raise RuntimeError("the AI engine is not installed. Run install.sh, or use --engine flow.")
    return AiEngine(quality, gpu=-1 if info["gpu"] is None else info["gpu"], uhd=max(size) > 2600)

"""The AI detail networks and the hardware they run on.

Both networks look at brightness and return what a plain enlargement is missing:
  general  Real-ESRGAN "general x4 v3" (Tencent ARC, BSD-3). 1.2 million weights. Its last layer is
           folded down to brightness and to the size needed, which gives the same picture as running
           the original and shrinking it, without computing pixels that would be thrown away.
  lite     a 26 thousand weight network taught to copy "general", for processors and small graphics chips.
They run through ncnn: Vulkan on NVIDIA, AMD and Intel graphics (half precision where the chip has it),
or SIMD code on the processor.
"""
import importlib
import json
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from . import system
from .system import CACHE

HERE = Path(__file__).resolve().parent
# billions of multiply-adds for each source pixel, and how far a pixel's result reaches
COST = {"general": 1.2085e-3, "lite": 2.45e-5}
REACH = {"general": 24, "lite": 7}
_lock = threading.Lock()


def available():
    try:
        system.preload()
        importlib.import_module("ncnn")
        return True
    except ImportError:
        return False


def _weights(model, denoise):
    z = np.load(HERE / "models" / f"{model}.npz")
    n = sum(1 for k in z.files if k[0] == "g")
    if model == "general":            # two trained versions, one cleans noise harder; blend them
        return [z[f"g{i:03d}"].astype(np.float32) * denoise + z[f"d{i:03d}"].astype(np.float32) * (1 - denoise) for i in range(n)]
    return [z[f"g{i:03d}"].astype(np.float32) for i in range(n)]


def _fold(w, b, scale):
    """Last layer makes 4x4 outputs per pixel. Averaging 2x2 blocks of them is linear, so do it to the weights."""
    if scale == 4:
        return w, b
    f = lambda a: a.reshape(2, 2, 2, 2, *a.shape[1:]).mean((1, 3)).reshape(4, *a.shape[1:])
    return f(w), f(b)


def build(model, scale, denoise):
    """Write the ncnn files for one network, once, and return their paths."""
    denoise = round(float(denoise) * 4) / 4 if model == "general" else 0
    stamp = int((HERE / "models" / f"{model}.npz").stat().st_mtime)
    stem = CACHE / "nets" / f"{model}-x{scale}-{int(denoise * 100)}-{stamp}"
    p, b = stem.with_suffix(".param"), stem.with_suffix(".bin")
    with _lock:
        if p.exists() and b.exists():
            return p, b
        w = _weights(model, denoise)
        w[-2], w[-1] = _fold(w[-2], w[-1], scale)
        lines, blob, i, prev, k = [], bytearray(), 0, "in", 0
        ch = w[0].shape[1]
        lines.append(f"Input in 0 1 in 0=0 1=0 2={ch}")

        def conv(a, bias, top):
            nonlocal prev
            lines.append(f"Convolution c{k} 1 1 {prev} {top} 0={a.shape[0]} 1=3 4=1 5=1 6={a.size}")
            blob.extend(struct.pack("<I", 0) + a.astype("<f4").tobytes() + bias.astype("<f4").tobytes())
            prev = top
        while i < len(w):
            last = i + 2 >= len(w)
            conv(w[i], w[i + 1], f"b{k}")
            i += 2
            k += 1
            if not last:
                lines.append(f"PReLU p{k} 1 1 {prev} q{k} 0={w[i].size}")
                blob.extend(w[i].astype("<f4").tobytes())
                prev = f"q{k}"
                i += 1
        lines.append(f"PixelShuffle ps 1 1 {prev} out 0={scale}")
        stem.parent.mkdir(parents=True, exist_ok=True)
        for path, data in ((b, bytes(blob)), (p, f"7767517\n{len(lines)} {len(lines)}\n".encode() + "\n".join(lines).encode() + b"\n")):
            tmp = path.with_suffix(path.suffix + f".{os.getpid()}")
            tmp.write_bytes(data)
            os.replace(tmp, path)
    return p, b


class Net:
    """One network on one device. gpu = -1 is the processor."""

    def __init__(self, model, scale, denoise=0.5, gpu=-1, threads=0):
        system.preload()
        import ncnn
        self.ncnn, self.model, self.scale, self.gpu = ncnn, model, scale, gpu
        self.net = ncnn.Net()
        o = self.net.opt
        o.use_vulkan_compute = gpu >= 0
        o.num_threads = threads or system.cores()
        o.use_fp16_packed = o.use_fp16_storage = o.use_fp16_arithmetic = True      # ncnn turns these off where unsupported
        if gpu >= 0:
            self.net.set_vulkan_device(gpu)
        p, b = build(model, scale, denoise)
        if self.net.load_param(str(p)) or self.net.load_model(str(b)):
            raise RuntimeError("the AI model could not be loaded")
        self.gate = threading.Lock()

    def tile(self, planes):
        """planes: float32 (channels, h, w) in 0..1 -> (h*scale, w*scale)"""
        with self.gate:
            ex = self.net.create_extractor()
            keep = np.ascontiguousarray(planes)      # ncnn borrows this memory, so it must outlive the call
            m = self.ncnn.Mat(keep).clone()
            ex.input("in", m)
            r, out = ex.extract("out")
        if r:
            raise MemoryError("the graphics chip ran out of memory")
        return np.array(out).reshape(planes.shape[1] * self.scale, planes.shape[2] * self.scale)


def missing_detail(net, pic, tile=192, skip_flat=True, tick=None):
    """What a bicubic enlargement of this Picture lacks, as float32 brightness steps, at net.scale."""
    y, s, w, h = pic.y, net.scale, pic.w, pic.h
    if net.model == "general":
        src = pic.bgr()[..., ::-1]
        planes = np.ascontiguousarray(src.transpose(2, 0, 1), dtype=np.float32) / 255
        lum = planes[0] * .2126 + planes[1] * .7152 + planes[2] * .0722
    else:
        lum = np.clip((y.astype(np.float32) - 16) / 219, 0, 1)
        planes = lum[None]
    out = np.zeros((h * s, w * s), np.float32)
    pad = REACH[net.model]
    done = 0
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            if tick:
                tick()
            y1, x1 = min(h, ty + tile), min(w, tx + tile)
            if skip_flat:       # plain sky or black bars have nothing to recover
                a = y[ty:y1, tx:x1]
                q = a[: a.shape[0] // 8 * 8, : a.shape[1] // 8 * 8]
                if q.size and q.reshape(q.shape[0] // 8, 8, -1, 8).max((1, 3)).astype(int).__sub__(q.reshape(q.shape[0] // 8, 8, -1, 8).min((1, 3))).max() <= 3:
                    continue
            a0, b0, a1, b1 = max(0, ty - pad), max(0, tx - pad), min(h, y1 + pad), min(w, x1 + pad)
            r = net.tile(planes[:, a0:a1, b0:b1])
            if net.model == "general":
                near = lum[a0:a1, b0:b1]
                r = r + np.repeat(np.repeat(near, s, 0), s, 1) - cv2.resize(near, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            out[ty * s:y1 * s, tx * s:x1 * s] = r[(ty - a0) * s:(y1 - a0) * s, (tx - b0) * s:(x1 - b0) * s]
            done += 1
    return out * 219, done


_PROBE = """
import sys, time, json
sys.path.insert(0, sys.argv[1])
import numpy as np
from lokieditz.upscaler import Net, COST
gpu = int(sys.argv[2])
rng = np.random.default_rng(0)
y, x = np.mgrid[0:160, 0:160]
im = (np.sin(x / 5.) * np.cos(y / 7.) * .3 + .5 + rng.normal(0, .02, (160, 160))).astype(np.float32)
res = {}
for model, ch in (("lite", 1), ("general", 3)):
    p = np.repeat(im[None], ch, 0)
    n = Net(model, 2, .5, gpu)
    r = n.tile(p)
    if gpu >= 0:
        ref = Net(model, 2, .5, -1).tile(p)
        if not np.isfinite(r).all() or np.abs(r - ref).mean() > .01:
            raise SystemExit(3)
    k, t = 0, time.time()
    while k < 2 or (time.time() - t < .6 and k < 40):
        n.tile(p); k += 1
    res[model] = round(160 * 160 * COST[model] / ((time.time() - t) / k), 2)
import ncnn
res["name"] = ncnn.get_gpu_info(gpu).device_name() if gpu >= 0 else "processor"
print("RESULT" + json.dumps(res), flush=True)
"""


def probe(refresh=False):
    """Time every device in a separate process (a bad driver crashes instead of raising).

    -> {"installed", "devices": [{"gpu", "name", "lite", "general"}]}, speeds in billions of
    multiply-adds a second. Cached until refresh.
    """
    f = CACHE / f"upscale-probe-{system.fingerprint()}.json"
    if not refresh:
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            pass
    res = {"installed": available(), "devices": []}
    if res["installed"]:
        for gpu in (-1, 0, 1):
            try:
                p = subprocess.run([sys.executable, "-c", _PROBE, str(HERE.parent), str(gpu)], capture_output=True, text=True, timeout=90)
                line = [x for x in p.stdout.splitlines() if x.startswith("RESULT")]
                if line:
                    res["devices"].append({"gpu": gpu, **json.loads(line[0][6:])})
            except (subprocess.TimeoutExpired, ValueError):
                continue
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res


def best_device(model):
    """(gpu index, billions of multiply-adds a second) of the quickest working device for a model."""
    d = [x for x in probe()["devices"] if x.get(model)]
    if not d:
        return -1, 0.0
    b = max(d, key=lambda x: x[model])
    return b["gpu"], b[model]

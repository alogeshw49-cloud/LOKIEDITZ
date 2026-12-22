"""AI previews for the editor, and live hardware numbers."""
import glob
import os
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from . import analyse, enhance, media, upscaler
from .flow import Picture


class Meter:
    """CPU, memory and graphics use, read straight from the system."""

    def __init__(self):
        self.last, self.cpu, self.rc6, self.gpu = None, 0.0, None, None
        self.nv = shutil.which("nvidia-smi")
        self.nv_at, self.nv_val = 0, None

    @staticmethod
    def _num(path):
        try:
            return float(Path(path).read_text())
        except (OSError, ValueError):
            return None

    def read(self):
        now = time.time()
        a = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
        idle, tot = a[3] + a[4], sum(a)
        if self.last and tot > self.last[1]:
            self.cpu = 100 * (1 - (idle - self.last[0]) / (tot - self.last[1]))
        self.last = (idle, tot)
        m = {x.split(":")[0]: int(x.split()[1]) / 1048576 for x in open("/proc/meminfo") if x.startswith(("MemTotal", "MemAvailable"))}
        gpu = vram = None
        for d in sorted(glob.glob("/sys/class/drm/card[0-9]")):
            b = self._num(d + "/device/gpu_busy_percent")                          # AMD
            if b is not None:
                gpu, u, t = b, self._num(d + "/device/mem_info_vram_used"), self._num(d + "/device/mem_info_vram_total")
                vram = [u / 2 ** 30, t / 2 ** 30] if u is not None and t else None
                break
            for f in (d + "/gt/gt0/rc6_residency_ms", d + "/power/rc6_residency_ms"):   # Intel: time not asleep
                r = self._num(f)
                if r is not None:
                    if self.rc6 and now > self.rc6[1] + .2:
                        self.gpu = min(100.0, max(0.0, 100 * (1 - (r - self.rc6[0]) / ((now - self.rc6[1]) * 1000))))
                    self.rc6 = (r, now)
                    gpu, vram = self.gpu, "shared"
                    break
            if gpu is not None:
                break
        if gpu is None and self.nv:
            if now - self.nv_at > 2:
                self.nv_at = now
                try:
                    o = subprocess.run([self.nv, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=3).stdout.split("\n")[0].split(",")
                    self.nv_val = float(o[0]), [float(o[1]) / 1024, float(o[2]) / 1024]
                except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                    self.nv_val = None
            if self.nv_val:
                gpu, vram = self.nv_val
        return {"cpu": round(self.cpu), "ram": [round(m["MemTotal"] - m["MemAvailable"], 1), round(m["MemTotal"], 1)],
                "gpu": None if gpu is None else round(gpu), "vram": [round(x, 1) for x in vram] if isinstance(vram, list) else vram}


class Enhance:
    def __init__(self, app):
        self.app = app
        self.clip = self.report = self.s = None
        self.frames, self.nets, self.done = OrderedDict(), {}, OrderedDict()
        self.lock, self.ai_lock, self.newest = threading.Lock(), threading.Lock(), 0

    def plan(self, q):
        if not self.report:
            raise ValueError("the clip is still being checked")
        over = {k: q.get(k) for k in ("detail", "clean", "light", "colour", "contrast", "vivid")}
        self.s = s = enhance.plan(self.report, q.get("profile", "auto"), str(q.get("size", "4k")), q.get("model", "auto"), **over)
        fps = float(q.get("fps") or self.report["fps"])
        dev = {d["gpu"]: d["name"] for d in upscaler.probe()["devices"]}
        return {"settings": s, "seconds": enhance.estimate(s, self.report["duration"] * fps), "device": dev.get(s["gpu"], "processor")}

    # ----- previews -----
    def _source(self, t, prefilter=""):
        t = round(max(0, min(t, self.clip["info"]["duration"] - .04)), 3)
        with self.lock:
            if (t, prefilter) in self.frames:
                self.frames.move_to_end((t, prefilter))
                return self.frames[t, prefilter]
        info = self.clip["info"]
        p = Picture(analyse.still(info, t, None, prefilter), *media.fit(info["width"], info["height"], None))
        with self.lock:
            self.frames[t, prefilter] = p
            while len(self.frames) > 6:
                self.frames.popitem(last=False)
        return p

    def frame(self, q):
        """JPEG of part of a frame. kind: before | quick | ai. rect: x,y,w,h as shares of the picture."""
        if not self.clip:
            raise ValueError("open a clip first")
        kind, t = q["kind"], float(q["t"])
        x, y, w, h = (min(1.0, max(0.0, float(v))) for v in q.get("rect", "0,0,1,1").split(","))
        wide = max(64, min(3840, int(float(q.get("wide", 1280)))))
        ask = int(q.get("ask", 0))
        self.newest = max(self.newest, ask)
        s = self.s
        pic = self._source(t, s["prefilter"] if s and kind != "before" else "")
        if s is None and kind != "before":
            raise ValueError("the clip is still being checked")
        # Cut the part out on even pixels, with a margin so edges match the full picture
        x0, y0 = int(x * pic.w) // 2 * 2, int(y * pic.h) // 2 * 2
        x1, y1 = min(pic.w, -(-int((x + w) * pic.w + .999) // 2) * 2), min(pic.h, -(-int((y + h) * pic.h + .999) // 2) * 2)
        key = (kind, round(t, 3), x0, y0, x1, y1, wide, str(sorted(s.items())) if s and kind != "before" else "")
        with self.lock:
            if key in self.done:
                self.done.move_to_end(key)
                return self.done[key]
        m = 0 if (x0, y0, x1, y1) == (0, 0, pic.w, pic.h) else 24
        a0, b0, a1, b1 = max(0, x0 - m), max(0, y0 - m), min(pic.w, x1 + m), min(pic.h, y1 + m)
        planes = enhance.Engine._planes(pic)
        part = pic if not m else Picture(np.concatenate([planes[0][b0:b1, a0:a1].reshape(-1)] + [p[b0 // 2:b1 // 2, a0 // 2:a1 // 2].reshape(-1) for p in planes[1:]]), a1 - a0, b1 - b0)
        if kind == "before":
            img, k = part.bgr(), 1.0
        else:
            k = s["factor"]
            z = dict(s, size=(round(part.w * k / 2) * 2, round(part.h * k / 2) * 2))
            part = enhance.Grade(enhance.scene_at(self.report, t), s["light"], s["colour"], s["contrast"], s["vivid"])(part)
            if kind == "quick" or s["model"] == "off":
                img = enhance.Engine(dict(z, model="off")).quick(part).bgr()
            else:
                def tick():
                    if ask and ask < self.newest:       # the person has moved on; do not finish an old view
                        raise InterruptedError
                with self.ai_lock:
                    tick()
                    e = self._engine(z)
                    e.tick = tick
                    img = e.key_frame(part)[1].bgr()
            k = img.shape[1] / part.w
        c = img[int((y0 - b0) * k): int((y1 - b0) * k), int((x0 - a0) * k): int((x1 - a0) * k)]
        th = max(1, round(c.shape[0] * wide / c.shape[1]))
        c = cv2.resize(c, (wide, th), interpolation=cv2.INTER_AREA if wide < c.shape[1] else cv2.INTER_CUBIC)
        data = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
        with self.lock:
            self.done[key] = data
            while len(self.done) > 60:
                self.done.popitem(last=False)
        return data

    def _engine(self, s):
        k = (s["model"], s["half"], s["factor"], s["clean"], s["gpu"])
        if k not in self.nets:
            self.nets.clear()
            self.nets[k] = enhance.Engine(s)
        e = self.nets[k]
        e.s = s
        return e

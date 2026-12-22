"""4K enhancement: grade the light and colour, find detail with AI, carry it from frame to frame.

The AI is by far the slowest part, so it only looks at key frames. For the frames between, its detail
is moved along with the picture by optical flow and laid over that frame's own soft picture. That is
what makes it quick, and it is also what keeps it steady: neighbouring frames share the same detail
instead of getting a fresh guess each. Where the flow cannot be trusted (something newly uncovered,
a flash, a cut) the frame keeps its own detail.
"""
import json
import os
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import analyse as look, system
from . import media, upscaler
from .flow import CACHE, Picture, lib, shrink

# detail: strength of the found detail. clean: 0 keeps noise, 1 removes it. light, colour: how far towards
# a well exposed, neutral picture. contrast, vivid: added on top. gap: most frames per AI look, never more than a fifth of a second.
PROFILES = OrderedDict([
    ("auto", dict(label="AI Auto 4K", about="Works out the settings from the clip", detail=1.0, clean=None, light=.7, colour=.5, contrast=.12, vivid=.04, gap=12)),
    ("cinematic", dict(label="Cinematic 4K", about="Natural detail, deeper contrast, balanced colour", detail=.95, clean=.5, light=.6, colour=.5, contrast=.42, vivid=.07, gap=12)),
    ("lowlight", dict(label="Low-light recovery", about="Lifts dark footage and calms its noise", detail=.85, clean=1.0, light=1.0, colour=.6, contrast=.1, vivid=.08, gap=12)),
    ("detail", dict(label="Detail recovery", about="Stronger texture and edges", detail=1.3, clean=.25, light=.4, colour=.3, contrast=.12, vivid=.0, gap=6)),
    ("natural", dict(label="Natural", about="Sharper, with light and colour left alone", detail=.8, clean=.4, light=0, colour=0, contrast=0, vivid=0, gap=12)),
    ("max", dict(label="Maximum quality", about="Big AI model on every frame. Slow", detail=1.0, clean=None, light=.7, colour=.5, contrast=.12, vivid=.04, gap=1, model="general")),
    ("fast", dict(label="Ultra fast", about="Small AI model, fewest AI frames", detail=1.0, clean=.5, light=.7, colour=.5, contrast=.12, vivid=.04, gap=12, model="lite")),
])
SIZES = {"4k": 2160, "1440p": 1440, "1080p": 1080}


# ---------- light and colour ----------
class Grade:
    """Brightness curve and colour shift for one scene."""

    def __init__(self, sc, light=.7, colour=.5, contrast=.12, vivid=.04):
        x = np.clip((np.arange(256) - 16) / 219, 0, 1)
        lo = min(sc["black"], .10) * light * .7                              # haze off the blacks
        hi = max(sc["white"], .62)
        hi = 1 - (1 - hi) * light * .8 if hi < 1 else 1.0               # room at the top, never all of it
        c = np.clip((x - lo) / max(.2, hi - lo), 0, None)
        mid = float(np.clip((sc["mid"] - lo) / max(.2, hi - lo), .02, .98))
        g = 1.0
        if light > 0:
            goal = mid + light * (.85 * (.40 - mid) if mid < .40 else .4 * (.60 - mid) if mid > .72 and sc["white"] > .97 else 0)
            g = float(np.clip(np.log(goal) / np.log(mid), .42, 1.35))
        e = .045                                                        # a finite slope at black, so noise there is not blown up
        c = ((c + e) ** g - e ** g) / ((1 + e) ** g - e ** g)
        knee = .86                                                      # roll highlights off instead of clipping them
        over = c > knee
        c[over] = knee + (1 - knee) * (1 - np.exp(-(c[over] - knee) / (1 - knee))) / (1 - np.exp(-max(1.0, (c.max() - knee) / (1 - knee))))
        flat = np.clip((sc["high"] - sc["low"]) / .75, 0, 1)            # already contrasty scenes get less
        k = contrast * (1.25 - .6 * flat)
        s = c * c * (3 - 2 * c)
        c = np.clip(c + k * (s - c), 0, 1)
        self.curve = np.maximum.accumulate(c)
        gain = np.clip((self.curve + .02) / (x + .02), .5, 4.0) ** .6
        want = 1 + vivid + (.10 * colour * np.clip((14 - sc["saturation"]) / 14, 0, 1))
        if sc["skin"] > .05:
            want = min(want, 1.05)
        self.vivid = float(want if light or colour or vivid else 1.0)
        du, dv = sc["cast"]
        size = float(np.hypot(du, dv))
        # A small cast is a white balance slip. A big one is usually the mood of the scene, so leave most of it.
        fix = colour * float(np.clip((size - 1.2) / 2, 0, 1)) * (1.0 if size < 9 else 9 / size) if sc["neutral"] > .1 else 0
        self.shift = (-du * fix, -dv * fix)
        tone = np.minimum(1, x * 1.6 + .1)
        self.ylut = np.round((16 + 219 * self.curve) * 256).astype(np.int32)
        self.cg = np.round(256 * gain * self.vivid).astype(np.int32)
        self.uo, self.vo = (np.round(256 * z * tone * gain).astype(np.int32) for z in self.shift)
        self.plain = not (light or colour or contrast or vivid)

    def __call__(self, pic):
        if self.plain:
            return pic
        out = np.empty_like(pic.buf)
        lib().sm_grade(pic.buf.ctypes.data, pic.w, pic.h, *[a.ctypes.data for a in (self.ylut, self.cg, self.uo, self.vo)], out.ctypes.data)
        return Picture(out, pic.w, pic.h)


# ---------- settings ----------
def plan(report, profile="auto", size="4k", model="auto", **over):
    """Turn a report and a profile into exact settings, with an estimate of the AI cost."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile '{profile}'. Choose from: {', '.join(PROFILES)}")
    s = {k: v for k, v in PROFILES[profile].items() if k not in ("label", "about")}
    s.update({k: float(v) if k != "gap" else int(v) for k, v in over.items() if v is not None and k in ("detail", "clean", "light", "colour", "contrast", "vivid", "gap")})
    w, h = report["width"], report["height"]
    short = SIZES.get(size) or int(size)
    k = short / min(w, h)
    if max(w, h) * k > 1.7778 * short + 2 and short == 2160 and max(w, h) / min(w, h) < 2.6:
        k = 3840 / max(w, h)                                            # wider than 16:9 still fits a UHD frame
    k = max(1.0, k)
    out = tuple(int(round(x * k / 2)) * 2 for x in (w, h))
    if s["clean"] is None:
        s["clean"] = float(np.clip(.25 + report["noise"] / 6 + report["blocks"] * .5, .25, 1))
    # A clip that was enlarged before has nothing above half its size, so the AI can work on a half-size copy
    half = report["detail"] < (.36 if profile == "fast" else .30) and min(w, h) >= 700 and k <= 2.05 and profile not in ("max", "detail")
    pick = PROFILES[profile].get("model") if model == "auto" else model
    ready = upscaler.available()
    px = w * h / (4 if half else 1) / 1e6

    def cost(m):
        gpu, speed = upscaler.best_device(m)
        return gpu, (px * upscaler.COST[m] * 1e6 / speed if speed else None)
    if k < 1.05 and s["detail"] == 0:
        pick = "off"
    if not ready:
        pick = "off"
    elif pick is None:
        c = cost("general")[1]
        pick = "general" if c is not None and c / s["gap"] < .30 else "lite"
    # Real noise is cleaned over time before anything is brightened or sharpened
    n = s["clean"] * report["noise"]
    s["prefilter"] = f"hqdn3d={min(7, n * .7):.1f}:{min(12, n * 1.6):.1f}:{min(12, n * 2):.1f}:{min(18, n * 3):.1f}" if n > 1.1 else ""
    gpu, sec = cost(pick) if pick != "off" else (-1, 0)
    if pick != "off" and sec is None:
        pick, sec = "off", 0
    s.update(model=pick, gpu=gpu, half=bool(half), size=out, factor=round(k, 3), ai_seconds=sec, noise=report["noise"], fps=report["fps"])
    s["gap"] = int(max(1, min(s["gap"], round(report["fps"] * .2))))
    return s


def scene_at(report, t):
    for sc in report["scenes"]:
        if t < sc["end"] - 1e-6:
            return sc
    return report["scenes"][-1]


# ---------- the engine ----------
class Engine:
    """Enhances single pictures, or carries detail between them. Safe to use from several threads."""

    def __init__(self, s, tick=None):
        lib()
        self.s, self.tick = s, tick
        self.net = None
        if s["model"] != "off":
            self.scale = 4 if s["half"] or s["factor"] > 2.05 else 2
            self.net = upscaler.Net(s["model"], self.scale, 1 - s["clean"], s["gpu"])
            # small chips get small jobs, so the desktop stays usable and drivers do not time out
            slow = s["ai_seconds"] and s["ai_seconds"] > 1.5
            self.tile = 160 if slow else 256
        self.local = threading.local()
        self.blur = .85 + .5 * s["clean"]
        self.trust = 7 + 1.6 * s["noise"]

    def dis(self):
        if not hasattr(self.local, "dis"):
            self.local.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        return self.local.dis

    # Enlarged with and without its own finest detail
    def _base(self, pic):
        w, h = self.s["size"]
        y = pic.y
        own = y if (w, h) == (pic.w, pic.h) else cv2.resize(y, (w, h), interpolation=cv2.INTER_CUBIC)
        b = cv2.GaussianBlur(y, (5, 5), self.blur)
        soft = b if (w, h) == (pic.w, pic.h) else cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
        return own, soft

    def detail(self, pic, base=None, window=None):
        """The padded detail plane for one key frame: 128 = nothing to add to the soft picture."""
        w, h = self.s["size"]
        own, soft = base or self._base(pic)
        d = cv2.subtract(own, soft, dtype=cv2.CV_32F)
        if self.net is not None:
            small = pic
            if self.s["half"]:
                hw, hh = pic.w // 4 * 2, pic.h // 4 * 2
                small = Picture(np.concatenate([cv2.resize(p, z, interpolation=cv2.INTER_AREA).reshape(-1) for p, z in
                                                zip(self._planes(pic), ((hw, hh), (hw // 2, hh // 2), (hw // 2, hh // 2)))]), hw, hh)
            m, _ = upscaler.missing_detail(self.net, small, self.tile, tick=self.tick)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA if m.shape[0] > h else cv2.INTER_CUBIC)
            if small is not pic:                     # measured against the half-size copy; make it against this frame
                m -= cv2.subtract(own, cv2.resize(small.y, (w, h), interpolation=cv2.INTER_CUBIC), dtype=cv2.CV_32F)
            m[np.abs(m) < .7] = 0                   # below one brightness step it is only texture noise
            d += m * self.s["detail"]
        else:
            d *= 1 + .5 * self.s["detail"]
        d += 128.5
        np.clip(d, 0, 255, out=d)
        u8 = d.astype(np.uint8)
        out = np.empty((h + 16) * (w + 16) + 64, np.uint8)
        lib().sm_pad(u8.ctypes.data, w, h, out.ctypes.data)
        return out

    @staticmethod
    def _planes(pic):
        return [pic.buf[o:o + w * h].reshape(h, w) for o, w, h in pic.planes()]

    def _finish(self, pic, luma):
        w, h = self.s["size"]
        out = np.empty(w * h * 3 // 2, np.uint8)
        out[: w * h] = luma.reshape(-1)
        for i, p in enumerate(self._planes(pic)[1:]):
            o = w * h + i * (w * h // 4)
            if self.s["clean"] >= .35:              # colour speckle from noise and compression
                p = cv2.medianBlur(p, 3)
            cv2.resize(p, (w // 2, h // 2), dst=out[o:o + w * h // 4].reshape(h // 2, w // 2), interpolation=cv2.INTER_CUBIC)
        return Picture(out, w, h)

    def _field(self, pic, key, share):
        """Where this frame's pixels are in a key frame, and how well they match there."""
        k = min(1.0, 640 / max(pic.w, pic.h))
        size = max(64, round(pic.w * k / 2) * 2), max(64, round(pic.h * k / 2) * 2)
        fs = size[0] // 2, size[1] // 2
        (a, a2), (b, b2) = pic.gray(size, fs), key.gray(size, fs)
        f = shrink(self.dis().calc(a, b, None), fs) * .5
        gx, gy = np.meshgrid(np.arange(fs[0], dtype=np.float32), np.arange(fs[1], dtype=np.float32))
        there = cv2.remap(b2, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        e = cv2.boxFilter(cv2.absdiff(a2, there), cv2.CV_32F, (5, 5))
        q = np.exp(-(e / self.trust) ** 2)
        return np.stack([f[..., 0], f[..., 1], q * share]).astype(np.float32), q

    def key_frame(self, pic):
        """An AI frame: its detail plane, and the finished picture."""
        base = self._base(pic)
        d = self.detail(pic, base)
        w, h = self.s["size"]
        m = np.zeros((3, 2, 2), np.float32)
        m[2] = 1
        y = np.empty((h, w), np.uint8)
        lib().sm_carry(base[1].ctypes.data, base[0].ctypes.data, w, h, d.ctypes.data, m.ctypes.data, None, None, 2, 2, y.ctypes.data)
        return d, self._finish(pic, y)

    def between(self, pic, before, after, pos):
        """A frame between key frames. before/after: (picture, detail plane) or None. pos: 0..1."""
        own, soft = self._base(pic)
        w, h = self.s["size"]
        fa, qa = self._field(pic, before[0], 1.0)
        fb = None
        if after is not None:
            fb, qb = self._field(pic, after[0], 1.0)
            wa, wb = (1 - pos) * qa, pos * qb
            most = np.maximum(qa, qb) / np.maximum(wa + wb, 1e-6)
            fa[2], fb[2] = wa * most, wb * most
        y = np.empty((h, w), np.uint8)
        lib().sm_carry(soft.ctypes.data, own.ctypes.data, w, h, before[1].ctypes.data, fa.ctypes.data,
                       None if fb is None else after[1].ctypes.data, None if fb is None else fb.ctypes.data, fa.shape[2], fa.shape[1], y.ctypes.data)
        return self._finish(pic, y)

    def quick(self, pic):
        """No AI: enlarged and lightly crisped. For instant previews."""
        own, soft = self._base(pic)
        return self._finish(pic, cv2.addWeighted(own, 1.35, soft, -.35, 0))


def render(src, dst, report, s, start=0.0, dur=None, fps=None, codec="auto", crf=None, bitrate=None, audio=True,
           hardware=True, progress=None, cancel=None, keyint=None):
    """Enhance a clip. report and s come from analyse() and plan(). Returns facts about the result."""
    info = src if isinstance(src, dict) else media.probe(src)
    dur = min(info["duration"] - start, dur or 1e12)
    if dur <= 0:
        raise ValueError("the start is after the end of the clip")
    dst = Path(dst)
    if dst.resolve() == Path(info["path"]).resolve():
        raise ValueError("the output would overwrite the original clip")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fps = Fraction(fps).limit_denominator(1001) if fps else info["fps"]
    total = max(1, round(dur * float(fps)))
    size = media.fit(info["width"], info["height"], None)
    if codec == "auto":
        codec = "h265" if hardware and media.codec_args("h265", 20)[0] != "libx265" else "h264"
    crf = crf if crf is not None else 18
    part = dst.with_name(dst.name + ".part")
    begun = time.time()
    tell = progress or (lambda *a: None)
    ai_time = [0.0, 0]

    def tick():
        if cancel is not None and cancel.is_set():
            raise InterruptedError
    eng = Engine(s, tick)
    grades = {}

    scenes, now = report["scenes"], [0]

    def grade(t, cut):
        # The report places scene changes to about an eighth of a second. Switch the look on the exact
        # frame where the picture changes, or a flash of the wrong grade would show.
        while now[0] + 1 < len(scenes) and t > scenes[now[0] + 1]["start"] - (.35 if cut else -.35):
            now[0] += 1
        sc = scenes[now[0]]
        k = sc["start"]
        if k not in grades:
            grades[k] = Grade(sc, s["light"], s["colour"], s["contrast"], s["vivid"])
        return grades[k]

    def look_at(pic):
        t = time.time()
        r = eng.key_frame(pic)
        ai_time[0] += time.time() - t
        ai_time[1] += 1
        return r

    def carry(pic, a, ka, b, kb, pos):
        after = None if kb is None else (b, kb.result()[0])
        tick()
        return eng.between(pic, (a, ka.result()[0]), after, pos)

    workers = max(2, system.cores())
    cv2.setNumThreads(1)
    pool, brain = ThreadPoolExecutor(workers), ThreadPoolExecutor(2 if s["gpu"] >= 0 and s["model"] != "off" else 1)
    reader = writer = None
    jobs, done = deque(), 0

    def drain(limit):
        nonlocal done
        while len(jobs) > limit:
            kind, f = jobs.popleft()
            r = f.result()
            writer.write((r[1] if kind == "key" else r).buf)
            done += 1
            tell(done, total, time.time() - begun)
    try:
        reader = media.Reader(info, start, dur, size, fps=fps, prefilter=s["prefilter"])
        writer = media.Writer(part, s["size"], fps, codec, crf, None, 0, False, hardware,
                              source=(info["path"], start, dur) if audio and info["audio"] else None, bitrate=bitrate, keyint=keyint)
        key = keyjob = last = None
        wait = []

        def flush(b, kb):
            """Hand over the frames waiting between the last key frame and the next (if any)."""
            for i, p in enumerate(wait):
                jobs.append(("between", pool.submit(carry, p, key, keyjob, b, kb, (i + 1) / (len(wait) + 1))))
            wait.clear()
        for t, buf in reader:
            tick()
            if done + len(jobs) + len(wait) >= total:
                break
            raw = Picture(buf, *size)
            small = shrink(raw.y, (64, 36))
            cut = last is not None and cv2.absdiff(small, last).mean() > 22 and cv2.compareHist(
                *[cv2.calcHist([a], [0], None, [32], [0, 256]) for a in (small, last)], cv2.HISTCMP_CORREL) < .8
            last = small
            pic = grade(t + start, cut)(raw)
            if key is None or cut or len(wait) >= s["gap"] - 1:
                job = brain.submit(look_at, pic)
                flush(None if cut else pic, None if cut else job)
                jobs.append(("key", job))
                key, keyjob = pic, job
            else:
                wait.append(pic)
            drain(s["gap"] + workers + 1)
        if key is None:
            raise media.MediaError("could not decode the video")
        flush(None, None)
        drain(0)
        writer.close()
        os.replace(part, dst)
    except BaseException as e:
        if cancel is not None:
            cancel.set()
        for _, j in jobs:
            j.cancel()
        if writer:
            writer.abort()
        part.unlink(missing_ok=True)
        if isinstance(e, InterruptedError):
            from .render import Cancelled
            raise Cancelled() from None
        raise
    finally:
        brain.shutdown(wait=True, cancel_futures=True)
        pool.shutdown(wait=True, cancel_futures=True)
        if reader:
            reader.close()
    took = time.time() - begun
    if s["gpu"] < 0:
        _learn(max(.01, took - ai_time[0]), done, s["size"])
    return {"output": str(dst), "size": s["size"], "fps": float(fps), "frames": done, "seconds": round(done / float(fps), 3), "model": s["model"],
            "device": "off" if s["model"] == "off" else "graphics chip" if s["gpu"] >= 0 else "processor", "encoder": writer.name,
            "ai_frames": ai_time[1] if s["model"] != "off" else 0, "took_seconds": round(took, 2), "render_fps": round(done / max(took, .01), 3)}


# ---------- estimate ----------
_pace = None


def _seconds_per_mp():
    """Everything but the AI, per finished megapixel: learned from past renders, or a quick timing at first."""
    global _pace
    f = CACHE / "enhance-pace.json"
    if _pace is None:
        try:
            _pace = float(json.loads(f.read_text())["pace"])
        except (OSError, ValueError, KeyError, TypeError):
            y = np.random.default_rng(0).integers(0, 255, (500, 500), np.uint8)
            t = time.time()
            for _ in range(5):
                cv2.GaussianBlur(cv2.resize(y, (1000, 1000), interpolation=cv2.INTER_CUBIC), (5, 5), 1)
            _pace = (time.time() - t) / 5 * 9
    return _pace


def _learn(seconds, frames, size):
    global _pace
    if frames >= 30:
        new = seconds / frames / (size[0] * size[1] / 1e6)
        _pace = new if _pace is None else .5 * _pace + .5 * new
        try:
            CACHE.mkdir(parents=True, exist_ok=True)
            (CACHE / "enhance-pace.json").write_text(json.dumps({"pace": _pace}))
        except OSError:
            pass


def estimate(s, frames):
    """Rough seconds for a render."""
    rest = s["size"][0] * s["size"][1] / 1e6 * _seconds_per_mp()
    ai = (s["ai_seconds"] or 0) / s["gap"]
    return frames * (max(rest, ai) if s["gpu"] >= 0 else rest + ai)

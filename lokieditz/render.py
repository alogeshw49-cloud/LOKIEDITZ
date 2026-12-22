"""The render loop: walk the time map, interpolate, blur, encode."""
import os
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import media
from . import shake as shakes
from .curves import TimeMap
from .flow import HardCut, Picture, average, make_engine, shrink


class Cancelled(Exception):
    pass


def default_fps(src):
    """Match the source, but keep playback between 24 and 60."""
    if src > 60:
        return Fraction(60)
    return src if src >= Fraction(23) else Fraction(30)


class _Frame:
    __slots__ = ("t", "img", "small", "cut", "pair")

    def __init__(self, t, img):
        self.t, self.img = t, img
        self.small = shrink(img.y, (64, max(8, round(img.h * 64 / img.w))))
        self.cut, self.pair = False, None       # both describe the step to the next frame


def _frames(reader, engine, gap, size):
    """Source frames with repeats removed and shot changes marked."""
    prev, held, recent = None, None, deque(maxlen=12)
    for t, img in reader:
        f = _Frame(t, Picture(img, *size))
        if prev is None:
            prev = f
            continue
        d = cv2.absdiff(prev.small, f.small)
        # A repeated frame (30 fps saved as 60, say) would show as a stutter in slow motion.
        # Skip it, but only across short gaps so a real pause stays a pause.
        if d.max() <= 1 and t - prev.t < gap * 3.6:
            held = f
            continue
        if held is not None and t - prev.t > gap * 4.4:
            prev.pair = engine.pair(prev.img, held.img)
            yield prev
            prev = held
        held = None
        mean = float(d.mean())
        usual = float(np.median(recent)) if recent else 6.0
        hist = cv2.compareHist(*[cv2.calcHist([x], [0], None, [32], [0, 256]) for x in (prev.small, f.small)],
                               cv2.HISTCMP_CORREL)
        prev.cut = mean > 18 and mean > 3.5 * max(usual, 2.0) and (hist < 0.75 or mean > 45)
        if not prev.cut:
            recent.append(mean)
        prev.pair = (HardCut if prev.cut else engine.pair)(prev.img, f.img)
        yield prev
        prev = f
    if prev is not None:
        if held is not None:
            prev.pair = engine.pair(prev.img, held.img)
            yield prev
            prev = held
        yield prev


def _sample(frames, t):
    """Picture at source time t from the buffered frames."""
    if t <= frames[0].t:
        return frames[0].img
    for a, b in zip(frames[:-1], frames[1:]):
        if t < b.t:
            k = (t - a.t) / (b.t - a.t)
            if k < 0.004:
                return a.img
            return b.img if k > 0.996 else a.pair.at(k)
    return frames[-1].img


def _compose(frames, times, shaker, n):
    p = _sample(frames, times[0]) if len(times) == 1 else average([_sample(frames, t) for t in times])
    return shaker(p, n) if shaker else p


def _needs_flow(a, b, wanted):
    """Does any output moment fall between these two frames?"""
    edge = 0.004 * (b.t - a.t)
    i = np.searchsorted(wanted, a.t + edge)
    return i < len(wanted) and wanted[i] < b.t - edge


def shake_hits(shake, tmap):
    """When the shake lands, as [(seconds of finished video, weight)]."""
    if shakes.STYLES.get(shake["style"], {}).get("mode") == "always":
        return []
    at = shake.get("at", "auto")
    if isinstance(at, dict):
        bpm = float(at["bpm"])
        if not 20 <= bpm <= 400:
            raise ValueError("the beat must be between 20 and 400 BPM")
        return [(t, 1.0) for t in np.arange(0, tmap.out_dur, 60 / bpm).tolist()]
    if at == "auto":
        src = [h for h in shakes.auto_hits(tmap.keys) if 0 <= h[0] <= tmap.dur] or [(shake["focus"] if shake.get("focus") is not None else tmap.dur / 2, 1.0)]
    else:
        src = [(float(t), 1.0) for t in at if 0 <= float(t) <= tmap.dur]
    out = []
    for t, w in sorted(src):
        t = float(np.interp(t, tmap.src, tmap.out))
        if out and t - out[-1][0] < .2:         # too close to read as two hits
            out[-1] = (out[-1][0], max(w, out[-1][1]))
        else:
            out.append((t, w))
    return out


def render(src, dst, keys, start=0.0, dur=None, fps=None, height=None, engine="auto", quality="balanced",
           blur=0.5, audio="tape", codec="h264", crf=16, sharpen=0.0, deflicker=False, draft=False, hardware=True, shake=None, exact=False,
           progress=None, cancel=None, keyint=None):
    """Render src through a speed curve. keys are (seconds from start, speed).

    blur is the shutter as a share of the output frame (0.5 = 180 degrees); it only
    applies where the clip runs faster than real time, the way a real camera would smear.
    shake is None or {"style", "strength", "speed", "at"}; "at" is "auto" (where the speed
    changes), {"bpm": n} (every beat of the finished video) or a list of clip times. "focus"
    is where to hit when the speed never changes.
    Returns a dict of facts about the result.
    """
    info = src if isinstance(src, dict) else media.probe(src)
    start = max(0.0, start)
    dur = min(info["duration"] - start, dur or 1e12)
    if dur <= 0:
        raise ValueError("the start is after the end of the clip")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.resolve() == Path(info["path"]).resolve():
        raise ValueError("the output would overwrite the original clip")
    tmap = TimeMap(keys, dur, exact)
    fps = Fraction(fps).limit_denominator(1001) if fps else default_fps(info["fps"])
    size = media.fit(info["width"], info["height"], height)
    total = max(1, round(tmap.out_dur * float(fps)))
    eng = make_engine(engine, quality, size)
    begun = time.time()
    tell = progress or (lambda *a: None)

    shaker, hits = None, []
    if shake and shake.get("style"):
        hits = shake_hits(shake, tmap)
        shaker = shakes.Shaker(shake["style"], hits, total, float(fps), size, float(shake.get("strength", 1)), float(shake.get("speed", 1)))
    centre = tmap.source(np.arange(total) / float(fps))
    speed = tmap.speed(centre)
    gap = 1 / float(info["fps"])
    wav = None
    part = dst.with_name(dst.name + ".part")
    reader = writer = None
    pool, prep = ThreadPoolExecutor(eng.workers), ThreadPoolExecutor(eng.workers)
    cv2.setNumThreads(1)     # frames run in parallel already
    try:
        if info["audio"] and audio != "mute":
            wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
            a = media.load_audio(info["path"], start, dur)
            media.write_wav(wav, (media.stretch if audio == "stretch" else media.tape)(a, tmap))
        reader = media.Reader(info, start, dur, size, deflicker)
        writer = media.Writer(part, size, fps, codec, crf, wav, sharpen, draft, hardware, keyint=keyint)
        src_frames, buf, ended = _frames(reader, eng, gap, size), [], False
        jobs, done = deque(), 0

        def drain(limit):
            nonlocal done
            while len(jobs) > limit:
                writer.write(jobs.popleft().result().buf)
                done += 1
                tell(done, total, time.time() - begun)

        # Every moment each output frame looks at, worked out up front so that motion
        # analysis can start early, and is skipped for pairs nothing falls between.
        plan, low = [], 0.0
        for c, s in zip(centre.tolist(), speed.tolist()):
            span = blur * s / float(fps) if blur and s > 1.15 else 0.0      # source seconds the shutter is open
            count = 1 if span < gap * 0.3 else int(min(12, max(3, round(span / gap * 2) + 1)))
            times = [c] if count == 1 else (c + np.linspace(-0.5, 0.5, count) * span).tolist()
            low = max(low, times[0])
            plan.append([max(low, x) for x in times])
        wanted = np.sort(np.concatenate(plan))
        ahead = 2 * gap                         # keep motion analysis a couple of frames in front

        for n, times in enumerate(plan):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            while not ended and (not buf or buf[-1].t <= times[-1] + ahead):
                try:
                    f = next(src_frames)
                except StopIteration:
                    ended = True
                    break
                if buf and _needs_flow(buf[-1], f, wanted):
                    prep.submit(buf[-1].pair.prepare)
                buf.append(f)
            while len(buf) > 1 and buf[1].t <= times[0]:
                buf.pop(0)
            jobs.append(pool.submit(_compose, list(buf), times, shaker, n))
            drain(3 * eng.workers)
        drain(0)
        writer.close()
        os.replace(part, dst)
    except BaseException:
        for j in list(locals().get("jobs", [])):
            j.cancel()
        if writer:
            writer.abort()
        part.unlink(missing_ok=True)
        raise
    finally:
        prep.shutdown(wait=True, cancel_futures=True)
        pool.shutdown(wait=True, cancel_futures=True)
        if reader:
            reader.close()
        if wav:
            os.unlink(wav)
    took = time.time() - begun
    return {"output": str(dst), "engine": eng.name + ("" if eng.name == "flow" else " (GPU)" if eng.gpu >= 0 else " (CPU)"),
            "encoder": writer.name, "size": size, "fps": float(fps), "frames": total,
            "shake_hits": [round(h[0], 2) for h in hits], "source_seconds": round(dur, 3), "output_seconds": round(total / float(fps), 3), "took_seconds": round(took, 2)}

"""Turns a timeline into a finished video.

Clips are decoded one after another and fed to a single encoder, each with an exact number of
frames, so any number of clips takes the same memory and picture and sound cannot drift apart.
Sound is mixed separately to the same clock.
"""
import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import analyse, enhance, media, shake, system
from .curves import TimeMap
from .flow import Picture
from .library import ROOT
from .render import Cancelled, render

SR = media.SR
SHAPES = {"auto": None, "16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:3": (4, 3), "3:4": (3, 4), "4:5": (4, 5), "21:9": (21, 9)}
SIZES = {"4k": 2160, "1440": 1440, "1080": 1080, "720": 720, "480": 480}


def _place(p):
    """Where a clip sits on the canvas: fit or fill, extra zoom, and an offset as a share of the canvas."""
    p = p or {}
    n = lambda k, d, a, b: min(b, max(a, float(p.get(k, d))))
    return {"fill": bool(p.get("fill")), "z": n("z", 1, .05, 8), "x": n("x", 0, -2, 2), "y": n("y", 0, -2, 2)}


def clean(project, lib):
    """Check a project from the window and fill in what is missing."""
    clips, music = [], []
    for c in project.get("clips", []):
        it = lib.items[c["m"]]
        dur = it["info"]["duration"]
        a, b = max(0.0, float(c["a"])), min(dur, float(c["b"]))
        if it["info"]["kind"] == "audio" or b - a < .01:
            continue
        k = {"id": c.get("id"), "info": it["info"], "a": a, "b": b, "len": b - a, "v": 0.0 if c.get("mute") or project.get("vmute") else min(4.0, max(0.0, float(c.get("v", 1)))), "fx": None, "shakes": [], "place": _place(c.get("place"))}
        for g in c.get("regions") or []:            # already worked out by the window, in seconds of the finished clip
            if g.get("style") in shake.STYLES:
                q = [float(g[x]) for x in ("t0", "t1", "origin")]
                hits = [(float(t), min(1.0, max(0.0, float(w)))) for t, w in g.get("hits", [])][:5000]
                if np.isfinite(q).all() and q[1] > q[0]:
                    k["shakes"].append({"id": g.get("id"), "style": g["style"], "hits": hits, "strength": min(3.0, max(.05, float(g.get("strength", 1)))),
                                        "speed": min(3.0, max(.2, float(g.get("speed", 1)))), "window": tuple(q)})
        sp, ai = c.get("speed") or None, c.get("ai") or None
        if it["info"]["kind"] == "image":
            sp = ai = None
        if sp or ai:
            fx = {"keys": None, "sound": "tape", "quality": "balanced", "engine": "flow", "ai": None}
            if sp and sp.get("keys"):
                fx["keys"] = [[float(t) - a, float(s)] for t, s in sp["keys"]]
                if not np.isfinite(fx["keys"]).all() or min(s for _, s in fx["keys"]) <= 0:
                    raise ValueError("a speed curve has a bad point")
                fx["sound"] = sp.get("sound") if sp.get("sound") in ("tape", "stretch", "mute") else "tape"
                q = sp.get("quality", "balanced")
                fx["engine"], fx["quality"] = ("ai", "balanced") if q == "ai" else ("flow", q if q in ("fast", "balanced", "best") else "balanced")
                k["len"] = TimeMap(fx["keys"], b - a, True).out_dur
            if ai and ai.get("profile") in enhance.PROFILES:
                fx["ai"] = {x: ai[x] for x in ("profile", "model", "detail", "clean", "light", "colour", "contrast", "vivid") if ai.get(x) is not None}
            if fx["keys"] or fx["ai"]:
                k["fx"] = fx
        clips.append(k)
    for c in project.get("music", []):
        it = lib.items[c["m"]]
        a, b = max(0.0, float(c["a"])), min(it["info"]["duration"], float(c["b"]))
        if b - a < .01 or not it["info"]["audio"]:
            continue
        music.append({"info": it["info"], "at": max(0.0, float(c["at"])), "a": a, "b": b, "v": 0.0 if c.get("mute") or project.get("amute") else min(4.0, max(0.0, float(c.get("v", 1)))),
                      "fi": max(0.0, float(c.get("fi", 0))), "fo": max(0.0, float(c.get("fo", 0)))})
    if not clips:
        raise ValueError("add a video clip first")
    return clips, music


def frame(clips, canvas=None, size="auto", fps=None):
    """Output (width, height) and frame rate. Without a chosen canvas: the shape of the first video,
    the size of the sharpest one, and the frame rate that most of the timeline uses."""
    canvas = canvas or {}
    vids = [c for c in clips if c["info"]["kind"] != "image"]
    r = SHAPES.get(canvas.get("shape", "auto"))
    w, h = (vids[0]["info"]["width"], vids[0]["info"]["height"]) if vids else (1920, 1080)
    top = max([2160 if c.get("fx") and c["fx"]["ai"] else min(c["info"]["width"], c["info"]["height"]) for c in vids] or [1080])
    if canvas.get("shape") == "custom":
        w, h = (min(7680, max(16, int(canvas.get(k) or 1080))) for k in ("w", "h"))
        top = min(w, h)
    elif r:
        w, h = r
    k = (SIZES.get(str(size)) or top) / min(w, h)
    share = {}
    for c in vids:
        share[c["info"]["fps"]] = share.get(c["info"]["fps"], 0) + c["len"]
    rate = Fraction(fps).limit_denominator(1001) if fps else max(share, key=share.get) if share else Fraction(30)
    if not fps and rate > 120:
        rate = Fraction(60)
    return (max(2, round(w * k / 2) * 2), max(2, round(h * k / 2) * 2)), Fraction(rate)


def schedule(clips, fps):
    """First frame number of every clip, and the end. Rounded from the running total, so errors never add up."""
    t, out = 0.0, [0]
    for c in clips:
        t += c["len"]
        out.append(max(out[-1] + 1, round(t * float(fps))))
    return out


def layout(i, size, p):
    """The clip's rectangle on the canvas, x, y, w, h, on even pixels. Same sums as rectOf() in edit.html."""
    w, h = size
    k = (max if p["fill"] else min)(w / i["width"], h / i["height"]) * p["z"]
    rw, rh = max(2, round(i["width"] * k / 2) * 2), max(2, round(i["height"] * k / 2) * 2)
    if abs(rw - w) <= 2 and abs(rh - h) <= 2:       # do not leave a hairline when it was meant to fill
        rw, rh = w, h
    return round((w - rw) / 4 + p["x"] * w / 2) * 2, round((h - rh) / 4 + p["y"] * h / 2) * 2, rw, rh


def _paint(size, colour):
    """An I420 canvas in one colour (#rrggbb)."""
    w, h = size
    try:
        r, g, b = (int(colour[k:k + 2], 16) / 255 for k in (1, 3, 5))
    except (ValueError, TypeError, IndexError):
        r = g = b = 0.0
    y = .2126 * r + .7152 * g + .0722 * b
    v = np.empty(w * h * 3 // 2, np.uint8)
    v[: w * h] = round(16 + 219 * y)
    v[w * h: w * h * 5 // 4] = round(128 + 224 * (b - y) / 1.8556)
    v[w * h * 5 // 4:] = round(128 + 224 * (r - y) / 1.5748)
    return v


def _decode(c, n, size, fps, canvas, hw):
    """Exactly n frames of one clip, placed on the canvas, as I420 buffers."""
    W, H = size
    i = c["info"]
    x, y, rw, rh = layout(i, size, c["place"])
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + rw), min(H, y + rh)
    whole = (x0, y0, x1, y1) == (0, 0, W, H)
    bg = canvas.get("bg", "black")
    paint = None if whole else _paint(size, canvas.get("colour") if bg == "colour" else "#000000")
    if x1 <= x0 or y1 <= y0:                        # moved right off the canvas
        for _ in range(n):
            yield paint
        return
    if bg == "blur" and not whole:
        sw, sh = max(16, round(W / 24) * 2), max(16, round(H / 24) * 2)
        vf = (f"split[a][b];[a]scale={sw}:{sh}:force_original_aspect_ratio=increase:flags=area:out_color_matrix=bt709:out_range=tv,crop={sw}:{sh},format=yuv420p,gblur=sigma={sw / 28:.2f}:planes=1,gblur=sigma={sw / 56:.2f}:planes=6,"
              f"scale={W}:{H}:flags=bicubic,lutyuv=y=16+(val-16)*0.72[g];[b]scale={rw}:{rh}:flags=bicubic:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1[f];[g][f]overlay={x}:{y}:shortest=1,format=yuv420p")
        w, h, paint = W, H, None
    else:
        w, h = x1 - x0, y1 - y0
        vf = f"scale={rw}:{rh}:flags=bicubic:out_color_matrix=bt709:out_range=tv,format=yuv420p" + ("" if (w, h) == (rw, rh) else f",crop={w}:{h}:{x0 - x}:{y0 - y}")

    def on_canvas(buf):
        if paint is None:
            return buf
        out, f, o, q = paint.copy(), np.frombuffer(buf, np.uint8), 0, 0
        for d in (1, 2, 2):
            cw, ch = W // d, H // d
            a, b = w // d, h // d
            out[o:o + cw * ch].reshape(ch, cw)[y0 // d:y0 // d + b, x0 // d:x0 // d + a] = f[q:q + a * b].reshape(b, a)
            o, q = o + cw * ch, q + a * b
        return out
    still = i["kind"] == "image"
    vf = ",".join(media.to_sdr(i) + (["scale=in_range=pc:in_color_matrix=bt601:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd", "format=yuv420p", "setparams=range=tv:colorspace=bt709"] if still else [f"fps={fps}:start_time=0"]) + [vf, "setsar=1"])
    size_ = w * h * 3 // 2
    got, last = 0, None
    for accel in ([media.VAAPI["h264_vaapi"][1]] if hw else []) + [None]:
        pre = ["-hwaccel", "vaapi", "-hwaccel_device", accel] if accel else []
        src = ["-i", i["file"]] if still else [*pre, "-ss", f"{c['a']:.6f}", "-i", i["path"]]
        p = subprocess.Popen(media.FF + ["-v", "error", *src, "-t", f"{n / float(fps) + .5:.6f}", "-map", "0:V:0", "-an", "-sn",
                                         "-vf", vf, "-frames:v", str(1 if still else n), "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        media._big_pipe(p.stdout)
        try:
            while got < (1 if still else n):
                buf = bytearray(size_)
                view, k = memoryview(buf), 0
                while k < size_:
                    r = p.stdout.readinto(view[k:])
                    if not r:
                        break
                    k += r
                if k < size_:
                    break
                last = on_canvas(buf)
                got += 1
                yield last
        finally:
            p.stdout.close()
            if p.poll() is None:         # kill, not terminate: a full pipe would keep ffmpeg waiting for ever
                p.kill()
            p.wait()
        if got:
            break
    if last is None:
        raise media.MediaError(f"could not read {Path(i['path']).name}")
    while got < n:                       # the file ended a frame early: hold the last picture
        got += 1
        yield last


# ---------- slow motion and AI on single clips ----------
STORE = 12e9           # bytes of finished renders to keep


def _key(*x):
    return hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _stamp(i):
    if Path(i["path"]).parent == ROOT / "fx":       # our own renders: the name says it all, and their date moves when they are used
        return [Path(i["path"]).name]
    st = os.stat(i["path"])
    return [i["path"], st.st_size, st.st_mtime_ns]


def touch(f):
    """Mark a render as used, with everything that belongs to it."""
    for x in (f, f.with_name(f.stem + ".view.mp4"), f.with_name(f.stem + ".view.webm")):
        try:
            os.utime(x)
        except OSError:
            pass


def tidy():
    """Drop the renders that have not been used for longest once there are too many."""
    try:
        all_ = sorted(((f.stat().st_mtime, f.stat().st_size, f) for f in (ROOT / "fx").iterdir() if f.suffix in (".mp4", ".webm")), reverse=True)
    except OSError:
        return
    left = 0
    for when, size, f in all_:
        left += size
        if left > STORE and time.time() - when > 600:
            f.unlink(missing_ok=True)


def steps(c, short, rate):
    """The files a clip's effects are kept in, in the order they are made: [("speed", path), ("ai", path)].
    Each name covers exactly what that file depends on, so one effect can change without redoing the other."""
    fx, i, out = c["fx"], c["info"], []
    if not fx:
        return out
    d, sound = ROOT / "fx", fx["sound"] if i["audio"] else "mute"
    base = _stamp(i) + [round(c["a"], 6), round(c["b"], 6)]
    if fx["keys"]:
        base = _key(base, [[round(t, 6), round(s, 6)] for t, s in fx["keys"]], sound, fx["quality"], fx["engine"], min(short, i["width"], i["height"]), rate, 5)
        out.append(("speed", d / f"{base}.mp4"))
    if fx["ai"]:
        out.append(("ai", d / f"{_key(base, fx['ai'], short, sound != 'mute', 5)}.mp4"))
    return out


def placed(c, short, rate):
    """The clip with its finished effect files in place of the original."""
    f = steps(c, short, rate)
    if not f:
        return c
    k = media.probe(f[-1][1])
    k.update(kind="video", pix="yuv420p", sound="aac" if k["audio"] else None)
    return {**c, "info": k, "a": 0.0, "b": k["duration"], "fx": None}


def effects(clips, wh, rate, hardware=True, say=None, tell=None, cancel=None):
    """Render the clips that have effects to files of their own, and return the list with those in place.
    What is there already, from an earlier export or from the Render buttons, is used as it is."""
    say, out = say or (lambda x: None), []
    todo, short = [c for c in clips if c["fx"]], min(wh)
    (ROOT / "fx").mkdir(parents=True, exist_ok=True)
    for c in clips:
        fx = c["fx"]
        if not fx:
            out.append(c)
            continue
        n = f" (clip {todo.index(c) + 1} of {len(todo)})" if len(todo) > 1 else ""
        work, a, dur = c["info"], c["a"], c["b"] - c["a"]
        sound = fx["sound"] if work["audio"] else "mute"
        for kind, f in steps(c, short, rate):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if not f.exists():
                if kind == "speed":
                    say("Slow motion" + n)
                    render(work, f, fx["keys"], a, dur, rate, short, fx["engine"], fx["quality"], .5, sound, "h264", 11,
                           progress=tell, cancel=cancel, hardware=hardware, exact=True, keyint=15)
                else:
                    say("Checking light and detail" + n)
                    rep = analyse.analyse(work, a, dur, stop=cancel)
                    for s in rep["scenes"]:
                        s["start"], s["end"] = s["start"] + a, s["end"] + a
                    o = dict(fx["ai"])
                    s = enhance.plan(rep, o.pop("profile"), str(short), o.pop("model", "auto"), **o)
                    say("AI enhance" + n)
                    enhance.render(work, f, rep, s, a, dur, None, "h264", 12, None, sound != "mute", hardware, tell, cancel, keyint=15)
            touch(f)
            work, a = media.probe(f), 0.0
            dur = work["duration"]
        out.append(placed(c, short, rate))
    return out


# ---------- one shake on its own ----------
def segment_file(c, g, wh, rate, canvas):
    """Where the finished picture of one shake region is kept, and its first and last frame inside the clip."""
    f, n = float(rate), max(1, round(c["len"] * float(rate)))
    a, b = max(0, int(g["window"][0] * f)), min(n, int(np.ceil(g["window"][1] * f)) + 1)
    near = [{k: v for k, v in s.items() if k != "id"} for s in c["shakes"] if s["window"][1] > a / f and s["window"][0] < b / f]
    bg = canvas.get("bg", "black")
    return ROOT / "fx" / f"{_key(_stamp(c['info']), round(c['a'], 6), a, b, near, c['place'], bg, canvas.get('colour') if bg == 'colour' else '', wh, rate, 's1')}.mp4", a, b


def segment(c, a, b, wh, rate, canvas, dst, progress=None, cancel=None, hardware=True):
    """Frames a to b of one clip, finished exactly as the export draws them."""
    f, writer, n = float(rate), None, b - a
    moved = [{**s, "window": tuple(x - a / f for x in s["window"])} for s in c["shakes"]]
    part, begun = dst.with_name(dst.name + ".part"), time.time()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = media.Writer(part, wh, rate, "h264", 13, None, 0, False, hardware, keyint=15)
        for k, buf in enumerate(_frames([{**c, "a": c["a"] + a / f, "shakes": moved}], [0, n], wh, rate, canvas, hardware and media.hardware_decoder())):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            writer.write(buf)
            if progress:
                progress(k + 1, n, time.time() - begun)
        writer.close()
        os.replace(part, dst)
    except BaseException:
        if writer:
            writer.abort()
        part.unlink(missing_ok=True)
        raise


def _frames(clips, marks, wh, rate, canvas, hw):
    """Every frame of the finished video in order. Shakes are worked out on all cores, a few frames ahead."""
    f = float(rate)
    n = max(2, system.cores())
    with ThreadPoolExecutor(n) as pool:
        wait = deque()
        try:
            for k, c in enumerate(clips):
                count = marks[k + 1] - marks[k]
                moves = [shake.Shaker(g["style"], g["hits"], count, f, wh, g["strength"], g["speed"], g["window"]) for g in c.get("shakes", [])]
                for j, buf in enumerate(_decode(c, count, wh, rate, canvas, hw and not c["info"]["hdr"])):
                    todo = [m for m in moves if m.busy[j]]
                    if todo:
                        wait.append(pool.submit(_shaken, buf, wh, todo, j))
                    elif wait:
                        wait.append(buf)
                    else:
                        yield buf
                    while len(wait) > n + 2 or (wait and not isinstance(wait[0], Future)):
                        x = wait.popleft()
                        yield x.result() if isinstance(x, Future) else x
            while wait:
                x = wait.popleft()
                yield x.result() if isinstance(x, Future) else x
        finally:
            for x in wait:
                if isinstance(x, Future):
                    x.cancel()


def _shaken(buf, wh, moves, j):
    p = Picture(buf if isinstance(buf, np.ndarray) else np.frombuffer(buf, np.uint8), *wh)
    for m in moves:
        p = m(p, j)
    return p.buf


# ---------- sound ----------
def _pcm(path, a, dur, folder, k):
    f = Path(folder) / f"{k}.pcm"
    subprocess.run(media.FF + ["-v", "error", "-ss", f"{a:.6f}", "-i", str(path), "-t", f"{dur:.6f}", "-map", "0:a:0", "-ac", "2", "-ar", str(SR), "-f", "s16le", str(f)],
                   check=False, capture_output=True)
    n = f.stat().st_size // 4 if f.exists() else 0
    return np.memmap(f, np.int16, "r", shape=(n, 2)) if n else np.zeros((0, 2), np.int16)


def mix(clips, music, marks, fps, dst, folder, cancel=None):
    """Mix everything to a 16 bit WAV as long as the picture. Works in slices, so length does not cost memory."""
    import wave
    total = round(marks[-1] / float(fps) * SR)
    parts = []
    for k, c in enumerate(clips):
        if c["v"] > 0 and c["info"]["audio"]:
            at, end = (round(m / float(fps) * SR) for m in marks[k:k + 2])
            a = _pcm(c["info"]["path"], c["a"], (end - at) / SR, folder, f"c{k}")
            parts.append((at, a[: end - at], c["v"], 0.0, 0.0))
        if cancel is not None and cancel.is_set():
            raise Cancelled()
    for k, c in enumerate(music):
        at = round(c["at"] * SR)
        if c["v"] > 0 and at < total:
            a = _pcm(c["info"]["path"], c["a"], min(c["b"] - c["a"], (total - at) / SR), folder, f"m{k}")
            parts.append((at, a[: total - at], c["v"], c["fi"], c["fo"]))
    if not parts:
        return False
    step = SR * 20
    with wave.open(str(dst), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        for s in range(0, total, step):
            e = min(total, s + step)
            out = np.zeros((e - s, 2), np.float32)
            for at, a, v, fi, fo in parts:
                x, y = max(s, at), min(e, at + len(a))
                if y <= x:
                    continue
                p = a[x - at:y - at].astype(np.float32) * (v / 32768)
                n = np.arange(x - at, y - at, dtype=np.float32)
                g = np.minimum(1, (n + 1) / max(SR * .004, fi * SR)) * np.minimum(1, (len(a) - n) / max(SR * .004, fo * SR))      # 4 ms ramps: no clicks at cuts
                out[x - s:y - s] += p * g[:, None]
            m = np.abs(out)
            loud = m > .85                                  # bend peaks over instead of clipping them
            if loud.any():
                out[loud] = np.sign(out[loud]) * (.85 + .15 * np.tanh((m[loud] - .85) / .15))
            f.writeframes((out * 32767).astype("<i2").tobytes())
            if cancel is not None and cancel.is_set():
                raise Cancelled()
    return True


# ---------- export ----------
def can_copy(clips, music, canvas=None, size="auto", fps=None):
    """Can the original streams be joined without encoding? Returns (yes, why not)."""
    f = clips[0]["info"]
    if any(c.get("fx") or c.get("shakes") for c in clips):
        return False, "a clip has slow motion, shake or AI on it"
    if any(c["info"]["kind"] == "image" for c in clips):
        return False, "there is an image on the timeline"
    if any(c["place"] != _place(None) for c in clips):
        return False, "a clip was resized or moved on the canvas"
    if music:
        return False, "there is music on the timeline"
    if any(c["v"] != 1 for c in clips):
        return False, "a clip's volume was changed"
    if (canvas or {}).get("shape", "auto") != "auto" or str(size) in SIZES or fps:
        return False, "size, shape or frame rate was changed"
    if any((c["info"][k] != f[k]) for c in clips for k in ("codec", "width", "height", "fps", "pix", "sound")):
        return False, "the clips were recorded with different settings"
    if f["codec"] not in ("h264", "hevc", "av1", "vp9"):
        return False, f"{f['codec']} cannot be copied"
    return True, ""


def copy(clips, dst, progress=None, cancel=None):
    """Join without encoding. Instant and untouched, but a cut can only start on a key frame."""
    total = sum(c["b"] - c["a"] for c in clips)
    part = dst.with_name(dst.name + ".part")
    esc = lambda p: str(Path(p).resolve()).replace("'", "'\\''")
    t = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write("ffconcat version 1.0\n" + "".join(f"file '{esc(c['info']['path'])}'\n" + (f"inpoint {c['a']:.6f}\n" if c["a"] > .001 else "") +
                (f"outpoint {c['b']:.6f}\n" if c["b"] < c["info"]["duration"] - .02 else "") for c in clips))
        f.flush()
        p = subprocess.Popen(media.FF + ["-v", "error", "-progress", "pipe:1", "-f", "concat", "-safe", "0", "-i", f.name, "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                                         "-movflags", "+faststart", "-avoid_negative_ts", "make_zero", "-f", "mp4", str(part)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in p.stdout:
            if cancel is not None and cancel.is_set():
                p.kill()
            if line.startswith("out_time_us=") and progress and line[12:].strip().lstrip("-").isdigit():
                progress(min(100, max(1, int(int(line[12:]) / 1e4 / max(total, .01)))), 100, time.time() - t)
        err = p.stderr.read()
        p.wait()
    if cancel is not None and cancel.is_set():
        part.unlink(missing_ok=True)
        raise Cancelled()
    if p.returncode:
        part.unlink(missing_ok=True)
        raise media.MediaError("could not join these clips without encoding: " + media.why(err.strip().splitlines()[-1:]))
    os.replace(part, dst)
    return {"output": str(dst), "encoder": "copied", "seconds": round(media.probe(dst)["duration"], 3), "took_seconds": round(time.time() - t, 2)}


def export(clips, music, dst, canvas=None, size="auto", fps=None, codec="h264", crf=16, bitrate=None, hardware=True, progress=None, cancel=None, say=None):
    """Render the timeline. Returns facts about the result."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if any(dst.resolve() == Path(c["info"]["path"]).resolve() for c in clips + music):
        raise ValueError("the output would overwrite one of your clips")
    if codec == "copy":
        ok, why = can_copy(clips, music, canvas, size, fps)
        if not ok:
            raise ValueError(f"instant copy is not possible because {why}")
        return copy(clips, dst, progress, cancel)
    system.room(dst.parent)
    wh, rate = frame(clips, canvas, size, fps)
    clips = effects(clips, wh, rate, hardware, say, progress, cancel)
    if say:
        say("Exporting")
    marks = schedule(clips, rate)
    total = marks[-1]
    hw = hardware and media.hardware_decoder()
    part = dst.with_name(dst.name + ".part")
    begun, done, writer = time.time(), 0, None
    with tempfile.TemporaryDirectory(prefix="lokieditz-", dir=dst.parent) as d:
        wav = Path(d) / "mix.wav"
        has = mix(clips, music, marks, rate, wav, d, cancel)
        try:
            writer = media.Writer(part, wh, rate, codec, crf, wav if has else None, 0, False, hardware, bitrate=bitrate)
            for buf in _frames(clips, marks, wh, rate, canvas or {}, hw):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                writer.write(buf)
                done += 1
                if progress and (done % 5 == 0 or done == total):
                    progress(done, total, time.time() - begun)
            writer.close()
            os.replace(part, dst)
        except BaseException:
            if writer:
                writer.abort()
            part.unlink(missing_ok=True)
            raise
    took = time.time() - begun
    return {"output": str(dst), "encoder": writer.name, "size": wh, "fps": float(rate), "frames": total, "seconds": round(total / float(rate), 3),
            "took_seconds": round(took, 2), "render_fps": round(total / max(took, .01), 1), "decoder": "graphics chip" if hw else "processor"}


def still(info, t, wide=640, exact=False):
    """One JPEG frame, for places the browser cannot show yet. exact: the very frame a player shows at time t."""
    if exact and info["kind"] != "image":
        t = max(0.0, (int(t * float(info["fps"]) + .02) - .3) / float(info["fps"]))
    if info["kind"] == "image":
        img = cv2.imread(info["file"])
        k = min(1, wide / img.shape[1])
        return cv2.imencode(".jpg", cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
    k = min(1, wide / info["width"])
    w, h = max(2, round(info["width"] * k / 2) * 2), max(2, round(info["height"] * k / 2) * 2)
    b = analyse.still(info, t, (w, h)).reshape(h * 3 // 2, w)
    return cv2.imencode(".jpg", cv2.cvtColor(b, cv2.COLOR_YUV2BGR_I420), [cv2.IMWRITE_JPEG_QUALITY, 95 if exact else 85])[1].tobytes()

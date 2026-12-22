"""Looks at a clip and decides what it needs: scenes, light, colour, noise, real detail."""
import subprocess

import cv2
import numpy as np

from . import media


def _pipe(info, args, w, h, t=None):
    ss = ["-ss", f"{t:.3f}"] if t else []
    return subprocess.Popen(media.FF + ["-v", "error"] + ss + ["-i", info["path"], "-map", "0:V:0", "-an", "-sn"] + args +
                            ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def still(info, t, size=None, prefilter=""):
    """One I420 frame at time t, at the clip's own size unless told otherwise."""
    w, h = size or media.fit(info["width"], info["height"], None)
    n = w * h * 3 // 2
    vf = ",".join(media.to_sdr(info) + [f"scale={w}:{h}:flags=bicubic:out_color_matrix=bt709:out_range=tv"] + ([prefilter] if prefilter else []))
    lead = .3 if prefilter and t > .3 else 0        # let a filter that works over time warm up
    for at in (t, max(0, t - .5), 0):         # the very end of a clip may have nothing to show
        go = lead if at == t else 0
        p = _pipe(info, ["-vf", vf] + (["-ss", f"{go}"] if go else []) + ["-frames:v", "1"], w, h, at - go)
        d = p.communicate()[0]
        if len(d) >= n:
            return np.frombuffer(d[:n], np.uint8).copy()
    raise media.MediaError("could not read a frame from this clip")


def _noise(y):
    """Noise strength in brightness steps, read from the calmest parts of the picture."""
    f = y.astype(np.float32)
    lap = cv2.filter2D(f, cv2.CV_32F, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]))
    h, w = y.shape[0] // 16 * 16, y.shape[1] // 16 * 16
    b = lambda a: a[:h, :w].reshape(h // 16, 16, w // 16, 16).swapaxes(1, 2).reshape(-1, 256)
    m, t = b(f), b(cv2.absdiff(f, cv2.GaussianBlur(f, (0, 0), 3)))
    ok = (m.mean(1) > 24) & (m.mean(1) < 228) & (m.std(1) > .05)
    if ok.sum() < 12:
        return 0.0
    calm = np.argsort(t[ok].mean(1))[: max(8, int(ok.sum() * .2))]
    return float(np.median(np.abs(b(lap)[ok][calm]).mean(1)) / (6 * .7979))


def _real_detail(y):
    """How much of the frame's resolution holds real detail, 0..1. A clip enlarged earlier scores low."""
    f = cv2.GaussianBlur(y.astype(np.float32), (0, 0), .5)
    loss = lambda a: cv2.absdiff(a, cv2.resize(cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA),
                                              (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC))
    half = cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA)
    a, b = loss(f), loss(half)
    g = cv2.resize(cv2.boxFilter(b, -1, (15, 15)), (f.shape[1], f.shape[0]))
    busy = g > np.percentile(g, 80)
    return float(np.clip(a[busy].mean() / max(1e-3, g[busy].mean()), 0, 1))


def _blocks(y):
    """Compression blocks: how much bigger the steps are on the 8 pixel grid than off it."""
    d = np.abs(np.diff(y.astype(np.int16), axis=1)).astype(np.float32).mean(0)
    n = len(d) // 8 * 8
    c = d[:n].reshape(-1, 8).mean(0)
    return float(max(0, c[7] / max(.05, np.delete(c, 7).mean()) - 1))


def light(u):
    """Light and colour facts for a stack of small I420 frames given as (Y, U, V) arrays."""
    y, cu, cv = (a.astype(np.float32) for a in u)
    lum = np.clip((y - 16) / 219, 0, 1)
    p = np.percentile(lum, [.5, 5, 50, 95, 99.5])
    du, dv = cu - 128, cv - 128
    small = lum.reshape(-1, lum.shape[-2], lum.shape[-1])
    q = small[:, ::2, ::2][:, : cu.shape[-2], : cu.shape[-1]].reshape(-1)
    du, dv = du.reshape(-1), dv.reshape(-1)
    sat = np.hypot(du, dv)
    near = (sat < 20) & (q > .15) & (q < .92)
    cast = (float(np.median(du[near])), float(np.median(dv[near]))) if near.mean() > .08 else (0.0, 0.0)
    skin = (du > -32) & (du < -3) & (dv > 6) & (dv < 34) & (dv > -du * .5) & (q > .2)
    return {"black": float(p[0]), "low": float(p[1]), "mid": float(p[2]), "high": float(p[3]), "white": float(p[4]),
            "saturation": float(sat.mean()), "cast": cast, "neutral": float(near.mean()), "skin": float(skin.mean())}


def analyse(info, start=0.0, dur=None, tell=None, stop=None):
    """The full report. tell(share done, text) is called along the way."""
    tell = tell or (lambda *a: None)
    dur = info["duration"] - start if dur is None else min(dur, info["duration"] - start)
    w, h = media.fit(info["width"], info["height"], None)
    # 1. The whole clip, small: where scenes change and how each one is lit
    sw = 128
    sh = max(16, round(sw * h / w / 4) * 4)
    rate = min(8.0, max(1.0, 1500 / max(dur, .1)), float(info["fps"]))
    n = sw * sh * 3 // 2
    vf = ",".join(media.to_sdr(info) + [f"fps={rate:.4f}", f"scale={sw}:{sh}:flags=area:out_color_matrix=bt709:out_range=tv"])
    p = _pipe(info, ["-t", f"{dur:.3f}", "-vf", vf], sw, sh, start)
    frames, total = [], max(1, int(dur * rate))
    while True:
        d = p.stdout.read(n)
        if len(d) < n:
            break
        frames.append(np.frombuffer(d, np.uint8))
        if len(frames) % 8 == 0:
            tell(min(.7, .7 * len(frames) / total), "Finding scenes")
            if stop is not None and stop.is_set():
                p.kill()
                p.wait()
                raise InterruptedError
    p.wait()
    if not frames:
        raise media.MediaError("could not read this clip")
    f = np.stack(frames)
    y = f[:, : sw * sh].reshape(-1, sh, sw)
    u = f[:, sw * sh: sw * sh * 5 // 4].reshape(-1, sh // 2, sw // 2)
    v = f[:, sw * sh * 5 // 4:].reshape(-1, sh // 2, sw // 2)
    cuts = [0]
    diff = [float(cv2.absdiff(a, b).mean()) for a, b in zip(y[:-1], y[1:])]
    for i, d in enumerate(diff):
        near = np.median(diff[max(0, i - 8): i + 9])
        hist = cv2.compareHist(*[cv2.calcHist([a], [0], None, [32], [0, 256]) for a in (y[i], y[i + 1])], cv2.HISTCMP_CORREL)
        if d > 14 and d > 3 * max(near, 1.5) and (hist < .8 or d > 40) and (i + 1 - cuts[-1]) / rate > .3:
            cuts.append(i + 1)
    scenes = []
    for a, b in zip(cuts, cuts[1:] + [len(y)]):
        k = np.unique(np.linspace(a, b - 1, 24).astype(int))
        scenes.append({"start": round(a / rate, 3), "end": round(b / rate, 3) if b < len(y) else round(dur, 3), **light((y[k], u[k], v[k]))})
    # 2. A few frames at full size: noise, blocks, real detail
    at = [start + dur * x for x in (.12, .37, .62, .87)]
    noise, real, block = [], [], []
    for i, t in enumerate(at):
        tell(.7 + .3 * i / len(at), "Checking detail and noise")
        yy = still(info, t)[: w * h].reshape(h, w)
        if yy.std() < 4:
            continue
        noise.append(_noise(yy))
        real.append(_real_detail(yy))
        block.append(_blocks(yy))
    med = lambda a, d: float(np.median(a)) if a else d
    nz, rd, bl = med(noise, 0.0), med(real, .5), med(block, 0.0)
    bits = info.get("bitrate") or 0
    bpp = bits / (w * h * float(info["fps"])) if bits else None
    dark = np.mean([s["mid"] for s in scenes])
    words = ["dark" if dark < .2 else "bright" if dark > .62 else "normal light",
             "very noisy" if nz > 5 else "noisy" if nz > 2.5 else "clean",
             "soft" if rd < .3 else "sharp" if rd > .5 else "medium detail"]
    if bl > .35 or (bpp is not None and bpp < .03):
        words.append("heavily compressed")
    if any(s["skin"] > .06 for s in scenes):
        words.append("people")
    tell(1.0, "Analysis done")
    return {"width": w, "height": h, "fps": round(float(info["fps"]), 3), "duration": round(dur, 2), "codec": info["codec"], "bitrate": bits,
            "noise": round(nz, 2), "detail": round(rd, 3), "blocks": round(bl, 3), "scenes": scenes, "summary": ", ".join(words)}

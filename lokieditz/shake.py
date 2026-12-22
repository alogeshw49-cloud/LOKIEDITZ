"""Camera shake. Every style is a row of numbers read by one formula, and web/index.html runs
the same formula for its live preview, so a change here shows up in both.

Lengths are pixels on a picture whose shorter side is 720; angles are degrees; times are
seconds of finished video, so a shake keeps its pace however slow the clip is running.
"""
import ctypes
import math

import numpy as np

# noise/swing = [sideways, up-down, rotation]; nf/sf = their speeds in Hz; sp = swing phase
# tau = how fast each part dies after a hit: [noise, swing, zoom]; shutter in output frames
STYLES = {
    "handheld": dict(label="Handheld", about="Calm, like a real camera in the hand", mode="always",
                     noise=[19, 24, 1.1], nf=[.6, .55, .5], zoom=.05, shutter=1.0),
    "impact": dict(label="Impact", about="Hard hit that fades fast", mode="hit", tau=[.17, .17, .17], rise=.012,
                   noise=[62, 78, 3.2], nf=[11, 12, 9], zoom=.10, shutter=1.1),
    "earthquake": dict(label="Earthquake", about="Rumble that swells and settles", mode="rumble",
                       noise=[25, 30, 1.5], nf=[8.5, 9.5, 6], zoom=.05, shutter=1.1),
    "zoom-punch": dict(label="Zoom punch", about="Quick zoom on each hit", mode="hit", tau=[.13, .13, .13], rise=.035,
                       swing=[0, -14, 0], sf=[0, 0, 0], sp=[1.5708] * 3, zoom=.21, shutter=1.4),
    "s-shake": dict(label="S-Shake", about="Smooth swing with heavy blur", mode="hit", tau=[.27, .27, .27], rise=.02,
                    swing=[150, 52, -5.5], sf=[3.1, 6.2, 3.1], sp=[0, 0, .4], zoom=.12, shutter=2.0),
    "rgb-glitch": dict(label="RGB glitch", about="Colours split and slices jump", mode="hit", tau=[.27, .27, .19], rise=0,
                       noise=[46, 30, 1.4], nf=[0, 0, 0], step=24, zoom=.07, rgb=30, slices=1, shutter=0),
    "whip": dict(label="Whip", about="Fast sideways snap", mode="hit", tau=[.1, .075, .1], rise=0, alternate=1,
                 swing=[430, 20, 3], sf=[3.4, 7, 3.4], sp=[1.5708, 0, 1.5708], zoom=.03, shutter=1.4),
    "twist": dict(label="Twist", about="Rotates and springs back", mode="hit", tau=[.24, .24, .24], rise=.02,
                  swing=[0, 0, 15], sf=[0, 0, 2.9], sp=[0, 0, .25], zoom=.27, shutter=1.6),
    "edit-mix": dict(label="Edit mix", about="Impact, swing, zoom and RGB together", mode="hit", tau=[.17, .27, .15], rise=.02,
                     noise=[34, 47, 1.6], nf=[11, 12, 9], swing=[105, 36, -5.5], sf=[3.1, 6.2, 3.1], sp=[0, 0, .4],
                     zoom=.20, rgb=20, shutter=1.7),
}
PHASE = [[0.6, 3.9, 5.1, 1.7], [2.8, 0.9, 4.4, 5.6], [5.0, 2.2, 1.1, 3.5]]
RATE = [[1.02, .86, 1.21, .93], [.91, 1.15, .82, 1.07], [1.12, .95, 1.04, .84]]
TAU2 = 2 * math.pi
MAX_SUB = 24
EDGE = .12


def _noise(t, f, c):
    p, k = PHASE[c], RATE[c]
    return sum(a * np.sin(TAU2 * f * m * k[i] * t + p[i]) for i, (a, m) in enumerate(((1, 1), (.7, 1.7), (.45, 2.6), (.25, 4.1)))) / 1.7


def _jump(n, c):
    """A repeatable random step in -1..1"""
    v = np.sin(n * 12.9898 + (c + 1) * 78.233) * 43758.5453
    return (v - np.floor(v)) * 2 - 1


def evaluate(style, t, hits, strength=1.0, speed=1.0):
    """x, y, rotation, zoom, rgb split, slices at output times t. hits: [(time, weight)]."""
    s = STYLES[style]
    t = np.asarray(t, float)
    zero = np.zeros_like(t)
    hits = sorted(hits)
    if s["mode"] == "always":
        en = es = ez = np.ones_like(t)
        d, sign, u = t, 1.0, t * speed
    else:
        ht, hw = np.array([h[0] for h in hits] or [1e9]), np.array([h[1] for h in hits] or [0.0])
        i = np.searchsorted(ht, t, side="right") - 1
        on = i >= 0
        i = np.maximum(i, 0)
        d = np.where(on, t - ht[i], 0.0)
        w = np.where(on, hw[i], 0.0)
        sign = np.where(i % 2 == 0, 1.0, -1.0) if s.get("alternate") else 1.0
        u = t * speed
        if s["mode"] == "rumble":
            k = np.clip(d / .35, 0, 1) * np.clip((2.2 - d) / 1.3, 0, 1)
            en = es = ez = w * k * k * (3 - 2 * k)
        else:
            r = np.minimum(1, d / s["rise"]) if s["rise"] else 1.0
            en, es, ez = (w * r * np.exp(-d / q) for q in s["tau"])
            d = d * speed
    out = [zero.copy() for _ in range(3)]
    for c in range(3):
        if "noise" in s:
            if s.get("step"):
                out[c] += s["noise"][c] * np.where(en > .03, en, 0) * _jump(np.floor(u * s["step"]), c)
            else:
                out[c] += s["noise"][c] * en * _noise(u, s["nf"][c], c)
        if "swing" in s:
            out[c] += sign * s["swing"][c] * es * np.sin(TAU2 * s["sf"][c] * d + s["sp"][c])
    return (*[v * strength for v in out], 1 + s["zoom"] * ez * strength, s.get("rgb", 0) * ez * strength, s.get("slices", 0) * ez * min(strength, 1.5))


def auto_hits(keys):
    """Hits where the speed changes: full strength dropping into slow motion, softer coming out.

    keys: [(source seconds, speed)]. Returns [(source seconds, weight)].
    """
    runs, i = [], 0
    ls = [math.log(k[1]) for k in keys]
    while i < len(keys) - 1:
        up = ls[i + 1] - ls[i]
        if abs(up) < 1e-6:
            i += 1
            continue
        j = i + 1
        while j < len(keys) - 1 and (ls[j + 1] - ls[j]) * up > 1e-9:
            j += 1
        if abs(ls[j] - ls[i]) > .35:
            a, b = keys[j - 1][0], keys[j][0]
            runs.append((a + (b - a) * (.68 if up < 0 else .6), 1.0 if up < 0 else .6))
        i = j
    return runs


class Shaker:
    """Works out the whole shake up front, then moves one finished frame at a time."""

    def __init__(self, style, hits, total, fps, size, strength=1.0, speed=1.0, window=None, offset=0.0):
        # window: (begins, ends, origin) in seconds of this clip. The shake runs only between the first two,
        # and its own clock starts at origin. offset: time of frame 0.
        if style not in STYLES:
            raise ValueError(f"unknown shake '{style}'. Choose from: {', '.join(STYLES)}")
        self.size = w, h = size
        unit = min(w, h) / 720
        s = STYLES[style]
        t = np.arange(total) / fps + offset
        w0, w1, self.origin = window or (-1e9, 1e9, 0.0)
        open_ = s["shutter"] / max(fps, 48)

        def at(q):
            q = np.asarray(q, float)
            x, y, r, z, rgb, sl = evaluate(style, np.maximum(q - self.origin, 0), hits, strength, speed)
            if window:                  # a soft edge, so a region never ends with a jump
                g = np.where((q >= w0) & (q <= w1), np.clip((w1 - q) / EDGE, 0, 1), 0.0)
                if s["mode"] == "always":
                    g = g * np.clip((q - w0) / EDGE, 0, 1)
                x, y, r, z, rgb, sl = x * g, y * g, r * g, 1 + (z - 1) * g, rgb * g, sl * g
            lim = .9
            return np.clip(x * unit, -lim * w, lim * w), np.clip(y * unit, -lim * h, lim * h), np.radians(r), np.maximum(z, .5), rgb * unit, sl
        # Enough in-between positions that blur looks smooth, and no more: still moments cost nothing.
        probe = [at(t + k * open_) for k in np.linspace(-.5, .5, 5)]
        far = math.hypot(w, h) / 2
        travel = sum(np.hypot(b[0] - a[0], b[1] - a[1]) + far * (np.abs(b[2] - a[2]) + np.abs(b[3] - a[3])) * .6 for a, b in zip(probe[:-1], probe[1:]))
        self.sub = np.clip(np.ceil(travel / max(2.0, 2.5 * unit)).astype(int), 1, MAX_SUB) if open_ else np.ones(total, int)
        x, y, r, z, self.rgb, self.slices = at(t)
        self.busy = (np.hypot(x, y) + far * (np.abs(r) + np.abs(z - 1)) > .15 * unit) | (self.rgb >= 1) | (self.sub > 1)
        self.at, self.t, self.open = at, t, open_

    def __call__(self, pic, n):
        if not self.busy[n]:
            return pic
        from .flow import Picture, lib
        w, h = self.size
        k = int(self.sub[n])
        q = self.t[n] + ((np.arange(k) + .5) / k - .5) * self.open
        x, y, r, z, _, _ = self.at(q)
        c, s = np.cos(r) / z, np.sin(r) / z
        out, src = np.empty_like(pic.buf), pic.padded()
        for (o, pw, ph), p in zip(pic.planes(), src):
            f = pw / w
            cx, cy = (pw - 1) / 2, (ph - 1) / 2
            dx, dy = cx + x * f, cy + y * f
            m = np.stack([c, s, cx - c * dx - s * dy, -s, c, cy + s * dx - c * dy], 1).astype(np.float64)
            m = np.ascontiguousarray(m)
            if lib().sm_shake(p.ctypes.data, pw, ph, m.ctypes.data, k, out.ctypes.data + o):
                raise MemoryError("not enough memory for the shake")
        d = int(self.rgb[n] / 2) * 2
        if d:
            split = np.empty_like(out)
            if lib().sm_split(out.ctypes.data, w, h, min(d, w // 4 * 2), split.ctypes.data):
                raise MemoryError("not enough memory for the shake")
            out = split
        if self.slices[n] > .12:
            self._slice(out, n, float(self.slices[n]))
        return Picture(out, w, h)

    def _slice(self, buf, n, amount):
        w, h = self.size
        k = int(math.floor(max(0.0, self.t[n] - self.origin) * 24))
        y, q = buf[: w * h].reshape(h, w), w * h
        u, v = buf[q:q + q // 4].reshape(h // 2, w // 2), buf[q + q // 4:].reshape(h // 2, w // 2)
        for i in range(min(12, int(9 * amount) + 1)):        # same numbers as slicesAt() in edit.html
            p, q_, e = (float(_jump(k * 13 + i, c)) * .5 + .5 for c in (3, 4, 5))
            a = int(p * .93 * h / 2)
            b = min(h // 2, a + max(1, int((.011 + q_ * .06) * h / 2)))
            d = int((e * .2 - .1) * amount * w)
            y[2 * a:2 * b] = np.roll(y[2 * a:2 * b], 2 * d, 1)
            u[a:b], v[a:b] = np.roll(u[a:b], d, 1), np.roll(v[a:b], d, 1)

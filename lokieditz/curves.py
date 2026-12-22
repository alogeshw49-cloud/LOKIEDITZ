"""Speed curves.

A curve is a list of keys (source_time_seconds, speed). 1.0 is real time,
0.1 is ten times slower, 3.0 is three times faster. Between keys the speed is
eased in log space, because the eye reads 1x->0.5x and 0.5x->0.25x as equal
steps; easing in linear space makes ramps feel like they slam into the slow part.
"""
import math

import numpy as np

MIN_SPEED, MAX_SPEED = 0.01, 16.0


def _clean(keys, dur):
    """Clip to the clip, sort, and drop keys that fall outside it."""
    keys = sorted((float(t), min(MAX_SPEED, max(MIN_SPEED, float(s)))) for t, s in keys)
    if not keys:
        return [(0.0, 1.0), (dur, 1.0)]
    raw = keys
    inside = [(t, s) for t, s in raw if 0 < t < dur]
    return [(0.0, speed_at(raw, 0.0))] + inside + [(dur, speed_at(raw, dur))]


def speed_at(keys, t):
    """Speed at time(s) t, eased between keys."""
    ts = np.array([k[0] for k in keys], float)
    ls = np.log(np.array([k[1] for k in keys], float))
    t = np.asarray(t, float)
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, max(0, len(ts) - 2))
    if len(ts) == 1:
        out = np.full(t.shape, math.exp(ls[0]))
    else:
        w = np.clip((t - ts[i]) / np.maximum(ts[i + 1] - ts[i], 1e-9), 0, 1)
        w = w * w * w * (w * (w * 6 - 15) + 10)
        out = np.exp(ls[i] + (ls[i + 1] - ls[i]) * w)
    return float(out) if out.ndim == 0 else out


class TimeMap:
    """Maps output time to source time by integrating 1/speed."""

    def __init__(self, keys, dur, exact=False):
        # exact: the clip is a window onto a longer curve (keys may lie outside it), so leave the keys alone
        self.keys, self.dur = sorted((float(t), min(MAX_SPEED, max(MIN_SPEED, float(s)))) for t, s in keys) if exact else _clean(keys, dur), dur
        n = int(min(400000, max(4000, dur * 2000)))
        self.src = np.linspace(0, dur, n + 1)
        inv = 1.0 / speed_at(self.keys, self.src)
        step = dur / n
        self.out = np.concatenate([[0], np.cumsum((inv[1:] + inv[:-1]) * 0.5 * step)])
        self.out_dur = float(self.out[-1])

    def source(self, out_t):
        return np.interp(out_t, self.out, self.src)

    def speed(self, src_t):
        return speed_at(self.keys, src_t)


# name: (label, one-line description, needs a focus moment)
PRESETS = {
    "super-slow":     ("Super slow", "The whole clip at one slow speed", False),
    "fast-to-slow":   ("Fast to slow", "Rushes in, then melts into slow motion", True),
    "slow-to-fast":   ("Slow to fast", "Floats, then takes off", True),
    "hero":           ("Hero", "Real time, slow at the big moment, real time again", True),
    "fast-slow-fast": ("Fast slow fast", "The classic velocity edit", True),
    "slow-fast-slow": ("Slow fast slow", "Slow open, a rush through the middle, slow close", True),
    "bullet-time":    ("Bullet time", "Snaps to nearly frozen, then releases", True),
    "impact":         ("Impact", "Full speed until the hit, instant slow, gradual recovery", True),
    "launch":         ("Launch", "Winds up slow, then blasts away", True),
    "whip":           ("Whip", "Normal pace with one very fast swipe, good at a cut", True),
    "pulse":          ("Pulse", "Slow beats that repeat, for music edits", False),
    "staircase":      ("Staircase", "Steps down 1x, 1/2, 1/4, then slow", False),
    "breathe":        ("Breathe", "Gentle drift in and out, dreamy", False),
}


def preset(name, dur, slow=0.2, fast=2.5, focus=None, hold=None, ramp=None, beats=4):
    """Keys for a preset. focus/hold/ramp are in source seconds."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset '{name}'. Choose from: {', '.join(PRESETS)}")
    f = dur * 0.5 if focus is None else min(dur, max(0.0, focus))
    h = min(1.0, dur * 0.25) if hold is None else min(hold, dur)
    r = min(0.6, dur * 0.2) if ramp is None else max(0.01, min(ramp, dur * 0.5))
    a, b = f - h / 2, f + h / 2          # the slow window
    snap = min(0.06, r)                  # short enough to feel instant, long enough not to jump
    if name == "super-slow":
        k = [(0, slow), (dur, slow)]
    elif name == "fast-to-slow":
        k = [(0, fast), (a - r, fast), (a, slow), (dur, slow)]
    elif name == "slow-to-fast":
        k = [(0, slow), (b, slow), (b + r, fast), (dur, fast)]
    elif name == "hero":
        k = [(0, 1), (a - r, 1), (a, slow), (b, slow), (b + r, 1), (dur, 1)]
    elif name == "fast-slow-fast":
        k = [(0, fast), (a - r, fast), (a, slow), (b, slow), (b + r, fast), (dur, fast)]
    elif name == "slow-fast-slow":
        k = [(0, slow), (a - r, slow), (a, fast), (b, fast), (b + r, slow), (dur, slow)]
    elif name == "bullet-time":
        q, d = min(r, 0.25), max(MIN_SPEED, slow * 0.4)
        a, b = f - h * 0.3, f + h * 0.3
        k = [(0, 1), (a - q, 1.4), (a, d), (b, d), (b + q, 1.4), (b + q + r, 1), (dur, 1)]
    elif name == "impact":
        k = [(0, fast), (f - snap, fast), (f, slow), (f + h, slow), (f + h + 2 * r, 1), (dur, 1)]
    elif name == "launch":
        k = [(0, 1), (a - r, 1), (a, slow), (f, slow), (f + snap * 2, fast * 1.6), (f + snap * 2 + r, fast), (dur, fast)]
    elif name == "whip":
        q = min(r, 0.3)
        k = [(0, 1), (f - q, 1), (f, fast * 2.5), (f + q, 1), (dur, 1)]
    elif name == "pulse":
        n, k = max(1, int(beats)), []
        for i in range(n):
            s, e = dur * i / n, dur * (i + 1) / n
            w = e - s
            k += [(s + w * 0.02, 1.6), (s + w * 0.30, 1.6), (s + w * 0.42, slow), (s + w * 0.88, slow)]
    elif name == "staircase":
        k, lv = [], [1, 0.5, 0.25, slow]
        lv = sorted({v for v in lv if v >= slow}, reverse=True)
        for i, v in enumerate(lv):
            s, e = dur * i / len(lv), dur * (i + 1) / len(lv)
            k += [(s + snap if i else 0, v), (e - snap if i < len(lv) - 1 else dur, v)]
    else:  # breathe
        n = max(2, int(beats)) * 2
        k = [(dur * i / n, 1.0 if i % 2 == 0 else max(slow, 0.05)) for i in range(n + 1)]
    return _clean(_monotone(k), dur)


def _monotone(k):
    """Keep key times strictly increasing where windows overlap on short clips."""
    out = [k[0]]
    if k[-1][0] > k[0][0]:
        lo = k[0][0]
        for t, s in k[1:-1]:
            if t <= lo:                       # window starts before the clip does
                if t <= k[0][0]:
                    out.append((t, s))
                    continue
                t = lo + 1e-3
            out.append((t, s))
            lo = t
        out.append(k[-1] if k[-1][0] > lo else (lo + 1e-3, k[-1][1]))
    # keys at or before 0 shape the opening speed, so drop the synthetic first key then
    early = [x for x in out[1:] if x[0] <= out[0][0]]
    return sorted(out[1:]) if early else out


def parse(text, dur):
    """'0:2, 1.5s:0.1, 100%:2' -> keys. Bare numbers are seconds; % is of the clip."""
    keys = []
    for part in text.replace(";", ",").split(","):
        if not part.strip():
            continue
        try:
            t, s = part.split(":")
            t, s = t.strip(), s.strip().rstrip("x")
            t = float(t[:-1]) / 100 * dur if t.endswith("%") else float(t.rstrip("s"))
            keys.append((t, float(s)))
        except ValueError:
            raise ValueError(f"bad curve point '{part.strip()}'. Use time:speed, e.g. '0:2, 1.5:0.1, 100%:2'")
        if keys[-1][1] <= 0:
            raise ValueError("speed must be above 0")
    if not keys:
        raise ValueError("the curve is empty")
    return _clean(keys, dur)

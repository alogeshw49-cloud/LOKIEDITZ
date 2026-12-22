"""Clips where every frame carries its own number as a bar code, and every second starts with a beep."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(tempfile.mkdtemp(prefix="lokieditz-test-"))
for k, d in (("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache"), ("XDG_STATE_HOME", "state")):
    os.environ[k] = str(HOME / d)              # never the real projects of whoever runs this
sys.path.insert(0, str(ROOT))
from lokieditz import system  # noqa: E402


def make(path, n, fps, size, first):
    w, h = size
    rate = eval(str(fps))
    p = subprocess.Popen([system.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-f", "lavfi", "-i",
                          f"aevalsrc=0.6*sin(2*PI*700*t)*lt(mod(t\\,1)\\,0.1):s=44100:d={n / rate}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", str(path)], stdin=subprocess.PIPE)
    for k in range(n):
        img = np.full((h, w), 90, np.uint8)
        for b in range(12):
            img[h // 3:2 * h // 3, b * w // 12:(b + 1) * w // 12] = 230 if (k + first) >> b & 1 else 20
        p.stdin.write(img.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return path


def read(path):
    """Every frame as BGR, with the colours the file says it has."""
    from lokieditz import media
    i = media.probe(path)
    w, h = i["width"], i["height"]
    d = subprocess.run([system.FFMPEG, "-v", "error", "-i", str(path), "-vf", "scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int", "-fps_mode", "passthrough",
                        "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(d, np.uint8).reshape(-1, h, w, 3)


def number(img):
    g = img[..., 1]
    h, w = g.shape
    return sum(int(g[h // 2 - 4:h // 2 + 4, int((b + .5) * w / 12) - 2:int((b + .5) * w / 12) + 2].mean() > 125) << b for b in range(12))


@pytest.fixture(scope="session")
def media_dir():
    d = HOME / "Videos" / "My clips é"         # spaces and accents on purpose
    d.mkdir(parents=True)
    make(d / "a.mp4", 150, 30, (640, 360), 0)
    make(d / "b 60.mp4", 120, 60, (640, 360), 1024)
    make(d / "tall.mov", 60, "30000/1001", (360, 640), 2048)
    import cv2
    cv2.imwrite(str(d / "photo.png"), np.full((300, 500, 3), (32, 96, 160), np.uint8))
    return d

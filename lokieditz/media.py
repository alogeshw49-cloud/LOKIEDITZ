"""ffmpeg in and out: probing, decoding with exact timestamps, encoding, audio."""
import fcntl
import glob
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
from fractions import Fraction

import cv2
import numpy as np

from . import system

FF = [system.FFMPEG, "-hide_banner", "-nostdin", "-y"]


class MediaError(RuntimeError):
    pass


_sync = None


def _passthrough():
    """Keep every frame at its own time. The option was renamed in ffmpeg 5.1."""
    global _sync
    if _sync is None:
        o = subprocess.run([system.FFMPEG, "-version"], capture_output=True, text=True).stdout
        m = re.match(r"ffmpeg version n?(\d+)\.(\d+)", o)
        _sync = ["-vsync", "0"] if m and (int(m[1]), int(m[2])) < (5, 1) else ["-fps_mode", "passthrough"]
    return _sync


def probe(path):
    r = subprocess.run([system.FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True)
    if r.returncode:
        raise MediaError(f"cannot read {path}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'not a video'}")
    j = json.loads(r.stdout)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    if not v:
        raise MediaError(f"{path} has no video in it")
    rot = 0
    for d in v.get("side_data_list", []):
        rot = int(d.get("rotation", rot) or 0)
    w, h = v["width"], v["height"]
    sar = v.get("sample_aspect_ratio", "1:1")
    try:
        n, d = map(int, sar.split(":"))
        w = round(w * n / d) if n and d else w
    except ValueError:
        pass
    if rot % 180:
        w, h = h, w
    fps = Fraction(0)
    for k in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = Fraction(v.get(k, "0/1"))
        except (ZeroDivisionError, ValueError):
            continue
        if fps > 0:
            break
    dur = float(v.get("duration") or j["format"].get("duration") or 0)
    if dur <= 0 or fps <= 0 or "image2" in j["format"]["format_name"] or j["format"]["format_name"].endswith("_pipe"):
        raise MediaError(f"{path} is a still image or has no length")
    return {"path": str(path), "width": w, "height": h, "fps": fps, "duration": dur,
            "audio": any(s["codec_type"] == "audio" for s in j["streams"]),
            "hdr": v.get("color_transfer") in ("smpte2084", "arib-std-b67"),
            "plain": v.get("color_space") in (None, "unknown", "unspecified") and "yuv" in v.get("pix_fmt", ""),
            "codec": v.get("codec_name", "?"), "bitrate": int(v.get("bit_rate") or j["format"].get("bit_rate") or 0)}


def fit(w, h, height):
    """Output size: shorter side capped at `height`, always even."""
    k = min(1.0, height / min(w, h)) if height else 1.0
    return max(2, round(w * k / 2) * 2), max(2, round(h * k / 2) * 2)


def to_sdr(info):
    """Filters that bring HDR into standard colour. Files that do not say how their colours are stored get
    the usual reading for their size (ffmpeg alone would treat HD like old TV and shift the reds)."""
    if info.get("plain") and not info["hdr"]:
        return ["setparams=colorspace=" + ("bt709" if max(info["width"], info["height"]) >= 1280 or min(info["width"], info["height"]) >= 720 else "smpte170m")]
    return ["zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"] if info["hdr"] else []


def _big_pipe(f):
    """A roomier pipe: far fewer switches between ffmpeg and us."""
    try:
        fcntl.fcntl(f, 1031, 1 << 20)       # F_SETPIPE_SZ
    except OSError:
        pass


class Reader:
    """Yields (time, I420 bytes). Times are the file's real timestamps, so phone clips with
    a variable frame rate stay smooth instead of picking up repeated or dropped frames."""

    def __init__(self, info, start, dur, size, deflicker=False, fps=None, prefilter=""):
        w, h = size
        vf = to_sdr(info)
        if fps:                                  # even steps, for work that keeps the clip's own timing
            vf.append(f"fps={fps}")
        if prefilter:
            vf.append(prefilter)
        if deflicker:
            vf.append("deflicker=size=9:mode=pm")
        vf += [f"scale={w}:{h}:flags=lanczos:out_color_matrix=bt709:out_range=tv", "format=yuv420p", "showinfo=checksum=0"]
        self.n = w * h * 3 // 2
        self.p = subprocess.Popen(
            FF + ["-ss", f"{start:.6f}", "-i", info["path"], "-t", f"{dur:.6f}", "-map", "0:V:0", "-an", "-sn",
                  "-vf", ",".join(vf), *_passthrough(), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        _big_pipe(self.p.stdout)
        self.times, self.tail = queue.Queue(), []
        self.err = threading.Thread(target=self._stderr, daemon=True)
        self.err.start()

    def _stderr(self):
        pat = re.compile(rb"\] n: *\d+ .*?pts_time:([-\d.e+]+)")
        for line in self.p.stderr:
            m = pat.search(line)
            if m:
                self.times.put(float(m.group(1)))
            elif b"Parsed_showinfo" not in line and not line.startswith(b"frame="):
                self.tail = (self.tail + [line.decode(errors="replace").strip()])[-6:]
        self.times.put(None)

    def __iter__(self):
        last = -1.0
        while True:
            buf = bytearray(self.n)
            view, got = memoryview(buf), 0
            while got < self.n:
                k = self.p.stdout.readinto(view[got:])
                if not k:
                    break
                got += k
            if got < self.n:
                break
            t = self.times.get(timeout=30)
            if t is None:
                break
            if t <= last:
                continue
            last = t
            yield t, np.frombuffer(buf, np.uint8)
        self.p.wait()
        if last < 0:
            raise MediaError("could not decode the video: " + (self.tail[-1] if self.tail else "no frames"))

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()
        self.p.stdout.close()


_enc = {}
DEVICES = [d for d in sorted(glob.glob("/dev/dri/renderD*")) if os.access(d, os.R_OK | os.W_OK)]
VAAPI = {c: ["-vaapi_device", d] for d in DEVICES[:1] for c in ("h264_vaapi", "hevc_vaapi", "av1_vaapi")}


def _pick_device():
    """Laptops with two graphics chips: use the one that really encodes, whichever comes first in the list."""
    if len(DEVICES) < 2:
        return
    for d in DEVICES:
        try:
            ok = subprocess.run(FF + ["-v", "error", "-vaapi_device", d, "-f", "lavfi", "-i", "color=s=640x360:d=0.2", "-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi",
                                      "-rc_mode", "CQP", "-qp", "24", "-f", "null", "-"], capture_output=True, timeout=15).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if ok:
            for c in VAAPI:
                VAAPI[c] = ["-vaapi_device", d]
            return


def _works(codec, args):
    """Try a hardware encoder for real; being listed by ffmpeg does not mean the chip has it."""
    if codec not in _enc:
        if codec in VAAPI and not _enc.get("picked"):
            _enc["picked"] = True
            _pick_device()
        up = ["-vf", "format=nv12,hwupload"] if codec in VAAPI else []
        try:
            _enc[codec] = subprocess.run(FF + ["-v", "error"] + VAAPI.get(codec, []) + ["-f", "lavfi", "-i", "color=s=640x360:d=0.2"] + up
                                         + args + ["-f", "null", "-"], capture_output=True, timeout=15).returncode == 0
        except subprocess.TimeoutExpired:
            _enc[codec] = False
    return _enc[codec]


def hardware_encoder():
    """Can this computer's graphics chip write H.264 through VAAPI?"""
    return "h264_vaapi" in VAAPI and _works("h264_vaapi", ["-c:v", "h264_vaapi", "-rc_mode", "CQP", "-qp", "24"])


_dec = None


def hardware_decoder():
    """Can the graphics chip read H.264? Tried for real on a tiny clip, once."""
    global _dec
    if _dec is None:
        _dec = False
        if "h264_vaapi" in VAAPI:
            with tempfile.TemporaryDirectory() as d:
                f = d + "/t.mp4"
                try:
                    subprocess.run(FF + ["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:d=0.4:r=25", "-c:v", "libx264" if system.has_encoder("libx264") else "libopenh264", "-pix_fmt", "yuv420p", f], check=True, capture_output=True, timeout=15)
                    r = subprocess.run(FF + ["-v", "error", "-hwaccel", "vaapi", "-hwaccel_device", VAAPI["h264_vaapi"][1], "-hwaccel_output_format", "vaapi", "-i", f,
                                             "-vf", "hwdownload,format=nv12", "-f", "null", "-"], capture_output=True, timeout=15)
                    _dec = r.returncode == 0
                except (subprocess.SubprocessError, OSError):
                    pass
    return _dec


def codec_args(codec, crf, draft=False, hardware=True):
    """Quickest encoder that works here: NVIDIA, then Intel/AMD (VAAPI), then the CPU."""
    if codec == "prores":
        return "prores_ks", ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
    if codec == "lossless":
        return "ffv1", ["-c:v", "ffv1", "-level", "3", "-slices", "16", "-slicecrc", "1", "-pix_fmt", "yuv420p"]
    base = {"h264": "h264", "h265": "hevc", "av1": "av1"}[codec]
    tag = ["-tag:v", "hvc1"] if codec == "h265" else []
    if hardware:
        nv = ["-c:v", base + "_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", str(crf + 2), "-b:v", "0", "-pix_fmt", "yuv420p"]
        if _works(base + "_nvenc", nv):
            return base + "_nvenc", nv + tag
        va = ["-c:v", base + "_vaapi", "-rc_mode", "CQP", "-qp", str(crf + 2)]
        if base + "_vaapi" in VAAPI and _works(base + "_vaapi", va):
            return base + "_vaapi", va + tag
    if codec == "av1":
        av1 = ["-c:v", "libsvtav1", "-preset", "10", "-crf", str(crf + 12), "-pix_fmt", "yuv420p"]
        if _works("libsvtav1", av1):
            return "libsvtav1", av1
        raise MediaError("this ffmpeg cannot write AV1. Choose H.264 or H.265.")
    sw = {"h264": "libx264", "h265": "libx265"}[codec]
    if not system.has_encoder(sw):              # some distributions ship ffmpeg without them
        if codec == "h264" and system.has_encoder("libopenh264"):
            return "libopenh264", ["-c:v", "libopenh264", "-b:v", f"{max(3, 40 - crf)}M", "-pix_fmt", "yuv420p"]
        raise MediaError(f"this computer's ffmpeg cannot write {'H.264' if codec == 'h264' else 'H.265'}. Run install.sh again to add a complete one.")
    extra = ["-x265-params", "log-level=error"] if codec == "h265" else []
    speed = "ultrafast" if draft else "superfast"
    return sw, ["-c:v", sw, "-preset", speed, "-crf", str(crf), "-pix_fmt", "yuv420p"] + extra + tag


def _audio_codec(path):
    r = subprocess.run([system.FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return r.stdout.strip().split("\n")[0].strip(",")


def why(lines):
    """The useful part of what ffmpeg said, in words that help."""
    t = " ".join(x.decode(errors="replace") if isinstance(x, bytes) else x for x in lines).strip()
    if "No space left" in t:
        return "the disk is full. Free some space and try again."
    if "Permission denied" in t or "Read-only file system" in t:
        return "this folder cannot be written to. Choose another one."
    return t or "unknown reason"


def web_video(mp4, quality=0):
    """Arguments and file type for a light copy the window can play. Some browsers come without H.264 and AAC; they get VP8 and Opus."""
    if mp4:
        x264 = system.has_encoder("libx264")
        v = ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "fastdecode", "-crf", "18" if quality else "24", "-bf", "0"] if x264 else ["-c:v", "libopenh264", "-b:v", "12M" if quality else "4M"]
        return v + ["-g", "12", "-pix_fmt", "yuv420p"], ["-c:a", "aac", "-b:a", "128k", "-ac", "2", "-ar", "48000"], ".mp4", ["-movflags", "+faststart", "-f", "mp4"]
    return (["-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8", "-crf", "12" if quality else "22", "-b:v", "14M" if quality else "4M", "-g", "12", "-threads", "4", "-pix_fmt", "yuv420p"],
            ["-c:a", "libopus", "-b:a", "128k", "-ac", "2", "-ar", "48000"], ".webm", ["-f", "webm"])


class Writer:
    def __init__(self, path, size, fps, codec="h264", crf=16, wav=None, sharpen=0.0, draft=False, hardware=True,
                 source=None, bitrate=None, keyint=None):
        w, h = size
        self.name, enc = codec_args(codec, crf, draft, hardware)
        if bitrate and codec not in ("prores", "lossless"):          # kbit/s instead of a quality level
            for flag in ("-crf", "-cq", "-qp", "-rc_mode", "-b:v"):
                if flag in enc:
                    i = enc.index(flag)
                    del enc[i:i + 2]
            enc += ["-b:v", f"{int(bitrate)}k", "-maxrate", f"{int(bitrate * 1.5)}k", "-bufsize", f"{int(bitrate * 3)}k"]
        vf = [f"unsharp=5:5:{sharpen:.2f}:5:5:0"] if sharpen > 0 else []
        vf.append("setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")
        if self.name.endswith("_vaapi"):
            vf.append("format=nv12,hwupload")
        cmd = FF + ["-v", "error"] + VAAPI.get(self.name, []) + ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
        if wav:
            cmd += ["-i", str(wav)]
        if source:
            path_, start, dur = source
            cmd += (["-ss", f"{start:.6f}"] if start else []) + ["-t", f"{dur:.6f}", "-i", str(path_)]
        cmd += ["-map", "0:v"] + (["-map", "1:a"] if wav or source else []) + ["-vf", ",".join(vf)] + enc + (["-g", str(keyint)] if keyint else [])        # close key frames: quick to seek
        cmd += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
        if wav:
            cmd += ["-c:a", "pcm_s16le"] if codec == "prores" else ["-c:a", "aac", "-b:a", "192k"]
        if source:          # keep the original sound untouched where the file type allows it
            name = _audio_codec(source[0])
            keep = not source[1] and (codec == "lossless" or name in ("aac", "mp3", "ac3", "eac3", "alac"))
            cmd += ["-c:a", "copy"] if keep else ["-c:a", "flac"] if codec == "lossless" else ["-c:a", "aac", "-b:a", "256k"]
        kind = "matroska" if codec == "lossless" else "mov" if str(path).endswith((".mov", ".mov.part")) else "mp4"
        cmd += ([] if kind == "matroska" else ["-movflags", "+faststart"]) + ["-f", kind, str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        _big_pipe(self.p.stdin)
        self.log = []
        self.t = threading.Thread(target=lambda: self.log.extend(self.p.stderr), daemon=True)
        self.t.start()

    def write(self, frame):
        try:
            self.p.stdin.write(memoryview(frame))
        except BrokenPipeError:
            self.p.wait()
            self.t.join(2)
            raise MediaError("could not write the video: " + why(self.log[-3:]))

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        self.t.join(2)
        if self.p.returncode:
            raise MediaError("could not write the video: " + why(self.log[-3:]))

    def abort(self):
        self.p.kill()
        self.p.wait()


# ---------- audio ----------
SR = 48000


def load_audio(path, start, dur):
    r = subprocess.run(FF + ["-v", "error", "-ss", f"{start:.6f}", "-i", str(path), "-t", f"{dur:.6f}", "-map", "0:a:0",
                             "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    a = np.frombuffer(r.stdout, np.float32).reshape(-1, 2)
    n = int(round(dur * SR))
    return np.pad(a, ((0, max(0, n - len(a))), (0, 0)))[:n]


def tape(a, tmap):
    """Pitch follows speed, like slowing a tape."""
    n = int(tmap.out_dur * SR)
    if n < 1 or not len(a):
        return np.zeros((n, 2), np.float32)
    p = np.clip(tmap.source(np.arange(n + 1) / SR) * SR, 0, len(a) - 1)
    step = np.diff(p)
    out = np.empty((n, 2), np.float32)
    x = np.arange(len(a))
    for c in range(2):
        lin = np.interp(p[:-1], x, a[:, c])
        cum = np.concatenate([[0], np.cumsum(a[:, c], dtype=np.float64)])
        box = np.diff(np.interp(p, np.arange(len(cum)), cum)) / np.maximum(step, 1e-9)
        out[:, c] = np.where(step > 1, box, lin)     # averaging avoids harsh aliasing when sped up
    return out


def stretch(a, tmap):
    """Pitch kept: overlap-add, with each grain nudged to line up with the last one."""
    n = int(tmap.out_dur * SR)
    win, hop, seek = 2048, 1024, 512
    w = np.hanning(win + 1)[:-1].astype(np.float32)[:, None]
    pad = np.pad(a, ((seek + win, 2 * win + 2 * seek), (0, 0)))
    mono = pad.mean(1)
    out = np.zeros((n + 2 * win, 2), np.float32)
    want = None
    for o in range(0, n + win, hop):
        s = int(min(tmap.source(o / SR) * SR, len(a))) + seek + win - win // 2
        if want is not None:
            region = mono[s - seek:s + seek + hop]
            ref = mono[want:want + hop]
            c = np.fft.irfft(np.fft.rfft(region, 4096) * np.conj(np.fft.rfft(ref, 4096)))[:2 * seek]
            e = np.concatenate([[0], np.cumsum(region.astype(np.float64) ** 2)])
            s += int(np.argmax(c / np.sqrt(e[hop:hop + 2 * seek] - e[:2 * seek] + 1e-6))) - seek
        out[o:o + win] += pad[s:s + win] * w
        want = s + hop
    return out[win // 2:win // 2 + n]


def write_wav(path, a):
    import wave
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())


# ---------- finding the big moment ----------
def motion(info, start=0.0, dur=None):
    """(times, movement per second) at low resolution. Hard cuts are ignored."""
    dur = info["duration"] - start if dur is None else dur
    w = 160
    h = max(16, round(w * info["height"] / info["width"] / 2) * 2)
    r = subprocess.run(FF + ["-v", "error", "-ss", f"{start:.6f}", "-i", info["path"], "-t", f"{dur:.6f}", "-map", "0:V:0",
                             "-vf", f"fps=15,scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"], capture_output=True)
    f = np.frombuffer(r.stdout, np.uint8)[: len(r.stdout) // (w * h) * w * h].reshape(-1, h, w)
    if len(f) < 3:
        return np.array([0.0, dur]), np.array([0.0, 0.0])
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    m = []
    for a, b in zip(f[:-1], f[1:]):
        if cv2.absdiff(a, b).mean() > 45:
            m.append(0.0)
            continue
        fl = dis.calc(a, b, None)
        fl = fl - np.median(fl, axis=(0, 1))         # ignore camera pan
        m.append(float(np.percentile(np.hypot(fl[..., 0], fl[..., 1]), 97)))
    m = np.convolve(np.pad(np.array(m), 3, "edge"), np.hanning(9)[1:-1] / np.hanning(9).sum(), "valid")
    return (np.arange(len(m)) + 0.5) / 15, m


def find_focus(info, start, dur, hold=None, ramp=None):
    """The moment with the most movement, leaving room for the speed change on both sides."""
    return pick_focus(*motion(info, start, dur), dur, hold, ramp)


def pick_focus(t, m, dur, hold=None, ramp=None):
    hold = min(1.0, dur * 0.25) if hold is None else hold
    ramp = min(0.6, dur * 0.2) if ramp is None else ramp
    edge = min(dur * 0.4, hold / 2 + ramp + min(0.3, dur * 0.05))
    ok = (t > edge) & (t < dur - edge)
    if not ok.any() or m[ok].max() < 0.05:
        return dur / 2
    return float(t[ok][np.argmax(m[ok])])

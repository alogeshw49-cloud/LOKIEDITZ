"""Media the editor has open. Opening only reads the file's header, so it takes a moment;
thumbnails, the sound wave and a light preview copy are made in the background and kept on
disk, so the same file opens fully prepared the next time."""
import hashlib
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import media, system
from .flow import CACHE

ROOT = CACHE / "media"
LIMIT = 4 * 2 ** 30                 # bytes of previews kept on disk
PLAYS = {"h264", "vp8", "vp9", "av1"}
PLAYS_SOUND = {"aac", "mp3", "opus", "vorbis", "flac", None}
FAST = ["mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"]
FOLDERS = ("VIDEOS", "DOWNLOAD", "DESKTOP", "DOCUMENTS", "MUSIC", "PICTURES")


def _probe(path):
    if not Path(path).is_file():
        raise media.MediaError(f"{path} was not found")
    r = subprocess.run([system.FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], capture_output=True, text=True)
    if r.returncode:
        raise media.MediaError(f"{Path(path).name} is not a video or sound file this app can read")
    j = json.loads(r.stdout)
    if "image2" in j["format"]["format_name"] or j["format"]["format_name"].endswith("_pipe"):
        return _image(path)
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    has_video = any(s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic") for s in j["streams"])
    if has_video:
        info = media.probe(path)
        v = next(s for s in j["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic"))
        info.update(kind="video", pix=v.get("pix_fmt"), container=j["format"]["format_name"], sound=a and a["codec_name"])
        return info
    dur = float(j["format"].get("duration") or (a or {}).get("duration") or 0)
    if not a or dur <= 0:
        raise media.MediaError(f"{Path(path).name} has no video or sound in it")
    return {"kind": "audio", "path": str(path), "duration": dur, "sound": a["codec_name"], "audio": True, "container": j["format"]["format_name"]}


STILL = 3600.0          # an image can be stretched up to an hour


def _image(path):
    """A picture, turned upright, kept as a plain JPEG that both the window and ffmpeg read the same way."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)           # follows the camera's rotation note
    if img is None:
        raise media.MediaError(f"{Path(path).name} is an image type this app cannot read")
    h, w = img.shape[:2]
    k = min(1.0, 3840 / max(w, h))
    w, h = max(2, round(w * k / 2) * 2), max(2, round(h * k / 2) * 2)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return {"kind": "image", "path": str(path), "pixels": img, "width": w, "height": h, "duration": STILL, "fps": media.Fraction(30), "audio": False, "sound": None,
            "codec": "image", "pix": "yuvj420p", "hdr": False, "container": "image"}


class Library:
    def __init__(self, files):
        self.files, self.items, self.lock = files, {}, threading.Lock()
        self.jobs = [queue.PriorityQueue(), queue.PriorityQueue()]      # quick looks, preview copies
        self.n = 0
        self.mp4 = True             # can the window play H.264 and AAC? It says so when it opens
        for q in self.jobs:
            threading.Thread(target=self._work, args=(q,), daemon=True).start()
        threading.Thread(target=self._tidy, daemon=True).start()

    # ----- opening -----
    def open(self, path):
        path = Path(path).expanduser().resolve()
        st = path.stat()
        key = hashlib.sha1(f"{path}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
        with self.lock:
            if key in self.items:
                return self.items[key]
        d = ROOT / key
        info = None
        try:
            info = json.loads((d / "info.json").read_text())
            info["fps"] = media.Fraction(info["fps"]) if info.get("fps") else None
        except (OSError, ValueError, KeyError):
            info = _probe(path)
            d.mkdir(parents=True, exist_ok=True)
            if info["kind"] == "image":
                img = info.pop("pixels")
                info["file"] = str(d / "image.jpg")
                cv2.imwrite(info["file"], img, [cv2.IMWRITE_JPEG_QUALITY, 96])
                k = 108 / img.shape[0]
                cv2.imwrite(str(d / "thumbs.jpg"), cv2.resize(img, (max(16, round(img.shape[1] * k)), 108), interpolation=cv2.INTER_AREA))
            (d / "info.json").write_text(json.dumps({**info, "fps": str(info["fps"]) if info.get("fps") else None}))
        os.utime(d)
        it = {"id": key, "name": path.name, "info": info, "dir": d, "thumbs": None, "wave": None, "proxy": None, "share": 1.0, "error": None}
        plays, sounds = (PLAYS, PLAYS_SOUND) if self.mp4 else (PLAYS - {"h264"}, PLAYS_SOUND - {"aac"})
        native = info["kind"] == "audio" and info["sound"] in sounds and "mp4" not in info["container"] or (
            info["kind"] == "audio" and info["sound"] in {"aac", "mp3"} & sounds)
        if info["kind"] == "video":
            native = (info["codec"] in plays and info["pix"] in ("yuv420p", "yuvj420p") and info["container"] in FAST and info["sound"] in sounds
                      and max(info["width"], info["height"]) <= 4096)
        it["native"] = native
        if native:
            self.files[f"m-{key}-play"] = path
        if info["kind"] == "image":
            it["native"] = True
            self.files[f"m-{key}-play"], self.files[f"m-{key}-thumbs"] = Path(info["file"]), d / "thumbs.jpg"
            it["thumbs"] = {"url": f"/media/m-{key}-thumbs", "n": 1, "w": max(16, round(info["width"] * 108 / info["height"])), "h": 108}
            with self.lock:
                self.items[key] = it
            return it
        with self.lock:
            self.items[key] = it
            self.n += 1
            n = self.n
        self.jobs[0].put((0, n, key, "look"))
        # Heavy files play from a light copy, so cuts and scrubbing stay smooth on small computers
        if not native or (info["kind"] == "video" and (min(info["width"], info["height"]) > 720 or info["fps"] > 31)):
            it["share"] = 0.0
            self.jobs[1].put((0 if not native else 1, n, key, "proxy"))
        return it

    def path(self, key):
        return self.items[key]["info"]["path"]

    def public(self, it):
        i = it["info"]
        v = it["proxy"] or (it["native"] and "native")
        return {"id": it["id"], "name": it["name"], "kind": i["kind"], "duration": i["duration"], "width": i.get("width"), "height": i.get("height"),
                "fps": float(i["fps"]) if i.get("fps") else None, "audio": bool(i["audio"]), "codec": i.get("codec"),
                "url": f"/media/m-{it['id']}-{'proxy' if it['proxy'] else 'play'}" if v else None, "light": bool(it["proxy"]), "making": it["share"] if it["share"] < 1 else None,
                "thumbs": it["thumbs"], "wave": it["wave"], "error": it["error"]}

    def find(self, name, size, mtime_ms):
        """A file dropped on the window arrives without its folder. Look for the original, so nothing has to be copied."""
        roots = [Path(i["info"]["path"]).parent for i in self.items.values()]
        try:
            conf = (Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "user-dirs.dirs").read_text()
        except OSError:
            conf = ""
        for f in FOLDERS:
            line = [x for x in conf.splitlines() if x.startswith(f"XDG_{f}_DIR=")]
            p = Path(line[0].split("=", 1)[1].strip('"').replace("$HOME", str(Path.home()))) if line else Path.home() / {"DOWNLOAD": "Downloads"}.get(f, f.capitalize())
            if p != Path.home():
                roots.append(p)
        roots += [Path("/media") / (os.environ.get("USER") or "x"), Path("/run/media") / (os.environ.get("USER") or "x")]
        stop, seen = time.time() + 1.2, set()
        for root in roots:
            for base, dirs, names in os.walk(root):
                if time.time() > stop:
                    return None
                if base in seen:
                    dirs[:] = []
                    continue
                seen.add(base)
                if name in names:
                    p = Path(base) / name
                    try:
                        st = p.stat()
                        if st.st_size == size and abs(st.st_mtime * 1000 - mtime_ms) < 2:
                            return p
                    except OSError:
                        pass
                deep = len(Path(base).relative_to(root).parts)
                dirs[:] = [] if deep >= 4 else [x for x in dirs if x[0] != "." and x not in ("node_modules", "venv", "build", "__pycache__")]
        return None

    # ----- background work -----
    def _work(self, q):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except OSError:
            pass
        while True:
            _, _, key, what = q.get()
            it = self.items.get(key)
            if it:
                try:
                    (self._look if what == "look" else self._proxy)(it)
                except Exception as e:                      # noqa: BLE001  the clip still works without its extras
                    if what == "proxy":
                        it["share"] = 1.0
                    if what == "proxy" and not it["native"]:
                        it["error"] = str(e) or "could not make a preview of this file"

    def _look(self, it):
        i, d = it["info"], it["dir"]
        dur = i["duration"]
        if i["kind"] == "video":
            n = int(min(80, max(6, dur * 1.5)))
            h = 54
            w = max(16, round(h * i["width"] / i["height"] / 2) * 2)
            f = d / "thumbs.jpg"
            if not f.exists():
                # Key frames alone are enough for long clips and need a fraction of the decoding
                skip = ["-skip_frame", "nokey"] if dur > 20 else []
                tmp = d / "thumbs.part.jpg"
                r = subprocess.run(media.FF + ["-v", "error", *skip, "-i", i["path"], "-map", "0:V:0", "-an", "-vf",
                                               ",".join(media.to_sdr(i) + [f"fps={n / dur:.6f}:round=up", f"scale={w}:{h}", f"tile=10x{-(-n // 10)}"]), "-frames:v", "1", "-q:v", "4", str(tmp)],
                                   capture_output=True)
                if r.returncode or not tmp.exists():
                    n = 0
                else:
                    os.replace(tmp, f)
            if n:
                self.files[f"m-{it['id']}-thumbs"] = f
                it["thumbs"] = {"url": f"/media/m-{it['id']}-thumbs", "n": n, "w": w, "h": h}
        if i["audio"]:
            f = d / "wave.json"
            if not f.exists():
                rate = min(60.0, 6000 / dur)
                r = subprocess.run(media.FF + ["-v", "error", "-i", i["path"], "-map", "0:a:0", "-ac", "1", "-ar", "6000", "-f", "s16le", "-"], capture_output=True)
                a = np.abs(np.frombuffer(r.stdout, np.int16).astype(np.int32))
                k = max(1, int(6000 / rate))
                a = np.pad(a, (0, -len(a) % k)).reshape(-1, k).max(1) if len(a) else np.zeros(1)
                f.write_text(json.dumps({"rate": 6000 / k, "v": np.minimum(99, a / 32768 * 100).astype(int).tolist()}))
            it["wave"] = json.loads(f.read_text())

    def _proxy(self, it):
        i = it["info"]
        vid, snd, ext, kind = media.web_video(self.mp4)
        f = it["dir"] / ("proxy" + (ext if i["kind"] == "video" or not self.mp4 else ".m4a"))
        if not f.exists():
            tmp = f.with_name("part-" + f.name)
            sound = ["-map", "0:a:0?"] + snd
            if i["kind"] == "audio":
                tries = [(["-i", i["path"]], sound)]
            else:
                w, h = media.fit(i["width"], i["height"], 540)
                fps = min(i["fps"], 30) if i["fps"] <= 31 or i["fps"] % 1 else (30 if i["fps"] % 30 == 0 else 25 if i["fps"] % 25 == 0 else 30)
                soft = ["-map", "0:V:0", "-vf", ",".join(media.to_sdr(i) + [f"fps={fps}", f"scale={w}:{h}:flags=fast_bilinear"])] + vid + sound
                tries = [(["-i", i["path"]], soft)]
                dev = media.VAAPI.get("h264_vaapi")
                if dev and not i["hdr"]:
                    if self.mp4 and media.hardware_encoder():        # decode, shrink and encode without leaving the graphics chip
                        full = ["-map", "0:V:0", "-vf", f"fps={fps},scale_vaapi=w={w}:h={h}:format=nv12", "-c:v", "h264_vaapi", "-rc_mode", "CQP", "-qp", "26", "-g", "12", "-bf", "0"] + sound
                        tries.insert(0, (["-hwaccel", "vaapi", "-hwaccel_device", dev[1], "-hwaccel_output_format", "vaapi", "-i", i["path"]], full))
                    tries.insert(-1, (["-hwaccel", "vaapi", "-hwaccel_device", dev[1], "-i", i["path"]], soft))
            ok = False
            for src, out in tries:
                p = subprocess.Popen(media.FF + ["-v", "error", "-progress", "pipe:1"] + src + out + kind + [str(tmp)],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                for line in p.stdout:
                    if line.startswith("out_time_us="):
                        try:
                            it["share"] = min(.99, int(line[12:]) / 1e6 / i["duration"])
                        except ValueError:
                            pass
                if p.wait() == 0:
                    try:
                        ok = abs(_probe(tmp)["duration"] - i["duration"]) < max(.5, i["duration"] * .02)
                    except (media.MediaError, OSError):
                        ok = False
                if ok:
                    break
            if not ok:
                tmp.unlink(missing_ok=True)
                raise media.MediaError("could not make a preview of this file")
            os.replace(tmp, f)
        self.files[f"m-{it['id']}-proxy"] = f
        it["proxy"], it["share"] = str(f), 1.0

    def _tidy(self):
        try:
            all_ = [(d.stat().st_mtime, d, sum(f.stat().st_size for f in d.iterdir())) for d in ROOT.iterdir() if d.is_dir() and d.name != "fx"]
        except OSError:
            return
        left = sum(x[2] for x in all_)
        for _, d, size in sorted(all_, key=lambda x: x[0]):
            if left < LIMIT:
                break
            if d.name not in self.items:
                shutil.rmtree(d, ignore_errors=True)
                left -= size

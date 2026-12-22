"""Server side of the editor window."""
import json
import os
import re
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path

from . import analyse, edit, enhance, media, render, system, upscaler
from .gui_enhance import Enhance
from .library import Library
from .projects import Projects
from .renders import Renders



def _nice(n):
    """Give this thread, and the programs it starts, a back seat to the window."""
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), n)
    except OSError:
        pass


class Edit:
    def __init__(self, app):
        self.app, self.lib = app, Library(app.files)
        self.lock = threading.Lock()
        self.looks, self.reports = OrderedDict(), {}
        self.store = Projects()
        self.renders = Renders(app, self.lib, _nice)

    def upload(self, name, stream, n):
        """A dropped file whose original could not be found is copied in."""
        d = self.app.out / "Imported"
        d.mkdir(parents=True, exist_ok=True)
        f, k = d / name, 1
        while f.exists():
            k += 1
            f = d / f"{Path(name).stem}_{k}{Path(name).suffix}"
        with open(f, "wb") as o:
            while n > 0:
                b = stream.read(min(n, 1 << 20))
                if not b:
                    break
                o.write(b)
                n -= len(b)
                self.app.seen = time.time()
        try:
            return self.lib.public(self.lib.open(f))
        except media.MediaError:
            f.unlink(missing_ok=True)
            raise

    # ----- AI look of one clip -----
    def report(self, m):
        """What the AI found in a clip. Checked once in the background, then remembered on disk."""
        with self.lock:
            r = self.reports.get(m)
            if r is None:
                it, r = self.lib.items[m], {"state": "running", "share": 0, "text": "Checking the clip"}
                self.reports[m] = r
                f = it["dir"] / "report.json"

                def work():
                    _nice(8)
                    try:
                        try:
                            rep = json.loads(f.read_text())
                        except (OSError, ValueError):
                            rep = analyse.analyse(it["info"], tell=lambda a, b: r.update(share=a, text=b))
                            f.write_text(json.dumps(rep))
                        r.update(text="Checking your hardware")
                        upscaler.probe()
                        r.update(state="done", share=1, report=rep)
                    except Exception as e:                  # noqa: BLE001
                        r.update(state="error", error=str(e) or type(e).__name__)
                threading.Thread(target=work, daemon=True).start()
        return r

    def look(self, q):
        """One frame as JPEG, before or after enhancement. The settings come along with the request."""
        m = q["m"]
        r = self.report(m)
        with self.lock:
            e = self.looks.get(m)
            if e is None:
                e = self.looks[m] = Enhance(self.app)
                e.clip = {"info": self.lib.items[m]["info"]}
                while len(self.looks) > 3:
                    self.looks.popitem(last=False)
            self.looks.move_to_end(m)
        e.report = r.get("report")
        if q["kind"] != "before":
            if not e.report:
                return None
            s = json.loads(q["s"])
            if getattr(e, "asked", None) != q["s"]:
                e.plan(s)
                e.asked = q["s"]
        return e.frame(q)

    def plan(self, q):
        r = self.report(q["m"])
        if r["state"] != "done":
            return {"state": r["state"], "text": r.get("error") or r["text"], "share": r["share"]}
        s = q["s"]
        p = enhance.plan(r["report"], s.get("profile", "auto"), str(s.get("size", "4k")), s.get("model", "auto"), **{k: s.get(k) for k in ("detail", "clean", "light", "colour", "contrast", "vivid")})
        rep = r["report"]
        return {"state": "done", "settings": p, "seconds": enhance.estimate(p, float(q.get("frames", 0))), "summary": rep["summary"], "scenes": len(rep["scenes"]), "noise": rep["noise"], "detail": rep["detail"]}

    def load(self, p):
        """Open the files a project uses. One that has moved is looked for by name; a project is never saved over with clips missing."""
        if not p:
            return {"project": None}
        found, lost = {}, []
        for k, f in p.get("files", {}).items():
            g = Path(f)
            if not g.is_file() and k in p.get("marks", {}):
                g = self.lib.find(g.name, *p["marks"][k]) or g
            try:
                found[k] = self.lib.public(self.lib.open(g))
            except (OSError, media.MediaError):
                lost.append(Path(f).name)
        kept = self.store.keep(p) if lost else None
        # a file changed on disk opens under a new id; follow it
        for part in ("clips", "music", "bin"):
            p[part] = [({**c, "m": found[c["m"]]["id"]} if part != "bin" else found[c]["id"]) for c in p.get(part) or [] if (c["m"] if part != "bin" else c) in found]
        return {"project": p, "items": list(found.values()), "lost": lost, "kept": kept}

    # ----- requests -----
    def get(self, path, q):
        if path == "media":
            want = q.get("ids", "").split(",")
            return {"items": [self.lib.public(self.lib.items[k]) for k in want if k in self.lib.items]}, None
        if path == "last":
            return self.load(self.store.last()), None
        if path == "projects":
            return {"projects": self.store.list()}, None
        if path == "still":
            info = media.probe(self.app.files["r-" + q["r"]]) | {"kind": "video"} if q.get("r") else self.lib.items[q["m"]]["info"]
            return edit.still(info, float(q["t"]), int(q.get("w", 640)), bool(q.get("exact"))), "image/jpeg"
        if path == "look":
            try:
                d = self.look(q)
            except InterruptedError:
                d = None
            return (d, "image/jpeg") if d else ({"skipped": True}, None)
        if path == "renders":
            return self.renders.list(), None
        return None, None

    def post(self, path, q):
        if path == "find":           # files picked or dropped in the window: use the originals where they are
            out = []
            for f in q["files"]:
                p = self.lib.find(Path(f["name"]).name, int(f["size"]), float(f["mtime"]))
                try:
                    out.append(self.lib.public(self.lib.open(p)) if p else None)
                except media.MediaError as e:
                    out.append({"error": str(e)})
            return {"items": out}
        if path == "open":
            return self.lib.public(self.lib.open(q["path"]))
        if path == "save":
            if q.get("session") != self.app.session:
                raise ValueError("This project is open in another LOKIEDITZ window. Changes here are not saved any more.")
            p = {k: q.get(k) for k in ("name", "clips", "music", "bin", "canvas", "vmute", "amute", "size", "fps")}
            ids = {c["m"] for c in (p["clips"] or []) + (p["music"] or [])} | set(p["bin"] or [])
            p["files"], p["marks"] = {}, {}
            for k in ids:
                if k in self.lib.items:
                    f = p["files"][k] = self.lib.path(k)
                    try:
                        st = os.stat(f)
                        p["marks"][k] = [st.st_size, st.st_mtime_ns // 1_000_000]
                    except OSError:
                        pass
            self.store.save(p)
            return {"ok": True}
        if path == "project":
            return self.load(self.store.open(q["name"]))
        if path == "rename":
            return {"name": self.store.free(q["name"], q.get("was"))}
        if path == "forget":
            return self.store.forget(q["name"])
        if path == "check":
            clips, music = edit.clean(q["project"], self.lib)
            ok, why = edit.can_copy(clips, music, q["project"].get("canvas"), q.get("size", "auto"), q.get("fps") or None)
            wh, rate = edit.frame(clips, q["project"].get("canvas"), q.get("size", "auto"), q.get("fps") or None)
            return {"copy": ok, "why": why, "size": wh, "fps": float(rate), "seconds": sum(c["len"] for c in clips),
                    "cached": self.renders.cached(clips, wh, rate, q["project"].get("canvas") or {})}
        if path == "plan":
            return self.plan(q)
        if path == "render":
            return self.renders.add(q)
        if path == "rcancel":
            return self.renders.cancel(q.get("id"))
        if path == "export":
            self.export(q)
            return {"ok": True}
        return None

    # ----- export -----
    def export(self, q):
        app = self.app
        clips, music = edit.clean(q["project"], self.lib)
        codec = q.get("codec", "h264")
        if codec not in ("h264", "h265", "av1", "prores", "lossless", "copy"):
            raise ValueError("unknown format")
        ai = q.get("ai") or None
        if ai:                          # "enhance everything" is the same effect, put on every clip that has none of its own
            if ai not in enhance.PROFILES:
                raise ValueError("unknown enhancement")
            for c in clips:
                if c["info"]["kind"] == "image":
                    continue
                c["fx"] = c["fx"] or {"keys": None, "sound": "tape", "quality": "balanced", "engine": "flow", "ai": None}
                c["fx"]["ai"] = c["fx"]["ai"] or {"profile": ai}
        opt = dict(canvas=q["project"].get("canvas"), size=q.get("size", "auto"), fps=q.get("fps") or None, codec=codec,
                   crf=int(q.get("crf") or 16), bitrate=float(q["bitrate"]) if q.get("bitrate") else None)
        if codec == "copy":
            ok, why = edit.can_copy(clips, music, opt["canvas"], opt["size"], opt["fps"])
            if not ok:
                raise ValueError(f"instant copy is not possible because {why}")
        with app.lock:
            if app.job["state"] == "running":
                raise ValueError("an export is already running")
            name = re.sub(r"[^\w .()-]+", "", str(q.get("name") or "")).strip(" .") or time.strftime("LOKIEDITZ %Y-%m-%d %H.%M")
            ext = {"prores": ".mov", "lossless": ".mkv"}.get(codec, ".mp4")
            n, dst = 1, app.out / (name + ext)
            while dst.exists():
                n += 1
                dst = app.out / f"{name}_{n}{ext}"
            app.cancel.clear()
            app.job = {"state": "running", "done": 0, "total": 0, "spent": 0, "step": "Starting"}
        threading.Thread(target=self._run, args=(clips, music, dst, opt), daemon=True).start()

    def _run(self, clips, music, dst, opt):
        app, job = self.app, self.app.job
        _nice(5)

        def tell(a, b, c):
            job.update(done=a, total=b, spent=c)
        mine = False
        try:
            self.renders.turn(app.cancel, lambda: job.update(step="Finishing the render that is running"))
            mine = True
            r = edit.export(clips, music, dst, progress=tell, cancel=app.cancel, say=lambda x: job.update(step=x, done=0, total=0, spent=0), **opt)
            show = dst
            if opt["codec"] != "h264" or not self.lib.mp4 or min(r.get("size") or (0,)) > 1080:
                job.update(step="Making a preview", done=0, total=0)
                vid, snd, ext, kind = media.web_video(self.lib.mp4)
                show = app.tmp / f"edit-result{ext}"
                subprocess.run(media.FF + ["-v", "error", "-i", str(dst), "-map", "0:v:0", "-map", "0:a:0?", "-vf", "scale='if(gt(iw,ih),-2,min(720,iw))':'if(gt(iw,ih),min(720,ih),-2)'"] + vid + snd + kind + [str(show)], check=True)
            app.files["edit-result"] = show
            job.update(state="done", result=r, video=f"/media/edit-result?v={time.time_ns()}")
        except (render.Cancelled, InterruptedError):
            job.update(state="idle")
        except Exception as e:                              # noqa: BLE001  shown in the window
            system.log.exception("export failed")
            job.update(state="error", error=str(e) or type(e).__name__)
        finally:
            if mine:
                self.renders.done()

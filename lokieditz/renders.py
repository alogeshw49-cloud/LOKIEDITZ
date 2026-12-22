"""The render queue: effects rendered on their own, kept on disk, and shared with the final export.

One job is one effect of one clip: its speed, its AI enhance, or one shake region. Jobs run one after
another in the background. Everything a result depends on is part of its file name, so a changed setting
simply asks for another file, and going back to an old setting finds the old file again.
"""
import subprocess
import threading
import time
from pathlib import Path

from . import edit, media, render, system

VIEW = 1080            # sharper results also get a light copy, for playing in the window
WEIGHT = {"speed": 1.0, "check": .25, "ai": 6.0, "view": .5, "shake": 1.0}


class Renders:
    def __init__(self, app, lib, nice):
        self.app, self.lib, self.nice = app, lib, nice
        self.jobs, self.n = {}, 0
        self.lock = threading.Condition()
        self.engine = threading.Lock()      # renders and exports take turns, so no effect is ever made twice at once
        self.exporting = False
        self.thread = None
        self.infos = {}

    # ----- what is there already -----
    def _show(self, f):
        """Facts about a finished file, and the address the window plays it from."""
        st = f.stat()
        k = (f.name, st.st_size, st.st_mtime_ns)
        i = self.infos.get(f.name)
        if not i or i[0] != k[1]:
            i = self.infos[f.name] = (st.st_size, media.probe(f))
        i, key = i[1], f.stem
        self.app.files["r-" + key] = f
        v = self._view(f)
        r = {"key": key, "url": f"/media/r-{key}", "w": i["width"], "h": i["height"], "fps": float(i["fps"]), "seconds": i["duration"], "mb": round(st.st_size / 1e6, 1)}
        if v.exists():
            self.app.files[f"r-{key}-view"] = v
            r["url"] += "-view"
        return r

    def _view(self, f):
        return f.with_name(f.stem + (".view.mp4" if self.lib.mp4 else ".view.webm"))

    def _ready(self, f):
        """Finished, and in a form this window can play."""
        return f.exists() and (self.lib.mp4 or self._view(f).exists())

    def shake_size(self, wh):
        k = min(1, VIEW / min(wh))
        return round(wh[0] * k / 2) * 2, round(wh[1] * k / 2) * 2

    def _source(self, c, wh, rate):
        """The clip a shake is laid over: with its slow motion, and with its AI enhance if that has been rendered."""
        fx = c["fx"]
        if fx and fx["ai"] and not edit.steps(c, min(wh), rate)[-1][1].exists():
            c = {**c, "fx": {**fx, "ai": None} if fx["keys"] else None}
        return c

    def cached(self, clips, wh, rate, canvas):
        """Every finished render that still fits the timeline as it is now."""
        out = []
        for c in clips:
            r = {"id": c["id"], "speed": None, "ai": None, "shakes": {}}
            for kind, f in edit.steps(c, min(wh), rate):
                if self._ready(f):
                    edit.touch(f)
                    r[kind] = self._show(f)
            s = self._source(c, wh, rate)
            if not s["fx"] or edit.steps(s, min(wh), rate)[-1][1].exists():
                s = edit.placed(s, min(wh), rate)
                for g in c["shakes"]:
                    f, a, _ = edit.segment_file(s, g, self.shake_size(wh), rate, canvas)
                    if self._ready(f):
                        edit.touch(f)
                        r["shakes"][g["id"]] = {**self._show(f), "from": a / float(rate)}
            out.append(r)
        return out

    # ----- the queue -----
    def add(self, q):
        clips, _ = edit.clean(q["project"], self.lib)
        canvas = q["project"].get("canvas") or {}
        wh, rate = edit.frame(clips, canvas, q.get("size", "auto"), q.get("fps") or None)
        by, made = {c["id"]: c for c in clips}, []
        with self.lock:
            for it in q["items"]:
                c = by.get(it["clip"])
                if not c or it["what"] not in ("speed", "ai", "shake"):
                    raise ValueError("that clip is not on the timeline any more")
                g = next((g for g in c["shakes"] if g["id"] == it.get("region")), None)
                if (it["what"] == "shake" and not g) or (it["what"] == "speed" and not (c["fx"] and c["fx"]["keys"])) or (it["what"] == "ai" and not (c["fx"] and c["fx"]["ai"])):
                    raise ValueError("there is no such effect on this clip any more")
                if any(j["sig"] == it.get("sig") and j["state"] in ("queued", "running") for j in self.jobs.values()):
                    continue
                self.n += 1
                j = {"id": self.n, "sig": it.get("sig"), "clip": it["clip"], "what": it["what"], "region": it.get("region"), "name": it.get("name", ""),
                     "state": "queued", "share": 0.0, "step": "Waiting", "left": None, "stop": threading.Event(), "work": (c, g, wh, rate, canvas)}
                self.jobs[self.n] = j
                made.append(self.n)
            for k in list(self.jobs)[:-60]:
                if self.jobs[k]["state"] not in ("queued", "running"):
                    del self.jobs[k]
            if not self.thread:
                self.thread = threading.Thread(target=self._loop, daemon=True)
                self.thread.start()
            self.lock.notify_all()
        return {"ids": made}

    def cancel(self, k=None):
        with self.lock:
            for j in self.jobs.values():
                if (k is None or j["id"] == k) and j["state"] in ("queued", "running"):
                    j["stop"].set()
                    if j["state"] == "queued":
                        j.update(state="cancelled", step="Cancelled")
                    else:
                        j["step"] = "Stopping"
        return {"ok": True}

    def list(self):
        with self.lock:
            return {"jobs": [{k: v for k, v in j.items() if k not in ("stop", "work", "at")} for j in self.jobs.values()], "waiting": self.exporting}

    def _loop(self):
        self.nice(10)
        while True:
            with self.lock:
                while self.exporting or not (j := next((j for j in self.jobs.values() if j["state"] == "queued"), None)):
                    self.lock.wait()
                j.update(state="running", step="Starting")
            begun = time.time()
            try:
                with self.engine:
                    r = self._make(j)
                j.update(state="done", share=1.0, left=0, step="Done", result=r, took=round(time.time() - begun, 1))
            except (render.Cancelled, InterruptedError):
                j.update(state="cancelled", step="Cancelled")
            except Exception as e:                          # noqa: BLE001  shown in the window
                system.log.exception("render failed: %s", j["name"])
                j.update(state="error", step="Failed", error=str(e) or type(e).__name__)
            edit.tidy()

    def _make(self, j):
        c, g, wh, rate, canvas = j["work"]
        stop, short, begun = j["stop"], min(wh), time.time()
        if j["what"] == "speed":
            c = {**c, "fx": {**c["fx"], "ai": None}}
        elif j["what"] == "shake":
            c = self._source(c, wh, rate)
        # what is left to do, with a rough weight for each part; real speed takes over as it goes
        plan = []
        for kind, f in edit.steps(c, short, rate):
            if not f.exists():
                plan += ["check", "ai"] if kind == "ai" else [kind]
        view = (j["what"] == "ai" and short > VIEW) or not self.lib.mp4
        last = edit.steps(c, short, rate)[-1][1] if c["fx"] else None
        plan += ["shake"] if g else []
        plan += ["view"] if view and (g or not self._view(last).exists()) else []
        now = {"k": -1, "t": begun}
        total = sum(WEIGHT[p] for p in plan) or 1.0

        def say(x):
            now["k"] = min(now["k"] + 1, len(plan) - 1)
            now["t"] = time.time()
            j["step"] = x
            tell(0, 1)

        def tell(a, b, *_):
            if stop.is_set():
                return
            k, s = max(0, now["k"]), min(1.0, a / max(b, 1e-9))
            done, w = sum(WEIGHT[p] for p in plan[:k]), WEIGHT[plan[k]] if plan else 1.0
            j["share"] = max(j["share"], min(.995, (done + w * s) / total))
            spent = time.time() - now["t"]
            if s > .02 and spent > .4:
                rest = sum(WEIGHT[p] for p in plan[k + 1:])
                pace = (time.time() - begun) / max(1e-6, done + w * s)
                left = spent * (1 - s) / s + rest * pace
                j["left"] = round(left if j["left"] is None else j["left"] * .7 + left * .3, 1)

        def check():
            if stop.is_set():
                raise render.Cancelled()
        check()
        system.room(edit.ROOT)
        c = edit.effects([c], wh, rate, True, say, tell, stop)[0]
        check()
        if not g:
            f = Path(c["info"]["path"])
            if view:
                self._light(f, say, tell, stop)
            return self._show(f)
        f, a, b = edit.segment_file(c, g, self.shake_size(wh), rate, canvas)
        if not f.exists():
            say("Rendering the shake")
            edit.segment(c, a, b, self.shake_size(wh), rate, canvas, f, tell, stop)
        if view:
            self._light(f, say, tell, stop)
        return {**self._show(f), "from": a / float(rate)}

    def _light(self, f, say, tell, stop):
        """A copy the window can play and seek without effort. The sharp file is still what the export uses."""
        v = self._view(f)
        if v.exists():
            return
        say("Making it quick to play")
        i, part = media.probe(f), v.with_name(v.name + ".part")
        w, h = media.fit(i["width"], i["height"], VIEW)
        vid, snd, _, kind = media.web_video(self.lib.mp4, 1)
        dev, tail = media.VAAPI.get("h264_vaapi"), ["-c:a", "copy"] if self.lib.mp4 else snd
        out = tail + kind + [str(part)]
        tries = [["-i", str(f), "-map", "0:v:0", "-map", "0:a:0?", "-vf", f"scale={w}:{h}:flags=bilinear"] + vid]
        if self.lib.mp4 and dev and media.hardware_encoder() and media.hardware_decoder():
            tries.insert(0, ["-hwaccel", "vaapi", "-hwaccel_device", dev[1], "-hwaccel_output_format", "vaapi", "-i", str(f), "-map", "0:v:0", "-map", "0:a:0?",
                             "-vf", f"scale_vaapi=w={w}:h={h}:format=nv12", "-c:v", "h264_vaapi", "-rc_mode", "CQP", "-qp", "20", "-g", "12", "-bf", "0"])
        try:
            for a in tries:
                p = subprocess.Popen(media.FF + ["-v", "error", "-progress", "pipe:1"] + a + out, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                for line in p.stdout:
                    if stop.is_set():
                        p.kill()
                    elif line.startswith("out_time_us=") and line[12:].strip().isdigit():
                        tell(int(line[12:]) / 1e6, i["duration"])
                if p.wait() == 0:
                    part.replace(v)
                    return
                if stop.is_set():
                    raise render.Cancelled()
        finally:
            part.unlink(missing_ok=True)

    # ----- a turn for the export -----
    def turn(self, cancel, wait):
        """The export goes next: the render that is running is finished first, because the export will want it."""
        with self.lock:
            self.exporting = True
        while not self.engine.acquire(timeout=.2):
            wait()
            if cancel.is_set():
                self.done(False)
                raise render.Cancelled()

    def done(self, had=True):
        if had:
            self.engine.release()
        with self.lock:
            self.exporting = False
            self.lock.notify_all()

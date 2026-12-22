"""The real window in a real browser: import, edit, effects, compare, export, crash and reopen. Needs playwright and Chrome (or LOKIEDITZ_TEST_BROWSER=firefox)."""
import base64
import json
import os
import re
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest
from conftest import HOME, ROOT, number, read

pw = pytest.importorskip("playwright.sync_api")
APP = os.environ.get("LOKIEDITZ_APP", "").split() or [sys.executable, "-m", "lokieditz"]       # or an installed package
ENV = {**os.environ, "HOME": str(HOME), "PYTHONUNBUFFERED": "1"}


def start(*more):
    p = subprocess.Popen([*APP, "gui", *more, "--no-browser"], cwd=ROOT, env=ENV, stdout=subprocess.PIPE, text=True)
    return p, re.search(r"http\S+", p.stdout.readline())[0]


@pytest.fixture(scope="module")
def page():
    with pw.sync_playwright() as w:
        if os.environ.get("LOKIEDITZ_TEST_BROWSER") == "firefox":
            b = w.firefox.launch()
        else:
            b = w.chromium.launch(channel=os.environ.get("LOKIEDITZ_TEST_CHANNEL", "chrome"), args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        g = b.new_context(viewport={"width": 1400, "height": 900}).new_page()
        g.errors = []
        g.on("pageerror", lambda e: g.errors.append(str(e)))
        g.set_default_timeout(60000)
        yield g
        b.close()


def shot(g):
    u = g.evaluate("(lookNow(1280),$('#gl').toDataURL('image/png'))")
    return cv2.imdecode(np.frombuffer(base64.b64decode(u.split(",")[1]), np.uint8), 1)


def settle(g):
    g.wait_for_function("V.concat(vs,vb).every(v=>!v.seeking&&v.goal==null)&&shownAt&&shownAt.frame==fr()")
    g.wait_for_timeout(60)


def test_everything(page, media_dir):
    g, ev = page, page.evaluate
    p, url = start()
    try:
        g.goto(url)
        g.wait_for_function("window.up")
        g.set_input_files("#file", [str(media_dir / "a.mp4"), str(media_dir / "b 60.mp4"), str(media_dir / "tall.mov")])
        g.wait_for_function("P.clips.length==3&&P.clips.every(c=>M[c.m].url)&&plan")
        ev("()=>{P.clips[0].b=2;P.clips[1].b=1;commit();addFx(P.clips[0],'rgb-glitch',[.5,1.2]);P.clips[0].regions[0].strength=.05;commit()}")
        g.wait_for_timeout(800)
        # a second start does not open a second editor
        q = subprocess.run([*APP, "gui", "--no-browser"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=60)
        assert "already open" in q.stdout
        # Render, with progress
        g.click("#tabs button:nth-child(3)")
        g.click(".rb button.go")
        g.wait_for_function("RD[sShake(P.clips[0],P.clips[0].regions[0])]")
        # slow motion on the second clip
        ev("()=>{const c=P.clips[1];sel=c.id;rg=null;tab='speed';constant(c,.5);commit()}")
        g.wait_for_timeout(600)
        ev("render([[P.clips[1],'speed']])")
        g.wait_for_function("RD[sSpeed(P.clips[1])]")
        # export, then every frame looked at in the window is the frame in the file
        g.click("#export")
        g.click("#xgo")
        g.wait_for_function("busy")
        g.wait_for_function("!busy", timeout=180000)
        r = ev("api('/api/job')")["result"]
        ev("$('#xd').close()")
        f = read(r["output"])
        s = [round(x * r["fps"]) for x in ev("starts()")]
        wrong = []
        for k in [0, 7, 20, 40, s[1] - 1, s[1], s[1] + 9, s[2] - 1]:
            ev(f"seek({k}/fps())")
            settle(g)
            a, b = number(cv2.resize(shot(g), (640, 360))), number(cv2.resize(f[k], (640, 360)))
            if a != b:
                wrong.append((k, a, b))
        assert not wrong
        # Before / After stays open and where it is while playing
        ev("compare(true);cutX=.3;place();seek(.2);play()")
        g.wait_for_timeout(700)
        assert ev("[playing,cmpOn,cutX,!$('#bar1').hidden]") == [True, True, .3, True]
        ev("pause()")
        # a name, then a crash without warning
        g.keyboard.press("Control+s")
        g.fill("#pname", "My first film")
        g.click("#psave")
        g.wait_for_function("P.name=='My first film'&&!dirty")
        ev("addFx(P.clips[2],'impact',[.1,1]);0")
        g.wait_for_function("!dirty")
        p.send_signal(signal.SIGKILL)
        p.wait()
        p, url = start()
        g.goto(url)
        g.wait_for_function("window.up&&plan")
        assert ev("[P.name,P.clips.length,P.clips[2].regions.length]") == ["My first film", 3, 1]
        assert ev("!!srcRes(P.clips[1])")                              # the render was kept too
        # new project, and back
        ev("projects()")
        g.click("#b-new")
        g.wait_for_function("!P.clips.length&&!$('#pd').open")
        ev("projects()")
        g.click("#plist button")
        g.wait_for_function("P.clips.length==3&&P.name=='My first film'")
        # a file that went missing: nothing of the project is lost
        g.wait_for_timeout(900)
        os.rename(media_dir / "tall.mov", HOME / "elsewhere.mov")
        g.reload()
        g.wait_for_function("window.up")
        assert ev("P.clips.length") == 2
        kept = json.loads((HOME / "data/lokieditz/projects/saved/My first film (files missing).json").read_text())
        assert len(kept["clips"]) == 3
        os.rename(HOME / "elsewhere.mov", media_dir / "tall.mov")
        # another window takes over; the old one may not save any more
        w2 = g.context.new_page()
        w2.goto(url)
        w2.wait_for_function("window.up")
        ev("save()")
        g.wait_for_function("stopSave")
        w2.close()
        assert not g.errors
        # nobody without the key gets in
        import urllib.error
        import urllib.request
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url.split("?")[0] + "api/cut/last")
    finally:
        p.terminate()
        t = time.time()
        p.wait(20)
        assert time.time() - t < 15

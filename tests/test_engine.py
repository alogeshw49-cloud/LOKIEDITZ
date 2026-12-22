import json
import subprocess
import sys
import threading

import numpy as np
import pytest
from conftest import ROOT, make, number, read

from lokieditz import edit, flow, library, media, projects, shake, system, upkeep


@pytest.fixture(scope="module")
def lib():
    return library.Library({})


def clip(lib, f, a, b, **k):
    return {"id": f"{f.name}{a}", "m": lib.open(f)["id"], "a": a, "b": b, **k}


def test_cuts_are_exact_and_sound_stays_in_step(lib, media_dir, tmp_path):
    p = {"clips": [clip(lib, media_dir / "a.mp4", 1, 2), clip(lib, media_dir / "b 60.mp4", .5, 1.5), clip(lib, media_dir / "a.mp4", 3, 4)], "music": []}
    c, m = edit.clean(p, lib)
    r = edit.export(c, m, tmp_path / "o.mp4")
    n = [number(i) for i in read(tmp_path / "o.mp4")]
    assert r["frames"] == len(n) == 90
    assert n[:30] == list(range(30, 60)) and n[60:] == list(range(90, 120))
    assert n[30:60] == list(range(1054, 1114, 2))
    s = np.abs(media.load_audio(tmp_path / "o.mp4", 0, 3)[:, 0]) > .2
    on = np.flatnonzero(s & ~np.concatenate([[False], s[:-1]]))
    on = on[np.concatenate([[True], np.diff(on) > 4800])] / 48000
    assert np.abs(on[0]) < .03 and np.abs(on[-1] - 2) < .03


def test_slow_motion_shake_canvas_and_image(lib, media_dir, tmp_path):
    p = {"clips": [clip(lib, media_dir / "a.mp4", 0, 1, speed={"keys": [[0, .5], [5, .5]], "sound": "tape", "quality": "balanced"},
                        regions=[{"id": "r", "style": "impact", "strength": 1, "speed": 1, "t0": .2, "t1": .8, "origin": .2, "hits": [[0, 1]]}]),
                   clip(lib, media_dir / "photo.png", 0, 1)], "music": [], "canvas": {"shape": "1:1", "bg": "blur"}}
    c, m = edit.clean(p, lib)
    r = edit.export(c, m, tmp_path / "o.mp4", p["canvas"], "480")
    assert r["frames"] == 90 and tuple(r["size"]) == (480, 480)
    end = read(tmp_path / "o.mp4")[-1][200:280, 200:280].mean((0, 1))
    assert np.abs(end - (32, 96, 160)).max() < 4


@pytest.mark.parametrize("style", sorted(shake.STYLES))
def test_every_shake_moves_the_picture(style):
    s = shake.Shaker(style, [(0, 1)], 30, 30, (320, 180), window=(0, 1, 0), strength=1, speed=1)
    assert s.busy.any()


def test_enhance_makes_it_larger(lib, media_dir, tmp_path):
    c, m = edit.clean({"clips": [clip(lib, media_dir / "a.mp4", 0, .2, ai={"profile": "fast"})], "music": []}, lib)
    assert tuple(edit.export(c, m, tmp_path / "o.mp4", None, "1080")["size"]) == (1920, 1080)


def test_all_fast_libraries_agree():
    import platform
    if platform.machine() != "x86_64":
        pytest.skip("x86 only")
    code = "import sys,ctypes,hashlib,numpy as np;from lokieditz import flow;flow._native=lambda:ctypes.CDLL(sys.argv[1]);r=np.random.RandomState(1);" \
           "a=flow.Picture(r.randint(16,235,320*180*3//2,dtype=np.uint8),320,180);b=flow.Picture(np.roll(a.buf,2),320,180);" \
           "print(flow.FlowEngine('balanced').pair(a,b).at(.5).buf[::97].tolist())"
    have = open("/proc/cpuinfo").read()
    outs = [json.loads(subprocess.run([sys.executable, "-c", code, str(ROOT / f"lokieditz/libfast-{k}.so")], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
            for k, f in (("any", ""), ("sse4", "sse4_1"), ("avx2", "avx2")) if f in have]
    for o in outs[1:]:
        assert np.abs(np.array(o) - outs[0]).mean() < 1.5


def test_projects_survive_damage(tmp_path):
    s = projects.Projects(tmp_path)
    s.save({"clips": [1], "name": "A/b: ü"})
    s.when = 0
    s.save({"clips": [1, 2], "name": "A/b: ü"})
    assert s.list()[0]["clips"] == 2 and "/" not in s.list()[0]["name"]
    (tmp_path / "last.json").write_text('{"clips": [1, 2')          # cut off half way, as after a power cut
    assert s.last()["clips"] == [1]
    with pytest.raises(ValueError):
        s.open("../../etc/passwd")
    with pytest.raises(ValueError):
        s.free("A b: ü")
    s.forget("A/b: ü")
    assert not s.list() and list((tmp_path / "backups").glob("*.json"))


def test_originals_are_safe_and_a_full_disk_is_explained(lib, media_dir, monkeypatch):
    c, m = edit.clean({"clips": [clip(lib, media_dir / "a.mp4", 0, 1)], "music": []}, lib)
    before = (media_dir / "a.mp4").read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        edit.export(c, m, media_dir / "a.mp4")
    monkeypatch.setattr(system.shutil, "disk_usage", lambda d: type("U", (), {"free": 1e6})())
    with pytest.raises(ValueError, match="almost full"):
        edit.export(c, m, media_dir / "x.mp4")
    assert (media_dir / "a.mp4").read_bytes() == before
    assert "disk is full" in media.why([b"av_interleaved_write_frame(): No space left on device"])


def test_broken_files_give_a_clear_error(lib, tmp_path):
    f = tmp_path / "broken.mp4"
    f.write_bytes(b"not a video" * 100)
    with pytest.raises(media.MediaError, match="not a video"):
        lib.open(f)
    with pytest.raises(OSError):
        lib.open(tmp_path / "gone.mp4")


def test_vp8_copies_for_browsers_without_h264(media_dir):
    lb = library.Library({})
    lb.mp4 = False
    it = lb.open(make(media_dir / "vp8.mp4", 30, 30, (320, 180), 5))
    for _ in range(200):
        if it["proxy"]:
            break
        threading.Event().wait(.1)
    assert it["proxy"].endswith(".webm") and not it["native"]


def test_update_only_keeps_what_matches_its_checksum(tmp_path, monkeypatch):
    import hashlib
    import http.server
    good = b"#!/bin/sh\necho new\n"
    files = {"X-9.0.0-x86_64.AppImage": good, "X-9.0.0-aarch64.AppImage": good}
    sums = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items())

    class H(http.server.BaseHTTPRequestHandler):
        bad = False

        def do_GET(self):
            n = self.path[1:]
            d = json.dumps({"tag_name": "v9.0.0", "assets": [{"name": k, "browser_download_url": f"http://127.0.0.1:{s.server_port}/{k}"} for k in [*files, "SHA256SUMS"]]}).encode() \
                if n == "latest" else sums.encode() if n == "SHA256SUMS" else files[n] + (b"tampered" if H.bad else b"")
            self.send_response(200)
            self.send_header("Content-Length", str(len(d)))
            self.end_headers()
            self.wfile.write(d)

        def log_message(self, *a):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    app = tmp_path / "LOKIEDITZ.AppImage"
    app.write_text("old")
    monkeypatch.setenv("APPIMAGE", str(app))
    monkeypatch.setenv("LOKIEDITZ_RELEASES", f"http://127.0.0.1:{s.server_port}/latest")
    H.bad = True
    assert upkeep.main(["update"]) == 1 and app.read_text() == "old"
    H.bad = False
    assert upkeep.main(["update"]) == 0 and app.read_bytes() == good
    assert [x.name for x in tmp_path.iterdir()] == [app.name]
    s.shutdown()


def test_memory_stays_flat(lib, media_dir, tmp_path):
    c, m = edit.clean({"clips": [clip(lib, media_dir / "a.mp4", 0, 2)], "music": []}, lib)

    def rss():
        return int(next(x for x in open("/proc/self/status") if x.startswith("VmRSS")).split()[1]) / 1024
    for _ in range(3):
        edit.export(c, m, tmp_path / "o.mp4")
    first = rss()
    for _ in range(12):
        edit.export(c, m, tmp_path / "o.mp4")
    assert rss() - first < 40
    assert flow.lib()

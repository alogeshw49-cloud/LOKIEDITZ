#!/usr/bin/env python3
"""LOKIEDITZ: video editor with slow motion, camera shake and offline 4K enhancement.

  lokieditz                                   open the app
  lokieditz clip.mp4 --preset hero            render with a preset
  lokieditz clip.mp4 --speed 0.1              ten times slower
  lokieditz clip.mp4 --curve "0:2, 1.5:0.1, 100%:2"
  lokieditz clip.mp4 --preset hero --shake s-shake      camera shake on the speed changes
  lokieditz join a.mp4@1-4 b.mp4 --music song.mp3 -o out.mp4
  lokieditz enhance clip.mp4                            make it 4K (enhance -h for options)
  lokieditz presets | shakes | doctor [--report] | update | uninstall | version
"""
import argparse
import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lokieditz import system  # noqa: E402,F401  first: it finds the C++ library where a system has none

try:
    import cv2                                          # noqa: F401
    import numpy                                        # noqa: F401
except ImportError as e:
    sys.exit(f"Missing Python package: {e.name}. Run install.sh again.")

from lokieditz import __version__, curves, flow, media, render, shake  # noqa: E402


def seconds(text):
    """'90', '1:30' or '0:01:30.5' -> seconds"""
    v = 0.0
    try:
        for p in str(text).split(":"):
            v = v * 60 + float(p)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a time. Use seconds or 1:30")
    return v


def positive(text):
    try:
        v = float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        v = 0
    if v <= 0:
        raise argparse.ArgumentTypeError(f"'{text}' must be a number above 0")
    return v


def parser():
    p = argparse.ArgumentParser(prog="lokieditz", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips", nargs="*", help="video files, or: gui, presets, shakes, doctor")
    g = p.add_argument_group("speed (pick one)")
    g.add_argument("--preset", choices=list(curves.PRESETS), metavar="NAME", help="see 'presets' for the list")
    g.add_argument("--speed", type=positive, help="one constant speed, e.g. 0.1 = 10x slower")
    g.add_argument("--curve", help="time:speed points, e.g. '0:2, 1.5:0.1, 100%%:2'")
    g = p.add_argument_group("shape a preset")
    g.add_argument("--slow", type=positive, default=0.2, help="slowest speed (default 0.2 = 5x slower)")
    g.add_argument("--fast", type=positive, default=2.5, help="fastest speed (default 2.5)")
    g.add_argument("--at", default="auto", help="the big moment, in clip time, or 'auto' to find the most movement (default)")
    g.add_argument("--hold", type=positive, help="seconds of source to keep slow")
    g.add_argument("--ramp", type=positive, help="seconds of source for each speed change")
    g.add_argument("--beats", type=int, default=4, help="repeats for pulse and breathe")
    g = p.add_argument_group("camera shake")
    g.add_argument("--shake", choices=list(shake.STYLES), metavar="NAME", help="see 'shakes' for the list")
    g.add_argument("--shake-strength", type=positive, default=1.0, help="0.5 = gentle, 2 = wild (default 1)")
    g.add_argument("--shake-speed", type=positive, default=1.0, help="how fast it moves (default 1)")
    g.add_argument("--shake-at", default="auto", help="auto = where the speed changes (default); clip times like '1.2,3'; or bpm:120")
    g = p.add_argument_group("clip")
    g.add_argument("--start", type=seconds, default=0.0)
    g.add_argument("--end", type=seconds)
    g = p.add_argument_group("quality")
    g.add_argument("--engine", choices=["auto", "ai", "flow"], default="auto", help="auto = optical flow, or AI for best quality on a good GPU")
    g.add_argument("--quality", choices=["fast", "balanced", "best"], default="balanced")
    g.add_argument("--fps", type=positive, help="output frame rate (default: like the source, 24 to 60)")
    g.add_argument("--height", type=int, help="shorter side in pixels, e.g. 1080 (never upscales)")
    g.add_argument("--blur", type=float, default=0.5, help="motion blur in fast parts, 0 = off, 0.5 = film-like")
    g.add_argument("--sharpen", type=float, default=0.0, help="0 to 1")
    g.add_argument("--deflicker", action="store_true", help="even out flickering lights")
    g = p.add_argument_group("output")
    g.add_argument("-o", "--output", help="file, or folder when there are several clips")
    g.add_argument("--audio", choices=["tape", "stretch", "mute"], default="tape", help="tape = pitch drops as it slows, stretch = pitch kept")
    g.add_argument("--codec", choices=["h264", "h265", "prores"], default="h264")
    g.add_argument("--crf", type=int, default=16, help="lower = better and bigger (default 16)")
    g.add_argument("--cpu-encode", action="store_true", help="do not use the graphics chip to write the video")
    p.add_argument("--report", action="store_true", help=argparse.SUPPRESS)
    g.add_argument("--draft", action="store_true", help="quick 480p test")
    g.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    g.add_argument("--json", action="store_true", help="machine-readable result")
    g.add_argument("--no-browser", action="store_true", help=argparse.SUPPRESS)
    return p


def shake_times(text):
    if text == "auto":
        return text
    if text.startswith("bpm:"):
        return {"bpm": positive(text[4:])}
    return [seconds(x) for x in text.split(",") if x.strip()]


def bar(done, total, spent):
    left = spent / done * (total - done)
    n = int(28 * done / total)
    sys.stderr.write(f"\r  {'█' * n}{'░' * (28 - n)} {done}/{total}  {done / max(spent, 1e-6):.1f} fps  {int(left // 60)}:{int(left % 60):02d} left ")
    sys.stderr.flush()


def one(path, a, many):
    info = media.probe(path)
    dur = min(a.end or 1e12, info["duration"]) - a.start
    if dur <= 0:
        raise ValueError("the start and end leave nothing to render")
    focus, label = None, a.preset
    if a.curve:
        keys, label = curves.parse(a.curve, dur), "ramp"
    elif a.speed:
        keys, label = [(0, a.speed), (dur, a.speed)], f"{a.speed:g}x"
    else:
        label = a.preset or "hero"
        if curves.PRESETS[label][2]:
            focus = media.find_focus(info, a.start, dur, a.hold, a.ramp) if a.at == "auto" else seconds(a.at) - a.start
        keys = curves.preset(label, dur, a.slow, a.fast, focus, a.hold, a.ramp, a.beats)
    shk = None
    if a.shake:
        at = shake_times(a.shake_at)
        shk = {"style": a.shake, "strength": a.shake_strength, "speed": a.shake_speed,
               "at": [t - a.start for t in at] if isinstance(at, list) else at, "focus": focus}
        if at == "auto" and focus is None and not shake.auto_hits(curves.TimeMap(keys, dur).keys):
            shk["focus"] = media.find_focus(info, a.start, dur)
        label += "_" + a.shake
    ext = ".mov" if a.codec == "prores" else ".mp4"
    src = Path(path)
    if a.output and not many and not Path(a.output).is_dir():
        out = Path(a.output)
        if not out.suffix:
            out = out.with_suffix(ext)
    else:
        out = (Path(a.output) if a.output else src.parent) / f"{src.stem}_{label}{ext}"
    tm = curves.TimeMap(keys, dur)
    plan = {"input": str(src), "size": [info["width"], info["height"]], "source_fps": round(float(info["fps"]), 3),
            "source_seconds": round(dur, 3), "output_seconds": round(tm.out_dur, 3),
            "focus": None if focus is None else round(focus + a.start, 3),
            "curve": ", ".join(f"{t:.2f}:{s:.3g}" for t, s in tm.keys), "output": str(out)}
    if shk:
        plan["shake"] = a.shake
        plan["shake_hits"] = [round(t, 2) for t, _ in render.shake_hits(shk, tm)]
    if not a.json:
        print(f"{src.name}: {info['width']}x{info['height']} {float(info['fps']):.4g} fps, {dur:.2f}s -> {tm.out_dur:.2f}s  [{label}]")
        if focus is not None:
            print(f"  big moment at {focus + a.start:.2f}s")
    if a.dry_run:
        if not a.json:
            print("  curve:", plan["curve"])
        if shk:
            print("  shake hits at:", ", ".join(f"{t}s" for t in plan["shake_hits"]) or "all through", "of the finished video")
        return plan
    height = min(a.height or 480, 480) if a.draft else a.height
    r = render.render(info, out, keys, a.start, dur, a.fps, height, a.engine, "fast" if a.draft else a.quality, a.blur, a.audio,
                      a.codec, 23 if a.draft else a.crf, a.sharpen, a.deflicker, a.draft, not a.cpu_encode, shk,
                      None if a.json or not sys.stderr.isatty() else bar)
    if not a.json:
        if sys.stderr.isatty():
            sys.stderr.write("\n")
        print(f"  saved {r['output']}  ({r['frames']} frames at {r['fps']:.4g} fps, {r['engine']} engine, {r['took_seconds']:.0f}s)")
    return {**plan, **r}


def doctor(report=False):
    """What works on this computer, and what to install where something does not."""
    import platform
    good = True
    name, _ = system.distro()
    total, free = system.memory()
    r = system.release()
    print(f"LOKIEDITZ {__version__} ({r['kind']}) on {name}, {platform.machine()}, Python {platform.python_version()}")
    print(f"ok  processor: {system.cores()} cores, fast engine {Path(flow.lib()._name).name}")
    print(f"{'ok ' if total > 3.5 else '-- '} memory: {total:.1f} GB, {free:.1f} GB free" + ("" if total > 3.5 else ". Edit in 1080p or lower; 4K needs more"))
    disk = shutil.disk_usage(Path.home()).free / 1e9
    print(f"{'ok ' if disk > 3 else '-- '} disk: {disk:.0f} GB free in your home folder")
    for tool in (system.FFMPEG, system.FFPROBE):
        try:
            v = subprocess.run([tool, "-version"], capture_output=True, text=True, timeout=20).stdout.split("\n")[0].split(" Copyright")[0]
        except (OSError, subprocess.TimeoutExpired):
            v = ""
        good &= bool(v)
        print(f"{'ok ' if v else 'NO '} {Path(tool).name}: {(v + ' (' + tool + ')') if v else 'missing. ' + system.how_to_install(apt='ffmpeg', dnf='ffmpeg-free', pacman='ffmpeg', zypper='ffmpeg')}")
    if not good:
        return 1
    print(f"ok  opencv {cv2.__version__}, numpy {numpy.__version__}")
    try:
        enc = media.codec_args("h264", 16)[0]
        print(f"ok  encoder: {enc}" + (" (graphics chip)" if enc.endswith(("_vaapi", "_nvenc")) else " (processor)"))
    except media.MediaError as e:
        good = False
        print(f"NO  encoder: {e}")
        enc = ""
    print("ok  decoder: " + ("graphics chip" if media.hardware_decoder() else "processor"))
    if not media.DEVICES and list(Path("/dev/dri").glob("renderD*")):
        print("--  your user may not use the graphics chip. Run: sudo usermod -aG render,video $USER, then log out and in")
    elif enc.startswith("lib") and media.DEVICES:
        print("--  tip: a video driver may let the graphics chip write videos, which is quicker: " +
              system.how_to_install(apt="va-driver-all", dnf="mesa-va-drivers intel-media-driver", pacman="libva-mesa-driver intel-media-driver", zypper="Mesa-libva"))
    i = flow.probe_ai(refresh=True)
    if not i["installed"]:
        print("--  slow-motion AI: not installed. Optical flow does the work without it")
    elif i["gpu"] is None:
        print("--  slow-motion AI: installed, no fast enough graphics chip. Optical flow is used unless you choose AI")
    else:
        print(f"ok  slow-motion AI: GPU {i['gpu']}, about {1 / i['sec_720p']:.0f} frames/s at 720p")
    from lokieditz import cli_enhance
    cli_enhance.doctor()
    ways = system.windows("x")
    print(f"ok  window: opens in {ways[0][0]}" if ways else "NO  window: no browser found. " + system.how_to_install(apt="firefox", dnf="chromium", pacman="chromium", zypper="chromium"))
    good &= bool(ways)
    if report:
        print(f"\nLog, newest last ({system.LOG}):")
        try:
            print("\n".join(system.LOG.read_text(errors="replace").splitlines()[-60:]).replace(str(Path.home()), "~"))
        except OSError:
            print("(empty)")
    print(f"\n{'Everything needed is here.' if good else 'Something is missing, see NO above.'}")
    return 0 if good else 1


def join(argv):
    """Cut and join from the command line."""
    import re
    from lokieditz import edit, library
    p = argparse.ArgumentParser(prog="lokieditz join", description="Join clips. Add @start-end to use part of one: a.mp4@1.5-4 b.mp4@0:10-")
    p.add_argument("clips", nargs="+")
    p.add_argument("--music", help="sound file under the whole video; @start-end works here too")
    p.add_argument("--music-volume", type=float, default=0.6)
    p.add_argument("--clip-volume", type=float, default=1.0)
    p.add_argument("--fade", type=float, default=1.0, help="music fade in and out, seconds")
    p.add_argument("--shape", choices=list(edit.SHAPES), default="auto")
    p.add_argument("--size", choices=["auto", *edit.SIZES], default="auto")
    p.add_argument("--fill", action="store_true", help="crop to fill the shape instead of adding bars")
    p.add_argument("--background", choices=["black", "blur"], default="black", help="what fills the bars")
    p.add_argument("--fps", type=positive)
    p.add_argument("--codec", choices=["h264", "h265", "av1", "prores", "lossless", "copy"], default="h264", help="copy = instant, no re-encoding")
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("-o", "--output", required=True)
    a = p.parse_args(argv)

    def part(text):
        m = re.match(r"(.+)@([\d:.]*)-([\d:.]*)$", text)
        path, s, e = (m[1], m[2], m[3]) if m else (text, "", "")
        i = library._probe(path)
        s, e = seconds(s) if s else 0.0, seconds(e) if e else i["duration"]
        if not 0 <= s < e:
            raise ValueError(f"nothing to use in {text}")
        return i, s, min(e, i["duration"])
    try:
        clips = []
        for c in a.clips:
            i, s, e = part(c)
            if i["kind"] == "audio":
                raise ValueError(f"{c} has no video. Use --music for sound.")
            clips.append({"info": i, "a": s, "b": e, "len": e - s, "v": a.clip_volume, "fx": None, "place": {"fill": a.fill, "z": 1, "x": 0, "y": 0}})
        total, music = sum(c["b"] - c["a"] for c in clips), []
        if a.music:
            i, s, e = part(a.music)
            music = [{"info": i, "at": 0.0, "a": s, "b": min(e, s + total), "v": a.music_volume, "fi": a.fade, "fo": a.fade}]
        r = edit.export(clips, music, a.output, {"shape": a.shape, "bg": a.background}, a.size, a.fps, a.codec, a.crf, progress=bar if sys.stderr.isatty() else None)
    except (RuntimeError, ValueError, OSError, argparse.ArgumentTypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"saved {r['output']}  ({r['seconds']}s of video in {r['took_seconds']}s, {r['encoder']})")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "join":
        return join(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "enhance":
        from lokieditz import cli_enhance
        return cli_enhance.main(sys.argv[2:])
    p = parser()
    a = p.parse_args()
    first = a.clips[0] if a.clips else "gui"
    if first == "presets":
        for k, (_, d, _f) in curves.PRESETS.items():
            print(f"{k:16}{d}")
        return 0
    if first == "shakes":
        for k, v in shake.STYLES.items():
            print(f"{k:16}{v['about']}")
        return 0
    if first == "doctor":
        return doctor(a.report)
    if first == "gui":
        from lokieditz import gui
        return gui.main(a.clips[1] if len(a.clips) > 1 else None, not a.no_browser)
    if sum(x is not None for x in (a.preset, a.speed, a.curve)) > 1:
        p.error("pick only one of --preset, --speed, --curve")
    if a.at != "auto":
        try:
            seconds(a.at)
        except argparse.ArgumentTypeError as e:
            p.error(str(e))
    try:
        shake_times(a.shake_at)
    except argparse.ArgumentTypeError as e:
        p.error(str(e))
    res, bad = [], 0
    for c in a.clips:
        try:
            res.append(one(c, a, len(a.clips) > 1))
        except (media.MediaError, ValueError, RuntimeError, OSError) as e:
            bad += 1
            res.append({"input": c, "error": str(e)})
            print(f"error: {c}: {e}", file=sys.stderr)
    if a.json:
        print(json.dumps(res if len(res) > 1 else res[0], indent=1))
    return 1 if bad else 0


def run():
    system.start_log()
    try:
        return main()
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(run())

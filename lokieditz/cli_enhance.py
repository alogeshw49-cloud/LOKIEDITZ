"""lokieditz enhance: 4K enhancement from the command line."""
import argparse
import json
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

from . import analyse, enhance, media, system, upscaler


def parser():
    p = argparse.ArgumentParser(prog="lokieditz enhance", description="Make clips 4K: AI detail, light, colour, noise. Fully offline.")
    p.add_argument("clips", nargs="+", help="video files")
    p.add_argument("--profile", choices=list(enhance.PROFILES), default="auto", metavar="NAME", help="; ".join(f"{k}: {v['about']}" for k, v in enhance.PROFILES.items()))
    p.add_argument("--size", default="4k", help="4k (default), 1440p, 1080p, or the shorter side in pixels")
    p.add_argument("--model", choices=["auto", "lite", "general", "off"], default="auto", help="lite = small and quick, general = Real-ESRGAN, big and best")
    for k, h in (("detail", "strength of recovered detail, 1 = normal"), ("clean", "noise cleaning 0-1"), ("light", "exposure correction 0-1"),
                 ("colour", "white balance correction 0-1"), ("contrast", "0-0.8"), ("vivid", "0-0.3")):
        p.add_argument(f"--{k}", type=float, help=h)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float)
    p.add_argument("--fps", type=float, help="output frame rate (default: same as the clip)")
    p.add_argument("--codec", choices=["auto", "h264", "h265", "av1", "lossless"], default="auto")
    p.add_argument("--crf", type=int, default=18, help="quality: lower = better and bigger")
    p.add_argument("--bitrate", type=float, help="kbit/s, instead of --crf")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--cpu-encode", action="store_true")
    p.add_argument("-o", "--output")
    p.add_argument("--analyse", action="store_true", help="print the report and the chosen settings, then stop")
    p.add_argument("--benchmark", action="store_true", help="shrink the clip, restore it, and score the result against the original")
    p.add_argument("--json", action="store_true")
    return p


def score(a, b):
    """PSNR, SSIM and, when this ffmpeg has it, VMAF of a against b."""
    vmaf = "libvmaf" in subprocess.run([system.FFMPEG, "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    g = "[0:v]split=3[a][b][c];[1:v]split=3[d][e][f];[a][d]psnr;[b][e]ssim;[c][f]" + ("libvmaf" if vmaf else "ssim")
    e = subprocess.run([system.FFMPEG, "-i", str(a), "-i", str(b), "-lavfi", g, "-f", "null", "-"], capture_output=True, text=True).stderr

    def last(q):
        m = re.findall(q, e)
        return float(m[-1]) if m else None
    return {"psnr": last(r"PSNR y:([0-9.]+)"), "ssim": last(r"SSIM Y:([0-9.]+)"), "vmaf": last(r"VMAF score: ([0-9.]+)")}


def benchmark(path, a):
    """Truth test: halve the clip, compress it, bring it back, compare with the original."""
    info = media.probe(path)
    dur = min(a.duration or 2.0, info["duration"] - a.start)
    w, h = (x // 4 * 4 for x in media.fit(info["width"], info["height"], 1080))
    rows = []
    with tempfile.TemporaryDirectory() as d:
        ref, low, plain = (f"{d}/{n}.mp4" for n in ("ref", "low", "plain"))
        x = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
        for cmd in (["-ss", str(a.start), "-t", str(dur), "-i", path, "-vf", f"scale={w}:{h}:flags=area", *x, "-crf", "8", ref],
                    ["-i", ref, "-vf", f"scale={w // 2}:{h // 2}:flags=area", *x, "-crf", "20", low],
                    ["-i", low, "-vf", f"scale={w}:{h}:flags=lanczos", *x, "-crf", "10", plain]):
            subprocess.run(media.FF + ["-v", "error", *cmd], check=True)
        rows.append({"what": "plain enlargement (Lanczos)", "fps": None, **score(plain, ref)})
        small = media.probe(low)
        rep = analyse.analyse(small)
        for what, model, gap in (("small AI, 1 in 6 frames", "lite", 6), ("big AI, 1 in 6 frames", "general", 6), ("big AI, every frame", "general", 1)):
            s = enhance.plan(rep, "natural", str(min(w, h)), model, detail=1.0)
            if s["model"] == "off":
                continue
            s["gap"], s["size"] = gap, (w, h)
            r = enhance.render(small, f"{d}/o.mp4", rep, s, codec="h264", crf=10, hardware=False)
            rows.append({"what": what, "fps": r["render_fps"], **score(r["output"], ref)})
    return {"size": f"{w // 2}x{h // 2} -> {w}x{h}", "rows": rows}


def main(argv):
    p = parser()
    a = p.parse_args(argv)
    if a.size not in enhance.SIZES and not a.size.isdigit():
        p.error("--size must be 4k, 1440p, 1080p or a number")
    from .render import Cancelled
    bad, out = 0, []
    live = sys.stderr.isatty() and not a.json
    for c in a.clips:
        try:
            if a.benchmark:
                b = benchmark(c, a)
                out.append(b)
                if not a.json:
                    print(f"{Path(c).name}  {b['size']}")
                    for r in b["rows"]:
                        print(f"  {r['what']:30} PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.4f}  VMAF {r['vmaf'] if r['vmaf'] is not None else 'n/a'}  {str(r['fps']) + ' frames/s' if r['fps'] else ''}")
                continue
            info = media.probe(c)
            rep = analyse.analyse(info, a.start, a.duration, tell=(lambda x, t: sys.stderr.write(f"\r  {t} {int(100 * x)}%   ")) if live else None)
            s = enhance.plan(rep, a.profile, a.size, a.model, **{k: getattr(a, k) for k in ("detail", "clean", "light", "colour", "contrast", "vivid")})
            if a.start:                              # scene times count from the start of the clip
                for sc in rep["scenes"]:
                    sc["start"], sc["end"] = sc["start"] + a.start, sc["end"] + a.start
            n = rep["duration"] * (a.fps or rep["fps"])
            if not a.json:
                sys.stderr.write("\r" + " " * 40 + "\r")
                print(f"{Path(c).name}: {rep['width']}x{rep['height']} -> {s['size'][0]}x{s['size'][1]}, {rep['summary']}, {len(rep['scenes'])} scene(s)")
                print(f"  AI: {s['model']}, 1 of every {s['gap']} frames, detail {s['detail']:.2f}, clean {s['clean']:.2f}; roughly {enhance.estimate(s, n):.0f}s")
            if a.analyse:
                out.append({"report": rep, "settings": s})
                continue
            ext = ".mkv" if a.codec == "lossless" else ".mp4"
            dst = Path(a.output) if a.output and len(a.clips) == 1 and not Path(a.output).is_dir() else (
                Path(a.output) if a.output else Path(c).parent) / f"{Path(c).stem}_{a.profile}_{min(s['size'])}p{ext}"

            def bar(done, total, spent):
                left = spent / done * (total - done)
                sys.stderr.write(f"\r  {done}/{total}  {done / max(spent, .01):.2f} frames/s  {int(left // 60)}:{int(left % 60):02d} left   ")
            r = enhance.render(info, dst, rep, s, a.start, a.duration, a.fps, a.codec, a.crf, a.bitrate, not a.no_audio, not a.cpu_encode, bar if live else None)
            r["peak_ram_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
            out.append(r)
            if not a.json:
                print(f"{chr(10) if live else ''}  saved {r['output']}  ({r['frames']} frames, {r['render_fps']} frames/s, {r['ai_frames']} AI frames on the {r['device']}, {r['encoder']}, {r['peak_ram_mb']} MB)")
        except Cancelled:
            return 130
        except (RuntimeError, ValueError, OSError, MemoryError) as e:
            bad += 1
            out.append({"input": c, "error": str(e)})
            print(f"error: {c}: {e}", file=sys.stderr)
    if a.json:
        print(json.dumps(out[0] if len(out) == 1 else out, indent=1, default=str))
    return 1 if bad else 0


def doctor():
    i = upscaler.probe(refresh=True)
    if not i["installed"]:
        return print("--  4K AI: not installed. Run install.sh to add it.")
    for d in i["devices"]:
        s = 1920 * 1080 * upscaler.COST["lite"] / d["lite"]
        g = 1920 * 1080 * upscaler.COST["general"] / d["general"]
        print(f"ok  4K AI on {'the processor' if d['gpu'] < 0 else d['name']}: {s:.1f}s small model, {g:.1f}s big model per 1080p AI frame")

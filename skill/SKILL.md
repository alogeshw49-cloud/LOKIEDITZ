---
name: lokieditz
description: LOKIEDITZ, an offline Linux video editor. Cuts, trims and joins clips, adds music, reshapes for reels, turns any video clip into smooth super slow motion with optical flow or AI frame interpolation, and adds cinematic speed ramps (fast to slow, slow to fast, hero, bullet time, velocity edits) and cinematic camera shakes (S-Shake, impact, zoom punch, RGB glitch, whip, twist), and enhances or upscales video to 4K offline with AI detail recovery, noise cleaning and automatic light and colour. Use whenever the user wants to cut, trim, join or merge videos, add music to a video, slow motion, slowmo, a speed ramp, speed curve, velocity edit, camera shake, shake effect, 4K upscaling, video enhancement, sharpening or restoring a clip, fixing dark or noisy footage, frame interpolation, "make this 60 fps", or "smooth this clip", or shares a video and wants its speed changed, even if they do not say "optical flow".
---

# LOKIEDITZ

`scripts/loki.py` does everything: it reads the clip, follows a speed curve, makes the missing in-between frames, and writes a finished video. Use it rather than ffmpeg's `minterpolate` or `setpts`: it handles things moving in front of each other, shot changes, repeated frames, phone clips with a variable frame rate, HDR, sound and motion blur.

## Cut, join, add music

```bash
python3 scripts/loki.py join a.mp4@1.5-4 b.mp4@0:10- --music song.mp3 -o out.mp4      # @start-end picks a part
python3 scripts/loki.py join a.mp4 b.mp4 --shape 9:16 --fill --size 1080 -o reel.mp4
python3 scripts/loki.py join a.mp4 b.mp4 --shape 16:9 --background blur -o wide.mp4      # shapes: 16:9 9:16 1:1 4:3 3:4 4:5 21:9
python3 scripts/loki.py join a.mp4 b.mp4 --codec copy -o out.mp4                       # instant, clips must match
```

Cuts are exact to the frame, except with `--codec copy`, where a cut starts on the nearest key frame before it. To combine steps, cut first, then slow motion or shake, then `enhance` last.

## Set up

Needs `ffmpeg`, plus `numpy` and `opencv-python-headless`:

```bash
python3 -c "import cv2, numpy" || pip install --break-system-packages numpy opencv-python-headless
python3 scripts/loki.py doctor
```

That is enough for the optical-flow engine, which runs on any CPU. On the user's own Linux machine, `./install.sh` also adds the AI engine, a launcher in their apps and the `lokieditz` command. It may ask for sudo to add system packages, so let the user run it.

## Make a clip

```bash
python3 scripts/loki.py clip.mp4 --speed 0.1                         # 10x slower throughout
python3 scripts/loki.py clip.mp4 --preset hero --slow 0.1            # finds the big moment itself
python3 scripts/loki.py clip.mp4 --preset fast-to-slow --at 3.2      # or say where it is
python3 scripts/loki.py clip.mp4 --curve "0:2, 1.5:0.1, 100%:2"      # any curve, time:speed
python3 scripts/loki.py a.mp4 b.mp4 --preset impact -o out/          # several clips
```

Add a camera shake to any of these:

```bash
python3 scripts/loki.py clip.mp4 --preset hero --shake s-shake                         # hits where the speed changes
python3 scripts/loki.py clip.mp4 --speed 1 --shake impact --shake-at 1.2,3.4           # shake only, at clip times
python3 scripts/loki.py clip.mp4 --preset fast-slow-fast --shake edit-mix --shake-at bpm:128
```

If they ask for a shake without naming one, use `s-shake` for smooth and cinematic, `impact` for a hit, `edit-mix` for social-media edits. `loki.py shakes` lists all nine. For shake with no speed change, pass `--speed 1`, because the default preset slows the clip.

1. Run with `--dry-run` first. It prints the length before and after, the moment it chose, and the curve, in a second or two.
2. For a long or large clip, add `--draft` to check the feel at 480p before the full render.
3. Render, look at a few frames from the slow part, then send the file.

Pick the preset from what the user says. If they only say "slow motion", use `--speed 0.2`. For "cinematic" with no detail, use `hero`. `references/presets.md` has every preset, every option, and fixes for common problems; read it when the request goes beyond the examples above.

## Make it 4K

```bash
python3 scripts/loki.py enhance clip.mp4                              # works out the settings itself
python3 scripts/loki.py enhance clip.mp4 --profile lowlight           # auto cinematic lowlight detail natural max fast
python3 scripts/loki.py enhance clip.mp4 --analyse --json             # report and chosen settings only
python3 scripts/loki.py enhance clip.mp4 --start 5 --duration 2 -o test.mp4
```

Needs `pip install ncnn` for the AI; without it the clip is still enlarged. Start with `--analyse`, then a 2 second test, then the full render: 4K is slow on a CPU, and the time estimate is printed. To combine with slow motion, do the slow motion first and enhance its result, so invented frames are cleaned up too. `references/enhance.md` covers how it works, every option, and what to change when a result looks wrong.

## Choices that matter

- **How slow.** Interpolation invents frames between real ones. From 30 fps, 5x to 10x looks clean on most clips; past that, fast or blurry motion starts to warp. If the user has a 60, 120 or 240 fps original, ask for it, because real frames always beat made-up ones.
- **Engine.** `auto` is the fast optical-flow engine, and only switches to AI for `--quality best` on a good GPU. AI is better where people or objects cross each other. With `--engine ai`, the AI makes one to three key frames per gap and optical flow fills the rest, so it is usable on a CPU for short clips.
- **Time.** On 2 CPU cores, expect about 80 frames a second at 720p and 50 at 1080p; more cores or a graphics chip that writes video (found automatically) go faster. `--quality fast` is quicker still for a small loss. Total frames = output seconds x fps.
- **Sound.** The default drops the pitch as the clip slows. Use `--audio stretch` to keep the pitch, or `--audio mute` when music will go on top.
- The original is never changed. The result goes next to it, named after the preset, unless `-o` says otherwise.

`--json` prints a machine-readable result. With no arguments, `loki.py` opens the app window (media library, timeline, shake regions, Render buttons, Before / After), which only makes sense on the user's own desktop.

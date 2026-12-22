# 4K enhancement

## What happens

1. **Check:** the whole clip is read small to find scenes and how each is lit; four full-size frames give noise, compression and how much real detail there is.
2. **Grade:** one brightness curve and colour shift per scene, switched on the exact cut. Large colour casts are treated as mood and mostly kept.
3. **AI detail:** a network runs on key frames only (at most a fifth of a second apart, always after a cut). Flat areas are skipped. A clip with no real detail at its own size is worked on at half size.
4. **Carry:** optical flow moves that detail onto the frames between. Where the match is poor, the frame keeps its own detail.
5. **Encode** on the graphics chip when possible. Original sound is copied, not re-encoded, where the file type allows.

## Models

- `general`: Real-ESRGAN general x4 v3 (BSD-3, licence in `scripts/lokieditz/models`). Best, needs a real graphics card.
- `lite`: 25 thousand weights, taught to copy `general`. About 20 times quicker, close on most footage, weaker on text and fine texture.
- `auto` measures this computer and uses `general` only when it can keep up. `doctor` prints the measured speeds.

Both run in ncnn, through Vulkan on NVIDIA, AMD and Intel graphics or on the CPU. SwinIR and the large Real-ESRGAN models are left out on purpose: they are more than ten times heavier than `general`.

## Options

| Option | Effect |
|---|---|
| `--profile` | `auto`, `cinematic`, `lowlight`, `detail`, `natural` (light and colour untouched), `max` (big model, every frame), `fast` |
| `--size` | `4k`, `1440p`, `1080p`, or the shorter side in pixels. Shape is kept; vertical clips become 2160x3840 |
| `--model` | `auto`, `lite`, `general`, `off` |
| `--detail --clean --light --colour --contrast --vivid` | override one part of a profile |
| `--fps` | repeats or drops frames; for truly smoother motion use the slow-motion engine first |
| `--codec` | `auto`, `h264`, `h265`, `av1`, `lossless` (FFV1 in .mkv) |
| `--crf`, `--bitrate` | quality level, or kbit/s |
| `--benchmark` | shrinks the clip, restores it, and prints PSNR, SSIM and VMAF (if ffmpeg has it) against the original |

## When something looks wrong

- **Plastic or painted look:** `--detail 0.6`, or `--profile natural`.
- **Halos on edges:** lower `--detail`.
- **Too bright, or the mood is gone:** `--light 0.3 --colour 0`.
- **Grain smeared away:** `--clean 0.2`.
- **Detail shimmers on fast motion:** `--profile max`, or `--model lite` with `--profile detail`.
- **Very slow:** `--profile fast`, or `--size 1440p`.

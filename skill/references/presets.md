# Presets, options and fixes

## Presets

| Preset | Speed over the clip | Good for |
|---|---|---|
| `super-slow` | slow all the way | water, hair, sports replays |
| `fast-to-slow` | fast, then slow to the end | arriving at a moment |
| `slow-to-fast` | slow, then fast to the end | leaving a moment |
| `hero` | 1x, slow, 1x | walks, jumps, reveals |
| `fast-slow-fast` | fast, slow, fast | velocity edits |
| `slow-fast-slow` | slow, fast, slow | travel, transitions inside one shot |
| `bullet-time` | 1x, nearly frozen, 1x | jumps, splashes, punches |
| `impact` | fast, instant slow, gradual return | hits, kicks, drops |
| `launch` | 1x, slow, burst, fast | take-offs, cars |
| `whip` | 1x with one very fast swipe | hiding a cut |
| `pulse` | repeating slow beats | music edits, with `--beats` |
| `staircase` | 1x, 1/2, 1/4, slow | tension |
| `breathe` | gentle drift in and out | dreamy b-roll |

Shape them with:

- `--slow 0.1` slowest speed, `--fast 3` fastest speed. `bullet-time` goes to 0.4 of `--slow`; `launch` and `whip` briefly go past `--fast`.
- `--at 3.2` the big moment, in seconds of the original clip. The default `auto` picks the most movement after ignoring camera pans, so check it with `--dry-run`: the most movement is not always the moment the user means.
- `--hold 0.8` seconds of source kept slow. `--ramp 0.4` seconds of source for each speed change; shorter is snappier.

Custom curves: `--curve "0:1, 2:1, 2.4:0.1, 50%:0.1, 100%:3"`. Times are seconds from `--start`, or a share of the clip with `%`. Speeds run from 0.01 to 16. Points are joined with eased ramps; two points close together make a snap.

To match a target length, adjust `--slow` or `--hold` and read the output length from `--dry-run`.

## Camera shake

| `--shake` | Look |
|---|---|
| `handheld` | calm drift all through the clip |
| `impact` | hard hit, fast decay |
| `earthquake` | rumble that swells and settles |
| `zoom-punch` | quick zoom on each hit; best with `--shake-at bpm:N` |
| `s-shake` | smooth swing with heavy blur, the usual velocity-edit shake |
| `rgb-glitch` | colours split and slices jump |
| `whip` | sideways snap, left then right |
| `twist` | rotates and springs back |
| `edit-mix` | impact, swing, zoom and RGB together |

- `--shake-strength 0.5` gentle, `2` wild. `--shake-speed` changes how fast it moves.
- `--shake-at auto` hits as the clip drops into slow motion and, softer, as it leaves. With no speed change it hits the big moment. Give clip times (`1.2,3.4`) or a tempo (`bpm:128`, counted from the start of the finished video) instead. `--dry-run` prints when the hits land.
- Edges that would show are filled with a mirror of the picture. If that is visible, lower the strength.

## Other options

| Option | Effect |
|---|---|
| `--start 1:05 --end 1:09` | use part of the clip |
| `--quality fast/balanced/best` | detail of the motion analysis (`best` is about 3x slower) |
| `--fps 60` | output frame rate; 24 or 30 is more film-like, 60 is smoothest |
| `--height 1080` | shrink so the shorter side is 1080 |
| `--blur 0.5` | motion blur where the clip runs fast; 0 off, 1 heavy |
| `--sharpen 0.4` | light sharpening |
| `--deflicker` | evens out light flicker, common in high-frame-rate indoor clips |
| `--codec h264/h265/prores` | prores is for further editing |
| `--cpu-encode` | write the video on the CPU: slower than a graphics chip, better quality for the size |
| `--crf 16` | lower is better and larger |

To make a clip smoother without slowing it: `--speed 1 --fps 60`.

## When something looks wrong

- **Warping around fast limbs or crossing objects:** try `--engine ai`, then `--quality best`, then a less extreme `--slow`. Motion blur baked into the original cannot be undone.
- **Stutter:** the clip has many repeated frames, as some screen recordings do. Up to three repeats in a row are removed automatically; beyond that, use a better source.
- **Flicker in the slow part:** add `--deflicker`.
- **"AI engine is not installed":** use `--engine flow`, or run `install.sh`.
- **AI crashes on a laptop GPU:** `--engine flow`, then `loki.py doctor` to test the GPU again after a driver update.
- **Slow render:** run `loki.py doctor`. It shows whether the graphics chip is writing the video and what to install if not.
- **HDR clips** are converted to standard colour.

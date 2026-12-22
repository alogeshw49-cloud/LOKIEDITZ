# LOKIEDITZ

A small video editor for Linux with really smooth slow motion, camera shakes and AI enhancement to 4K.
Everything runs on your own computer. No account, no uploads, no watermark, and no internet needed once it is installed.

![Before and After, inside the editor](docs/before-after.png)

- **Edit:** cut, split, trim, reorder, music, images, mute and extract sound, undo everything
- **Speed:** optical-flow slow motion, speed ramps with an editable curve, optional AI frames
- **Shake:** nine camera shakes, as blocks you drag onto a clip and resize
- **Enhance:** AI detail, noise cleaning, light and colour, up to 4K
- **Before / After:** split screen, side by side or toggle, while it plays
- **Canvas:** 16:9, 9:16, 1:1, 4:3, 3:4, 4:5, 21:9 or any size, with black, coloured or blurred backgrounds
- **Export:** H.264, H.265, AV1, ProRes, lossless, or an instant copy without re-encoding
- **Safe:** saved by itself after every change, with backups. Your original videos are never changed.

## Install

Pick one. Files are on the [Releases](../../releases/latest) page.

| System | Command |
|---|---|
| Ubuntu, Debian, Mint, Pop!_OS | `sudo apt install ./lokieditz_*_amd64.deb` |
| Fedora | `sudo dnf install ./lokieditz-*.x86_64.rpm` |
| openSUSE | `sudo zypper install --allow-unsigned-rpm ./lokieditz-*.x86_64.rpm` |
| Arch, Manjaro, anything else | `chmod +x LOKIEDITZ-*.AppImage && ./LOKIEDITZ-*.AppImage` |
| Flatpak | `flatpak install --user ./LOKIEDITZ-*.flatpak` |

On an ARM64 computer take the `arm64` or `aarch64` files.
Run `./LOKIEDITZ-*.AppImage add-to-menu` once to get the AppImage into your app menu.

These packages bring their own Python, ffmpeg and AI models, so nothing else has to be installed except a browser.

### From source

```bash
git clone https://github.com/alogeshw49-cloud/LOKIEDITZ.git
cd LOKIEDITZ
chmod +x install.sh
./install.sh
```

This installs into your home folder. Missing system packages are added with apt, dnf, pacman or zypper, after asking.
`./install.sh --deps-only` adds only those packages, `--yes` does not ask, and `--no-ai` leaves out the slow-motion AI.

### Check a download

```bash
sha256sum -c --ignore-missing SHA256SUMS
```

## Use

Open **LOKIEDITZ** from the app menu, or run `lokieditz`. Drop your videos in, then:

1. Drag clips on the timeline to order them, and drag their ends to trim. **S** splits at the playhead.
2. Pick a clip and use the tabs on the right: Clip, Speed, Shake, Enhance.
3. Press **Render** under an effect to see it finished. **C** opens Before / After.
4. Press **Export**. Videos go to the `LOKIEDITZ` folder inside your Videos folder.

**Project** (Ctrl+S) names a project, opens another, or starts a new one. The Shortcuts button lists every key.

| Command | What it does |
|---|---|
| `lokieditz` | open the editor |
| `lokieditz clip.mp4 --preset hero` | slow motion without the window |
| `lokieditz join a.mp4@1-4 b.mp4 --music song.mp3 -o out.mp4` | cut and join |
| `lokieditz enhance clip.mp4` | make it 4K |
| `lokieditz doctor` | what works on this computer, and what to add |
| `lokieditz update` | get the newest release |
| `lokieditz uninstall` | remove it |

## What you need

| | Least | Better |
|---|---|---|
| System | Linux with glibc 2.28 (Debian 10, Ubuntu 20.04, Fedora 29 or newer) | |
| Processor | x86_64 or ARM64, 2 cores | 4 cores or more, AVX2 |
| Memory | 4 GB for 1080p | 8 GB or more for 4K |
| Disk | 1 GB, plus room for your videos | |
| Browser | Chrome, Chromium, Brave, Edge, Vivaldi or Firefox, for the window | a Chromium-based one |

Installing from source needs Python 3.10 or newer.

### Graphics

A graphics chip is optional. What works is found by trying it, and the processor does the rest.

| | Video in and out | AI |
|---|---|---|
| Intel | VAAPI, with `intel-media-va-driver` | Vulkan |
| AMD | VAAPI, with Mesa | Vulkan |
| NVIDIA | NVENC, with NVIDIA's own driver | Vulkan |
| None | x264 and x265 on the processor | ncnn on the processor |

4K AI on a processor alone is slow: expect around a second for every 1080p AI frame with the small model on two cores. The window shows an estimate before you start.

## When something is wrong

Run `lokieditz doctor --report`. It lists what works, says which package to install for what does not, and shows the log. The log stays on your computer, in `~/.local/state/lokieditz/`.

- **No window opens:** install Chromium or Firefox, or open the address that `lokieditz` prints. `LOKIEDITZ_BROWSER=firefox lokieditz` picks a browser.
- **The AppImage does not start and mentions FUSE:** add `--appimage-extract-and-run`.
- **Your user may not use the graphics chip:** `sudo usermod -aG render,video $USER`, then log out and in.
- **Playback stutters:** wait until the line under the clip in the media list is gone; a light preview copy is being made.
- **Files missing when a project opens:** the complete project is kept under its name with "(files missing)". Put the files back and open that one.

Projects are in `~/.local/share/lokieditz/projects/`, with backups beside them. Preview copies are in `~/.cache/lokieditz/` and can be deleted at any time.

## Update and remove

`lokieditz update` gets the newest release and only installs it if its checksum is right. It is the only command that uses the internet, and only when you run it. A copy from Git is updated with `git pull && ./install.sh`, which `lokieditz update` does for you.

`lokieditz uninstall` (or `./uninstall.sh`) removes the app and its cache. Saved projects stay unless you add `--purge`. Videos are never touched.

## Build it yourself

```bash
packaging/bundle.sh            # everything in one folder, build/LOKIEDITZ-VERSION-ARCH
packaging/packages.sh x86_64   # AppImage, deb, rpm and tar.xz, in dist/
pip install pytest playwright && python -m pytest tests
```

It needs bash, curl, python3 with pip, zstd, xz, and `rpmbuild` for the RPM.
Pushing a tag such as `v3.0.0` makes GitHub Actions build all packages, try them on several distributions, and publish them with checksums.

## License

[MIT](LICENSE). The packages also contain FFmpeg (GPL), OpenCV, ncnn, RIFE and Real-ESRGAN models: see [THIRD_PARTY.md](THIRD_PARTY.md).

# Other people's work in LOKIEDITZ

LOKIEDITZ itself is under the MIT License. These parts are not ours.

| Part | Where | License | Source |
|---|---|---|---|
| Real-ESRGAN "general x4 v3" weights | `lokieditz/models/general.npz` | BSD-3-Clause, see `lokieditz/models/LICENSE-Real-ESRGAN.txt` | https://github.com/xinntao/Real-ESRGAN |
| RIFE v4.6 and v4.26 models | packages, or downloaded by `install.sh` | MIT | https://github.com/hzwer/Practical-RIFE, https://github.com/nihui/rife-ncnn-vulkan |
| rife-ncnn-vulkan-python-tntwise | packages, or installed by pip | MIT | https://github.com/TNTwise/rife-ncnn-vulkan-python-tntwise |
| ncnn | packages, or installed by pip | BSD-3-Clause | https://github.com/Tencent/ncnn |
| NumPy | packages, or installed by pip | BSD-3-Clause | https://numpy.org |
| OpenCV (headless) | packages, or installed by pip | Apache-2.0, with FFmpeg libraries under LGPL-2.1 | https://github.com/opencv/opencv-python |
| Pillow | packages, or installed by pip | MIT-CMU | https://python-pillow.org |
| Python | packages | Python-2.0.1 | https://github.com/astral-sh/python-build-standalone |
| Vulkan loader | packages, used only where the system has none | Apache-2.0 | https://github.com/KhronosGroup/Vulkan-Loader |
| libstdc++, libgcc, libgomp | packages, used only where the system has none | GPL-3.0 with the GCC Runtime Library Exception | https://gcc.gnu.org |
| FFmpeg, with x264, x265 and others | packages, as separate programs in `bin/` | GPL-3.0-or-later, text in `licenses/ffmpeg.txt` | https://github.com/BtbN/FFmpeg-Builds, https://ffmpeg.org |

FFmpeg is run as a program of its own and is not linked into LOKIEDITZ. The scripts that built the copy in the packages,
and the source of every library in it, are at the FFmpeg-Builds address above.

The "lite" network (`lokieditz/models/lite.npz`) was trained for this project to copy the output of the Real-ESRGAN model.
Each Python package keeps its full license text in its `.dist-info` folder.

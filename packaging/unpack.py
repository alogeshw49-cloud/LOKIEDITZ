"""Unpack wheels (only what runs), or single libraries out of a conda package."""
import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

SKIP = ("rife_ncnn_vulkan_python/include/", "rife_ncnn_vulkan_python/lib/", "rife_ncnn_vulkan_python/bin/", "rife_ncnn_vulkan_python/share/", "rife_ncnn_vulkan_python/models/",
        "ncnn/model_zoo/", "ncnn/utils/", "cv2/gapi/", "cv2/data/", "cv2/qt/")
if sys.argv[1] == "--conda":
    _, _, pkg, out, *want = sys.argv
    z = zipfile.ZipFile(pkg)
    data = z.read(next(n for n in z.namelist() if n.startswith("pkg-")))
    t = tarfile.open(fileobj=io.BytesIO(subprocess.run(["zstd", "-dcq"], input=data, stdout=subprocess.PIPE, check=True).stdout))
    for n in want:
        to = Path(out) / n
        if f"lib/{n}" in t.getnames() and not to.exists():
            to.write_bytes(t.extractfile(f"lib/{n}").read())
else:
    _, wheels, site = sys.argv
    for w in sorted(Path(wheels).glob("*.whl")):
        z = zipfile.ZipFile(w)
        z.extractall(site, [n for n in z.namelist() if not n.startswith(SKIP) and not n.endswith(".pyi") and "/tests/" not in n])

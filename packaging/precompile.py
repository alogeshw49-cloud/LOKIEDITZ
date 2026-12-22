"""Compile the bundled Python files with the bundled Python, so the app starts quickly from read-only places."""
import os
import platform
import shutil
import subprocess
import sys

out, arch = sys.argv[1:]
py = os.path.join(out, "python/bin/python3.12")
cmd = [py]
if arch != platform.machine():
    q = shutil.which(f"qemu-{arch}-static") or shutil.which(f"qemu-{arch}")
    if not q:
        print("not compiled ahead of time: no emulator for", arch)
        sys.exit(0)
    cmd = [q, "-L", os.environ.get("QEMU_LD_PREFIX", f"/usr/{arch}-linux-gnu"), py]
subprocess.run(cmd + ["-I", "-m", "compileall", "-q", "--invalidation-mode", "unchecked-hash", "-s", out, os.path.join(out, "python/lib/python3.12"), os.path.join(out, "lokieditz")], check=False)

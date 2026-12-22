#!/usr/bin/env bash
# Installs LOKIEDITZ for you, from this folder. Everything goes into your home folder,
# except missing system packages, which are added with your package manager after asking.
#   ./install.sh              install or update
#   ./install.sh --yes        do not ask before adding system packages
#   ./install.sh --no-ai      without the slow-motion AI (optical flow and 4K AI stay)
#   ./install.sh --deps-only  only add the system packages
set -euo pipefail
: "${HOME:?HOME is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARE="${XDG_DATA_HOME:-$HOME/.local/share}"
DATA="$SHARE/lokieditz"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/lokieditz"
APPS="$SHARE/applications"
ICONS="$SHARE/icons/hicolor/scalable/apps"
BIN="$HOME/.local/bin"
AI=1 YES=0 DEPS=0 OPTS=()
for a in "$@"; do case "$a" in
  --no-ai) AI=0; OPTS+=("$a") ;;
  --yes|-y) YES=1 ;;
  --deps-only) DEPS=1 ;;
  -h|--help) sed -n '2,8s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
  --uninstall) exec "$HERE/uninstall.sh" ;;
  *) echo "unknown option $a (see --help)"; exit 2 ;;
esac; done
ARCH="$(uname -m)"
case "$ARCH" in x86_64|aarch64) ;; *) echo "Sorry, LOKIEDITZ runs on x86_64 and ARM64 computers. This one is $ARCH."; exit 1 ;; esac
if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ]; then
  echo "Run this without sudo. It installs into your home folder and asks for your password only if packages are missing."; exit 1
fi

# ---------- system packages ----------
have() { command -v "$1" >/dev/null 2>&1; }
lib() { { ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null || true; } | grep -q "$1"; }
if have apt-get; then PM=apt; elif have dnf; then PM=dnf; elif have pacman; then PM=pacman; elif have zypper; then PM=zypper; else PM=none; fi
need=()
# add APT DNF PACMAN ZYPPER: the name each distribution uses
add() { local -A n=([apt]="$1" [dnf]="$2" [pacman]="$3" [zypper]="$4" [none]="$1"); local x; for x in ${n[$PM]}; do need+=("$x"); done; }
{ have ffmpeg && have ffprobe; } || add ffmpeg ffmpeg-free ffmpeg ffmpeg
have python3 || add python3 python3 python python3
{ have python3 && python3 -c 'import ensurepip, venv' 2>/dev/null; } || add python3-venv python3-pip python python3-pip
have curl || add curl curl curl curl
have tar || add tar tar tar tar
have xz || add xz-utils xz xz xz
if [ $AI = 1 ]; then
  lib 'libvulkan\.so\.1' || add "libvulkan1 mesa-vulkan-drivers" "vulkan-loader mesa-vulkan-drivers" "vulkan-icd-loader" "libvulkan1 Mesa-vulkan-drivers"
  lib 'libgomp\.so\.1' || add libgomp1 libgomp gcc-libs libgomp1
fi
if [ ${#need[@]} -gt 0 ]; then
  echo "Missing system packages: ${need[*]}"
  if [ $PM = none ]; then echo "Install these with your package manager, then run this again."; exit 1; fi
  if [ $YES = 0 ]; then
    if [ ! -r /dev/tty ]; then echo "Run ./install.sh --yes to add them without being asked."; exit 1; fi
    read -rp "Add them now with $PM? [Y/n] " yn </dev/tty
    [[ "${yn:-y}" =~ ^[Yy] ]] || { echo "Stopped. Nothing was changed."; exit 1; }
  fi
  SUDO=(); if [ "$(id -u)" != 0 ]; then SUDO=(sudo); have sudo || { echo "sudo is missing. Add these packages as root, then run this again."; exit 1; }; fi
  case $PM in
    apt) "${SUDO[@]}" apt-get update; "${SUDO[@]}" apt-get install -y --no-install-recommends "${need[@]}" ;;
    dnf) "${SUDO[@]}" dnf install -y "${need[@]}" ;;
    pacman) "${SUDO[@]}" pacman -Sy --needed --noconfirm "${need[@]}" ;;
    zypper) "${SUDO[@]}" zypper --non-interactive install "${need[@]}" ;;
  esac
fi
if [ $DEPS = 1 ]; then echo "The system packages are here."; exit 0; fi
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed, this system has $(python3 -V). Use the AppImage instead; it brings its own."; exit 1; }

# ---------- the app ----------
# fetch URL FILE SHA256: download once, and only keep a file that matches its checksum
fetch() {
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --status; then return 0; fi
  mkdir -p "$(dirname "$2")"
  curl -fsSL --retry 3 -o "$2.part" "$1" || return 1
  echo "$3  $2.part" | sha256sum -c --status || { rm -f "$2.part"; echo "wrong checksum: $1"; return 1; }
  mv "$2.part" "$2"
}

# It was called Super SlowMo once. Take over what that downloaded, and remove its launcher.
OLD="$SHARE/super-slowmo"
if [ -d "$OLD/app" ] && [ ! -e "$DATA" ]; then mv "$OLD" "$DATA"; fi
rm -f "$APPS/super-slowmo.desktop" "$BIN/super-slowmo"

echo "Setting up Python packages"
mkdir -p "$DATA" "$CACHE" "$BIN" "$APPS" "$ICONS"
PY="$DATA/venv/bin/python"
"$PY" -c '' 2>/dev/null || python3 -m venv --clear "$DATA/venv"       # also after the system's Python was upgraded
pip() { "$PY" -m pip install -q --disable-pip-version-check --only-binary :all: "$@"; }
pip 'numpy>=1.26' 'opencv-python-headless>=4.9,<6' 'pillow>=10' || { echo "The Python packages could not be downloaded. Check your connection, or use the AppImage."; exit 1; }

echo "Copying the app"
NEW="$(mktemp -d "$DATA/app.XXXXXX")"
cp -r "$HERE/lokieditz" "$NEW/"
REPO="$(git -C "$HERE" remote get-url origin 2>/dev/null | sed -nE 's#^(https://github\.com/|git@github\.com:)([^/]+/[^/]+)$#\2#p' | sed 's/\.git$//' || true)"
"$PY" - "$NEW/release.json" "$HERE" "$REPO" "${OPTS[*]-}" <<'P'
import json, sys
f, src, repo, opts = sys.argv[1:]
json.dump({"kind": "source", "source": src, "repo": repo, "options": opts.split()}, open(f, "w"))
P
if [ -d "$DATA/app" ]; then rm -rf "${DATA:?}/app"; fi
mv "$NEW" "$DATA/app"
chmod 755 "$DATA/app"
cp "$HERE/packaging/icon.svg" "$ICONS/lokieditz.svg"
rm -f "$DATA/icon.svg"

# Fedora and openSUSE ship an ffmpeg that cannot write H.264 with x264. Fetch a complete one for LOKIEDITZ only.
FF="$(PATH="$PATH" "$PY" -I -c 'import sys; sys.path.insert(0, sys.argv[1]); from lokieditz import system; print(int(system.has_encoder("libx264") and system.has_encoder("libvpx")))' "$DATA/app")"
if [ "$FF" != 1 ]; then
  echo "Adding a complete ffmpeg"
  B=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest
  case "$ARCH" in x86_64) N=ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz ;; *) N=ffmpeg-n8.1-latest-linuxarm64-gpl-8.1.tar.xz ;; esac
  T="$(mktemp -d "$DATA/get.XXXXXX")"
  if S="$(curl -fsSL "$B/checksums.sha256" | awk -v f="$N" '$2 == f { print $1 }')" && fetch "$B/$N" "$T/f.tar.xz" "$S"; then
    mkdir -p "$DATA/ffmpeg"
    tar xf "$T/f.tar.xz" -C "$DATA/ffmpeg" --strip-components=2 --wildcards '*/bin/ffmpeg' '*/bin/ffprobe'
  else echo "It could not be downloaded. Exports will use what your system has."; fi
  rm -rf "${T:?}"
fi

echo "Adding the 4K AI"
pip 'ncnn>=1.0.20250503,<2' || echo "The 4K AI could not be added. Enlarging to 4K still works, without AI detail."
if [ $AI = 1 ]; then
  echo "Adding the slow-motion AI"
  std=https://raw.githubusercontent.com/nihui/rife-ncnn-vulkan/master/models/rife-v4.6
  best=https://raw.githubusercontent.com/TNTwise/rife-ncnn-vulkan/master/models/rife-v4.26
  m="$DATA/models"
  { pip --no-deps 'rife-ncnn-vulkan-python-tntwise==1.4.5' &&
    fetch "$std/flownet.param" "$m/rife-v4.6/flownet.param" 724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c &&
    fetch "$std/flownet.bin" "$m/rife-v4.6/flownet.bin" f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958 &&
    { { fetch "$best/flownet.param" "$m/rife-v4.26/flownet.param" 79f16c28903f93f8308f0c4c947f8c7e0c17d99a57b85473e5f298dd578d137b &&
        fetch "$best/flownet.bin" "$m/rife-v4.26/flownet.bin" 94d58e30b75d7c7609cfa6f3bdad524deddd14f5f75e85c36d2f827ef5c64731; } || true; }
  } || echo "It could not be added. Slow motion uses optical flow, which works without it."
fi

cat > "$BIN/lokieditz" <<EOF
#!/bin/sh
if [ \$# -eq 0 ]; then set -- gui; fi
exec "$PY" -I -c 'import sys; sys.path.insert(0, sys.argv.pop(1)); sys.argv[0] = "lokieditz"; from lokieditz.__main__ import main; sys.exit(main())' "$DATA/app" "\$@"
EOF
chmod 755 "$BIN/lokieditz"
sed "s#^Exec=lokieditz#Exec=\"$BIN/lokieditz\"#; s#^Icon=.*#Icon=$ICONS/lokieditz.svg#" "$HERE/packaging/lokieditz.desktop" > "$APPS/lokieditz.desktop"
if have update-desktop-database; then update-desktop-database "$APPS" 2>/dev/null || true; fi

echo
"$BIN/lokieditz" doctor || true
echo
echo "Done. Open LOKIEDITZ from your app menu, or run: lokieditz"
case ":$PATH:" in *":$BIN:"*) ;; *) echo "(The lokieditz command works after you log out and in again. Until then: $BIN/lokieditz)" ;; esac

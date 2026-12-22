#!/usr/bin/env bash
# Puts the app and everything it needs into one folder that runs on any Linux with glibc 2.28 or newer.
#   packaging/bundle.sh [x86_64|aarch64]        -> build/LOKIEDITZ-VERSION-ARCH/
# The packages (AppImage, deb, rpm, Flatpak, tar.xz) are all made from this folder.
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH="${1:-$(uname -m)}"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' lokieditz/__init__.py)"
GET="${LOKIEDITZ_DOWNLOADS:-$PWD/build/downloads}"
OUT="build/LOKIEDITZ-$VERSION-$ARCH"
PYV=3.12
PBS=https://github.com/astral-sh/python-build-standalone/releases/download/20260718/cpython-3.12.13%2B20260718-$ARCH-unknown-linux-gnu-install_only_stripped.tar.gz
FF=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest
RIFE=https://raw.githubusercontent.com/nihui/rife-ncnn-vulkan/master/models/rife-v4.6
RIFE2=https://raw.githubusercontent.com/TNTwise/rife-ncnn-vulkan/master/models/rife-v4.26
case "$ARCH" in
  x86_64) FFA=linux64 CONDA=linux-64
    PBS_SUM=5854aa6ec71cad00334d5065633c210b2e7feb40956767a59a91791cadcf0b79
    LIBS="libvulkan-loader-1.4.370.0-h0e34353_0:ee9fe5ffbdf8df7bac46b1ea8975595ccbc75a8c58fb851948b8fd32a1321dbc libgomp-16.2.0-he0feb66_9:c8d4953ae0ee912dc315af0452a1554dde8d2c3ae41a08c1991da633f68784be
      libstdcxx-16.2.0-h934c35e_9:5c13463176cf4653ad6012fe91a0aabe76739507f9116494e4de3e946b25e762 libgcc-16.2.0-ha9f2e26_9:3f721811420284f9e13064296a63f5e0125b13773fe1bd4414f4b439e36e4743" ;;
  aarch64) FFA=linuxarm64 CONDA=linux-aarch64
    PBS_SUM=f226576b91491ffa5739aa85726521e9031f4d87f80627d64ed348ac77cb31e9
    LIBS="libvulkan-loader-1.4.370.0-h1a77ef7_0:19f076e3dda59ec800b1d33d62d8357df9b3fbfc3ad7ede202b253aa8489731a libgomp-16.2.0-h8acb6b2_9:787e064731d56b8894e04c22bf07e33f80700910ddc9ffba0edcd17b3cd09867
      libstdcxx-16.2.0-hef695bb_9:e2b2e31d52da31f08a3138aeb1cc23aa5abcc08b20769051b812a28d55d27d3b libgcc-16.2.0-h205dda4_9:e1e1e2bc30285429bf9b21b39168d6e9680d60af7d578d057ea521c94b4ccddb" ;;
  *) echo "no packages are made for $ARCH"; exit 2 ;;
esac

# fetch URL FILE SHA256: download once, keep only what matches
fetch() {
  mkdir -p "$(dirname "$2")"
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --status; then return 0; fi
  curl -fsSL --retry 4 -o "$2.part" "$1"
  echo "$3  $2.part" | sha256sum -c --status || { echo "wrong checksum: $1"; rm -f "$2.part"; exit 1; }
  mv "$2.part" "$2"
}

rm -rf "${OUT:?}"
mkdir -p "$OUT"/{bin,lib,models,share,licenses} "$GET"

echo "Python"
fetch "$PBS" "$GET/python-$ARCH.tar.gz" "$PBS_SUM"
L="python/lib/python$PYV"        # unpacked without what the app never uses
tar xf "$GET/python-$ARCH.tar.gz" -C "$OUT" --exclude='python/include' --exclude='python/share' --exclude='python/lib/lib*.so*' --exclude='python/lib/tcl*' --exclude='python/lib/tk*' \
  --exclude='python/lib/itcl*' --exclude='python/lib/thread*' --exclude='python/lib/pkgconfig' --exclude="$L/test" --exclude="$L/idlelib" --exclude="$L/tkinter" --exclude="$L/turtledemo" \
  --exclude="$L/ensurepip" --exclude="$L/lib2to3" --exclude="$L/pydoc_data" --exclude="$L/config-*" --exclude="$L/site-packages/*" --exclude="$L/lib-dynload/_tkinter*" --exclude="$L/lib-dynload/_test*" \
  --exclude='python/bin/[!p]*' --exclude='python/bin/pip*' --exclude='python/bin/pydoc*' --exclude='python/bin/*config'
SITE="$OUT/$L/site-packages"
mkdir -p "$SITE"

echo "Python packages"
python3 -m pip download -q --disable-pip-version-check --no-deps --require-hashes --only-binary :all: --python-version $PYV --implementation cp \
  --platform "manylinux_2_28_$ARCH" --platform "manylinux_2_27_$ARCH" --platform "manylinux2014_$ARCH" --platform "manylinux1_$ARCH" -r packaging/requirements.txt -d "$GET/wheels-$ARCH"
python3 packaging/unpack.py "$GET/wheels-$ARCH" "$SITE"

echo "ffmpeg"
F="ffmpeg-n8.1-latest-$FFA-gpl-shared-8.1.tar.xz"
if [ ! -f "$GET/$F" ]; then
  curl -fsSL --retry 4 -o "$GET/ffmpeg.sums" "$FF/checksums.sha256"      # a moving release: checked against its own list
  fetch "$FF/$F" "$GET/$F" "$(awk -v f="$F" '$2 == f { print $1 }' "$GET/ffmpeg.sums")"
fi
tar xf "$GET/$F" -C "$OUT" --strip-components=1 --wildcards '*/bin/ffmpeg' '*/bin/ffprobe' '*/lib/lib*.so.*' '*/LICENSE.txt'
mv "$OUT/LICENSE.txt" "$OUT/licenses/ffmpeg.txt"

echo "Fallback libraries"
for l in $LIBS; do
  n="${l%%:*}"
  fetch "https://conda.anaconda.org/conda-forge/$CONDA/$n.conda" "$GET/$CONDA/$n.conda" "${l##*:}"
  python3 packaging/unpack.py --conda "$GET/$CONDA/$n.conda" "$OUT/lib" libvulkan.so.1 libgomp.so.1 libstdc++.so.6 libgcc_s.so.1
done

echo "Models"
fetch "$RIFE/flownet.param" "$GET/rife-v4.6/flownet.param" 724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c
fetch "$RIFE/flownet.bin" "$GET/rife-v4.6/flownet.bin" f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958
fetch "$RIFE2/flownet.param" "$GET/rife-v4.26/flownet.param" 79f16c28903f93f8308f0c4c947f8c7e0c17d99a57b85473e5f298dd578d137b
fetch "$RIFE2/flownet.bin" "$GET/rife-v4.26/flownet.bin" 94d58e30b75d7c7609cfa6f3bdad524deddd14f5f75e85c36d2f827ef5c64731
cp -r "$GET"/rife-v4.* "$OUT/models/"

echo "LOKIEDITZ $VERSION"
mkdir -p "$OUT/lokieditz"
cp -r lokieditz/*.py lokieditz/web lokieditz/models "$OUT/lokieditz/"
if [ "$ARCH" = aarch64 ]; then cp lokieditz/libfast-arm64.so "$OUT/lokieditz/"; else cp lokieditz/libfast-{avx2,sse4,any}.so "$OUT/lokieditz/"; fi
cp LICENSE "$OUT/licenses/LOKIEDITZ.txt"
cp THIRD_PARTY.md "$OUT/licenses/"
cp packaging/icon.svg "$OUT/share/lokieditz.svg"
cp packaging/lokieditz.desktop "$OUT/share/"
sed "s/@VERSION@/$VERSION/; s/@DATE@/$(date -u +%F)/; s#lokieditz/LOKIEDITZ</url#${GITHUB_REPOSITORY:-lokieditz/LOKIEDITZ}</url#" packaging/io.github.lokieditz.LOKIEDITZ.metainfo.xml > "$OUT/share/io.github.lokieditz.LOKIEDITZ.metainfo.xml"
cp packaging/launch.sh "$OUT/lokieditz.sh"
printf '{"kind": "portable", "repo": "%s", "version": "%s"}\n' "${GITHUB_REPOSITORY:-}" "$VERSION" > "$OUT/release.json"
# Compiled ahead of time, because the installed files are read-only
python3 packaging/precompile.py "$OUT" "$ARCH"
find "$OUT" -type d -exec chmod 755 {} +
find "$OUT" -type f -exec chmod 644 {} +
chmod 755 "$OUT/lokieditz.sh" "$OUT"/bin/* "$OUT"/python/bin/python$PYV
du -sh "$OUT"

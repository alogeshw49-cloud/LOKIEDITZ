#!/usr/bin/env bash
# Makes the release files from build/LOKIEDITZ-VERSION-ARCH (see bundle.sh).
#   packaging/packages.sh ARCH [appimage] [deb] [rpm] [tar]      -> dist/
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH="${1:-$(uname -m)}"; shift || true
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' lokieditz/__init__.py)"
GET="${LOKIEDITZ_DOWNLOADS:-$PWD/build/downloads}"
SRC="$PWD/build/LOKIEDITZ-$VERSION-$ARCH"
[ -d "$SRC" ] || { echo "run packaging/bundle.sh $ARCH first"; exit 1; }
WHAT="${*:-appimage deb rpm tar}"
mkdir -p dist "$GET"
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct 2>/dev/null || date +%s)}"
export SOURCE_DATE_EPOCH
WORK="$(mktemp -d "$PWD/build/pack.XXXXXX")"
trap 'rm -rf "${WORK:?}"' EXIT

kind() { sed -i "s/\"kind\": \"[a-z]*\"/\"kind\": \"$2\"/" "$1/release.json"; }

# the same tree for deb and rpm: everything in /opt/lokieditz, with a command, a menu entry and an icon
tree() {
  local r="$1"
  mkdir -p "$r"/opt "$r"/usr/{bin,share/applications,share/icons/hicolor/scalable/apps,share/metainfo}
  cp -a "$SRC" "$r/opt/lokieditz"
  kind "$r/opt/lokieditz" "$2"
  ln -s /opt/lokieditz/lokieditz.sh "$r/usr/bin/lokieditz"
  cp "$SRC/share/lokieditz.desktop" "$r/usr/share/applications/"
  cp "$SRC/share/lokieditz.svg" "$r/usr/share/icons/hicolor/scalable/apps/"
  cp "$SRC/share/io.github.lokieditz.LOKIEDITZ.metainfo.xml" "$r/usr/share/metainfo/"
}

for w in $WHAT; do case "$w" in
  tar)
    tar -C build --owner=0 --group=0 --sort=name --mtime="@$SOURCE_DATE_EPOCH" -cf - "LOKIEDITZ-$VERSION-$ARCH" | xz -T0 -3 > "dist/LOKIEDITZ-$VERSION-$ARCH.tar.xz" ;;
  appimage)
    A="$WORK/LOKIEDITZ.AppDir"
    cp -a "$SRC" "$A"
    kind "$A" appimage
    ln -s lokieditz.sh "$A/AppRun"
    cp "$A/share/lokieditz.desktop" "$A/share/lokieditz.svg" "$A/"
    ln -s lokieditz.svg "$A/.DirIcon"
    T="$GET/appimagetool-$(uname -m).AppImage"; R="$GET/runtime-$ARCH"
    [ -f "$T" ] || curl -fsSL --retry 4 -o "$T" "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$(uname -m).AppImage"
    [ -f "$R" ] || curl -fsSL --retry 4 -o "$R" "https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-$ARCH"
    chmod +x "$T"
    env ARCH="$ARCH" "$T" --appimage-extract-and-run -n --runtime-file "$R" --comp zstd "$A" "dist/LOKIEDITZ-$VERSION-$ARCH.AppImage" >"$WORK/log" 2>&1 || { tail -20 "$WORK/log"; exit 1; } ;;
  deb)
    D="$WORK/deb"; case "$ARCH" in x86_64) DA=amd64 ;; aarch64) DA=arm64 ;; esac
    tree "$D" deb
    mkdir -p "$D/DEBIAN" "$D/usr/share/doc/lokieditz"
    cp packaging/copyright "$D/usr/share/doc/lokieditz/copyright"
    gzip -9n < CHANGELOG.md > "$D/usr/share/doc/lokieditz/changelog.gz"
    cat > "$D/DEBIAN/control" <<C
Package: lokieditz
Version: $VERSION
Architecture: $DA
Maintainer: LOKIEDITZ developers <noreply@github.com>
Installed-Size: $(du -sk "$D/opt" | cut -f1)
Depends: libc6 (>= 2.28)
Recommends: chromium | google-chrome-stable | chromium-browser | brave-browser | microsoft-edge-stable | firefox | firefox-esr, xdg-utils
Suggests: va-driver-all, mesa-vulkan-drivers
Section: video
Priority: optional
Homepage: https://github.com/${GITHUB_REPOSITORY:-lokieditz/LOKIEDITZ}
Description: video editor with smooth slow motion and offline 4K
 Cut, trim and join clips, add music and images, and reshape for any screen.
 Optical-flow slow motion, speed ramps, camera shakes and AI enhancement to
 4K are rendered on your own computer. Nothing is uploaded.
C
    (cd "$D" && find . -type f ! -path './DEBIAN/*' -printf '%P\0' | sort -z | xargs -0 md5sum > DEBIAN/md5sums)
    chmod -R u=rwX,go=rX "$D"
    dpkg-deb --root-owner-group -Zxz -z4 --build "$D" "dist/lokieditz_${VERSION}_$DA.deb" >/dev/null ;;
  rpm)
    tree "$WORK/tree" rpm
    rpmbuild -bb --target "$ARCH" --define "_topdir $WORK/rpm" --define "ver $VERSION" --define "tree $WORK/tree" --define "slug ${GITHUB_REPOSITORY:-lokieditz/LOKIEDITZ}" \
      --define "_binary_payload w3T0.zstdio" --define "_build_id_links none" packaging/lokieditz.spec >"$WORK/log" 2>&1 || { tail -20 "$WORK/log"; exit 1; }
    find "$WORK/rpm/RPMS" -name '*.rpm' -exec mv {} "dist/lokieditz-$VERSION-1.$ARCH.rpm" \; ;;
  *) echo "unknown package $w"; exit 2 ;;
esac; echo "made $w"; done
ls -la dist

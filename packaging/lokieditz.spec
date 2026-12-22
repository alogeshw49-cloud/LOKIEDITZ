# Built from a folder that is ready already (packaging/bundle.sh), so nothing is compiled, stripped or scanned here.
%global debug_package %{nil}
%global __os_install_post %{nil}
%global _missing_build_ids_terminate_build 0
AutoReqProv: no
Name: lokieditz
Version: %{ver}
Release: 1
Summary: Video editor with smooth slow motion and offline 4K
License: MIT AND GPL-3.0-or-later AND Apache-2.0 AND BSD-3-Clause AND Python-2.0.1
URL: https://github.com/%{slug}
Requires: glibc >= 2.28
Recommends: xdg-utils
Recommends: (chromium or google-chrome-stable or brave-browser or microsoft-edge-stable or firefox or MozillaFirefox)

%description
Cut, trim and join clips, add music and images, and reshape for any screen.
Optical-flow slow motion, speed ramps, camera shakes and AI enhancement to 4K
are rendered on your own computer. Nothing is uploaded.

%install
mkdir -p %{buildroot}
cp -a %{tree}/. %{buildroot}/

%files
/opt/lokieditz
/usr/bin/lokieditz
/usr/share/applications/lokieditz.desktop
/usr/share/icons/hicolor/scalable/apps/lokieditz.svg
/usr/share/metainfo/io.github.lokieditz.LOKIEDITZ.metainfo.xml

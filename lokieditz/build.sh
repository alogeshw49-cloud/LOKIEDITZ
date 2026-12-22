#!/bin/sh
# Rebuild the libraries that come with the source after changing fast.c. Needs gcc, and aarch64-linux-gnu-gcc for the ARM one.
set -e
cd "$(dirname "$0")"
F="-O3 -ffast-math -fopenmp-simd -Wall -shared -fPIC -s fast.c -lm"
if [ "$(uname -m)" = x86_64 ]; then
  gcc -mavx2 -mfma -mtune=haswell $F -o libfast-avx2.so
  gcc -msse4.1 -mssse3 -mtune=generic $F -o libfast-sse4.so
  gcc -mtune=generic $F -o libfast-any.so
fi
CC="$(command -v aarch64-linux-gnu-gcc || true)"
[ "$(uname -m)" = aarch64 ] && CC=gcc
[ -z "$CC" ] || "$CC" -mtune=cortex-a76 $F -o libfast-arm64.so

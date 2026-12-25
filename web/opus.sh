#!/bin/bash
# libopus for web builds, for fan.audio.stream, into third_party/fan/web/
# usage: web/opus.sh [opus source folder]   without one the release is downloaded
set -e
cd "$(dirname "$0")/.."
root=$PWD
VERSION=1.6.1
out=$root/third_party/fan/web
src=${1:-$root/third_party/fan/repos/opus-$VERSION}
build=$root/third_party/fan/repos/opus-web

if [[ -z "$1" && ! -d "$src" ]]; then
  curl -fL "https://downloads.xiph.org/releases/opus/opus-$VERSION.tar.gz" -o "$src.tar.gz"
  tar -C "$(dirname "$src")" -xzf "$src.tar.gz"
fi
rm -rf "$build"
mkdir -p "$out/lib" "$out/include"
emcmake cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-O2 -pthread -ffunction-sections" \
  -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF -DOPUS_STACK_PROTECTOR=OFF -DOPUS_FORTIFY_SOURCE=OFF > /dev/null
cmake --build "$build" -j"${JOBS:-$(nproc)}" > /dev/null
cp "$build/libopus.a" "$out/lib/"
mkdir -p "$out/include/opus"
cp "$src"/include/*.h "$out/include/opus/"
echo "built $out/lib/libopus.a"

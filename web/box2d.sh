#!/bin/bash
# Box2D for web builds with --physics, the desktop's version, into third_party/fan/web/
set -e
cd "$(dirname "$0")/.."
root=$PWD
VERSION=3.1.1
SHA256=fb6ef914b50f4312d7d921a600eabc12318bb3c55a0b8c0b90608fa4488ef2e4
out=$root/third_party/fan/web
src=$root/third_party/fan/repos/box2d-$VERSION
build=$root/third_party/fan/repos/box2d-web

if [[ ! -d "$src" ]]; then
  mkdir -p "$(dirname "$src")"
  curl -fL "https://github.com/erincatto/box2d/archive/refs/tags/v$VERSION.tar.gz" -o "$src.tar.gz"
  echo "$SHA256  $src.tar.gz" | sha256sum -c -
  tar -C "$(dirname "$src")" -xzf "$src.tar.gz"
fi
rm -rf "$build"
mkdir -p "$out/lib" "$out/include"
emcmake cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-pthread -ffunction-sections" \
  -DBOX2D_SAMPLES=OFF -DBOX2D_UNIT_TESTS=OFF -DBOX2D_BENCHMARKS=OFF -DBOX2D_DOCS=OFF > /dev/null
cmake --build "$build" --target box2d -j"${JOBS:-$(nproc)}" > /dev/null
cp "$(find "$build" -name 'libbox2d*.a' | head -1)" "$out/lib/libbox2d.a"
cp -r "$src/include/box2d" "$out/include/"
echo "built $out/lib/libbox2d.a"

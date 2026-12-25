#!/bin/bash
# OpenSSL's libcrypto for web builds, trimmed to what fan.network.crypto uses, into third_party/fan/web/
# usage: web/openssl.sh [openssl source folder]   without one the release is downloaded
set -e
cd "$(dirname "$0")/.."
root=$PWD
VERSION=3.6.5
URL=https://github.com/openssl/openssl/releases/download/openssl-$VERSION/openssl-$VERSION.tar.gz
out=$root/third_party/fan/web
build=$root/third_party/fan/repos/openssl-web
jobs=${JOBS:-$(nproc)}

rm -rf "$build"
mkdir -p "$build" "$out/lib" "$out/include"
if [[ -n "$1" ]]; then
  tar -C "$1" -c --exclude='*.obj' --exclude='*.o' --exclude='*.lib' --exclude='*.a' --exclude='*.pdb' --exclude='*.d' --exclude='*.exe' \
    --exclude=./fuzz/corpora --exclude=./.git . | tar -C "$build" -x
  # what an earlier build of it generated is for another system
  (cd "$build" && find . -name '*.in' | while read -r f; do rm -f "${f%.in}"; done; rm -f makefile Makefile configdata.pm)
else
  curl -fL "$URL" -o "$build.tar.gz"
  curl -fL "$URL.sha256" | awk -v f="$build.tar.gz" '{print $1 "  " f}' | sha256sum -c
  tar -C "$build" --strip-components=1 -xzf "$build.tar.gz"
fi
cd "$build"
# folders a trimmed source may lack, Configure reads them even when they aren't built
mkdir -p doc fuzz test demos
touch doc/build.info fuzz/build.info test/build.info
CC=emcc AR=emar RANLIB=emranlib perl ./Configure linux-generic32 \
  no-asm no-shared no-tests threads no-dso no-module no-engine no-sock no-afalgeng no-apps no-docs no-ui-console no-legacy \
  no-aria no-bf no-blake2 no-camellia no-cast no-cmp no-cms no-comp no-ct no-des no-dh no-dsa no-dtls no-ec2m no-gost no-http no-idea \
  no-lms no-md4 no-mdc2 no-ml-dsa no-ml-kem no-nextprotoneg no-ocb no-ocsp no-quic no-rc2 no-rc4 no-rc5 no-rmd160 no-scrypt no-seed \
  no-siphash no-slh-dsa no-sm2 no-sm3 no-sm4 no-srp no-srtp no-ssl3 no-tls1 no-ts no-whirlpool \
  -Oz -pthread -ffunction-sections -fdata-sections > configure.log 2>&1 || { tail -20 configure.log; exit 1; }
sed -i 's/^CROSS_COMPILE=.*/CROSS_COMPILE=/' Makefile
make -j"$jobs" build_generated > make.log 2>&1 && make -j"$jobs" libcrypto.a >> make.log 2>&1 || { tail -30 make.log; exit 1; }
cp libcrypto.a "$out/lib/"
rm -rf "$out/include/openssl"
cp -r include/openssl "$out/include/"
rm -f "$out"/include/openssl/*.in
# libuv's own header describes what fan/web/uv_web.cpp does for it
if [[ ! -f "$out/include/uv.h" ]]; then
  uv=$root/third_party/fan/repos/libuv-headers
  [[ -d "$uv" ]] || git clone --quiet --depth 1 -b v1.51.0 https://github.com/libuv/libuv "$uv"
  cp -r "$uv/include/uv.h" "$uv/include/uv" "$out/include/"
fi
echo "built $out/lib/libcrypto.a"

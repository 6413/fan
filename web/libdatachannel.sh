#!/bin/bash
# libdatachannel (WebRTC) for the web relay's server (fan.network.web_relay with FAN_WEB_RTC), static, without media
# usage: web/libdatachannel.sh <install folder> [source folder]   without one the source is downloaded
# prints the linker's flags last
set -e
out=$(mkdir -p "$1" && cd "$1" && pwd)
src=$2
if [[ -z "$src" ]]; then
  src=$out/src
  [[ -d "$src" ]] || git clone -q --depth 1 -b v0.25.0 https://github.com/paullouisageneau/libdatachannel.git "$src"
  git -C "$src" submodule update -q --init --depth 1 deps/libjuice deps/usrsctp deps/plog
fi
# usrsctp, the part that sends, did badly with losses for what is never sent again: see the comments in the patch
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if ! grep -q FAN_LEAST_WINDOW "$src/deps/usrsctp/usrsctplib/netinet/sctp_output.c"; then
  patch -s -p1 -d "$src/deps/usrsctp" < "$here/usrsctp.patch"
fi
cmake -S "$src" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF \
  -DNO_MEDIA=ON -DNO_WEBSOCKET=ON -DNO_EXAMPLES=ON -DNO_TESTS=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > /dev/null
cmake --build "$out/build" -j"${JOBS:-$(nproc)}" --target datachannel-static > /dev/null 2>&1 || cmake --build "$out/build" -j"${JOBS:-$(nproc)}" > /dev/null
mkdir -p "$out/lib" "$out/include/rtc"
find "$out/build" -name '*.a' -exec cp {} "$out/lib/" \;
cp "$src/include/rtc/rtc.h" "$src/include/rtc/version.h" "$out/include/rtc/"
echo "-L$out/lib -ldatachannel-static -ljuice-static -lusrsctp -lssl -lcrypto"

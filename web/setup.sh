#!/bin/bash
# toolchain for web/build.py: emsdk 4.0.1 (last with -sUSE_WEBGPU, matches imgui 1.91.7's wgpu backend)
# + libc++ std module source matching its libc++ (19.1.6), emsdk 4.0.1 doesn't ship std.cppm
set -e
cd "$(dirname "$0")/.."
D=third_party/fan
EMSDK_VERSION=4.0.1
LIBCXX_TAG=llvmorg-19.1.6

if [[ -z "$SKIP_EMSDK" ]]; then
  [[ -d $D/emsdk ]] || git clone --depth 1 https://github.com/emscripten-core/emsdk $D/emsdk
  $D/emsdk/emsdk install $EMSDK_VERSION
  $D/emsdk/emsdk activate $EMSDK_VERSION
fi

if [[ ! -f $D/std_module/std.cppm ]]; then
  rm -rf $D/repos/llvm-libcxx
  git clone --quiet --depth 1 --filter=blob:none --sparse -b $LIBCXX_TAG https://github.com/llvm/llvm-project $D/repos/llvm-libcxx
  git -C $D/repos/llvm-libcxx sparse-checkout set libcxx/modules
  python3 - $D/repos/llvm-libcxx/libcxx/modules $D/std_module <<'EOF'
import re, sys, shutil, os
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for d in ['std', 'std.compat']:
  shutil.copytree(os.path.join(src, d), os.path.join(dst, d), dirs_exist_ok=True)
cm = open(os.path.join(src, 'CMakeLists.txt')).read()
for out, var in [('std.cppm', 'LIBCXX_MODULE_STD'), ('std.compat.cppm', 'LIBCXX_MODULE_STD_COMPAT')]:
  files = re.search(r'set\(' + var + r'_SOURCES\n(.*?)\)', cm, re.S).group(1).split()
  text = open(os.path.join(src, out + '.in')).read().replace('@' + var + '_INCLUDE_SOURCES@', ''.join(f'#include "{f}"\n' for f in files))
  open(os.path.join(dst, out), 'w').write(text)
EOF
fi
python3 web/std_once.py $D/std_module

echo "done. build: source $D/emsdk/emsdk_env.sh && python3 web/build.py [--release]"

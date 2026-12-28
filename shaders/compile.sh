#!/usr/bin/env bash
# Compiles the 2D shaders to SPIR-V for programs built without FAN_SHADERC: x.frag -> x.frag.spv next to it, and
# spirv.txt with the checksum of every source they were made from. fan compares it when it loads one, so an old
# result is never used for a changed shader. Compiles only what changed (by content, not by time).
# The flags give the same result as fan's own compile at run time (compile_file in vk_core_shader_impl.cpp).
# GLSLC: which glslc, else the one in PATH, the Vulkan SDK or xmake's packages
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
list=shaders/spirv.txt
flags="--target-env=vulkan1.2 -O"

glslc=${GLSLC:-$(command -v glslc || true)}
if [ -z "$glslc" ]; then
  sdk=${VULKAN_SDK:-}
  for f in "${sdk//\\//}"/{Bin,bin}/glslc{,.exe} ~/.xmake/packages/s/shaderc/*/*/bin/glslc; do
    if [ -x "$f" ]; then glslc=$f; break; fi
  done
fi
[ -n "$glslc" ] || { echo "error: no glslc to compile the shaders: install shaderc or the Vulkan SDK, or set GLSLC" >&2; exit 1; }

# left out: 3D, and old ones that nothing loads and that don't compile
mapfile -t files < <(find shaders/vulkan -type f \( -name '*.vert' -o -name '*.frag' -o -name '*.comp' \) \
  -not -path '*/ray_tracing/*' -not -path '*/examples/*' \
  -not -name 'button.*' -not -name 'letter.*' -not -path '*/vulkan/downsample.frag' | LC_ALL=C sort)
# another compiler or other flags: everything again
head="# $flags $("$glslc" --version | tr -d '\r' | tr '\n' ' ')"
mapfile -t sums < <(cksum "${files[@]}" | tr -d '\r')
[ ${#sums[@]} = ${#files[@]} ] || { echo "error: could not read the shaders" >&2; exit 1; }

declare -A have=()
if [ -f $list ]; then
  mapfile -t old < $list
  if [ "${old[0]:-}" = "$head" ]; then for l in "${old[@]:1}"; do have[$l]=1; done; fi
fi
todo=()
for i in "${!files[@]}"; do
  if [ -z "${have[${sums[$i]}]:-}" ] || [ ! -s "${files[$i]}.spv" ]; then todo+=("${files[$i]}"); fi
done

if [ ${#todo[@]} -gt 0 ]; then
  # gone until all are done: after an error in one, none count as ready
  rm -f $list
  printf '%s\0' "${todo[@]}" | xargs -0 -P 6 -I{} "$glslc" $flags {} -o {}.spv
fi
printf '%s\n' "$head" "${sums[@]}" > $list
echo "shaders: ${#todo[@]} of ${#files[@]} compiled"

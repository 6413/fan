#!/bin/sh
# gui.vert and gui.frag as numbers into gui_shaders.h. Run after changing them, needs glslc of the Vulkan SDK
cd "$(dirname "$0")" || exit 1
{
  echo "// made by make_shaders.sh"
  one() { echo "static const uint32_t $1[] = {"; shift; glslc -O -mfmt=num "$@" -o - || exit 1; echo "};"; }
  one gui_vertex_spv gui.vert
  one gui_fragment_spv gui.frag
  one gui_fragment_subpixel_spv -DSUBPIXEL gui.frag
} > gui_shaders.h

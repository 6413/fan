#pragma once

// Reads .ttf files for own_gui_draw.h. Include before import std.
// stb_truetype by Sean Barrett: a library of its own, fan happens to have it in ImGui's folder.
#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#include <fan/stb/stb_truetype.h>

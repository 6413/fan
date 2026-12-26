// The color emojis of a font (COLR version 0: each one is a few one-color shapes on top of each other), for programs in
// the browser. FreeType draws them on the desktop, a page has only stb_truetype, which knows nothing of colors

#include <emscripten.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#if defined(__clang__)
  #pragma clang diagnostic ignored "-Wunused-function"
#endif
#include <fan/imgui/imstb_truetype.h>

namespace {
  std::uint32_t u16(const std::uint8_t* p) { return p[0] << 8 | p[1]; }
  std::uint32_t u32(const std::uint8_t* p) { return u16(p) << 16 | u16(p + 2); }
}

// draws each of the characters into its own cell of a grid. 0 in the characters: nothing goes there. to: r, g, b, a
// bytes, pitch in pixels. Characters the font does not have become 0
extern "C" void fan_web_draw_emojis(const unsigned char* font, unsigned int* characters, int count, int columns, int cell,
  unsigned int* to, int pitch) {
  stbtt_fontinfo info;
  if (!stbtt_InitFont(&info, font, stbtt_GetFontOffsetForIndex(font, 0))) {
    std::fill(characters, characters + count, 0);
    return;
  }
  const std::uint8_t* colr = nullptr;
  const std::uint8_t* cpal = nullptr;
  for (std::uint32_t i = 0, tables = u16(font + 4); i < tables; ++i) {
    const std::uint8_t* t = font + 12 + i * 16;
    if (u32(t) == 0x434F4C52) colr = font + u32(t + 8);
    if (u32(t) == 0x4350414C) cpal = font + u32(t + 8);
  }
  if (!colr || !cpal) {
    std::fill(characters, characters + count, 0);
    return;
  }
  const std::uint8_t* bases = colr + u32(colr + 4);
  const std::uint8_t* layers = colr + u32(colr + 8);
  std::uint32_t base_count = u16(colr + 2);
  const std::uint8_t* palette = cpal + u32(cpal + 8) + u16(cpal + 12) * 4;
  std::uint32_t colors = u16(cpal + 2);

  int ascent, descent, gap;
  stbtt_GetFontVMetrics(&info, &ascent, &descent, &gap);
  // a pixel is left free around each, so that neighbors don't show at the edges
  float scale = float(cell - 2) / (ascent - descent);
  std::vector<std::uint8_t> shape;
  std::vector<float> picture(cell * cell * 4); // with the alpha multiplied in

  for (int i = 0; i < count; ++i) {
    std::uint32_t glyph = characters[i] ? stbtt_FindGlyphIndex(&info, characters[i]) : 0;
    const std::uint8_t* base = nullptr;
    for (std::uint32_t low = 0, high = base_count; glyph && low < high;) {
      std::uint32_t middle = (low + high) / 2, at = u16(bases + middle * 6);
      if (at == glyph) { base = bases + middle * 6; break; }
      if (at < glyph) low = middle + 1;
      else high = middle;
    }
    if (!base) {
      characters[i] = 0;
      continue;
    }
    std::fill(picture.begin(), picture.end(), 0.f);
    int advance, bearing;
    stbtt_GetGlyphHMetrics(&info, glyph, &advance, &bearing);
    float left = 1.f + (cell - 2 - advance * scale) * 0.5f, line = 1.f + ascent * scale;
    float shift_x = left - std::floor(left), shift_y = line - std::floor(line);
    for (std::uint32_t l = 0, first = u16(base + 2), n = u16(base + 4); l < n; ++l) {
      const std::uint8_t* layer = layers + (first + l) * 4;
      std::uint32_t color = u16(layer + 2);
      const std::uint8_t white[4] {255, 255, 255, 255};
      const std::uint8_t* bgra = color < colors ? palette + color * 4 : white;
      int x0, y0, x1, y1;
      stbtt_GetGlyphBitmapBoxSubpixel(&info, u16(layer), scale, scale, shift_x, shift_y, &x0, &y0, &x1, &y1);
      int at_x = x0 + (int)std::floor(left), at_y = y0 + (int)std::floor(line);
      int w = x1 - x0, h = y1 - y0;
      if (w <= 0 || h <= 0) {
        continue;
      }
      shape.assign(w * h, 0);
      stbtt_MakeGlyphBitmapSubpixel(&info, shape.data(), w, h, w, scale, scale, shift_x, shift_y, u16(layer));
      for (int y = std::max(0, -at_y); y < std::min(h, cell - at_y); ++y) {
        for (int x = std::max(0, -at_x); x < std::min(w, cell - at_x); ++x) {
          float a = shape[y * w + x] / 255.f * bgra[3] / 255.f;
          if (a == 0.f) {
            continue;
          }
          float* p = &picture[((at_y + y) * cell + at_x + x) * 4];
          p[0] = p[0] * (1.f - a) + bgra[2] * a;
          p[1] = p[1] * (1.f - a) + bgra[1] * a;
          p[2] = p[2] * (1.f - a) + bgra[0] * a;
          p[3] = p[3] * (1.f - a) + a;
        }
      }
    }
    for (int y = 0; y < cell; ++y) {
      unsigned int* row = to + (i / columns * cell + y) * pitch + i % columns * cell;
      for (int x = 0; x < cell; ++x) {
        const float* p = &picture[(y * cell + x) * 4];
        auto byte = [&](float v) { return (std::uint32_t)std::min(255.f, v / std::max(p[3], 0.001f) + 0.5f); };
        row[x] = p[3] <= 0.f ? 0 : byte(p[0]) | byte(p[1]) << 8 | byte(p[2]) << 16 | (std::uint32_t)(p[3] * 255.f + 0.5f) << 24;
      }
    }
  }
}

// letters drawn by the browser with the fonts of the computer it runs on, each into its own cell of a grid: the line is em
// pixels under the cell's top, after one empty pixel on both sides. advances: how wide each is, in pixels
EM_JS(void, fan_web_js_draw_letters, (const unsigned int* characters, int count, int columns, int width, int height, int em,
  unsigned int* to, int pitch, float* advances), {
  const rows = Math.ceil(count / columns);
  const context = new OffscreenCanvas(columns * width, rows * height).getContext('2d', { willReadFrequently: true });
  context.fillStyle = '#fff';
  let chinese = null;
  const mark = new RegExp('^' + String.fromCharCode(92) + 'p{M}$', 'u'); // a backslash written here is lost on the way into the page
  for (let i = 0; i < count; ++i) {
    const code = HEAPU32[(characters >> 2) + i];
    if (chinese != code >= 0x2e80) {
      chinese = code >= 0x2e80;
      context.font = em + 'px ' + (chinese ? '"Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Noto Sans SC", ' : "") + 'sans-serif';
    }
    const text = String.fromCodePoint(code);
    // a mark goes on the letter before it: drawn on a space that then lies over that letter, told by a width below 0
    if (mark.test(text)) {
      const space = String.fromCharCode(0xa0);
      HEAPF32[(advances >> 2) + i] = -context.measureText(space).width;
      context.fillText(space + text, i % columns * width + 1, Math.floor(i / columns) * height + 1 + em);
      continue;
    }
    HEAPF32[(advances >> 2) + i] = context.measureText(text).width;
    context.fillText(text, i % columns * width + 1, Math.floor(i / columns) * height + 1 + em);
  }
  const drawn = context.getImageData(0, 0, columns * width, rows * height).data;
  for (let y = 0, from = 3; y < rows * height; ++y) {
    for (let x = 0, at = to + y * pitch * 4; x < columns * width; ++x, from += 4, at += 4) {
      HEAPU8[at] = HEAPU8[at + 1] = HEAPU8[at + 2] = 255;
      HEAPU8[at + 3] = drawn[from];
    }
  }
});
extern "C" void fan_web_draw_letters(const unsigned int* characters, int count, int columns, int width, int height, int em,
  unsigned int* to, int pitch, float* advances) {
  fan_web_js_draw_letters(characters, count, columns, width, height, em, to, pitch, advances);
}

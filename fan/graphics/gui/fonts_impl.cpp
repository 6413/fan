// Which font file has a character, and how it is drawn into the atlas. Nothing is drawn before it is needed:
// a size, a script or an emoji costs only what is on the screen.
module;

#if defined(FAN_WINDOW) && defined(FAN_GUI)
  #include <float.h>
  #include <stdarg.h>
  #include <stddef.h>
  #include <stdint.h>
  #if defined(FAN_WEB)
    #define STBTT_STATIC
    #define STB_TRUETYPE_IMPLEMENTATION
    #include <fan/stb/stb_truetype.h>
  #else
    #include <ft2build.h>
    #include FT_FREETYPE_H
  #endif
#endif

module fan.graphics.gui.base;

#if defined (FAN_WINDOW)

import std;

#if defined(FAN_GUI)

#if defined(FAN_AUDIO)
import fan.audio;
#endif

import fan.types.fstring;
import fan.types.vector;
import fan.types.color;
import fan.types.matrix;
import fan.math;
import fan.print.error;
import fan.print;
import fan.io.file;
import fan.i18n;
import fan.graphics.common_context;
import fan.graphics.gui.core;
#if !defined(FAN_GUI_WGPU)
import fan.graphics.gui.vulkan;
#endif
import fan.graphics.gui.types;
import fan.window.input;
#if defined(FAN_TEST)
import fan.test.mode;
#endif

namespace fan::graphics::gui {
  //------------------------------------------------------- settings

  static f32_t font_scale = 1.f;
  static f32_t font_weight = 1.f;                // the letters' coverage times this, 1 is the font as it is
  static bool font_subpixel = true;              // letters drawn per colour stripe of the screen, like Windows' own text
  static bool font_subpixel_bgr = false;         // the stripes go blue, green, red
  static bool emojis_enabled = false;
  static bool letters_outdated = false;          // forgotten before the next frame

  void reload_fonts() { letters_outdated = true; }
  void load_emojis() {
    emojis_enabled = true;
    reload_fonts();
  }
  std::uint32_t fonts_generation() {
    return core::get_current_context() ? (std::uint32_t)get_io().Fonts->generation : 0;
  }

  bool subpixel_supported() {
  #if defined(FAN_GUI_WGPU)
    return core::wgpu_has_subpixel_text();
  #else
    return core::vulkan_has_subpixel_text();
  #endif
  }
  template <typename T>
  static void set_letters(T& setting, T value) {
    if (std::exchange(setting, value) != value) {
      reload_fonts();
    }
  }
  void set_font_subpixel_bgr(bool bgr) { set_letters(font_subpixel_bgr, bgr); }
  void set_font_subpixel(bool enabled) { set_letters(font_subpixel, enabled); }
  void set_font_weight(f32_t weight) { set_letters(font_weight, std::clamp(weight, 0.5f, 4.f)); }
  void set_font_path(font::type_t type, const std::string& path) {
    // empty: back to the font the engine ships (the paths' first values)
    static const auto defaults = get_font_paths();
    if (type >= 0 && type < font::count) {
      get_font_paths()[type] = path.empty() ? defaults[type] : path;
    }
  }

  // how many real pixels one unit of the gui is: letters are drawn that much finer
#if defined(FAN_WEB)
  #if defined(FAN_WEB_ENGINE)
  extern "C" float fan_web_content_scale();
  #else
  extern "C" double emscripten_get_device_pixel_ratio();
  static f32_t fan_web_content_scale() { return (f32_t)emscripten_get_device_pixel_ratio(); }
  #endif
  extern "C" void fan_web_draw_emojis(const unsigned char* font, unsigned int* characters, int count, int columns, int cell,
    unsigned int* to, int pitch);
  extern "C" void fan_web_draw_letters(const unsigned int* characters, int count, int columns, int width, int height, int em,
    unsigned int* to, int pitch, float* advances);
  // the page's zoom as it is: letters made for another one are resized on their way to the screen and blur
  static f32_t wanted_font_density() { return std::clamp(fan_web_content_scale(), 0.5f, 6.f); }
#else
  static f32_t wanted_font_density() { return 1.f; }
#endif
  static f32_t font_density = 1.f;

  //------------------------------------------------------- which file has a character

  using ranges_t = std::initializer_list<std::pair<std::uint32_t, std::uint32_t>>;
  static bool in_ranges(std::uint32_t c, ranges_t ranges) {
    return std::ranges::any_of(ranges, [c](auto& r) { return c >= r.first && c <= r.second; });
  }
  static bool is_emoji(std::uint32_t c) {
    return in_ranges(c, {
      {0x203C, 0x2049}, {0x2122, 0x2139}, {0x2194, 0x21AA}, {0x231A, 0x23FF}, {0x24C2, 0x24C2}, {0x25AA, 0x25FE}, {0x2600, 0x27BF},
      {0x2934, 0x2935}, {0x2B05, 0x2B55}, {0x3030, 0x303D}, {0x3297, 0x3299},
      {0x1F000, 0x1F2FF},                        // mahjong, cards, enclosed letters, flags' letters
      {0x1F300, 0x1F64F}, {0x1F680, 0x1F6FF}, {0x1F900, 0x1F9FF}, {0x1FA70, 0x1FAFF}
    });
  }
  // the text's font is asked for these before the emojis' one
  static bool is_plain_text(std::uint32_t c) { return c < 0x2000 || in_ranges(c, {{0x2010, 0x203A}, {0x20AC, 0x20AC}, {0x2122, 0x2122}}); }
  // what says where a text goes or may break, and the emojis' variation signs
  static bool is_unseen(std::uint32_t c) {
    return in_ranges(c, {{0x200B, 0x200F}, {0x202A, 0x202E}, {0x2060, 0x2060}, {0x2066, 0x2069}, {0xFE0E, 0xFE0F}, {0xFEFF, 0xFEFF}});
  }
  static bool is_hangul(std::uint32_t c) { return in_ranges(c, {{0xAC00, 0xD7AF}, {0x1100, 0x11FF}, {0x3130, 0x318F}}); }
  static bool is_cjk(std::uint32_t c) {
    return in_ranges(c, {{0x2E80, 0x9FFF}, {0xAC00, 0xD7AF}, {0xF900, 0xFAFF}, {0xFE30, 0xFE4F}, {0xFF00, 0xFFEF}});
  }

  static const char* letter_font_path(bool bold) {
    return bold ? "fonts/Inter/Inter_18pt-Bold.ttf" : "fonts/Inter/Inter_18pt-Regular.ttf";
  }
  // Twemoji (Mozilla twemoji-colr v0.7.0, CC-BY 4.0, see fonts/twemoji/LICENSE.md), cut to the ranges above
  static constexpr const char* emoji_font_path = "fonts/twemoji/twemoji.ttf";

  struct font_file_t {
    std::string path;
    int index = 0;                               // in a collection
  };

#if !defined(FAN_WEB)
  #if !defined(_WIN32)
  // a font file of the system by how its name starts, the regular one of a family. The folders are looked through once,
  // when a text first needs it
  static std::string find_system_font(std::string_view name) {
    static const std::vector<std::filesystem::path> all = [] {
      std::vector<std::filesystem::path> found;
      std::vector<std::string> folders = {"/usr/share/fonts", "/usr/local/share/fonts", "/run/current-system/sw/share/X11/fonts"};
      if (const char* home = std::getenv("HOME")) {
        folders.push_back(std::string(home) + "/.local/share/fonts");
        folders.push_back(std::string(home) + "/.fonts");
        folders.push_back(std::string(home) + "/.nix-profile/share/fonts");
      }
      for (const auto& folder : folders) {
        std::error_code ec;
        std::filesystem::recursive_directory_iterator it(folder, std::filesystem::directory_options::skip_permission_denied, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
          auto type = it->path().extension();
          if (type == ".ttf" || type == ".otf" || type == ".ttc") {
            found.push_back(it->path());
          }
        }
      }
      return found;
    }();
    const std::filesystem::path* best = nullptr;
    int best_score = 0;
    for (const auto& path : all) {
      std::string file = path.stem().string();
      if (!file.starts_with(name)) {
        continue;
      }
      // Regular, else the whole family in one file, else whatever there is. The shortest name of those: not a condensed one
      int score = 1000 - (int)std::min<std::size_t>(file.size(), 200);
      score += file.contains("Regular") ? 2000 : file.contains("Bold") || file.contains("Italic") || file.contains("Oblique") ||
        file.contains("Light") || file.contains("Thin") || file.contains("Black") ? 0 : 1500;
      if (score > best_score) {
        best_score = score;
        best = &path;
      }
    }
    return best ? best->string() : std::string();
  }
  #endif

  // the first of them this computer has: a file on Windows, elsewhere how the name of one starts
  static std::string find_font(std::initializer_list<const char*> names) {
    for (const char* name : names) {
    #if defined(_WIN32)
      std::string file = std::string("C:/Windows/Fonts/") + name;
      std::error_code ec;
      if (std::filesystem::is_regular_file(file, ec)) {
        return file;
      }
    #else
      if (std::string file = find_system_font(name); !file.empty()) {
        return file;
      }
    #endif
    }
    return {};
  }

  // Chinese and Japanese
  static const font_file_t& cjk_font() {
    static const font_file_t found = [] {
      // a font put next to the program wins
      for (const char* own : {"fonts/cjk.ttf", "fonts/cjk.otf", "fonts/cjk.ttc"}) {
        if (auto p = fan::io::file::find_relative_path(own); !p.empty()) {
          return font_file_t{p.string()};
        }
      }
    #if defined(_WIN32)
      std::string file = find_font({"msyh.ttc", "Deng.ttf", "simhei.ttf", "simsun.ttc", "YuGothR.ttc", "msgothic.ttc"});
    #else
      std::string file = find_font({"NotoSansCJK", "NotoSansSC", "SourceHanSans", "wqy", "DroidSansFallback", "PingFang"});
    #endif
      if (file.empty()) {
        fan::print("no font with Chinese characters found, put one at fonts/cjk.ttf");
      }
      // the Noto Sans CJK collections hold JP, KR, SC, TC, HK in that order: 2 is simplified Chinese
      return font_file_t{file, file.ends_with(".ttc") && file.contains("NotoSansCJK") ? 2 : 0};
    }();
    return found;
  }

  // the computer's own font for a script. No font of the program has those letters, and one with all would be huge
  struct script_t {
    std::uint32_t from, to;
    std::initializer_list<const char*> windows, others;
  };
  static const script_t scripts[] = {
    {0x0370, 0x052F, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSans-", "DejaVuSans"}}, // Greek, Cyrillic
    {0x1F00, 0x1FFF, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSans-", "DejaVuSans"}},
    {0x0530, 0x058F, {"segoeui.ttf", "sylfaen.ttf"}, {"NotoSansArmenian", "DejaVuSans"}},
    {0x0590, 0x05FF, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSansHebrew", "DejaVuSans"}},
    {0xFB1D, 0xFB4F, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSansHebrew", "DejaVuSans"}},
    {0x0600, 0x077F, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSansArabic", "NotoNaskhArabic", "DejaVuSans"}},
    {0xFB50, 0xFDFF, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSansArabic", "NotoNaskhArabic", "DejaVuSans"}},
    {0xFE70, 0xFEFC, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSansArabic", "NotoNaskhArabic", "DejaVuSans"}},
    {0x0900, 0x097F, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansDevanagari", "Lohit-Devanagari"}},
    {0x0980, 0x09FF, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansBengali", "Lohit-Bengali"}},
    {0x0A00, 0x0A7F, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansGurmukhi"}},
    {0x0A80, 0x0AFF, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansGujarati"}},
    {0x0B80, 0x0BFF, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansTamil", "Lohit-Tamil"}},
    {0x0C00, 0x0C7F, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansTelugu"}},
    {0x0C80, 0x0CFF, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansKannada"}},
    {0x0D00, 0x0D7F, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansMalayalam"}},
    {0x0E00, 0x0E7F, {"LeelawUI.ttf", "tahoma.ttf"}, {"NotoSansThai", "NotoSerifThai", "Loma"}},
    {0x10A0, 0x10FF, {"segoeui.ttf", "sylfaen.ttf"}, {"NotoSansGeorgian", "DejaVuSans"}},
    {0xAC00, 0xD7AF, {"malgun.ttf"}, {}},        // on Linux the Chinese font has Korean too
    {0x1100, 0x11FF, {"malgun.ttf"}, {}},
    {0x3130, 0x318F, {"malgun.ttf"}, {}},
    // symbols, arrows, rare Latin letters
    {0, 0x1FFFF, {"segoeui.ttf"}, {"DejaVuSans", "NotoSans-"}},
    {0, 0x1FFFF, {"seguisym.ttf"}, {"NotoSansSymbols2", "NotoSansSymbols", "FreeSans"}},
  };
  static const std::string& script_font(std::size_t i) {
    static std::array<std::optional<std::string>, std::size(scripts)> found;
    if (!found[i]) {
    #if defined(_WIN32)
      found[i] = find_font(scripts[i].windows);
    #else
      found[i] = find_font(scripts[i].others);
    #endif
    }
    return *found[i];
  }

  //------------------------------------------------------- FreeType

  struct font_face_t {
    std::vector<unsigned char> data;
    FT_Face face = nullptr;
    int height = 0;                              // what it is set to now, in 1/64 pixels

    void set_height(f32_t pixels) {
      int wanted = (int)(pixels * 64.f);
      if (wanted == height) {
        return;
      }
      height = wanted;
      FT_Size_RequestRec size{FT_SIZE_REQUEST_TYPE_REAL_DIM, 0, wanted, 0, 0};
      FT_Request_Size(face, &size);
    }
  };
  // kept open from its first letter on. Null when it can't be read
  static font_face_t* open_font(const font_file_t& file) {
    static std::map<std::pair<std::string, int>, std::unique_ptr<font_face_t>> faces;
    if (file.path.empty()) {
      return nullptr;
    }
    auto [it, added] = faces.try_emplace({file.path, file.index});
    if (added) {
      static FT_Library library = [] { FT_Library l = nullptr; FT_Init_FreeType(&l); return l; }();
      auto face = std::make_unique<font_face_t>();
      std::error_code ec;
      bool opened;
      if (std::filesystem::file_size(file.path, ec) > 4'000'000 && !ec) {
        opened = FT_New_Face(library, file.path.c_str(), file.index, &face->face) == 0; // read as needed
      }
      else {
        std::ifstream in(file.path, std::ios::binary);
        face->data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        opened = FT_New_Memory_Face(library, face->data.data(), (FT_Long)face->data.size(), file.index, &face->face) == 0;
      }
      if (opened && FT_Select_Charmap(face->face, FT_ENCODING_UNICODE) == 0) {
        it->second = std::move(face);
      }
      else {
        fan::print("font can't be read: " + file.path);
      }
    }
    return it->second.get();
  }

  static bool draw_letter(font_face_t* face, core::font_t* font, std::uint32_t c, bool own, bool emoji, core::font_glyph_t* out) {
    if (!face) {
      return false;
    }
    FT_UInt index = FT_Get_Char_Index(face->face, c);
    if (index == 0) {
      return false;
    }
    face->set_height(font->font_size * font->density);
    FT_Int32 flags = FT_LOAD_NO_BITMAP | (emoji ? FT_LOAD_COLOR : 0) | FT_LOAD_TARGET_LIGHT;
    if (FT_Load_Glyph(face->face, index, flags) != 0) {
      return false;
    }
    FT_GlyphSlot slot = face->face->glyph;
    bool subpixel = own && font_subpixel && subpixel_supported();
    if (FT_Render_Glyph(slot, subpixel ? FT_RENDER_MODE_LCD : FT_RENDER_MODE_NORMAL) != 0) {
      return false;
    }
    const FT_Bitmap& bitmap = slot->bitmap;
    f32_t unit = 1.f / font->density;
    out->advance_x = slot->advance.x / 64.f * unit;
    f32_t shift = 0;
    if (emoji) {                                 // as wide as the line is high
      f32_t wide = std::max(out->advance_x, font->font_size);
      shift = (wide - out->advance_x) * 0.5f;
      out->advance_x = wide;
    }
    else {
      out->advance_x = std::round(out->advance_x);
    }
    int width = bitmap.pixel_mode == FT_PIXEL_MODE_LCD ? bitmap.width / 3 : bitmap.width, height = bitmap.rows;
    if (width == 0 || height == 0) {
      return true;
    }
    int x, y;
    std::uint32_t* to = font->container_atlas->place(width + 1, height + 1, &x, &y);
    if (!to) {
      return false;
    }
    auto strong = [own](std::uint32_t v) { return own ? std::min<std::uint32_t>((std::uint32_t)(v * font_weight), 255) : v; };
    for (int row = 0; row < height; ++row, to += core::font_atlas_t::width) {
      const std::uint8_t* from = bitmap.buffer + row * bitmap.pitch;
      for (int i = 0; i < width; ++i) {
        if (bitmap.pixel_mode == FT_PIXEL_MODE_LCD) {
          // red, green and blue coverage with alpha 0, that is how the shader knows them
          std::uint32_t r = strong(from[i * 3]), g = strong(from[i * 3 + 1]), b = strong(from[i * 3 + 2]);
          to[i] = font_subpixel_bgr ? core::col32(b, g, r, 0) : core::col32(r, g, b, 0);
        }
        else if (bitmap.pixel_mode == FT_PIXEL_MODE_BGRA) {
          const std::uint8_t* p = from + i * 4;
          std::uint32_t a = p[3];
          auto plain = [a](std::uint32_t v) { return std::min((v * 255 + a / 2) / a, 255u); }; // the alpha was multiplied in
          to[i] = a ? core::col32(plain(p[2]), plain(p[1]), plain(p[0]), a) : 0;
          out->colored = true;
        }
        else if (std::uint32_t a = strong(from[i])) {
          to[i] = core::col32(255, 255, 255, a);
        }
      }
    }
    out->visible = true;
    out->x0 = slot->bitmap_left * unit + shift;
    out->y0 = std::round(font->ascent) - slot->bitmap_top * unit;
    out->x1 = out->x0 + width * unit;
    out->y1 = out->y0 + height * unit;
    out->u0 = (f32_t)x;
    out->v0 = (f32_t)y;
    out->u1 = (f32_t)(x + width);
    out->v1 = (f32_t)(y + height);
    return true;
  }

  static font_file_t own_file(const std::string& path) {
    std::error_code ec;
    auto found = path.empty() ? std::filesystem::path() : std::filesystem::path(fan::io::file::find_relative_path(path));
    return {!found.empty() && std::filesystem::is_regular_file(found, ec) ? found.string() : std::string()};
  }
  // found once per path: the app may be started from another folder than the one with fonts/
  static const font_file_t& resolved(const std::string& path) {
    static std::map<std::string, font_file_t> all;
    auto [it, added] = all.try_emplace(path);
    if (added) {
      it->second = own_file(path);
    }
    return it->second;
  }
#endif

  //------------------------------------------------------- fonts

  static const std::string& family_path(int family) { return get_font_paths()[family]; }

#if !defined(FAN_WEB)
  static bool load_glyph(core::font_t* font, core::code_t c, core::font_glyph_t* out) {
    if (is_unseen(c)) {
      return true;
    }
    auto draw = [&](const font_file_t& file, bool own = false, bool emoji = false) { return draw_letter(open_font(file), font, c, own, emoji, out); };
    bool emoji = is_emoji(c);
    const font_file_t& own = resolved(family_path(font->family));
    if ((!emoji || is_plain_text(c)) && draw(own, true)) {
      return true;
    }
    if (emojis_enabled && emoji && draw(resolved(emoji_font_path), false, true)) {
      return true;
    }
    if (draw(resolved(letter_font_path(font->family == font::bold)))) {
      return true;
    }
    bool chinese = is_cjk(c);
    if (chinese && !is_hangul(c) && draw(cjk_font())) {
      return true;
    }
    for (std::size_t i = 0; i < std::size(scripts); ++i) {
      if (c >= scripts[i].from && c <= scripts[i].to && draw({script_font(i)})) {
        return true;
      }
    }
    return is_hangul(c) && draw(cjk_font());
  }
  static void measure_font(core::font_t* font) {
    font_face_t* face = open_font(resolved(family_path(font->family)));
    if (!face) {
      face = open_font(resolved(letter_font_path(false)));
    }
    font->ascent = font->font_size * 0.8f;
    font->descent = -font->font_size * 0.2f;
    if (face) {
      face->set_height(font->font_size * font->density);
      font->ascent = std::ceil(face->face->size->metrics.ascender / 64.f) / font->density;
      font->descent = std::ceil(face->face->size->metrics.descender / 64.f) / font->density;
    }
  }
#else
  // a page has no FreeType: the program's own fonts are drawn with stb_truetype, everything else by the browser with the
  // fonts of the computer it runs on
  struct web_face_t {
    std::vector<unsigned char> data;
    stbtt_fontinfo info;
    bool good = false;
  };
  static web_face_t& web_face(const std::string& path) {
    static std::map<std::string, std::unique_ptr<web_face_t>> faces;
    auto& face = faces[path];
    if (!face) {
      face = std::make_unique<web_face_t>();
      std::ifstream file(fan::io::file::find_relative_path(path), std::ios::binary);
      face->data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
      face->good = !face->data.empty() && stbtt_InitFont(&face->info, face->data.data(), stbtt_GetFontOffsetForIndex(face->data.data(), 0));
    }
    return *face;
  }
  static void set_place(core::font_glyph_t* out, f32_t x, f32_t y, int at_x, int at_y, int width, int height, f32_t unit) {
    out->visible = true;
    out->x0 = x;
    out->y0 = y;
    out->x1 = x + width * unit;
    out->y1 = y + height * unit;
    out->u0 = (f32_t)at_x;
    out->v0 = (f32_t)at_y;
    out->u1 = (f32_t)(at_x + width);
    out->v1 = (f32_t)(at_y + height);
  }
  static bool draw_own_letter(web_face_t& face, core::font_t* font, core::code_t c, core::font_glyph_t* out) {
    int glyph = face.good ? stbtt_FindGlyphIndex(&face.info, (int)c) : 0;
    if (!glyph) {
      return false;
    }
    f32_t unit = 1.f / font->density, scale = stbtt_ScaleForPixelHeight(&face.info, font->font_size * font->density);
    int advance, bearing, x0, y0, x1, y1;
    stbtt_GetGlyphHMetrics(&face.info, glyph, &advance, &bearing);
    out->advance_x = std::round(advance * scale * unit);
    bool striped = subpixel_supported(), subpixel = font_subpixel && striped;
    int fine = subpixel ? 3 : 1;
    stbtt_GetGlyphBitmapBox(&face.info, glyph, scale, scale, &x0, &y0, &x1, &y1);
    if (x1 <= x0 || y1 <= y0) {
      return true;
    }
    x0 -= subpixel;                              // the colours reach a little further
    x1 += subpixel;
    int width = x1 - x0, height = y1 - y0, x, y;
    std::uint32_t* to = font->container_atlas->place(width + 1, height + 1, &x, &y);
    if (!to) {
      return false;
    }
    static std::vector<unsigned char> drawn;
    int wide = width * fine;
    drawn.assign((std::size_t)wide * height, 0);
    int fine_x0, fine_y0, fine_x1, fine_y1;
    stbtt_GetGlyphBitmapBox(&face.info, glyph, scale * fine, scale, &fine_x0, &fine_y0, &fine_x1, &fine_y1);
    int left = std::max(fine_x0 - x0 * fine, 0);
    stbtt_MakeGlyphBitmap(&face.info, drawn.data() + left, std::min(fine_x1 - fine_x0, wide - left), std::min(fine_y1 - fine_y0, height), wide, scale * fine, scale, glyph);
    auto strong = [](int v) { return std::min<std::uint32_t>((std::uint32_t)(v * font_weight), 255); };
    for (int row = 0; row < height; ++row, to += core::font_atlas_t::width) {
      const unsigned char* from = drawn.data() + row * wide;
      for (int i = 0; i < width; ++i) {
        if (!subpixel) {
          // where the shader knows colour stripes, grey letters are three equal ones: white with a faint alpha beside
          // an empty pixel was taken for a full one, bright specks along the edges of a resized letter
          std::uint32_t a = strong(from[i]);
          to[i] = !a ? 0 : striped ? core::col32(a, a, a, 0) : core::col32(255, 255, 255, a);
          continue;
        }
        // each colour from its own third of the pixel and the ones beside it
        auto stripe = [&](int k) {
          int sum = 0;
          for (int n = k - 1; n <= k + 1; ++n) { sum += n >= 0 && n < wide ? from[n] : 0; }
          return strong(sum / 3);
        };
        std::uint32_t r = stripe(i * 3), g = stripe(i * 3 + 1), b = stripe(i * 3 + 2);
        to[i] = font_subpixel_bgr ? core::col32(b, g, r, 0) : core::col32(r, g, b, 0);
      }
    }
    set_place(out, x0 * unit, std::round(font->ascent) + y0 * unit, x, y, width, height, unit);
    return true;
  }
  static bool load_glyph(core::font_t* font, core::code_t c, core::font_glyph_t* out) {
    if (is_unseen(c)) {
      return true;
    }
    bool emoji = is_emoji(c);
    if ((!emoji || is_plain_text(c)) && draw_own_letter(web_face(family_path(font->family)), font, c, out)) {
      return true;
    }
    auto* atlas = font->container_atlas;
    static std::vector<unsigned int> cell_pixels;
    auto copy = [&](int width, int height, int* x, int* y) {
      std::uint32_t* to = atlas->place(width + 1, height + 1, x, y);
      for (int row = 0; to && row < height; ++row, to += core::font_atlas_t::width) {
        for (int i = 0; i < width; ++i) {
          unsigned int v = cell_pixels[(std::size_t)row * width + i];
          to[i] = v >> 24 ? v : 0;
        }
      }
      return to != nullptr;
    };
    unsigned int character = c;
    int x, y;
    if (emojis_enabled && emoji) {
      if (auto& face = web_face(emoji_font_path); !face.data.empty()) {
        int cell = std::clamp((int)std::ceil(font->font_size * font->density) + 2, 16, 162);
        cell_pixels.assign((std::size_t)cell * cell, 0);
        fan_web_draw_emojis(face.data.data(), &character, 1, 1, cell, cell_pixels.data(), cell);
        if (character) {
          if (!copy(cell, cell, &x, &y)) {
            return false;
          }
          f32_t size = font->font_size, pixel = size / (cell - 2);
          // the pictures reach from 0.84 above the line to 0.16 under it
          set_place(out, -pixel, std::round(font->ascent - size * 0.84f) - pixel, x, y, cell, cell, pixel);
          out->advance_x = size;
          out->colored = true;
          return true;
        }
        character = c;
      }
    }
    constexpr f32_t em_part = 0.78f;             // of the height of a line
    int em = std::max((int)std::ceil(font->font_size * em_part * font->density), 8), width = em + em / 5 + 2, height = em + em * 2 / 5 + 2;
    f32_t advance = 0;
    cell_pixels.assign((std::size_t)width * height, 0);
    fan_web_draw_letters(&character, 1, 1, width, height, em, cell_pixels.data(), width, &advance);
    if (advance == 0.f || !copy(width, height, &x, &y)) {
      return false;
    }
    f32_t pixel = font->font_size * em_part / em;
    // below 0: a mark that goes on the letter before it, its picture begins that far back. The cell's line is 1 + em
    // pixels under its top
    set_place(out, std::min(advance, 0.f) * pixel - pixel, std::round(font->ascent) - (1 + em) * pixel, x, y, width, height, pixel);
    out->advance_x = std::max(advance, 0.f) * pixel;
    return true;
  }
  static void measure_font(core::font_t* font) {
    auto& face = web_face(family_path(font->family));
    font->ascent = font->font_size * 0.8f;
    font->descent = -font->font_size * 0.2f;
    if (face.good) {
      int up, down, gap;
      stbtt_GetFontVMetrics(&face.info, &up, &down, &gap);
      f32_t scale = stbtt_ScaleForPixelHeight(&face.info, font->font_size);
      font->ascent = std::ceil(up * scale);
      font->descent = std::floor(down * scale);
    }
  }
#endif

  static void prepare_font(core::font_t* font) {
    // big letters are fine enough as they are
    font->density = std::min(std::max(160.f / font->font_size, 1.f), font_density);
    measure_font(font);
    font->ellipsis_char_count = 1;
    font->ellipsis_char = 0x2026;
    if (!font->find_glyph_no_fallback(0x2026)) {
      font->ellipsis_char = '.';
      font->ellipsis_char_count = 3;
    }
    font->ellipsis_char_step = font->get_char_advance(font->ellipsis_char);
    font->ellipsis_width = font->ellipsis_char_step * font->ellipsis_char_count;
  }

  // of a family at one of the sizes, made when it is first asked for
  static font_t* font_at(int family, std::size_t size) {
    static std::map<std::pair<int, std::size_t>, font_t*> made;
    static core::font_atlas_t* made_in = nullptr;
    auto* atlas = get_io().Fonts;
    if (std::exchange(made_in, atlas) != atlas) {
      made.clear();
    }
    auto& font = made[{family, size}];
    if (!font) {
      font = core::new_<core::font_t>();
      font->font_size = font_sizes[size] * 2.f;
      font->family = family;
      font->container_atlas = atlas;
      atlas->Fonts.push_back(font);
      prepare_font(font);
    }
    return font;
  }

  f32_t get_font_scale() { return font_scale; }
  static std::size_t text_size_index() {
    std::size_t index = 0;
    for (std::size_t i = 0; i < std::size(font_sizes); ++i) {
      if (font_sizes[i] < font_sizes[default_font_size_index] * font_scale) index = i;
    }
    return index;
  }
  void set_font_scale(f32_t scale) {
    font_scale = std::clamp(scale, 0.5f, 3.f);
    // the app sets the saved scale before the engine makes the gui's context
    if (is_gui_initialized() && get_context()) {
      get_io().FontDefault = font_at(font::regular, text_size_index());
    }
  }

  font_t* get_font(f32_t font_size, font::type_t type) {
    font_size = font_size / 2.f * font_scale;
    std::size_t best = 0;
    for (std::size_t i = 1; i < std::size(font_sizes); ++i) {
      if (std::abs(font_sizes[i] - font_size) < std::abs(font_sizes[best] - font_size)) {
        best = i;
      }
    }
    return font_at(type, best);
  }

  void init_fonts() {
    auto& io = get_io();
    font_density = wanted_font_density();
    io.Fonts->load_glyph = load_glyph;
  #if defined(FAN_GUI_WGPU)
    core::set_text_subpixel(subpixel_supported());
  #else
    core::vulkan_set_subpixel_atlas(subpixel_supported());
  #endif
    io.FontGlobalScale = 1.f;
    io.FontDefault = font_at(font::regular, text_size_index());
  }

  // between frames: letters drawn with other settings, or no room left for new ones
  void update_fonts() {
    auto* atlas = get_io().Fonts;
    f32_t density = wanted_font_density();
    if (!letters_outdated && !atlas->full && density == font_density) {
      return;
    }
    letters_outdated = false;
    font_density = density;
    atlas->forget_letters();
    for (core::font_t* font : atlas->Fonts) {
      prepare_font(font);
    }
  }
}

#endif
#endif

#pragma once

// Draws rounded boxes and text for own_gui.h, without ImGui. Letters and round corners are drawn once into one picture
// (the atlas), everything on screen is a rectangle cut out of it. On the desktop each is a fan sprite that is kept and
// only touched when it changed. fan's browser version has no sprites yet: there ImGui's list carries the rectangles.
// Sizes and places come in units of the window, inside it all is in real pixels: a phone has up to three per unit.
// Needs own_gui_font.h before import std.

#if defined(FAN_WEB_ENGINE)
extern "C" float fan_web_content_scale();
#endif

namespace own_gui {
  // what is drawn over what
  enum class layer_e { panel, focus, box, filled, knob, text, count };

  struct painter_t {
    void begin() {
      if (faces.empty()) load();
      if (full) clear();
      ++frame_nr;
    #if defined(FAN_WEB_ENGINE)
      density = std::clamp(fan_web_content_scale(), 1.f, 4.f);
    #else
      fan::vec2 window = fan::window::get_size();
      fan::graphics::camera_set_ortho(view.camera, fan::vec2(0, window.x), fan::vec2(0, window.y));
      fan::graphics::camera_set_center(view.camera, fan::vec3(window * 0.5f, 0));
      fan::graphics::viewport_set(view.viewport, 0, window);
    #endif
      for (auto& l : layers) l.quads.clear();
    }

    void end() {
      if (changed) atlas.reload(picture(), fan::graphics::image_presets::pixel_art());
      changed = false;
      if (frame_nr % 128 == 0) std::erase_if(laid, [&](const auto& l) { return l.second.seen + 1 < frame_nr; });
      show();
    }

    // wrap: the width a line may have, 0: one line
    fan::vec2 measure(std::string_view str, float size, float wrap = 0) {
      return str.empty() ? fan::vec2(0, size) : lay_out(str, size * density, wrap * density).area / density;
    }

    void write(std::string_view str, fan::vec2 pos, float size, const fan::color& color, float wrap = 0) {
      if (str.empty()) return;
      pos *= density;
      size *= density;
      pos = fan::vec2(std::floor(pos.x), std::floor(pos.y));
      float line_height = std::round(size);
      for (const auto& l : lay_out(str, size, wrap * density).letters) {
        const piece_t& p = letter(l.code, size);
        if (p.size.x > 0) add(layer_e::text, pos + fan::vec2(l.x, line_height * l.line) + p.offset, p.size, p.at, p.size, color);
      }
    }

    void fill(fan::vec2 pos, fan::vec2 size, const fan::color& color, float radius, layer_e layer) {
      box(pos, size, color, radius, 0, layer);
    }
    void outline(fan::vec2 pos, fan::vec2 size, const fan::color& color, float radius, float thickness, layer_e layer) {
      box(pos, size, color, radius, std::max(std::round(thickness * density), 1.f), layer);
    }

    int drawn = 0, touched = 0;                  // rectangles in the last frame, and how many of them had changed

  private:
    static constexpr int SIDE = 1024;

    struct piece_t {
      fan::vec2 at, size, offset;                // where in the atlas, offset: from the top of the line to its corner
    };
    struct quad_t {
      fan::vec2 pos, size, cut_at, cut_size;
      fan::color color;
    };
    struct layer_t {
      std::vector<quad_t> quads;
    #if !defined(FAN_WEB_ENGINE)
      std::vector<quad_t> shown;
      std::vector<fan::graphics::unlit_sprite_t> sprites;
    #endif
    };
    struct face_t {
      std::string file;
      stbtt_fontinfo info;
    };
    struct laid_t {
      struct letter_t { std::uint32_t code; float x; int line; };
      std::string text;
      float size, wrap;
      fan::vec2 area;
      std::vector<letter_t> letters;
      std::uint64_t seen = 0;
    };

    // the first has the look, the others help out with letters it lacks and are read only then
    static constexpr const char* FONTS[] = {
      "fonts/Rosehand/Rosehand-Regular.ttf", "fonts/Inter/Inter_18pt-Regular.ttf",
      "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/seguisym.ttf"
    };

    std::array<layer_t, std::size_t(layer_e::count)> layers;
    fan::graphics::render_view_t view;           // its own camera, so a game's camera doesn't move the gui
    fan::graphics::image_t atlas;
    std::vector<std::uint8_t> pixels;            // white, only the transparency differs
    std::unordered_map<std::uint64_t, piece_t> letters, corners;
    std::unordered_map<std::uint64_t, laid_t> laid;
    std::unordered_map<std::uint32_t, int> face_for;
    std::vector<std::unique_ptr<face_t>> faces;  // a font that can't be read is empty
    fan::vec2i pen;
    int row_height = 0;
    float density = 1.f;
    std::uint64_t frame_nr = 0;
    bool changed = false, full = false;

    void load() {
      if (!load_next_face()) fan::throw_error("own gui: no font");
      view.create();
      clear();
      atlas = fan::graphics::image_load(picture(), fan::graphics::image_presets::pixel_art());
    }

    bool load_next_face() {
      std::filesystem::path path = FONTS[faces.size()];
      if (path.is_relative()) path = fan::io::file::find_relative_path(path.generic_string());
      auto& face = *faces.emplace_back(std::make_unique<face_t>());
      std::error_code none;
      if (path.empty() || !std::filesystem::exists(path, none)) return false;
      face.file = fan::io::file::read(path.string());
      auto* data = (const unsigned char*)face.file.data();
      if (!face.file.empty() && stbtt_InitFont(&face.info, data, stbtt_GetFontOffsetForIndex(data, 0))) return true;
      face.file.clear();
      return false;
    }

    int face_index(std::uint32_t code) {
      auto [it, added] = face_for.try_emplace(code, 0);
      if (!added) return it->second;
      for (std::size_t i = 0; i < std::size(FONTS); ++i) {
        if (i == faces.size()) load_next_face();
        if (!faces[i]->file.empty() && stbtt_FindGlyphIndex(&faces[i]->info, int(code))) return it->second = int(i);
      }
      return 0;
    }

    void clear() {
      pixels.assign(SIDE * SIDE * 4, 255);
      for (int i = 0; i < SIDE * SIDE; ++i) pixels[i * 4 + 3] = i % SIDE < 4 && i / SIDE < 4 ? 255 : 0;
      letters.clear();
      corners.clear();
      pen = fan::vec2i(6, 0);
      row_height = 6;
      changed = true;
      full = false;
    }

    fan::image::info_t picture() {
      fan::image::info_t info{};
      info.data = pixels.data();
      info.size = SIDE;
      info.channels = 4;
      return info;
    }

    // room for a w * h piece, -1: the atlas is full and starts over in the next frame
    fan::vec2i reserve(int w, int h) {
      if (pen.x + w + 1 > SIDE) { pen = fan::vec2i(0, pen.y + row_height); row_height = 0; }
      if (pen.y + h + 1 > SIDE) { full = true; return -1; }
      fan::vec2i at = pen;
      pen.x += w + 1;
      row_height = std::max(row_height, h + 1);
      changed = true;
      return at;
    }

    std::uint8_t& alpha(int x, int y) { return pixels[(std::size_t(y) * SIDE + x) * 4 + 3]; }

    const piece_t& letter(std::uint32_t code, float size) {
      auto [it, added] = letters.try_emplace(std::uint64_t(code) << 32 | std::uint64_t(size * 16.f));
      if (!added) return it->second;
      auto& font = faces[face_index(code)]->info;
      float scale = stbtt_ScaleForPixelHeight(&font, size);
      // small capitals end on a whole pixel, their tops are sharp
      int left, bottom, right, top;
      float tall = stbtt_GetCodepointBox(&font, 'H', &left, &bottom, &right, &top) ? top * scale : 0.f;
      float scale_y = tall > 4.f && tall < 24.f ? scale * std::ceil(tall) / tall : scale;
      int glyph = stbtt_FindGlyphIndex(&font, int(code)), ascent, x0, y0, x1, y1;
      stbtt_GetFontVMetrics(&font, &ascent, nullptr, nullptr);
      stbtt_GetGlyphBitmapBox(&font, glyph, scale, scale_y, &x0, &y0, &x1, &y1);
      int w = x1 - x0, h = y1 - y0;
      if (w <= 0 || h <= 0) return it->second;   // a space
      fan::vec2i at = reserve(w, h);
      if (at.x < 0) return it->second;
      std::vector<std::uint8_t> shape(std::size_t(w) * h);
      stbtt_MakeGlyphBitmap(&font, shape.data(), w, h, w, scale, scale_y, glyph);
      for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) alpha(at.x + x, at.y + y) = shape[std::size_t(y) * w + x];
      return it->second = { fan::vec2(at), fan::vec2(w, h), fan::vec2(x0, y0 + std::ceil(ascent * scale)) };
    }

    // the top left quarter of a circle or of its line, with one more pixel to the right and below: a browser mixes neighbours in
    const piece_t& corner(float radius, float line) {
      auto [it, added] = corners.try_emplace(std::uint64_t(radius * 4.f) << 16 | std::uint64_t(line));
      int side = int(std::ceil(radius));
      if (!added || side == 0) return it->second;
      fan::vec2i at = reserve(side + 1, side + 1);
      if (at.x < 0) return it->second;
      for (int y = 0; y <= side; ++y) for (int x = 0; x <= side; ++x) {
        fan::vec2 away(std::max(radius - x - 0.5f, 0.f), std::max(radius - y - 0.5f, 0.f));
        float inside = std::clamp(float(radius - away.length()) + 0.5f, 0.f, 1.f);
        if (line > 0) inside -= std::clamp(float(radius - line - away.length()) + 0.5f, 0.f, 1.f);
        alpha(at.x + x, at.y + y) = std::uint8_t(inside * 255.f + 0.5f);
      }
      return it->second = { fan::vec2(at), fan::vec2(side) };
    }

    // ---- text: where each letter goes. Kept as long as the text is shown

    const laid_t& lay_out(std::string_view str, float size, float wrap) {
      std::uint64_t key = std::hash<std::string_view>{}(str);
      for (float f : { size, wrap }) key = (key ^ std::bit_cast<std::uint32_t>(f)) * 0x100000001b3ull;
      laid_t& l = laid[key];
      l.seen = frame_nr;
      if (l.text == str && l.size == size && l.wrap == wrap) return l;
      l.text = str;
      l.size = size;
      l.wrap = wrap;
      l.letters.clear();
      float x = 0, widest = 0;
      int line = 0;
      std::size_t word = 0;                      // first letter of the word that is being placed
      for (std::size_t i = 0; i < str.size();) {
        std::uint32_t code = next(str, i);
        int advance;
        auto& font = faces[face_index(code)]->info;
        float scale = stbtt_ScaleForPixelHeight(&font, size);
        stbtt_GetCodepointHMetrics(&font, int(code), &advance, nullptr);
        float step = std::round(scale * advance);  // whole pixels, as ImGui: every letter is equally sharp
        if (code == '\n') { widest = std::max(widest, x); x = 0; ++line; word = l.letters.size(); continue; }
        if (wrap > 0 && code != ' ' && x + step > wrap && !l.letters.empty() && x > 0) {
          // the word moves to the next line, one that fills a line alone is cut
          bool whole = word < l.letters.size() && l.letters[word].x > 0;
          if (!whole && word < l.letters.size()) word = l.letters.size();
          float from = word < l.letters.size() ? l.letters[word].x : x;
          widest = std::max(widest, from);
          ++line;
          for (std::size_t n = word; n < l.letters.size(); ++n) { l.letters[n].x -= from; l.letters[n].line = line; }
          x -= from;
        }
        l.letters.push_back({ code, x, line });
        x += step;
        if (code == ' ') word = l.letters.size();
      }
      l.area = fan::vec2(std::max(widest, x), (line + 1) * std::round(size));
      return l;
    }

    // the next letter of a utf8 text
    static std::uint32_t next(std::string_view str, std::size_t& i) {
      auto byte = [&](std::size_t at) { return at < str.size() ? std::uint32_t(std::uint8_t(str[at])) : 0u; };
      std::uint32_t c = byte(i++);
      int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : 0;
      if (more) c &= 0x3f >> more;
      while (more-- > 0) c = c << 6 | (byte(i++) & 0x3f);
      return c;
    }

    // thickness of the line in real pixels, 0: filled
    void box(fan::vec2 pos, fan::vec2 size, const fan::color& color, float radius, float line, layer_e layer) {
      pos = fan::vec2(std::round(pos.x * density), std::round(pos.y * density));
      size = fan::vec2(std::round(size.x * density), std::round(size.y * density));
      if (size.x < 1 || size.y < 1) return;
      radius = std::floor(std::min({ radius * density, size.x * 0.5f, size.y * 0.5f }) * 4.f) / 4.f;
      const piece_t& p = corner(radius, line);
      // the picture has the top left corner, the other three are it mirrored. low: left and top, high: right and bottom
      float r = p.size.x;
      fan::vec2 low(std::min(r, std::ceil(size.x * 0.5f)), std::min(r, std::ceil(size.y * 0.5f)));
      fan::vec2 high(std::min(r, std::floor(size.x * 0.5f)), std::min(r, std::floor(size.y * 0.5f)));
      fan::vec2 middle = size - low - high;
      if (r > 0) for (bool right : { false, true }) for (bool bottom : { false, true }) {
        fan::vec2 part(right ? high.x : low.x, bottom ? high.y : low.y);
        fan::vec2 at(right ? size.x - part.x : 0, bottom ? size.y - part.y : 0);
        add(layer, pos + at, part, p.at + fan::vec2(right ? part.x : 0, bottom ? part.y : 0),
          fan::vec2(right ? -part.x : part.x, bottom ? -part.y : part.y), color);
      }
      auto solid = [&](fan::vec2 at, fan::vec2 part) {
        if (part.x > 0 && part.y > 0) add(layer, pos + at, part, 2.f, 0.f, color);   // the white spot of the atlas
      };
      if (line > 0) {
        for (float y : { 0.f, size.y - line }) solid(fan::vec2(low.x, y), fan::vec2(middle.x, line));
        for (float x : { 0.f, size.x - line }) solid(fan::vec2(x, low.y), fan::vec2(line, middle.y));
        return;
      }
      solid(fan::vec2(low.x, 0), fan::vec2(middle.x, size.y));
      solid(fan::vec2(0, low.y), fan::vec2(low.x, middle.y));
      solid(fan::vec2(size.x - high.x, low.y), fan::vec2(high.x, middle.y));
    }

    // ---- to the screen

    void add(layer_e layer, fan::vec2 pos, fan::vec2 size, fan::vec2 cut_at, fan::vec2 cut_size, const fan::color& color) {
      layers[std::size_t(layer)].quads.push_back({ pos, size, cut_at / float(SIDE), cut_size / float(SIDE), color });
    }

    void show() {
      drawn = touched = 0;
    #if defined(FAN_WEB_ENGINE)
      namespace gui = fan::graphics::gui;
      auto* list = gui::get_background_draw_list();
      auto picture = (gui::texture_id_t)fan::graphics::image_get_handle(atlas);
      for (auto& l : layers) for (const auto& q : l.quads) {
        list->add_image(picture, q.pos / density, (q.pos + q.size) / density, q.cut_at, q.cut_at + q.cut_size, q.color.get_gui_color());
        ++drawn;
      }
      touched = drawn;
    #else
      for (std::size_t z = 0; z < layers.size(); ++z) {
        auto& l = layers[z];
        while (l.sprites.size() > l.quads.size()) l.sprites.pop_back();
        for (std::size_t i = 0; i < l.quads.size(); ++i) {
          const quad_t& q = l.quads[i];
          if (i < l.sprites.size()) {
            const quad_t& old = l.shown[i];
            if (std::memcmp(&q, &old, sizeof(q)) == 0) continue;
            auto& s = l.sprites[i];
            if (q.pos != old.pos || q.size != old.size) {
              s.set_position(q.pos + q.size * 0.5f);
              s.set_size(q.size * 0.5f);
            }
            if (q.cut_at != old.cut_at) s.set_tc_position(q.cut_at);
            if (q.cut_size != old.cut_size) s.set_tc_size(q.cut_size);
            s.set_color(q.color);
          }
          else l.sprites.push_back(fan::graphics::unlit_sprite_t{ {
            .render_view = &view,
            .position = fan::vec3(q.pos + q.size * 0.5f, 1000.f + float(z)),
            .size = q.size * 0.5f,
            .color = q.color,
            .image = atlas,
            .tc_position = q.cut_at,
            .tc_size = q.cut_size,
            .enable_culling = false
          } });
          ++touched;
        }
        drawn += int(l.quads.size());
        std::swap(l.shown, l.quads);
      }
    #endif
    }
  };
}

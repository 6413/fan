// Gear Works art and sound, all generated at startup so the demo needs no asset files.
// Textures: rusty riveted steel panels, worn tread plate, painted gears worn down to bare steel with rust, and
// steel axle pegs, each as color, normal and material maps lit by fan::graphics::set_material_lighting. Sounds: struck metal built from vibration modes, with bounces and a small room's echo.
// Included by gear_works.cpp after `import fan; import std;`.

namespace gw {
  // ---- noise ----
  float hash01(int x, int y, int seed) {
    std::uint32_t h = (std::uint32_t)x * 374761393u + (std::uint32_t)y * 668265263u + (std::uint32_t)seed * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float((h ^ (h >> 16)) & 0xffff) / 65535.f;
  }
  // smooth value noise that repeats every `period` cells
  float noise(float x, float y, int period, int seed) {
    int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
    float fx = x - x0, fy = y - y0;
    fx = fx * fx * (3 - 2 * fx);
    fy = fy * fy * (3 - 2 * fy);
    auto h = [&](int i, int j) { return hash01(((x0 + i) % period + period) % period, ((y0 + j) % period + period) % period, seed); };
    return std::lerp(std::lerp(h(0, 0), h(1, 0), fx), std::lerp(h(0, 1), h(1, 1), fx), fy);
  }
  // fractal noise in [0, 1]: `cells` cells across `size` pixels at the coarsest octave, repeating every `size` pixels
  float fbm(float x, float y, float size, int cells, int seed, int octaves = 5) {
    float sum = 0, amp = 0.5f, norm = 0;
    for (int i = 0; i < octaves; ++i) {
      int c = cells << i;
      sum += amp * noise(x * c / size, y * c / size, c, seed + i * 31);
      norm += amp;
      amp *= 0.5f;
    }
    return sum / norm;
  }
  // round craters of different sizes, one in some of the cells of a grid; depth 0..1. wrap: cells across a tile
  float pits(float x, float y, float cell, int seed, float density, int wrap = 1 << 20) {
    int cx = (int)std::floor(x / cell), cy = (int)std::floor(y / cell);
    float d = 0;
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
      int gx = cx + i, gy = cy + j, hx = ((gx % wrap) + wrap) % wrap, hy = ((gy % wrap) + wrap) % wrap;
      if (hash01(hx, hy, seed) > density) continue;
      float px = (gx + hash01(hx, hy, seed + 1)) * cell, py = (gy + hash01(hx, hy, seed + 2)) * cell;
      float r = cell * (0.12f + 0.33f * hash01(hx, hy, seed + 3) * hash01(hx, hy, seed + 4));
      float q = std::sqrt((x - px) * (x - px) + (y - py) * (y - py)) / r;
      if (q < 1.f) d = std::max(d, std::sqrt(1.f - q * q));
    }
    return d;
  }

  float smooth(float e0, float e1, float x) {
    float t = std::clamp((x - e0) / (e1 - e0), 0.f, 1.f);
    return t * t * (3 - 2 * t);
  }
  // jittered cells: x = distance to the border between the nearest two cells (F2 - F1), y = the nearest cell's hash
  fan::vec2 cells(float x, float y, float cell, int seed, int wrap = 1 << 20) {
    int cx = (int)std::floor(x / cell), cy = (int)std::floor(y / cell);
    float f1 = 1e9f, f2 = 1e9f, id = 0;
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
      int gx = cx + i, gy = cy + j, hx = ((gx % wrap) + wrap) % wrap, hy = ((gy % wrap) + wrap) % wrap;
      float px = (gx + 0.15f + 0.7f * hash01(hx, hy, seed)) * cell, py = (gy + 0.15f + 0.7f * hash01(hx, hy, seed + 1)) * cell;
      float d = std::sqrt((x - px) * (x - px) + (y - py) * (y - py));
      if (d < f1) { f2 = f1; f1 = d; id = hash01(hx, hy, seed + 2); }
      else if (d < f2) f2 = d;
    }
    return fan::vec2(f2 - f1, id);
  }
  // where rust has taken hold: noise pushed around by more noise, through a steep step, so patches get crisp ragged
  // edges like real corrosion fronts. cover 0..1, rim: the band along the edge, core: thick middles, near: just outside
  struct rust_mask_t { float cover = 0, rim = 0, core = 0, near = 0; };
  rust_mask_t rust_mask(float x, float y, float size, int cells_n, int seed, float bias) {
    float warp = size / cells_n * 0.3f;
    float wx = x + (fbm(x, y, size, cells_n * 3, seed + 40, 3) - 0.5f) * warp;
    float wy = y + (fbm(x + 57.f, y + 13.f, size, cells_n * 3, seed + 41, 3) - 0.5f) * warp;
    float n = 0, amp = 0.5f, norm = 0.5f * (1.f - std::ldexp(1.f, -7)) * 2.f;
    for (int i = 0; i < 7; ++i) {
      int c = cells_n << i;
      n += amp * noise(wx * c / size, wy * c / size, c, seed + i * 31);
      amp *= 0.5f;
      if ((n + 2.f * amp) / norm + bias < 0.5f) return {}; // even all the finer octaves at most can't reach the halo
    }
    n = n / norm + bias;
    float cover = smooth(0.645f, 0.657f, n);
    return { cover, smooth(0.645f, 0.655f, n) * smooth(0.7f, 0.665f, n), smooth(0.67f, 0.8f, n), smooth(0.5f, 0.645f, n) * (1.f - cover) };
  }
  fan::color mix(fan::color a, fan::color b, float t) {
    return fan::color(std::lerp(a.r, b.r, t), std::lerp(a.g, b.g, t), std::lerp(a.b, b.b, t), std::lerp(a.a, b.a, t));
  }
  fan::color scale(fan::color c, float k) { return fan::color(c.r * k, c.g * k, c.b * k, c.a); }

  // rust from dark crust to orange bloom, t and grain in [0, 1]
  fan::color rust_color(float t, float grain) {
    fan::color dark(0.17f, 0.085f, 0.05f, 1), mid(0.36f, 0.17f, 0.08f, 1), bloom(0.52f, 0.29f, 0.13f, 1);
    fan::color c = t < 0.5f ? mix(dark, mid, t * 2) : mix(mid, bloom, (t - 0.5f) * 2);
    return scale(c, 0.8f + 0.4f * grain);
  }

  // one texel of a lit material: color plus what the light needs (see fan::graphics::set_material_lighting)
  struct texel_t {
    fan::color albedo;
    float height = 0;  // in texture pixels, turned into the normal map
    float spec = 0.3f, gloss = 0.3f, ao = 1.f, metal = 0.f;
  };
  // blends every field
  texel_t blend(const texel_t& a, const texel_t& b, float t) {
    return { mix(a.albedo, b.albedo, t), std::lerp(a.height, b.height, t), std::lerp(a.spec, b.spec, t),
             std::lerp(a.gloss, b.gloss, t), std::lerp(a.ao, b.ao, t), std::lerp(a.metal, b.metal, t) };
  }
  texel_t rust_texel(float x, float y, float size, int seed, float grain) {
    float t = fbm(x, y, size, 16, seed, 4);
    return { rust_color(t, grain), 0.35f * grain + 1.2f * t, 0.05f, 0.08f, 0.85f, 0.f };
  }

  // layered rust: dark crust along the front, brown to orange scale inside with powdery ochre bloom, and in thick
  // patches flakes lifting at the edges with dark cracks between them. Rough, matte, a little raised
  texel_t rust_layers(float x, float y, float size, int seed, const rust_mask_t& m) {
    float mott = fbm(x, y, size, 24, seed, 4), fine = fbm(x, y, size, 96, seed + 1, 2);
    fan::vec2 cr = cells(x + 6.f * fine, y + 6.f * mott, 14.f, seed + 2, std::max(1, (int)(size / 14.f)));
    fan::color crust(0.1f, 0.06f, 0.045f, 1), brown(0.28f, 0.14f, 0.075f, 1), orange(0.47f, 0.23f, 0.1f, 1), ochre(0.55f, 0.36f, 0.17f, 1);
    fan::color c = mix(brown, orange, smooth(0.3f, 0.75f, mott) * (0.35f + 0.65f * m.core));
    c = mix(c, ochre, smooth(0.62f, 0.85f, fine) * m.core * 0.55f);
    c = scale(c, 0.8f + 0.35f * fine * (0.6f + 0.4f * cr.y));
    float crack = smooth(1.2f, 0.f, cr.x) * smooth(0.55f, 0.95f, m.core) * 0.7f; // only where it's thickest
    c = mix(c, crust, std::max(m.rim * 0.8f, crack * 0.75f));
    float lift = smooth(0.f, 3.f, cr.x) * smooth(0.55f, 0.95f, m.core) * 0.6f; // flakes rise toward their middles
    float h = 0.9f * mott + 0.35f * fine + 1.2f * m.core + 0.9f * m.rim + 1.1f * lift - 0.8f * crack;
    return { c, h, 0.4f, 0.08f + 0.1f * fine * (1.f - m.core), 1.f - 0.45f * crack, 0.f };
  }

  struct material_t {
    fan::graphics::image_t color, normal, mat;
  };

  // color, normal and material maps from f(x, y) -> texel_t; repeat tiles the height for the normals too
  struct maps_t {
    std::vector<fan::color> color, normal, mat;
  };
  maps_t maps_from(int w, int h, bool repeat, const std::vector<texel_t>& t, float bump) {
    std::vector<fan::color> color(t.size()), normal(t.size()), mat(t.size());
    auto height = [&](int x, int y) {
      x = repeat ? (x + w) % w : std::clamp(x, 0, w - 1);
      y = repeat ? (y + h) % h : std::clamp(y, 0, h - 1);
      return t[(std::size_t)y * w + x].height;
    };
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
      std::size_t i = (std::size_t)y * w + x;
      // Sobel slopes
      float gx = (height(x + 1, y - 1) + 2 * height(x + 1, y) + height(x + 1, y + 1) - height(x - 1, y - 1) - 2 * height(x - 1, y) - height(x - 1, y + 1)) / 8.f;
      float gy = (height(x - 1, y + 1) + 2 * height(x, y + 1) + height(x + 1, y + 1) - height(x - 1, y - 1) - 2 * height(x, y - 1) - height(x + 1, y - 1)) / 8.f;
      fan::vec3 n = fan::vec3(-gx * bump, -gy * bump, 1.f).normalize();
      color[i] = t[i].albedo;
      // fan uploads 4 channel pictures as sRGB, so the shader would read these through the sRGB curve: store them
      // pre-encoded so it reads back the plain values (alpha is never converted)
      auto enc = [](float v) { v = std::clamp(v, 0.f, 1.f); return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f; };
      normal[i] = fan::color(enc(n.x * 0.5f + 0.5f), enc(n.y * 0.5f + 0.5f), enc(n.z * 0.5f + 0.5f), 1.f);
      mat[i] = fan::color(enc(t[i].spec), enc(t[i].gloss), enc(t[i].ao), std::clamp(t[i].metal, 0.f, 1.f));
    }
    return { std::move(color), std::move(normal), std::move(mat) };
  }
  material_t upload(fan::graphics::engine_t& e, int w, int h, bool repeat, maps_t m) { // by value: image_load takes non-const data
    auto p = fan::graphics::image_presets::smooth();
    if (repeat) {
      auto r = fan::graphics::image_presets::pixel_art_repeat();
      r.min_filter = p.min_filter;
      r.mag_filter = p.mag_filter;
      p = r;
    }
    fan::vec2ui sz(w, h);
    return { e.image_load(m.color.data(), sz, p), e.image_load(m.normal.data(), sz, p), e.image_load(m.mat.data(), sz, p) };
  }
  material_t material_from(fan::graphics::engine_t& e, int w, int h, bool repeat, const std::vector<texel_t>& t, float bump = 2.5f) {
    return upload(e, w, h, repeat, maps_from(w, h, repeat, t, bump));
  }

  // ---- the made pictures are kept in the temp folder, so only the first start after a rebuild makes them ----
  // (8 bits a channel, as the GPU gets them anyway). Any rebuild of the demo makes them again
  constexpr char CACHE_STAMP[32] = __DATE__ " " __TIME__;
  std::filesystem::path cache_file(const std::string& key) {
    std::error_code ec;
    auto dir = std::filesystem::temp_directory_path(ec) / "fan_gear_works";
    std::filesystem::create_directories(dir, ec);
    return dir / (key + ".bin");
  }
  bool cache_load(const std::string& key, int w, int h, maps_t& m) {
    std::ifstream f(cache_file(key), std::ios::binary);
    char stamp[32]{};
    int size[2]{};
    if (!f.read(stamp, sizeof(stamp)) || !f.read((char*)size, sizeof(size))) return false;
    if (std::memcmp(stamp, CACHE_STAMP, sizeof(stamp)) != 0 || size[0] != w || size[1] != h) return false;
    std::size_t n = (std::size_t)w * h;
    std::vector<std::uint8_t> b(n * 4);
    for (auto* v : { &m.color, &m.normal, &m.mat }) {
      if (!f.read((char*)b.data(), (std::streamsize)b.size())) return false;
      v->resize(n);
      for (std::size_t i = 0; i < n; ++i) (*v)[i] = fan::color(b[i * 4] / 255.f, b[i * 4 + 1] / 255.f, b[i * 4 + 2] / 255.f, b[i * 4 + 3] / 255.f);
    }
    return true;
  }
  void cache_save(const std::string& key, int w, int h, const maps_t& m) {
    auto path = cache_file(key), part = path;
    part += ".part";
    {
      std::ofstream f(part, std::ios::binary);
      int size[2]{ w, h };
      f.write(CACHE_STAMP, sizeof(CACHE_STAMP));
      f.write((const char*)size, sizeof(size));
      std::vector<std::uint8_t> b;
      for (auto* v : { &m.color, &m.normal, &m.mat }) {
        b.resize(v->size() * 4);
        for (std::size_t i = 0; i < v->size(); ++i) {
          const fan::color& c = (*v)[i];
          float ch[4]{ c.r, c.g, c.b, c.a };
          for (int k = 0; k < 4; ++k) b[i * 4 + k] = (std::uint8_t)std::lround(std::clamp(ch[k], 0.f, 1.f) * 255.f);
        }
        f.write((const char*)b.data(), (std::streamsize)b.size());
      }
      if (!f) return;
    }
    std::error_code ec;
    std::filesystem::rename(part, path, ec);
  }
  // make_texels() -> std::vector<texel_t>, called only when the cache has no picture for key
  template <typename F>
  material_t cached_material(fan::graphics::engine_t& e, const std::string& key, int w, int h, bool repeat, F make_texels, float bump = 2.5f) {
    maps_t m;
    if (!cache_load(key, w, h, m)) {
      m = maps_from(w, h, repeat, make_texels(), bump);
      cache_save(key, w, h, m);
    }
    return upload(e, w, h, repeat, m);
  }
  template <typename F>
  std::vector<texel_t> texels(int w, int h, F f) {
    std::vector<texel_t> t((std::size_t)w * h);
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) t[(std::size_t)y * w + x] = f(x + 0.5f, y + 0.5f);
    return t;
  }
  template <typename F>
  material_t make_material(fan::graphics::engine_t& e, const std::string& key, int w, int h, bool repeat, F f, float bump = 2.5f) {
    return cached_material(e, key, w, h, repeat, [&] { return texels(w, h, f); }, bump);
  }
  // the same surface mirrored left to right (heights too, so it lights right)
  std::vector<texel_t> mirrored(const std::vector<texel_t>& t, int w, int h) {
    std::vector<texel_t> m(t.size());
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) m[(std::size_t)y * w + x] = t[(std::size_t)y * w + (w - 1 - x)];
    return m;
  }

  // a sprite lit by fan::graphics::set_material_lighting
  fan::graphics::sprite_t lit_sprite(const material_t& m, fan::vec3 pos, fan::vec2 size, fan::vec2 tc_size = fan::vec2(1, 1), fan::color tint = fan::color(1, 1, 1, 1)) {
    fan::graphics::sprite_properties_t p{
      .position = pos,
      .size = size,
      .color = tint,
      .image = m.color,
      .tc_size = tc_size,
      .flags = fan::graphics::sprite_flags_e::material,
      .enable_culling = false
    };
    p.images[1] = m.normal;
    p.images[2] = m.mat;
    return fan::graphics::sprite_t(p);
  }

  // ---- riveted steel panel, 1024 px, tiles; 2 px per world unit; the seed makes a different panel ----
  constexpr float PLATE_PX = 2.f;
  constexpr int PLATE_S = 1024;
  // fine wear, 0..1 a pixel: clusters of thin scratches that mostly run one way (something dragged across), and a
  // scatter of short scuffs. Drawn once up front instead of tested in every pixel
  std::vector<float> scratch_map(int S, int seed) {
    std::vector<float> b((std::size_t)S * S, 0.f);
    auto line = [&](fan::vec2 a, float ang, float len, float w, float k) {
      fan::vec2 d(std::cos(ang), std::sin(ang));
      int x0 = (int)std::floor(std::min(a.x, a.x + d.x * len) - w - 1), x1 = (int)std::ceil(std::max(a.x, a.x + d.x * len) + w + 1);
      int y0 = (int)std::floor(std::min(a.y, a.y + d.y * len) - w - 1), y1 = (int)std::ceil(std::max(a.y, a.y + d.y * len) + w + 1);
      for (int py = y0; py <= y1; ++py) for (int px = x0; px <= x1; ++px) {
        fan::vec2 q(px + 0.5f - a.x, py + 0.5f - a.y);
        float t = std::clamp(q.x * d.x + q.y * d.y, 0.f, len);
        float dist = (float)(q - d * t).length();
        float v = k * std::clamp(1.f - dist / w, 0.f, 1.f) * smooth(0.f, len * 0.2f, t) * smooth(len, len * 0.65f, t);
        float& o = b[(std::size_t)(((py % S) + S) % S) * S + (((px % S) + S) % S)];
        o = std::max(o, v);
      }
    };
    for (int c = 0; c < 16; ++c) {
      fan::vec2 at(hash01(c, 0, seed) * S, hash01(c, 1, seed) * S);
      float dir = hash01(c, 2, seed) * 6.283f, area = 50.f + 190.f * hash01(c, 4, seed);
      int n = 6 + (int)(hash01(c, 3, seed) * 26);
      for (int i = 0; i < n; ++i) {
        auto h = [&](int k) { return hash01(c * 97 + i, k, seed + 1); };
        line(at + fan::vec2(h(2) - 0.5f, h(3) - 0.5f) * area, dir + (h(0) - 0.5f) * 0.35f, 12.f + 150.f * h(1) * h(1), 0.6f + 0.8f * h(4), 0.35f + 0.65f * h(5));
      }
    }
    for (int i = 0; i < 160; ++i) {
      auto h = [&](int k) { return hash01(i, k, seed + 2); };
      line(fan::vec2(h(0) * S, h(1) * S), h(2) * 6.283f, 3.f + 14.f * h(3), 0.6f + 0.6f * h(4), 0.25f + 0.5f * h(5));
    }
    return b;
  }

  texel_t plate_px(float x, float y, int seed, const std::vector<float>& scr) {
    constexpr float S = (float)PLATE_S;
    const int s = seed * 1000;
    auto wrap = [](float d) { return d - S * std::round(d / S); };
    float grain = hash01((int)x, (int)y, s + 2);
    // mill scale: blotchy blue-grey and brown-grey, brushed along x
    fan::color steel = mix(fan::color(0.27f, 0.29f, 0.32f, 1), fan::color(0.31f, 0.29f, 0.27f, 1), smooth(0.35f, 0.65f, fbm(x, y, S, 3, s + 3)));
    float brush = noise(x / 60.f, y * 0.7f, (int)(S / 60.f), s + 4);
    steel = scale(steel, 0.8f + 0.4f * fbm(x, y, S, 5, s + 1, 6) + 0.05f * (grain - 0.5f));
    texel_t t{ steel, 0.12f * fbm(x, y, S, 64, s + 13, 3) + 0.06f * brush, 0.5f, 0.3f + 0.2f * brush, 1.f, 0.75f };
    // scratches are polished grooves: smoother, so they flash where the light glances off them; barely brighter
    float k = scr[(std::size_t)std::min((int)y, PLATE_S - 1) * PLATE_S + std::min((int)x, PLATE_S - 1)];
    t.albedo = scale(t.albedo, 1.f + 0.1f * k);
    t.gloss = std::lerp(t.gloss, 0.85f, k);
    t.height -= 0.2f * k;
    // rust takes hold first along the seams and around the rivets; run-off stains below some rivets
    float edge = std::min(std::min(x, S - x), std::min(y, S - y));
    float bias = 0.05f * smooth(90.f, 0.f, edge);
    const float R0 = 44.f, M = S / 2.f, R1 = S - 44.f;
    const fan::vec2 rivets[] = { {R0, R0}, {M, R0}, {R1, R0}, {R0, M}, {R1, M}, {R0, R1}, {M, R1}, {R1, R1} };
    float dome = -1, dome_r = 16.f, stain = 0;
    for (fan::vec2 r : rivets) {
      float dx = wrap(x - r.x), dy = wrap(y - r.y), d = std::sqrt(dx * dx + dy * dy);
      bias = std::max(bias, 0.14f * smooth(52.f, 15.f, d) * (0.6f + 0.4f * hash01((int)r.x, (int)r.y, s + 16)));
      if (dy > 10.f && dy < 440.f && hash01((int)r.x, (int)r.y, s + 14) > 0.4f) {
        float w = 2.5f + dy * 0.03f;
        float wob = dx - 8.f * (fbm(0.5f, y, S, 6, s + 15, 2) - 0.5f);
        stain = std::max(stain, std::exp(-wob * wob / (2 * w * w)) * std::pow(1.f - dy / 440.f, 1.5f) * (0.35f + 0.65f * noise(x / 3.f, y / 50.f, (int)(S / 3.f), s + 9)));
      }
      if (d < dome_r) dome = std::sqrt(1.f - d * d / (dome_r * dome_r));
      else if (d < dome_r + 6.f) t.ao = std::min(t.ao, 0.5f + 0.5f * (d - dome_r) / 6.f);
    }
    rust_mask_t rm = rust_mask(x, y, S, 5, s + 7, bias);
    // stains: thin brown wash, dulls the steel
    t.albedo = mix(t.albedo, fan::color(0.26f, 0.13f, 0.06f, 1), stain * 0.6f * (1.f - rm.cover));
    t.gloss *= 1.f - 0.6f * stain;
    t.ao *= 1.f - 0.2f * rm.near; // grime gathers along the rust's edge
    // and orange-brown stain bleeds out into the steel around it, fading
    t.albedo = mix(t.albedo, scale(fan::color(0.34f, 0.17f, 0.08f, 1), 0.8f + 0.4f * fbm(x, y, S, 40, s + 21, 3)), 0.55f * rm.near * rm.near);
    t.gloss *= 1.f - 0.5f * rm.near;
    texel_t rust = rust_layers(x, y, S, s + 20, rm);
    if (rm.cover > 0) t = blend(t, rust, rm.cover);
    if (float pit = pits(x, y, 8.f, s + 12, 0.3f, (int)(S / 8.f)) * rm.core; pit > 0) {
      t.height -= 0.8f * pit; t.ao *= 1.f - 0.45f * pit; t.albedo = scale(t.albedo, 1.f - 0.4f * pit);
    }
    if (dome >= 0) {
      texel_t head{ scale(fan::color(0.42f, 0.43f, 0.45f, 1), 0.9f + 0.2f * grain), 9.f * dome, 0.6f, 0.45f, 1.f, 0.85f };
      t = blend(head, rust, 0.5f * rm.cover + 0.25f * rm.near);
      t.height = 9.f * dome + 0.6f * rm.cover * rust.height;
    }
    // panel seam at the tile edge: a groove with rounded lips
    if (edge < 8.f) {
      float lip = smooth(2.f, 8.f, edge);
      t.height += -5.f * (1.f - lip);
      t.ao = std::min(t.ao, 0.3f + 0.7f * lip);
    }
    return t;
  }

  // ---- worn diamond tread plate, 512x256 px, tiles sideways ----
  texel_t tread_px(float x, float y) {
    constexpr float W = 512.f, H = 256.f;
    float grain = fbm(x, y, W, 8, 20, 5);
    texel_t base{ scale(fan::color(0.3f, 0.31f, 0.33f, 1), 0.8f + 0.35f * grain), 0.12f * fbm(x, y, W, 64, 24, 3), 0.3f, 0.35f, 0.8f, 0.6f };
    // grime and rust in the valleys
    base = blend(base, rust_texel(x, y, W, 22, grain), smooth(0.55f, 0.75f, fbm(x, y, W, 4, 21, 5)) * 0.8f);
    // lugs: long thin raised diamonds, alternating direction in a 64 px grid
    int cx = (int)std::floor(x / 64.f), cy = (int)std::floor(y / 64.f);
    float lx = std::fmod(x, 64.f) - 32.f, ly = std::fmod(y, 64.f) - 32.f;
    float s = ((cx + cy) & 1) ? 1.f : -1.f;
    float u = (lx + s * ly) * 0.7071f, v = (lx - s * ly) * 0.7071f;
    float lug = 1.f - std::max(std::abs(u) / 24.f, std::abs(v) / 6.5f);
    texel_t t = base;
    if (lug > -0.3f) t.ao = std::min(t.ao, 0.55f + 0.45f * smooth(-0.3f, 0.f, lug));
    if (lug > 0) {
      float top = smooth(0.f, 0.45f, lug);
      texel_t worn{ scale(fan::color(0.6f, 0.61f, 0.63f, 1), 0.9f + 0.2f * fbm(x, y, W, 64, 23, 2)), 0, 0.95f, 0.75f, 1.f, 0.85f };
      t = blend(base, worn, top * (0.5f + 0.4f * fbm(x, y, W, 32, 25, 2)));
      t.ao = 1.f;
      t.height = base.height + 7.f * top;
    }
    // rolled edge on top, darker at the bottom
    if (y < 12.f) {
      float c = std::sin(fan::math::pi * y / 12.f);
      t = { scale(fan::color(0.5f, 0.51f, 0.53f, 1), 0.9f + 0.2f * grain), 8.f * c, 0.85f, 0.6f, 1.f, 0.8f };
    }
    t.ao *= 1.f - 0.5f * smooth(H - 60.f, H, y);
    return t;
  }

  // ---- axle peg seen from above: a steel pin in a rusty collar, 96 px ----
  texel_t peg_px(float x, float y) {
    float dx = x - 48.f, dy = y - 48.f, d = std::sqrt(dx * dx + dy * dy);
    if (d > 46.f) return { fan::color(0, 0, 0, std::clamp((51.f - d) / 5.f, 0.f, 1.f) * 0.5f) }; // contact shadow
    float grain = noise(x / 4.f, y / 4.f, 24, 30);
    texel_t t{ scale(fan::color(0.44f, 0.45f, 0.47f, 1), 0.9f + 0.2f * grain), 0, 0.8f, 0.45f, 1.f, 0.85f };
    if (d > 30.f) {
      // collar: a flat ring, rusted
      t = blend(t, rust_texel(x, y, 96.f, 31, grain), 0.6f * fbm(x, y, 96.f, 4, 32, 4));
      t.height = 6.f * smooth(46.f, 42.f, d);
    }
    else t.height = 6.f + 12.f * std::sqrt(std::max(0.f, 1.f - d * d / 900.f)); // the pin's domed top
    if (d < 7.f) { t.height -= 10.f * smooth(7.f, 4.f, d); t.ao = 0.3f; t.albedo = scale(t.albedo, 0.4f); }
    t.albedo.a = std::clamp((46.f - d) * 1.5f, 0.f, 1.f);
    return t;
  }

  // ---- painted steel gear, worn to bare metal on the teeth and edges, with rust and a machined hub ----
  constexpr float GEAR_PX = 2.f;   // texture pixels per world unit
  constexpr float GEAR_PAD = 9.f;  // world units of soft shadow around the teeth
  struct gear_image_t {
    material_t maps;
    float radius = 0; // world radius the image's half width covers
  };

  gear_image_t make_gear_image(fan::graphics::engine_t& e, int teeth, float m, fan::color paint) {
    float pitch = m * teeth * 0.5f, tip = pitch + m, root = pitch - 1.25f * m;
    float hub = std::clamp(pitch * 0.2f, 8.f, 20.f);
    // the outline's radius by angle (the outline is star-shaped)
    constexpr int BINS = 8192;
    std::vector<float> rad(BINS, 0.f);
    auto outline = fan::graphics::gear_outline(teeth, m);
    for (std::size_t i = 0; i < outline.size(); ++i) {
      fan::vec2 a = outline[i], b = outline[(i + 1) % outline.size()];
      for (int k = 0; k <= 24; ++k) {
        fan::vec2 p = a + (b - a) * (k / 24.f);
        int bin = ((int)std::floor(fan::math::wrap_angle(p.angle()) / fan::math::two_pi * BINS)) % BINS;
        rad[bin] = std::max(rad[bin], (float)p.length());
      }
    }
    for (int pass = 0; pass < 2; ++pass)
      for (int i = 0; i < BINS; ++i) if (rad[i] == 0) rad[i] = std::max(rad[(i + BINS - 1) % BINS], rad[(i + 1) % BINS]);
    // spoke windows in big gears, three holes in middling ones, as in fan::graphics::gear_t
    bool spokes = root > 58.f, holes = !spokes && root > hub + 4.f;
    float w0 = hub * 1.8f, w1 = root - std::max(8.f, m * 1.6f), hole_r = (hub + root) * 0.5f, hole_s = std::min((root - hub) * 0.3f, 6.f);
    // distance into metal from the nearest cut-out (negative inside one)
    auto cut = [&](fan::vec2 p, float r, float ang) {
      float d = 1e9f;
      if (spokes) {
        float sector = fan::math::two_pi / 5, rel = std::remainder(ang, sector);
        float half = sector * 0.3f * (w0 + w1) * 0.5f;
        float inner = std::min(std::min(r - w0, w1 - r), half - std::abs(rel) * r * 0.95f);
        d = inner > 0 ? -std::min(inner, 7.f) : -inner;
      }
      if (holes) for (int i = 0; i < 3; ++i) d = std::min(d, (float)(p - fan::vec2::from_angle(fan::math::two_pi * i / 3, hole_r)).length() - hole_s);
      return d;
    };
    fan::color steel(0.6f, 0.61f, 0.63f, 1);
    paint = scale(mix(paint, fan::color(0.4f, 0.4f, 0.4f, 1), 0.3f), 0.7f); // industrial enamel: greyed, darkened by years
    float R = tip + GEAR_PAD;
    int n = ((int)std::ceil(2.f * R * GEAR_PX) + 3) & ~3;
    int seed = teeth * 17 + (int)(paint.r * 50) * 3;
    float S = (float)n;
    auto px = [&](float x, float y) -> texel_t {
      fan::vec2 p((x - S * 0.5f) / GEAR_PX, (y - S * 0.5f) / GEAR_PX);
      float r = (float)p.length(), ang = fan::math::wrap_angle(p.angle());
      float out = rad[(int)(ang / fan::math::two_pi * BINS) % BINS] - r, hole = cut(p, r, ang);
      float edge = std::min(out, hole); // world units into the metal from the nearest edge
      float cover = std::clamp(edge * GEAR_PX + 0.5f, 0.f, 1.f);
      // around the teeth a soft halo; in the cut-outs the board stays in the gear's shade, darkest by the rim
      float halo = smooth(GEAR_PAD, 0.f, -out);
      float shadow = out < 0 ? halo * halo * 0.6f : 0.3f + 0.45f * smooth(10.f, 0.f, -hole);
      if (cover <= 0) return { fan::color(0, 0, 0, shadow) };
      float grain = hash01((int)x, (int)y, seed);
      // bare steel, turned on a lathe: fine rings
      float rings = noise(r * 3.f, 0.5f, 1 << 16, seed + 3);
      texel_t bare{ scale(steel, 0.78f + 0.12f * rings), 0.3f * rings, 0.85f, 0.5f, 1.f, 0.9f };
      // paint: slightly thicker than the metal under it
      texel_t painted{ scale(paint, 0.85f + 0.2f * fbm(x, y, S, 3, seed + 2, 4) + 0.05f * (grain - 0.5f)), 0.8f, 0.38f, 0.18f + 0.14f * fbm(x, y, S, 10, seed + 4, 3), 1.f, 0.f }; // old enamel: dull, uneven
      // a film of dust and grime over the paint, heavier in patches
      painted.albedo = mix(painted.albedo, fan::color(0.3f, 0.28f, 0.25f, 1), 0.35f * smooth(0.35f, 0.8f, fbm(x, y, S, 6, seed + 13, 4)));
      // worn to bare on edges, tooth faces and chips
      float wear = smooth(1.f + 3.5f * fbm(x, y, S, 8, seed, 3) * fbm(x, y, S, 30, seed + 14, 2) * 2.f, 0.f, edge); // worn through in places, not evenly
      wear = std::max(wear, smooth(root + m * 0.6f, tip - m * 0.3f, r) * 0.9f);
      wear = std::max(wear, smooth(0.7f, 0.78f, fbm(x, y, S, 6, seed + 1, 5)));
      texel_t t = blend(painted, bare, wear);
      // rust where the paint is gone and in the roots; the paint blisters and lifts just outside it
      rust_mask_t rm = rust_mask(x, y, S, 5, seed + 5, 0.06f * wear + 0.08f * smooth(root + m * 0.5f, root - m * 0.4f, r) - 0.07f);
      t.height += 1.4f * rm.near * (1.f - wear) * smooth(0.4f, 0.7f, fbm(x, y, S, 40, seed + 6, 2));
      t.ao *= 1.f - 0.2f * rm.near;
      t.albedo = mix(t.albedo, fan::color(0.3f, 0.15f, 0.07f, 1), 0.45f * rm.near * rm.near); // stain bleeding into the paint
      if (rm.cover > 0) t = blend(t, rust_layers(x, y, S, seed + 7, rm), rm.cover);
      if (float pit = pits(x, y, 7.f, seed + 9, 0.3f) * rm.core; pit > 0) {
        t.height -= 0.6f * pit; t.ao *= 1.f - 0.4f * pit; t.albedo = scale(t.albedo, 1.f - 0.3f * pit);
      }
      // grime gathers by the hub and the roots
      t.ao *= 1.f - 0.3f * smooth(hub * 1.6f, hub, r) - 0.25f * smooth(root + m * 0.3f, root - m * 0.8f, r);
      // chamfered edges: the face rises from every edge
      t.height += 3.5f * smooth(0.f, 2.6f, edge);
      // hub boss: raised and machined, with a keyed bore and four bolts on bigger gears
      if (r < hub + 1.5f) {
        float rise = smooth(hub + 1.5f, hub - 0.5f, r);
        texel_t boss{ scale(steel, 0.78f + 0.12f * noise(r * 4.f, 0.5f, 1 << 16, seed + 10)), 0, 0.7f, 0.45f, 1.f, 0.85f };
        boss = blend(boss, rust_texel(x, y, S, seed + 11, grain), 0.35f * smooth(0.55f, 0.8f, fbm(x, y, S, 8, seed + 12, 3)));
        float h = 5.f + 7.f * rise;
        if (hub >= 12.f) {
          for (int i = 0; i < 4; ++i) {
            float bd = (float)(p - fan::vec2::from_angle(fan::math::half_pi * i + 0.785f, hub * 0.66f)).length(), br = hub * 0.16f;
            if (bd < br) { h += 4.f * std::sqrt(1.f - bd * bd / (br * br)); boss.spec = 0.8f; boss.gloss = 0.5f; }
            else if (bd < br * 1.35f) boss.ao = 0.6f;
          }
        }
        float bore = hub * 0.32f;
        if (r < bore || (std::abs(p.y) < bore * 0.3f && p.x > 0 && p.x < bore * 1.35f)) {
          boss = { fan::color(0.05f, 0.05f, 0.06f, 1), 0, 0.1f, 0.2f, 0.2f, 0.f };
          h = 0;
        }
        boss.height = h;
        t = blend(t, boss, rise);
        t.height = std::lerp(t.height, h, rise);
      }
      t.albedo.a = cover + shadow * (1.f - cover);
      float k = cover / std::max(t.albedo.a, 1e-4f);
      t.albedo = fan::color(t.albedo.r * k, t.albedo.g * k, t.albedo.b * k, t.albedo.a);
      return t;
    };
    auto key = std::format("gear_{}_{}_{:08x}", teeth, (int)std::lround(m * 100.f), (std::uint32_t)paint.get_rgba());
    return { make_material(e, key, n, n, false, px), S * 0.5f / GEAR_PX };
  }

  // ---- a machine's three pressed blades on a hub, drawn turning with the gear on its axle ----
  // painted steel worn bare at the edges, or bare brass. The blades are pitched, so the light slides over them as they turn
  constexpr float BLADE_R = 48.f;
  gear_image_t make_blades_image(fan::graphics::engine_t& e, fan::color paint, bool brass, int seed) {
    int n = ((int)std::ceil(2.f * (BLADE_R + 3.f) * GEAR_PX) + 3) & ~3;
    float S = (float)n;
    auto px = [&](float x, float y) -> texel_t {
      fan::vec2 p((x - S * 0.5f) / GEAR_PX, (y - S * 0.5f) / GEAR_PX);
      float r = (float)p.length();
      // how far into the nearest blade (negative outside) and where across it, -1..1
      float blade = -1e9f, across = 0;
      for (int k = 0; k < 3; ++k) {
        fan::vec2 d = fan::vec2::from_angle(fan::math::two_pi * k / 3, 1.f), q(-d.y, d.x);
        float u = p.x * d.x + p.y * d.y, w = p.x * q.x + p.y * q.y;
        float t = std::clamp((u - 9.f) / 37.f, 0.f, 1.f);
        float c = 3.f * t * t, hw = std::lerp(5.f, 13.f, t); // swept back, widening
        float in = std::min(hw - std::abs(w - c), std::min(u - 4.f, BLADE_R - 2.f - r));
        if (in > blade) { blade = in; across = std::clamp((w - c) / hw, -1.f, 1.f); }
      }
      constexpr float HUB = 13.f;
      float edge = std::max(blade, HUB - r);
      float cover = std::clamp(edge * GEAR_PX + 0.5f, 0.f, 1.f);
      if (cover <= 0) return { fan::color(0, 0, 0, 0) };
      float grain = fbm(x, y, S, 16, seed, 3);
      texel_t t;
      if (brass) {
        // brass: metal all through, tarnished brown in patches, rubbed bright at the edges
        float tarnish = smooth(0.45f, 0.75f, fbm(x, y, S, 5, seed + 1, 5));
        fan::color c = mix(scale(paint, 0.9f + 0.2f * grain), fan::color(0.3f, 0.2f, 0.1f, 1), tarnish * 0.7f);
        t = { c, 0, 0.8f, 0.62f - 0.3f * tarnish, 1.f, 1.f };
        t = blend(t, texel_t{ fan::color(0.85f, 0.66f, 0.38f, 1), 0, 0.9f, 0.75f, 1.f, 1.f }, smooth(2.f, 0.f, edge) * 0.8f);
      }
      else {
        texel_t painted{ scale(paint, 0.85f + 0.25f * fbm(x, y, S, 4, seed + 1, 4)), 0, 0.5f, 0.32f + 0.15f * grain, 1.f, 0.f };
        texel_t bare{ scale(fan::color(0.6f, 0.61f, 0.63f, 1), 0.9f + 0.15f * grain), 0, 0.9f, 0.6f, 1.f, 0.9f };
        float wear = smooth(2.f + 3.f * fbm(x, y, S, 10, seed + 2, 3), 0.f, edge);
        wear = std::max(wear, smooth(0.7f, 0.8f, fbm(x, y, S, 7, seed + 3, 5)));
        t = blend(painted, bare, wear);
        rust_mask_t rm = rust_mask(x, y, S, 4, seed + 4, 0.08f * wear - 0.06f);
        if (rm.cover > 0) t = blend(t, rust_layers(x, y, S, seed + 5, rm), rm.cover);
      }
      // rolled edges, then the blade's pitch and a pressed rib along its middle, or the domed hub with three rivets
      float h = 4.f * smooth(0.f, 1.5f, edge);
      if (blade >= HUB - r) {
        h += 3.5f * across + 1.8f * smooth(0.3f, 0.f, std::abs(across)) * smooth(10.f, 18.f, r);
        t.ao *= 1.f - 0.35f * smooth(HUB + 4.f, HUB, r);
      }
      else {
        h += 4.f + 3.f * std::sqrt(std::max(0.f, 1.f - r * r / (HUB * HUB)));
        for (int i = 0; i < 3; ++i) {
          float bd = (float)(p - fan::vec2::from_angle(fan::math::two_pi * i / 3 + 1.047f, 7.5f)).length();
          if (bd < 1.9f) { h += 2.f * std::sqrt(1.f - bd * bd / 3.61f); t.gloss = 0.5f; t.metal = 1.f; t.albedo = fan::color(0.5f, 0.5f, 0.52f, 1); }
          else if (bd < 2.6f) t.ao *= 0.6f;
        }
        if (r < 2.5f) { t.albedo = fan::color(0.04f, 0.04f, 0.05f, 1); t.ao = 0.3f; h -= 3.f; }
      }
      t.height = h;
      t.albedo.a = cover;
      return t;
    };
    return { make_material(e, std::format("blades_{}", seed), n, n, false, px), S * 0.5f / GEAR_PX };
  }

  struct textures_t {
    std::vector<material_t> plates; // board panels: two seeds, each also mirrored
    material_t tread, peg;
    gear_image_t fan_blades, pump_blades;
    fan::graphics::image_t dirt, vignette; // drawn over the board, and over everything
    std::map<std::pair<int, std::uint32_t>, gear_image_t> gears; // by teeth and paint
  };
  inline textures_t* g_textures = nullptr; // made once in main
  inline fan::graphics::engine_t* g_engine = nullptr;

  // a black picture whose alpha is f(x, y), to darken what is under it
  template <typename F>
  fan::graphics::image_t dark_overlay(fan::graphics::engine_t& e, int w, int h, F f) {
    std::vector<fan::color> c((std::size_t)w * h);
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) c[(std::size_t)y * w + x] = fan::color(0.02f, 0.015f, 0.01f, std::clamp(f(x + 0.5f, y + 0.5f), 0.f, 1.f));
    return e.image_load(c.data(), fan::vec2ui(w, h), fan::graphics::image_presets::smooth());
  }

  textures_t make_textures(fan::graphics::engine_t& e) {
    textures_t t;
    for (int seed = 0; seed < 2; ++seed) {
      std::vector<texel_t> tx; // made only if a panel isn't in the cache
      auto made = [&]() -> const std::vector<texel_t>& {
        if (tx.empty()) {
          auto scr = scratch_map(PLATE_S, 50 + seed);
          tx = texels(PLATE_S, PLATE_S, [&](float x, float y) { return plate_px(x, y, seed, scr); });
        }
        return tx;
      };
      t.plates.push_back(cached_material(e, std::format("plate_{}", seed), PLATE_S, PLATE_S, true, made));
      t.plates.push_back(cached_material(e, std::format("plate_{}_mirrored", seed), PLATE_S, PLATE_S, true, [&] { return mirrored(made(), PLATE_S, PLATE_S); }));
    }
    t.fan_blades = make_blades_image(e, fan::color(0.4f, 0.45f, 0.5f, 1), false, 3);
    t.pump_blades = make_blades_image(e, fan::color(0.7f, 0.5f, 0.24f, 1), true, 9);
    t.tread = make_material(e, "tread", 512, 256, true, tread_px);
    t.peg = make_material(e, "peg", 96, 96, false, peg_px);
    t.dirt = dark_overlay(e, 680, 208, [](float x, float y) {
        // big soft grime and oil stains that don't repeat with the plate tiles
        return 0.38f * smooth(0.42f, 0.8f, fbm(x, y, 680.f, 4, 31, 5)) + 0.2f * smooth(0.6f, 0.85f, fbm(x + 90.f, y, 680.f, 9, 32, 3));
      });
    t.vignette = dark_overlay(e, 128, 64, [](float x, float y) {
        float dx = (x - 64.f) / 64.f, dy = (y - 32.f) / 32.f;
        return 0.7f * smooth(0.55f, 1.35f, std::sqrt(dx * dx + dy * dy));
      });
    return t;
  }
  // made the first time a gear of that size and paint is needed
  const gear_image_t& gear_image(int teeth, float m, fan::color paint) {
    auto key = std::make_pair(teeth, paint.get_rgba());
    auto it = g_textures->gears.find(key);
    if (it == g_textures->gears.end()) it = g_textures->gears.emplace(key, make_gear_image(*g_engine, teeth, m, paint)).first;
    return it->second;
  }

  // ---- sounds, 48 kHz mono ----
  constexpr int RATE = 48000;
  using buffer_t = std::vector<float>;

  struct biquad_t {
    float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    // RBJ cookbook: 0 low pass, 1 high pass, 2 band pass; set() keeps the filter's state, so it can sweep
    biquad_t(int type, float f, float q) { set(type, f, q); }
    void set(int type, float f, float q) {
      float w = fan::math::two_pi * f / RATE, cs = std::cos(w), al = std::sin(w) / (2 * q), a0 = 1 + al;
      if (type == 0) { b0 = (1 - cs) / 2; b1 = 1 - cs; b2 = b0; }
      else if (type == 1) { b0 = (1 + cs) / 2; b1 = -(1 + cs); b2 = b0; }
      else { b0 = al; b1 = 0; b2 = -al; }
      b0 /= a0; b1 /= a0; b2 /= a0; a1 = -2 * cs / a0; a2 = (1 - al) / a0;
    }
    float operator()(float x) {
      float y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1; x1 = x; y2 = y1; y1 = y;
      return y;
    }
  };

  struct rng_t {
    std::uint32_t s;
    float operator()() { s = s * 1664525u + 1013904223u; return float(s >> 8) / float(1 << 24); } // [0, 1)
    float white() { return (*this)() * 2.f - 1.f; }
  };

  // a struck metal part: decaying partials at f0 * ratio, each split in two slightly detuned copies so it beats,
  // plus a short click of filtered noise
  void strike(buffer_t& b, float at, float f0, const std::vector<float>& ratios, float amp, float decay, float click, rng_t& rng) {
    int i0 = (int)(at * RATE);
    int k = 0;
    for (float ratio : ratios) {
      float f = f0 * ratio, a = amp * (0.5f + 0.5f * rng()) / std::sqrt((float)k + 1.f);
      float tau = decay / (1.f + 0.6f * k) * (0.7f + 0.6f * rng()), ph = rng() * 6.283f, beat = 1.f + 0.002f + 0.004f * rng();
      int len = std::min((int)b.size() - i0, (int)(tau * 6.f * RATE));
      for (int i = 0; i < len; ++i) {
        float t = i / (float)RATE, env = std::exp(-t / tau) * std::min(1.f, t * 4000.f);
        b[i0 + i] += a * env * 0.5f * (std::sin(fan::math::two_pi * f * t + ph) + std::sin(fan::math::two_pi * f * beat * t));
      }
      ++k;
    }
    biquad_t hp(1, 1800.f, 0.7f);
    for (int i = 0; i < (int)(0.006f * RATE) && i0 + i < (int)b.size(); ++i) b[i0 + i] += click * hp(rng.white()) * std::exp(-i / (0.0012f * RATE));
  }
  // a dull knock on the bench: low thump
  void knock(buffer_t& b, float at, float f, float amp) {
    int i0 = (int)(at * RATE);
    for (int i = 0; i < (int)(0.08f * RATE) && i0 + i < (int)b.size(); ++i) {
      float t = i / (float)RATE;
      b[i0 + i] += amp * std::sin(fan::math::two_pi * f * t * (1.f - 2.f * t)) * std::exp(-t * 45.f);
    }
  }
  // a small workshop: Schroeder reverb, four damped combs into two all-passes
  void room(buffer_t& b, float wet) {
    const int combs[] = { 1171, 1277, 1361, 1433 }, passes[] = { 347, 113 };
    buffer_t out(b.size(), 0.f);
    for (int d : combs) {
      buffer_t line(d, 0.f);
      float lp = 0;
      for (std::size_t i = 0; i < b.size(); ++i) {
        float y = line[i % d];
        lp = y * 0.7f + lp * 0.3f;
        line[i % d] = b[i] + lp * 0.8f;
        out[i] += y * 0.25f;
      }
    }
    for (int d : passes) {
      buffer_t line(d, 0.f);
      for (std::size_t i = 0; i < out.size(); ++i) {
        float y = line[i % d], x = out[i];
        line[i % d] = x + y * 0.5f;
        out[i] = y - x * 0.5f;
      }
    }
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = b[i] + wet * out[i];
  }
  // peak to `peak`, fade the end, hand to the audio engine
  fan::audio::sound_t finish(buffer_t& b, float peak, float wet = 0.22f) {
    if (wet > 0) room(b, wet);
    float m = 1e-6f;
    for (float v : b) m = std::max(m, std::abs(v));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] *= peak / m * std::min(1.f, (b.size() - i) / (0.02f * RATE));
    return fan::audio::sound_t(b.data(), b.size(), 1);
  }
  buffer_t silence(float seconds) { return buffer_t((std::size_t)(seconds * RATE), 0.f); }

  // modes of a toothed steel disk
  const std::vector<float> GEAR_MODES = { 1.f, 1.59f, 2.14f, 2.3f, 2.65f, 3.16f, 3.5f, 4.11f };

  struct sounds_t {
    fan::audio::sound_t clank, unclank, tick, hum, fanfare, thud, grind;
  };
  inline sounds_t* g_sfx = nullptr;
  inline bool sound_on = true;

  sounds_t make_sounds() {
    sounds_t s;
    rng_t rng{ 1234 };
    {
      // a gear slides onto its axle and its teeth drop into mesh: ring, bounce, settle
      auto b = silence(1.1f);
      strike(b, 0.f, 1180.f, GEAR_MODES, 1.f, 0.32f, 0.9f, rng);
      knock(b, 0.f, 120.f, 0.35f);
      strike(b, 0.052f, 1180.f, GEAR_MODES, 0.45f, 0.25f, 0.5f, rng);
      strike(b, 0.085f, 2950.f, { 1.f, 1.7f }, 0.25f, 0.05f, 0.4f, rng); // tooth against tooth
      strike(b, 0.11f, 1180.f, GEAR_MODES, 0.18f, 0.2f, 0.25f, rng);
      s.clank = finish(b, 0.4f);
    }
    {
      // set down where it meshes nothing: heavier, duller, a short rattle
      auto b = silence(0.8f);
      strike(b, 0.f, 640.f, GEAR_MODES, 0.8f, 0.12f, 0.7f, rng);
      knock(b, 0.f, 95.f, 0.6f);
      strike(b, 0.038f, 640.f, GEAR_MODES, 0.35f, 0.08f, 0.4f, rng);
      strike(b, 0.06f, 640.f, GEAR_MODES, 0.15f, 0.06f, 0.3f, rng);
      s.thud = finish(b, 0.34f);
    }
    {
      // pulled off the axle: a rising scrape, then a light ring as it comes free
      auto b = silence(0.7f);
      biquad_t bp(2, 2300.f, 3.f);
      for (int i = 0; i < (int)(0.12f * RATE); ++i) {
        float t = i / (float)RATE, env = std::sin(fan::math::pi * t / 0.12f);
        if (i % 64 == 0) bp.set(2, 1800.f + 9000.f * t, 4.f);
        b[i] += 0.6f * env * bp(rng.white()) * (0.6f + 0.4f * std::sin(fan::math::two_pi * 70.f * t));
      }
      strike(b, 0.115f, 1300.f, GEAR_MODES, 0.35f, 0.18f, 0.3f, rng);
      s.unclank = finish(b, 0.26f);
    }
    {
      // dropped back in the tray: small clatter
      auto b = silence(0.5f);
      strike(b, 0.f, 2350.f, GEAR_MODES, 0.7f, 0.06f, 0.6f, rng);
      strike(b, 0.045f, 2350.f, GEAR_MODES, 0.35f, 0.05f, 0.4f, rng);
      strike(b, 0.072f, 2350.f, GEAR_MODES, 0.15f, 0.04f, 0.3f, rng);
      knock(b, 0.f, 180.f, 0.2f);
      s.tick = finish(b, 0.2f);
    }
    {
      // the machine running, loops: mains hum of the motor, a bearing rumble, teeth meeting ten times a second
      constexpr float LOOP = 2.f, XF = 0.25f;
      auto b = silence(LOOP + XF);
      biquad_t rumble(0, 180.f, 0.7f), mesh(2, 1600.f, 5.f);
      for (std::size_t i = 0; i < b.size(); ++i) {
        float t = i / (float)RATE;
        float hum = 0.5f * std::sin(fan::math::two_pi * 100.f * t) + 0.22f * std::sin(fan::math::two_pi * 200.f * t) +
                    0.1f * std::sin(fan::math::two_pi * 300.f * t) + 0.05f * std::sin(fan::math::two_pi * 50.f * t);
        float wobble = 0.75f + 0.25f * std::sin(fan::math::two_pi * 0.5f * t);
        b[i] = 0.25f * hum + 1.6f * rumble(rng.white()) * wobble;
      }
      for (int k = 0; k < (int)((LOOP + XF) * 10.f); ++k) {
        int i0 = (int)((k * 0.1f + 0.004f * rng()) * RATE);
        float a = 0.5f + 0.5f * rng();
        for (int i = 0; i < (int)(0.03f * RATE) && i0 + i < (int)b.size(); ++i) b[i0 + i] += a * mesh(rng.white()) * std::exp(-i / (0.004f * RATE));
      }
      // fold the tail over the start so it loops without a seam
      int n = (int)(LOOP * RATE), xf = (int)(XF * RATE);
      for (int i = 0; i < xf; ++i) {
        float w = i / (float)xf;
        b[i] = b[i] * w + b[n + i] * (1.f - w);
      }
      b.resize(n);
      float m = 1e-6f;
      for (float v : b) m = std::max(m, std::abs(v));
      for (float& v : b) v *= 0.13f / m;
      s.hum = fan::audio::sound_t(b.data(), b.size(), 1);
    }
    {
      // solved: the latch drops, then a brass bell rings twice, a fourth apart
      auto b = silence(3.2f);
      strike(b, 0.f, 900.f, GEAR_MODES, 0.25f, 0.08f, 0.8f, rng);
      knock(b, 0.f, 110.f, 0.5f);
      const std::vector<float> BELL = { 0.5f, 1.f, 1.19f, 1.5f, 2.f, 2.5f, 2.66f, 3.01f };
      strike(b, 0.16f, 784.f, BELL, 0.9f, 1.4f, 0.3f, rng);
      strike(b, 0.5f, 1046.5f, BELL, 0.9f, 1.6f, 0.3f, rng);
      s.fanfare = finish(b, 0.34f, 0.3f);
    }
    {
      // jammed: the motor strains and the teeth grind
      auto b = silence(0.9f);
      biquad_t screech(2, 3200.f, 6.f), body(0, 400.f, 0.8f);
      float ph = 0;
      for (int i = 0; i < (int)(0.6f * RATE); ++i) {
        float t = i / (float)RATE, env = std::min(1.f, t * 40.f) * std::exp(-t * 3.f);
        ph += fan::math::two_pi * (70.f - 35.f * t) / RATE;
        float saw = std::fmod(ph / fan::math::two_pi, 1.f) * 2.f - 1.f;
        float rough = 0.55f + 0.45f * std::sin(fan::math::two_pi * 23.f * t);
        b[i] += env * (0.5f * body(saw + 0.3f * rng.white()) + 0.45f * rough * screech(rng.white()));
      }
      strike(b, 0.f, 700.f, GEAR_MODES, 0.4f, 0.1f, 0.6f, rng);
      s.grind = finish(b, 0.28f);
    }
    return s;
  }
}

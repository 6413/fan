// Gear Works: a gear puzzle. Drag gears from the tray onto fixed pegs so each machine turns at its speed and
// direction. Gears mesh only when their sizes fill the gap between two pegs, a loop of gears that can't agree
// on a direction jams, and a cheaper set of gears earns more stars. Everything runs on the main thread.
// Textures (steel plate, gear caps, tray) and sounds (clanks, motor hum, fanfare) are generated in code at
// startup, so the demo needs no asset files.
#include <fan/utils/utility.h>

import fan;
import std;

#include "gear_works_assets.h"

namespace gw {
  namespace gui = fan::graphics::gui;
  using vertex_t = fan::graphics::vertex_t;
  constexpr float VIEW_H = 760.f;

  const fan::color BG = fan::color::from_rgb(0x161d28);

  // ---- gears ----
  using gear_t = fan::graphics::gear_t;
  // a gear drawn with its worn, rusty painted texture
  gear_t make_gear(fan::vec2 p, float z, int teeth, fan::color paint);
  std::vector<vertex_t> gear_body(int teeth, float m, fan::color c) {
    return fan::graphics::polygon_fill(fan::graphics::gear_outline(teeth, m), c.mult_no_alpha(0.78f), c);
  }

  // ---- peg gear puzzle ----
  // gears from the tray go on fixed pegs; two gears mesh when the gap between their pegs equals the sum of their
  // radii, gears that would overlap without meshing don't fit, and a loop with an odd number of gears jams.
  // Each machine needs a set speed and direction; the cost is the total teeth used, par is the cheapest answer.
  struct machine_def_t {
    int peg;
    float want_rpm; // + is clockwise
    const char* name;
  };
  struct puzzle_def_t {
    const char* name;
    const char* hint;
    fan::vec2 motor;
    int motor_teeth;
    std::vector<fan::vec2> pegs;
    std::vector<machine_def_t> machines;
    std::vector<std::pair<int, int>> tray; // teeth, how many
    int par;
  };
  constexpr float PUZZLE_M = 6.f, MOTOR_RPM = 30.f;
  const fan::vec2 SHADOW(9.f, 12.f); // how far things on the board cast their shadow, away from the lamp
  float teeth_r(int teeth) { return PUZZLE_M * teeth * 0.5f; }
  fan::color teeth_color(int teeth) {
    switch (teeth) {
    case 10: return fan::color::from_rgb(0xff9f45);
    case 12: return fan::color::from_rgb(0xf28ab2);
    case 16: return fan::color::from_rgb(0xf2cc5a);
    case 20: return fan::color::from_rgb(0x81c784);
    case 24: return fan::color::from_rgb(0x4fc3c7);
    case 30: return fan::color::from_rgb(0x64a0e6);
    case 36: return fan::color::from_rgb(0xb39ddb);
    default: return fan::color::from_rgb(0xd4a35a);
    }
  }
  gear_t make_gear(fan::vec2 p, float z, int teeth, fan::color paint) {
    auto& img = gear_image(teeth, PUZZLE_M, paint);
    return gear_t({ .position = fan::vec3(p.x, p.y, z), .teeth = teeth, .module = PUZZLE_M, .image = &img.maps.color,
      .normal_map = &img.maps.normal, .material_map = &img.maps.mat, .image_radius = img.radius,
      .shadow_offset = SHADOW, .thickness = 3.5f });
  }
  const std::vector<puzzle_def_t> PUZZLES = {
    { "Fill the gap", "Find the gear that fills each gap between pegs",
      { -150.000f, -45.000f }, 20,
      { { 0.000f, -45.000f }, { 150.000f, -45.000f } },
      { { 1, 30.0f, "Fan" } },
      { { 16, 1 }, { 20, 1 }, { 24, 1 }, { 30, 1 } }, 50 },
    { "Triangle", "Three gears in a triangle can't all turn",
      { -135.000f, 6.962f }, 20,
      { { -15.000f, 6.962f }, { -75.000f, -96.962f }, { 135.000f, 6.962f } },
      { { 2, 20.0f, "Fan" } },
      { { 16, 1 }, { 20, 2 }, { 24, 1 }, { 30, 1 } }, 50 },
    { "Slower", "The fan needs a big gear to turn slowly",
      { -156.099f, -56.311f }, 20,
      { { -88.012f, -115.168f }, { 11.997f, -48.848f }, { 156.099f, 25.168f } },
      { { 1, 20.0f, "Fan" } },
      { { 10, 1 }, { 24, 1 }, { 30, 2 }, { 36, 1 } }, 40 },
    { "The long way", "The short way round turns the fan the wrong way",
      { -199.279f, 33.079f }, 20,
      { { -94.978f, -47.824f }, { 78.557f, -129.981f }, { 199.280f, -219.008f }, { -61.361f, 129.009f }, { 163.982f, 94.301f } },
      { { 2, 60.0f, "Fan" } },
      { { 10, 1 }, { 24, 2 }, { 36, 2 }, { 40, 2 } }, 126 },
    { "Crowded", "Most gears here jam something",
      { -255.906f, -32.405f }, 20,
      { { -161.661f, -50.682f }, { -39.172f, -147.287f }, { 135.380f, -67.314f }, { 255.906f, -121.142f }, { -159.058f, 57.287f }, { -29.416f, 32.448f } },
      { { 3, -30.0f, "Fan" } },
      { { 12, 2 }, { 20, 3 }, { 24, 2 }, { 40, 1 } }, 128 },
    { "Fan and pump", "One motor, two machines turning opposite ways",
      { -255.906f, -32.405f }, 20,
      { { -161.661f, -50.682f }, { -39.172f, -147.287f }, { 135.380f, -67.314f }, { 255.906f, -121.142f }, { -159.058f, 57.287f }, { -29.416f, 32.448f } },
      { { 1, -30.0f, "Pump" }, { 3, 30.0f, "Fan" } },
      { { 12, 2 }, { 20, 3 }, { 24, 2 }, { 40, 1 } }, 116 },
  };
  int level_count() { return (int)PUZZLES.size(); }

  void level_bar(int level, int& want, bool& restart) {
    if (gui::button("<") && level > 0) want = level - 1;
    gui::same_line();
    if (gui::button(">") && level + 1 < level_count()) want = level + 1;
    gui::same_line();
    gui::text("Puzzle " + std::to_string(level + 1) + " of " + std::to_string(level_count()) + ": " + PUZZLES[level].name);
    gui::same_line();
    if (gui::button("Restart")) restart = true;
  }

  std::string turn_text(float rpm) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.3g rpm %s", std::abs(rpm), rpm >= 0 ? "clockwise" : "counter-clockwise");
    return b;
  }

  // text centered over a world point, kept on screen
  void world_label(fan::vec2 world, const std::string& str, fan::color c, float size = 26.f) {
    fan::vec2 ws = fan::window::get_size(), sp = fan::graphics::world_to_screen(world);
    sp = fan::vec2(std::clamp(sp.x, 150.f, ws.x - 150.f), std::clamp(sp.y, 16.f, ws.y - 16.f));
    gui::text(str, { .color = c, .font_size = size, .pos = sp, .align = fan::graphics::align_e::center, .overlay = true });
  }

  // one peg puzzle: the motor turns at MOTOR_RPM, you put gears from the tray on pegs
  struct puzzle_t {
    fan::graphics::engine_t& engine;
    const puzzle_def_t& def;
    int level;
    textures_t& textures = *g_textures;
    sounds_t& sfx = *g_sfx;
    gear_t motor;
    std::vector<std::unique_ptr<gear_t>> on_peg; // per peg, null when empty
    std::vector<char> driven;                     // per peg, after drive()
    bool jam = false;
    double motor_angle = 0;
    float right_for = 0, anim_t = 0;
    bool paused = false, won = false, hide_win = false, hum_playing = false, show_help = true;
    int sounds_this_frame = 0, hover_peg = -1;
    // tray
    struct slot_t {
      int teeth, left;
      fan::vec2 pos;
      fan::graphics::sprite_t poly, side;
      fan::graphics::unlit_sprite_t shade;
    };
    std::vector<slot_t> tray;
    fan::graphics::sprite_t tray_back;
    // the gear in your hand
    int held = 0, held_slot = -1, snap = -1, fit = 0; // fit: 0 collides, 1 fits alone, 2 meshes
    std::pair<int, int> held_key{ -1, -1 };
    fan::graphics::polygon_t held_poly;
    std::vector<int> touch_mesh, touch_hit; // pegs (-1: motor) the held gear would mesh / hit
    // board
    std::vector<fan::graphics::sprite_t> panels; // the board, panel by panel, so they don't all look the same
    fan::graphics::unlit_sprite_t dirt, vignette;
    std::vector<fan::graphics::unlit_sprite_t> blade_shadows;
    std::vector<fan::graphics::sprite_t> peg_vis;
    std::vector<fan::graphics::sprite_t> blades; // per machine
    static constexpr float TRAY_Y = 318.f;

    puzzle_t(fan::graphics::engine_t& e, const puzzle_def_t& d, int lvl) : engine(e), def(d), level(lvl) {
      engine.get_clear_color() = BG;
      // 512 unit panels from the board's left edge; side by side they are always different kinds (two kinds, each also
      // mirrored), so no seam shows a mirror image
      constexpr float PANEL = PLATE_S / PLATE_PX;
      for (int j = 0; j < 3; ++j) for (int i = 0; i < 7; ++i) {
        fan::vec2 c(-1700.f + PANEL * (i + 0.5f), -520.f + PANEL * (j + 0.5f));
        constexpr int order[] = { 0, 2, 1, 3 };
        panels.push_back(lit_sprite(textures.plates[order[(i + 2 * j) % 4]], fan::vec3(c.x, c.y, 1.f), fan::vec2(PANEL * 0.5f)));
      }
      dirt = fan::graphics::unlit_sprite_t{ { .position = fan::vec3(0, 0, 2.f), .size = fan::vec2(1700.f, 520.f), .image = textures.dirt, .enable_culling = false } };
      vignette = fan::graphics::unlit_sprite_t{ { .position = fan::vec3(0, 0, 990.f), .size = fan::vec2(780.f, 440.f), .image = textures.vignette, .enable_culling = false } };
      motor = make_gear(def.motor, 100.f, def.motor_teeth, fan::color::from_rgb(0xc0392b));
      on_peg.resize(def.pegs.size());
      driven.assign(def.pegs.size(), 0);
      for (std::size_t i = 0; i < def.pegs.size(); ++i) {
        fan::vec2 p = def.pegs[i];
        bool mach = std::any_of(def.machines.begin(), def.machines.end(), [&](auto& m) { return m.peg == (int)i; });
        // machine axles a little blue; the peg texture's pin is 46 of its 48 px radius
        peg_vis.push_back(lit_sprite(textures.peg, fan::vec3(p.x, p.y, 40.f), fan::vec2(mach ? 20.f : 14.f), fan::vec2(1, 1),
          mach ? fan::color(0.75f, 0.88f, 1.f, 1.f) : fan::color(1, 1, 1, 1)));
      }
      // machine blades over their pegs
      for (std::size_t mi = 0; mi < def.machines.size(); ++mi) {
        auto& img = mi == 0 ? textures.fan_blades : textures.pump_blades;
        fan::vec2 bp = def.pegs[def.machines[mi].peg];
        blades.push_back(lit_sprite(img.maps, fan::vec3(bp.x, bp.y, 900.f), fan::vec2(img.radius)));
        blade_shadows.push_back(fan::graphics::unlit_sprite_t{ { .position = fan::vec3(bp.x + SHADOW.x * 2.f, bp.y + SHADOW.y * 2.f, 860.f),
          .size = fan::vec2(img.radius * 1.03f), .color = fan::color(0, 0, 0, 0.5f), .image = img.maps.color, .enable_culling = false } });
      }
      // tray along the bottom
      // square texels: the 512x256 texture spans 328x164
      tray_back = lit_sprite(textures.tread, fan::vec3(0, TRAY_Y + 20.f, 30.f), fan::vec2(1700.f, 82.f), fan::vec2(3400.f / 328.f, 1.f));
      float x0 = -(float)(def.tray.size() - 1) * 60.f;
      for (std::size_t i = 0; i < def.tray.size(); ++i) {
        auto [teeth, n] = def.tray[i];
        slot_t s{ teeth, n, fan::vec2(x0 + 120.f * i, TRAY_Y) };
        float mm = std::min(PUZZLE_M, 72.f / teeth); // shrunk to fit the tray
        auto& img = gear_image(teeth, PUZZLE_M, teeth_color(teeth));
        s.poly = lit_sprite(img.maps, fan::vec3(s.pos.x, s.pos.y, 600.f), fan::vec2(img.radius * mm / PUZZLE_M));
        s.side = lit_sprite(img.maps, fan::vec3(s.pos.x + 1.f, s.pos.y + 3.f, 599.f), fan::vec2(img.radius * mm / PUZZLE_M), fan::vec2(1, 1), fan::color(0.45f, 0.45f, 0.45f, 1));
        s.shade = fan::graphics::unlit_sprite_t{ { .position = fan::vec3(s.pos.x + SHADOW.x * 0.7f, s.pos.y + SHADOW.y * 0.7f, 590.f),
          .size = fan::vec2(img.radius * mm / PUZZLE_M * 1.04f), .color = fan::color(0, 0, 0, 0.6f), .image = img.maps.color, .enable_culling = false } };
        tray.push_back(std::move(s));
      }
      held_poly = fan::graphics::triangles_polygon(gear_body(16, PUZZLE_M, fan::color(0, 0, 0, 0)), fan::vec3(1e6f, 1e6f, 960.f));
      drive();
    }

    ~puzzle_t() {
      if (hum_playing) sfx.hum.stop();
    }

    void play(fan::audio::sound_t& s) {
      if (!sound_on || sounds_this_frame >= 4) return;
      ++sounds_this_frame;
      s.play();
    }

    const gear_t* gear_of(int node) const { return node < 0 ? &motor : on_peg[node].get(); }
    fan::vec2 pos_of(int node) const { return node < 0 ? def.motor : def.pegs[node]; }

    // what a gear of `teeth` on `peg` would mesh and hit
    int check(int peg, int teeth) {
      touch_mesh.clear();
      touch_hit.clear();
      float r = teeth_r(teeth);
      for (int o = -1; o < (int)def.pegs.size(); ++o) {
        if (o == peg || !gear_of(o)) continue;
        float d = (float)(pos_of(o) - def.pegs[peg]).length(), s = r + gear_of(o)->pitch_radius();
        if (std::abs(d - s) < 1.f) touch_mesh.push_back(o);
        else if (d < s + 2.f * PUZZLE_M) touch_hit.push_back(o);
      }
      return !touch_hit.empty() ? 0 : touch_mesh.empty() ? 1 : 2;
    }

    // which gears the motor turns, how fast, and whether a loop jams it
    void drive() {
      std::fill(driven.begin(), driven.end(), 0);
      jam = false;
      std::vector<int> queue{ -1 };
      while (!queue.empty()) {
        int a = queue.back();
        queue.pop_back();
        const gear_t& ga = *gear_of(a);
        for (int b = 0; b < (int)def.pegs.size(); ++b) {
          gear_t* gb = on_peg[b].get();
          if (!gb || b == a) continue;
          float d = (float)(def.pegs[b] - pos_of(a)).length();
          if (std::abs(d - ga.pitch_radius() - gb->pitch_radius()) >= 1.f) continue;
          float k = -ga.speed * ga.teeth / gb->teeth;
          if (!driven[b]) {
            gb->mesh_with(ga, (def.pegs[b] - pos_of(a)).angle());
            driven[b] = 1;
            queue.push_back(b);
          }
          else if (std::abs(gb->speed - k) > 1e-4f) jam = true;
        }
      }
    }

    float machine_rpm(const machine_def_t& m) const {
      return (!jam && on_peg[m.peg] && driven[m.peg]) ? MOTOR_RPM * on_peg[m.peg]->speed : 0.f;
    }
    bool machine_right(const machine_def_t& m) const {
      float r = machine_rpm(m);
      return r != 0 && std::abs(r - m.want_rpm) < 0.01f;
    }
    int cost() const {
      int c = 0;
      for (auto& g : on_peg) if (g) c += g->teeth;
      return c;
    }

    void put(int peg, int teeth) {
      fan::vec2 p = def.pegs[peg];
      on_peg[peg] = std::make_unique<gear_t>(make_gear(p, 100.f + (peg % 40) * 4.f, teeth, teeth_color(teeth)));
      drive();
      play(jam ? sfx.grind : fit == 2 ? sfx.clank : sfx.thud);
    }

    int slot_of(int teeth) const {
      for (int i = 0; i < (int)tray.size(); ++i) if (tray[i].teeth == teeth) return i;
      return -1;
    }

    // take a gear off its peg into your hand (to_tray: straight back to the tray)
    void lift(int peg, bool to_tray) {
      int teeth = on_peg[peg]->teeth;
      on_peg[peg].reset();
      drive();
      int s = slot_of(teeth);
      if (to_tray) { ++tray[s].left; play(sfx.unclank); }
      else { held = teeth; held_slot = s; }
      won = false;
    }

    int peg_at(fan::vec2 p, float range) const {
      int best = -1;
      float bd = range;
      for (int i = 0; i < (int)def.pegs.size(); ++i) {
        float d = (float)(def.pegs[i] - p).length();
        if (d < bd) { bd = d; best = i; }
      }
      return best;
    }

    // a placed gear under the mouse, the smallest one wins
    int gear_peg_at(fan::vec2 p) const {
      int best = -1;
      for (int i = 0; i < (int)def.pegs.size(); ++i) {
        auto& g = on_peg[i];
        if (g && (p - g->center()).length() < g->pitch_radius() && (best < 0 || g->teeth < on_peg[best]->teeth)) best = i;
      }
      return best;
    }

    void input(fan::vec2 mp, bool gui_mouse) {
      if (fan::window::is_key_clicked(fan::key_space)) paused = !paused;
      if (fan::window::is_key_clicked(fan::key_f1)) show_help = !show_help;
      hover_peg = gui_mouse ? -1 : gear_peg_at(mp);
      if (!gui_mouse && !held && fan::window::is_mouse_clicked(fan::mouse_left)) {
        // from the tray, or a placed gear
        for (int i = 0; i < (int)tray.size(); ++i) {
          if ((mp - tray[i].pos).length() < 50.f && tray[i].left > 0) {
            held = tray[i].teeth;
            held_slot = i;
            --tray[i].left;
            break;
          }
        }
        if (!held && hover_peg >= 0) lift(hover_peg, false);
      }
      if (!gui_mouse && !held && fan::window::is_mouse_clicked(fan::mouse_right) && hover_peg >= 0) lift(hover_peg, true);

      snap = -1;
      fit = 0;
      if (held) {
        snap = peg_at(mp, 60.f);
        if (snap >= 0 && on_peg[snap]) snap = -1;
        if (snap >= 0) fit = check(snap, held);
        if (!fan::window::is_mouse_down(fan::mouse_left)) {
          if (snap >= 0 && fit > 0) put(snap, held);
          else { ++tray[held_slot].left; play(sfx.tick); }
          held = 0;
          snap = -1;
        }
      }
      // the held gear follows the mouse, sits on the peg it would go on
      if (held) {
        std::pair<int, int> key{ held, snap >= 0 ? fit : 3 };
        if (key != held_key) {
          held_key = key;
          fan::color c = key.second == 0 ? fan::color::from_rgb(0xff5050) : key.second == 1 ? fan::color::from_rgb(0xffd166) :
            key.second == 2 ? fan::color::from_rgb(0x7dff9a) : teeth_color(held);
          held_poly.update_vertices(gear_body(held, PUZZLE_M, c.set_alpha(key.second == 3 ? 0.85f : 0.55f)));
        }
        fan::vec2 p = snap >= 0 ? def.pegs[snap] : mp;
        held_poly.set_position(fan::vec3(p.x, p.y, 960.f));
        if (snap >= 0) {
          for (int o : touch_mesh) {
            fan::vec2 q = pos_of(o);
            fan::graphics::line(fan::vec3(p.x, p.y, 965.f), fan::vec3(q.x, q.y, 965.f), fan::color(0.5f, 1.f, 0.6f, 0.9f), 4.f);
          }
          for (int o : touch_hit) {
            fan::vec2 q = pos_of(o);
            fan::graphics::circle(fan::vec3(q.x, q.y, 958.f), gear_of(o)->pitch_radius() + 8.f, fan::color(1.f, 0.3f, 0.3f, 0.35f));
          }
        }
      }
      else held_poly.set_position(fan::vec3(1e6f, 1e6f, 960.f));
    }

    // a curved arrow on a turning gear showing its direction
    void arrow(fan::vec2 c, float r, float k) {
      float a0 = -2.4f, a1 = -0.75f;
      if (k < 0) std::swap(a0, a1);
      fan::graphics::arc_arrow(fan::vec3(c.x, c.y, 920.f), std::max(12.f, r * 0.62f), a0, a1, fan::color(0.95f, 0.88f, 0.75f, 0.45f), 2.5f, 8.f);
    }

    void panel(int& want, bool& restart) {
      gui::set_next_window_pos(fan::vec2(12, 12), gui::cond_once);
      gui::begin("Gear Works", nullptr, gui::window_flags_always_auto_resize);
      level_bar(level, want, restart);
      gui::text(fan::color(0.6f, 0.85f, 1.f, 1.f), def.hint);
      gui::text("Cost " + std::to_string(cost()) + " teeth   (par " + std::to_string(def.par) + ")");
      gui::checkbox("Paused (Space)", &paused);
      gui::same_line();
      gui::checkbox("Sound", &sound_on);
      if (show_help) {
        gui::separator();
        gui::text("Drag gears from the tray onto pegs, drag a placed gear to move it, right click to put it back");
        gui::text("Two gears mesh when their sizes fill the gap between their pegs exactly");
        gui::text("Every mesh flips the direction, and speed x driving teeth / driven teeth");
        gui::text("A loop of gears that can't agree on a direction jams.  F1 hides this");
      }
      gui::end();

      if (won && !hide_win) {
        fan::vec2 ws = fan::window::get_size();
        int c = cost(), stars = c <= def.par ? 3 : c * 4 <= def.par * 5 ? 2 : 1;
        gui::set_next_window_pos(fan::vec2(ws.x * 0.5f - 170.f, ws.y * 0.2f), gui::cond_always);
        gui::begin("Solved", nullptr, gui::window_flags_always_auto_resize);
        gui::text(fan::color(1.f, 0.85f, 0.3f, 1.f), std::string(stars, '*') + std::string(3 - stars, '-') + "   cost " + std::to_string(c) + ", par " + std::to_string(def.par));
        if (stars < 3) gui::text("A cheaper set of gears does it too");
        if (level + 1 < level_count()) {
          if (gui::button("Next puzzle")) want = level + 1;
          gui::same_line();
        }
        else gui::text("That was the last puzzle");
        if (gui::button("Try again")) restart = true;
        gui::same_line();
        if (gui::button("Keep looking")) hide_win = true;
        gui::end();
      }
    }

    void frame(int& want, bool& restart) {
      float dt = std::min((float)engine.get_delta_time(), 0.05f);
      anim_t += dt;
      fan::vec2 ws = fan::window::get_size();
      fan::vec2 view_half(VIEW_H * 0.5f * (ws.y > 0 ? ws.x / ws.y : 16.f / 9.f), VIEW_H * 0.5f);
      engine.camera_set_ortho(engine.orthographic_render_view.camera, fan::vec2(0, view_half.x * 2.f), fan::vec2(0, view_half.y * 2.f));
      engine.camera_set_zoom(engine.orthographic_render_view.camera, 1.f);
      engine.camera_set_center(engine.orthographic_render_view.camera, fan::vec3(0, 0, 0));
      sounds_this_frame = 0;
      fan::vec2 mp = engine.get_mouse_position(engine.orthographic_render_view);
      input(mp, gui::want_io());
      // one warm work lamp hanging over the machine, a faint warm key from the upper left, a cool rim light skimming
      // in low from the upper right to pick out edges, a cool dim room, and a small hand light that follows the mouse.
      // The settings menu's "Lighting ambient" scales all of it: black turns it all off
      fan::graphics::set_material_lighting(fan::color(0.055f, 0.065f, 0.08f, 1.f), fan::vec3(-0.55f, -0.65f, 0.5f), fan::color(1.f, 0.9f, 0.78f, 0.22f), {
        { .position = fan::vec3(0.f, -60.f, 430.f), .radius = 1600.f, .color = fan::color(1.f, 0.83f, 0.62f, 1.35f) },
        { .position = fan::vec3(mp.x, mp.y, 170.f), .radius = 520.f, .color = fan::color(1.f, 0.95f, 0.85f, 0.3f) },
      });
      fan::graphics::set_material_rim_light(fan::vec3(0.75f, -0.5f, 0.22f), fan::color(0.6f, 0.75f, 1.f, 0.28f));
      if (!paused && !jam) motor_angle += MOTOR_RPM * fan::math::two_pi / 60.f * dt;

      // turn what is driven, mark what is jammed
      float t = (float)motor_angle; // gear ratios aren't whole numbers, so it isn't wrapped
      motor.drive(t);
      float pulse = 0.25f + 0.2f * std::sin(anim_t * 10.f);
      if (jam) fan::graphics::circle(fan::vec3(def.motor.x, def.motor.y, 930.f), motor.pitch_radius() + 8.f, fan::color(1.f, 0.2f, 0.2f, pulse));
      else arrow(def.motor, motor.pitch_radius(), motor.speed);
      for (int i = 0; i < (int)def.pegs.size(); ++i) {
        gear_t* g = on_peg[i].get();
        if (!g || !driven[i]) continue;
        g->drive(t);
        if (jam) fan::graphics::circle(fan::vec3(def.pegs[i].x, def.pegs[i].y, 930.f), g->pitch_radius() + 8.f, fan::color(1.f, 0.2f, 0.2f, pulse));
        else arrow(def.pegs[i], g->pitch_radius(), g->speed);
      }
      for (std::size_t mi = 0; mi < def.machines.size(); ++mi) {
        auto& m = def.machines[mi];
        if (on_peg[m.peg] && driven[m.peg]) {
          blades[mi].set_angle(fan::vec3(0, 0, on_peg[m.peg]->angle_at(t)));
          blade_shadows[mi].set_angle(fan::vec3(0, 0, on_peg[m.peg]->angle_at(t)));
        }
      }

      bool all_right = !def.machines.empty() && std::all_of(def.machines.begin(), def.machines.end(), [&](auto& m) { return machine_right(m); });
      right_for = all_right ? right_for + dt : 0.f;
      if (!won && right_for > 0.8f) { won = true; hide_win = false; play(sfx.fanfare); }

      bool hum = sound_on && !paused && !jam;
      if (hum != hum_playing) {
        if (hum) sfx.hum.play(true);
        else sfx.hum.stop();
        hum_playing = hum;
      }
      if (hover_peg >= 0 && !held && on_peg[hover_peg]) {
        gear_t& g = *on_peg[hover_peg];
        fan::graphics::circle(fan::vec3(def.pegs[hover_peg].x, def.pegs[hover_peg].y, g.get_position().z - 0.5f), g.tip_radius() + 5.f, fan::color::from_rgb(0xffd860).set_alpha(0.3f));
      }
      panel(want, restart);

      // labels on the picture
      world_label(def.motor - fan::vec2(0, motor.pitch_radius() + 30.f), "Motor  " + turn_text(MOTOR_RPM), fan::color(1.f, 0.6f, 0.55f, 1.f));
      if (jam) world_label(fan::vec2(0, -330.f), "Jammed: a loop of gears is trying to turn both ways", fan::color(1.f, 0.4f, 0.35f, 1.f), 30.f);
      for (auto& m : def.machines) {
        fan::vec2 p = def.pegs[m.peg];
        float top = on_peg[m.peg] ? on_peg[m.peg]->pitch_radius() : 30.f;
        world_label(p - fan::vec2(0, top + 56.f), std::string(m.name) + " needs " + turn_text(m.want_rpm), fan::color(1.f, 0.85f, 0.4f, 1.f));
        float r = machine_rpm(m);
        std::string now = jam ? "jammed" : r == 0 ? std::string("not turning") : "now " + turn_text(r);
        world_label(p - fan::vec2(0, top + 30.f), now, machine_right(m) ? fan::color(0.5f, 1.f, 0.6f, 1.f) : fan::color(1.f, 0.5f, 0.45f, 1.f));
      }
      for (auto& s : tray) {
        world_label(s.pos + fan::vec2(0, 50.f), std::to_string(s.teeth) + (s.left ? "  x" + std::to_string(s.left) : std::string("  none")),
          s.left ? fan::color(1, 1, 1, 0.95f) : fan::color(1, 1, 1, 0.35f), 22.f);
      }
      if (held && snap >= 0) {
        const char* what = fit == 0 ? "doesn't fit" : fit == 1 ? "fits, meshes nothing" : "meshes";
        world_label(def.pegs[snap] + fan::vec2(0, teeth_r(held) + 24.f), what, fan::color(1, 1, 1, 0.9f), 22.f);
      }
    }
  };

  // the current puzzle; switching levels rebuilds it
  struct game_t {
    fan::graphics::engine_t& engine;
    int level = 0;
    std::unique_ptr<puzzle_t> puzzle;

    game_t(fan::graphics::engine_t& e) : engine(e) { load(0); }

    void load(int i) {
      puzzle.reset();
      level = i;
      puzzle = std::make_unique<puzzle_t>(engine, PUZZLES[i], i);
    }

    void frame() {
      int want = level;
      bool restart = false;
      puzzle->frame(want, restart);
      if (want != level || restart) load(want);
    }
  };
}

int main() {
  fan::graphics::engine_t engine;
  gw::textures_t textures = gw::make_textures(engine);
  gw::g_textures = &textures;
  gw::sounds_t sfx = gw::make_sounds();
  gw::g_sfx = &sfx;
  gw::g_engine = &engine;
  {
    gw::game_t game(engine);
    engine.loop([&] { game.frame(); });
  }
  return 0;
}

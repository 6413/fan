// The live demo of the readme: a cart learns, while you watch, to swing two hanging rods up and keep them balanced.
// examples/graphics/2D/double_pendulum.cpp is the desktop's, with its network drawn too. The learning is the same code.
//   python3 web/build.py web/example/pendulum.cpp --release --fast --title="fan live demo" --out=build/pendulum
//     --fonts=Inter/Inter_18pt-Regular.ttf,Inter/Inter_18pt-Bold.ttf
#include <stddef.h>
#include <stdint.h>
#include <emscripten/html5.h>

import std;
import fan;

// sums in any order: several numbers at once, it learns three times as fast
#pragma clang fp reassociate(on) contract(fast)
#include "../../examples/graphics/2D/double_pendulum_brain.h"

namespace gui = fan::graphics::gui;

namespace {
  constexpr std::uint32_t grey = 0xffb8a298, blue = 0xffff9d4d, orange = 0xff4096ff, green = 0xff87d159, red = 0xff4d48e5;
  constexpr std::uint32_t faint(std::uint32_t color, std::uint32_t alpha) { return (color & 0xffffff) | alpha << 24; }

  // a cart shown in real time
  struct actor_t {
    dp::state_t now, before;
    float action = 0, held = 0; // held: seconds balanced so far

    void place(const dp::state_t& s) {
      now = before = s;
      action = held = 0;
    }
    void step(float push, dp::pull_t pull) {
      before = now;
      action = std::clamp(push, -1.f, 1.f);
      dp::simulate(now, action, pull);
      held = dp::balanced(now) ? held + dp::STEP : 0.f;
    }
    dp::state_t between(float f) const {
      dp::state_t s = now;
      s.x = std::lerp(before.x, now.x, f);
      s.a1 = std::lerp(before.a1, now.a1, f);
      s.a2 = std::lerp(before.a2, now.a2, f);
      return s;
    }
  };

  struct demo_t {
    dp::trainer_t brain{ dp::task_e::swing_up, std::random_device{}() };
    actor_t hero;
    std::vector<actor_t> tries{ 8 };
    std::mt19937 noise{ std::random_device{}() };
    std::deque<fan::vec2> trail; // in meters
    float left = 0, best = 0;
    bool pulling = false;
    // the settings, Esc
    bool settings = false, show_tries = true, show_trail = true;
    float speed = 1;
    float scale = 1; // pixels a meter
    float zoom = 1;  // around the rail's middle: the wheel, and the page's own zoom (Ctrl + wheel)
    float page_zoom = (float)emscripten_get_device_pixel_ratio();
    fan::vec2 rail = 0;

    demo_t() { place_all(); }

    void place_all() {
      hero.place(brain.start(false));
      for (auto& t : tries) t.place(brain.start(false));
      trail.clear();
    }

    static fan::vec2 joint(const dp::state_t& s) { return fan::vec2(s.x + std::sin(s.a1) * dp::LEN1, -std::cos(s.a1) * dp::LEN1); }
    static fan::vec2 tip(const dp::state_t& s) { return joint(s) + fan::vec2(std::sin(s.a2) * dp::LEN2, -std::cos(s.a2) * dp::LEN2); }
    fan::vec2 at(fan::vec2 meters) const { return rail + meters * scale; }

    void play(float dt, dp::pull_t pull) {
      std::normal_distribution<float> bell;
      for (left += dt; left >= dp::STEP; left -= dp::STEP) {
        hero.step(brain.decide(hero.now), pull);
        best = std::max(best, hero.held);
        if (dp::failed(hero.now, brain.task)) {
          hero.place(brain.start(false));
          trail.clear();
        }
        trail.push_back(tip(hero.now));
        if (trail.size() > 40) trail.pop_front();
        for (auto& t : tries) {
          t.step(brain.decide(t.now) + bell(noise) * std::exp(brain.log_std), {});
          if (dp::failed(t.now, brain.task) || t.held > 6.f) t.place(brain.start(false));
        }
      }
    }

    void draw_cart(gui::draw_list_t* list, const dp::state_t& s, bool shown) {
      fan::vec2 c = at(fan::vec2(s.x, 0)), m = at(joint(s)), t = at(tip(s));
      float width = scale * (shown ? 0.045f : 0.02f);
      if (shown) list->add_rect_filled(c - fan::vec2(0.19f, 0.09f) * scale, c + fan::vec2(0.19f, 0.09f) * scale, grey, scale * 0.03f);
      list->add_line(c, m, shown ? blue : faint(blue, 0x38), width);
      list->add_line(m, t, shown ? orange : faint(orange, 0x38), width);
      if (!shown) return;
      list->add_circle_filled(c, scale * 0.04f, 0xffffffff, 0);
      list->add_circle_filled(m, scale * 0.068f, blue, 0);
      list->add_circle_filled(t, scale * 0.08f, orange, 0);
      // how hard it pushes
      fan::vec2 low = c + fan::vec2(0, scale * 0.19f);
      list->add_line(low, low + fan::vec2(hero.action * scale * 0.5f, 0), green, scale * 0.035f);
    }

    void frame(fan::vec2 window, float dt) {
      auto& io = gui::get_io();
      float page_now = (float)emscripten_get_device_pixel_ratio();
      // a zoomed page has fewer units for the same window, the scene would stay as it is
      zoom *= page_now / std::exchange(page_zoom, page_now);
      if (!io.WantCaptureMouse) zoom *= std::pow(1.15f, std::clamp(io.MouseWheel, -3.f, 3.f));
      zoom = std::clamp(zoom, 0.25f, 8.f);
      scale = std::min(window.x / 5.6f, window.y / 3.6f) * zoom;
      rail = window * fan::vec2(0.5f, 0.54f);

      fan::vec2 mouse(io.MousePos);
      pulling = io.MouseDown[0] && (pulling || !io.WantCaptureMouse);
      dp::pull_t pull;
      if (pulling) {
        fan::vec2 d = (mouse - at(tip(hero.now))) / scale;
        pull = { std::clamp(d.x * 6.f, -4.f, 4.f), std::clamp(-d.y * 6.f, -4.f, 4.f) };
      }

      // most of each frame it practices, 64 carts at once
      auto begin = std::chrono::steady_clock::now();
      do { brain.work(); } while (std::chrono::steady_clock::now() - begin < std::chrono::duration<float>(dt * 0.65f));
      play(dt * speed, pull);

      auto* list = gui::get_background_draw_list();
      float reach = dp::RAIL + 0.2f;
      list->add_line(at(fan::vec2(-reach, 0)), at(fan::vec2(reach, 0)), faint(grey, 0x80), scale * 0.03f);
      for (float side : { -reach, reach }) {
        list->add_line(at(fan::vec2(side, -0.14f)), at(fan::vec2(side, 0.14f)), red, scale * 0.05f);
      }
      float part = left / dp::STEP;
      if (show_tries) for (auto& t : tries) draw_cart(list, t.between(part), false);
      for (std::size_t i = 1; show_trail && i < trail.size(); ++i) {
        list->add_line(at(trail[i - 1]), at(trail[i]), faint(orange, std::uint32_t(i * 160 / trail.size())), scale * 0.02f);
      }
      dp::state_t s = hero.between(part);
      if (pulling) list->add_line(at(tip(s)), mouse, 0x99ffffff, 2.f);
      draw_cart(list, s, true);

      {
        gui::font_scope_t big(std::clamp(window.y / 14.f, 24.f, 56.f));
        std::string say = hero.held > 0.5f ? std::format("Balanced for {:.1f} s", hero.held) : "Trying to swing up";
        fan::vec2 size = gui::calc_text_size(say);
        list->add_text(fan::vec2((window.x - size.x) * 0.5f, window.y - size.y * 1.8f), hero.held > 0.5f ? green : grey, say.c_str());
      }

      gui::set_next_window_pos(fan::vec2(12, 12), gui::cond_once);
      gui::begin("It learns while you watch", nullptr, gui::window_flags_always_auto_resize);
      gui::text("It starts out knowing nothing.");
      gui::text("The faint carts are its practice tries.");
      gui::separator();
      gui::text(std::format("Practiced: {:.1f} hours", brain.steps * dp::STEP / 3600.));
      gui::text(std::format("Longest balance: {:.1f} s", best));
      if (gui::button("Drop again")) place_all();
      gui::same_line();
      if (gui::button("Forget all")) {
        brain.reset(dp::task_e::swing_up, noise());
        best = 0;
        place_all();
      }
      gui::text_disabled("Hold the mouse to pull the tip, scroll to zoom");
      gui::text_disabled("Esc opens the settings");
      gui::end();
      if (gui::is_key_clicked(gui::key_t::key_escape, false)) settings = !settings;
      if (settings) draw_settings(window);
    }

    void draw_settings(fan::vec2 window) {
      gui::set_next_window_pos(window * 0.5f, gui::cond_always, fan::vec2(0.5f, 0.5f));
      gui::begin("Settings", &settings, gui::window_flags_always_auto_resize | gui::window_flags_no_collapse);
      gui::text("Text size");
      gui::same_line();
      if (gui::button("Smaller")) gui::set_font_scale(gui::get_font_scale() - 0.15f);
      gui::same_line();
      if (gui::button("Larger")) gui::set_font_scale(gui::get_font_scale() + 0.15f);
      gui::slider("Speed", &speed, 0.1f, 2.f);
      gui::checkbox("Practice tries", &show_tries);
      gui::checkbox("Trail of the tip", &show_trail);
      if (gui::button("Reset zoom")) zoom = 1;
      gui::same_line();
      if (gui::button("Close")) settings = false;
      gui::end();
    }
  };
}

int main() {
  // small text in a page: a plain font, and grey letter edges as the browser's own text has
  gui::set_font_path(gui::font::regular, "fonts/Inter/Inter_18pt-Regular.ttf");
  gui::set_font_path(gui::font::bold, "fonts/Inter/Inter_18pt-Bold.ttf");
  gui::set_font_subpixel(false);
  fan::graphics::engine_t engine;
  engine.get_clear_color() = fan::color::from_rgb(0x12161f);
  demo_t demo;
  engine.loop([&] {
    demo.frame(engine.viewport_get_size(), std::clamp((float)engine.get_delta_time(), 0.f, 1.f / 30.f));
  });
}

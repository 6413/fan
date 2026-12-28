// The live demo of the readme: a cart learns, while you watch, to swing two hanging rods up and keep them balanced.
// examples/graphics/2D/double_pendulum.cpp is the desktop's, with its network drawn too. The learning is the same code.
// The settings (Esc) are fan's own, as in every program.
//   python3 web/build.py web/example/pendulum.cpp --engine --static --release --fast --title="fan live demo" --out=build/pendulum
//     --fonts=Inter/Inter_18pt-Regular.ttf,Inter/Inter_18pt-Bold.ttf --data=icons@/data/icons
#include <stddef.h>
#include <stdint.h>

import std;
import fan;

// sums in any order: several numbers at once, it learns three times as fast
#pragma clang fp reassociate(on) contract(fast)
#include "../../examples/graphics/2D/double_pendulum_brain.h"

namespace gui = fan::graphics::gui;

namespace {
  // as they look on screen, 0xrrggbb
  constexpr std::uint32_t grey = 0x98a2b8, blue = 0x4d9dff, orange = 0xff9640, green = 0x59d187, red = 0xe5484d;
  std::uint32_t ink(std::uint32_t color, float alpha = 1) { return gui::pack_color(gui::screen_color(color, alpha)); }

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
    std::vector<actor_t> tries{ 5 };
    std::mt19937 noise{ std::random_device{}() };
    std::deque<fan::vec2> trail; // in meters
    float left = 0, best = 0;
    bool pulling = false;
    bool want_forget = false;
    float scale = 1; // pixels a meter
    float zoom = 1;  // around the rail's middle, the wheel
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
      if (shown) list->add_rect_filled(c - fan::vec2(0.19f, 0.09f) * scale, c + fan::vec2(0.19f, 0.09f) * scale, ink(grey), scale * 0.03f);
      list->add_line(c, m, ink(blue, shown ? 1.f : 0.12f), width);
      list->add_line(m, t, ink(orange, shown ? 1.f : 0.12f), width);
      if (!shown) return;
      list->add_circle_filled(c, scale * 0.04f, 0xffffffff, 0);
      list->add_circle_filled(m, scale * 0.068f, ink(blue), 0);
      list->add_circle_filled(t, scale * 0.08f, ink(orange), 0);
      // how hard it pushes
      fan::vec2 low = c + fan::vec2(0, scale * 0.19f);
      list->add_line(low, low + fan::vec2(hero.action * scale * 0.5f, 0), ink(green), scale * 0.035f);
    }

    void frame(fan::vec2 window, float dt) {
      auto& io = gui::get_io();
      bool world = !gui::want_io() && !gui::is_any_popup_open();
      if (world) zoom = std::clamp(zoom * std::pow(1.15f, std::clamp(io.MouseWheel, -3.f, 3.f)), 0.25f, 8.f);
      scale = std::min(window.x / 5.6f, window.y / 3.6f) * zoom;
      rail = window * fan::vec2(0.5f, 0.54f);

      fan::vec2 mouse(io.MousePos);
      pulling = io.MouseDown[0] && (pulling || world);
      dp::pull_t pull;
      if (pulling) {
        fan::vec2 d = (mouse - at(tip(hero.now))) / scale;
        pull = { std::clamp(d.x * 6.f, -4.f, 4.f), std::clamp(-d.y * 6.f, -4.f, 4.f) };
      }

      // most of each frame it practices, 64 carts at once
      auto begin = std::chrono::steady_clock::now();
      do { brain.work(); } while (std::chrono::steady_clock::now() - begin < std::chrono::duration<float>(dt * 0.65f));
      play(dt, pull);

      auto* list = gui::get_background_draw_list();
      float reach = dp::RAIL + 0.2f;
      list->add_line(at(fan::vec2(-reach, 0)), at(fan::vec2(reach, 0)), ink(grey, 0.25f), scale * 0.03f);
      for (float side : { -reach, reach }) {
        list->add_line(at(fan::vec2(side, -0.14f)), at(fan::vec2(side, 0.14f)), ink(red), scale * 0.05f);
      }
      float part = left / dp::STEP;
      for (auto& t : tries) draw_cart(list, t.between(part), false);
      for (std::size_t i = 1; i < trail.size(); ++i) {
        list->add_line(at(trail[i - 1]), at(trail[i]), ink(orange, 0.5f * i / trail.size()), scale * 0.02f);
      }
      dp::state_t s = hero.between(part);
      if (pulling) list->add_line(at(tip(s)), mouse, ink(0xffffff, 0.35f), 2.f);
      draw_cart(list, s, true);

      {
        gui::font_scope_t big(std::clamp(window.y / 14.f, 24.f, 56.f));
        std::string say = hero.held > 0.5f ? std::format("Balanced: {:.1f} s", hero.held) : "Swinging up";
        fan::vec2 size = gui::calc_text_size(say);
        list->add_text(fan::vec2((window.x - size.x) * 0.5f, window.y - size.y * 1.8f), ink(hero.held > 0.5f ? green : grey), say.c_str());
      }

      panel();
    }

    static void value(const char* name, const std::string& text) {
      gui::text_disabled(name);
      gui::same_line(gui::get_font_size() * 9.f);
      gui::text(text);
    }
    static void hint(const char* keys, const char* what) {
      const float font = gui::get_font_size(), top = gui::get_cursor_pos_y();
      gui::key_caps(keys);
      // in one column, as high as the word on the key
      gui::same_line(font * 5.f);
      gui::set_cursor_pos_y(top + std::round((std::round(font * 1.5f) - 2.f - gui::calc_text_size(what).y) * 0.5f));
      gui::text_disabled(what);
    }
    std::string practiced() const { return std::format("{:.1f} hours", brain.steps * dp::STEP / 3600.); }

    void panel() {
      const float font = gui::get_font_size();
      gui::set_next_window_pos(fan::vec2(font, font), gui::cond_once);
      gui::begin("##panel", nullptr, gui::window_flags_always_auto_resize | gui::window_flags_no_title_bar);
      gui::title("Double pendulum", 1.3f);
      gui::text_disabled("Reinforcement learning, trained live in the browser");
      gui::spacing();
      value("Training time", practiced());
      value("Longest balance", std::format("{:.1f} s", best));
      gui::spacing();
      fan::vec2 half((gui::get_content_region_avail().x - gui::get_style().ItemSpacing.x) * 0.5f, 0);
      if (gui::primary_button("Restart", half)) place_all();
      gui::same_line();
      if (gui::button("Reset training", half)) want_forget = true;
      gui::spacing();
      hint("Mouse", "pull the pendulum");
      hint("Wheel", "zoom");
      hint("Esc", "settings");

      if (std::exchange(want_forget, false)) gui::open_dialog("forget");
      if (gui::begin_dialog("forget", gui::icon_e::trash, "Reset training?",
        std::format("All progress will be lost ({} of training).", practiced()), true)) {
        auto answer = gui::dialog_buttons("Reset", "Cancel", true, true);
        if (answer == gui::dialog_answer_e::yes) {
          brain.reset(dp::task_e::swing_up, noise());
          best = 0;
          place_all();
        }
        if (answer != gui::dialog_answer_e::none) gui::close_current_popup();
        gui::end_dialog();
      }
      gui::end();
    }
  };
}

int main() {
  // small text in a page: a plain font, and at first grey letter edges as the browser's own text has
  gui::set_font_path(gui::font::regular, "fonts/Inter/Inter_18pt-Regular.ttf");
  gui::set_font_path(gui::font::bold, "fonts/Inter/Inter_18pt-Bold.ttf");
  bool first_visit = !std::filesystem::exists("fan_settings.json");
  fan::graphics::engine_t engine;
  if (first_visit) {
    static_cast<gui::settings_menu_t*>(engine.get_settings_menu())->config.interface_.font_subpixel = false;
    gui::set_font_subpixel(false);
  }
  engine.set_clear_color(gui::screen_color(0x12161f));
  demo_t demo;
  engine.loop([&] {
    demo.frame(engine.window.get_size(), std::clamp((float)engine.get_delta_time(), 0.f, 1.f / 30.f));
  });
}

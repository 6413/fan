// Five rods on a cart swing up from hanging and stay standing. Pull any rod or cart with the mouse: they get up again.
// "Learned" is driven by networks that learned by copying, "Calculated" by the swing-ups they copied.
// The physics and the drivers are in five_rods.h. What they load was made with five_rods_train.cpp.
#include <fan/utils/utility.h>
#include <coroutine>   // for the test, has to come before import std

import std;
import fan;

#include <fan/test/test.h>
#include "five_rods.h"

namespace rods {
  namespace gui = fan::graphics::gui;

  constexpr std::uint32_t GREY = 0x98a2b8, GREEN = 0x59d187, RED = 0xe5484d, CARD = 0x171b24, WHITE = 0xffffff;
  constexpr std::uint32_t ROD[R] = { 0x4d9dff, 0xff9640, 0xc77dff, 0x59d187, 0xffd43b };
  std::uint32_t ink(std::uint32_t color, float alpha = 1) { return gui::pack_color(gui::screen_color(color, alpha)); }

  // the folder five_rods next to this file, started from the fan folder, or next to the program
  std::string data_path(const std::string& name) {
    const std::string near_program = "five_rods/" + name;
    return std::filesystem::exists(near_program) ? near_program : "examples/graphics/2D/" + near_program;
  }

  struct cart_t {
    state_t now, before;
    calculated_t calculated;
    learned_t learned;
    bool use_learned = true, ready = false;
    float action = 0, held = 0;                  // held: seconds balanced so far
    int joint = -1;                              // the one the mouse holds
    fan::vec2 mouse;                             // meters from the middle of the rail, y up

    void load(int number) {
      ready = learned.length = 0;
      ready = calculated.plan.load(data_path(std::format("plan_{}.bin", number)))
        && load_network(data_path("calm.bin"), learned.calm, OBS)
        && load_network(data_path(std::format("swing_{}.bin", number)), learned.swing, SWING_INPUTS, &learned.length);
    }

    void place() {
      now = {};
      now.x = fan::random::value(-0.8f, 0.8f);
      for (float& a : now.a) a = PI + fan::random::value(-0.1f, 0.1f);
      before = now;
      calculated.stage = learned.stage = {};
      action = held = 0;
      joint = -1;
    }

    static fan::vec2 joint_position(const state_t& s, int which) {
      fan::vec2 p(s.x, 0);
      for (int i = 0; which < R && i <= which; ++i) p += fan::vec2(std::sin(s.a[i]), std::cos(s.a[i])) * LEN;
      return p;
    }
    // a soft spring from the joint to the mouse
    hand_t hand() const {
      if (joint < 0) return {};
      fan::vec2 speed(now.v, 0);
      for (int i = 0; joint < R && i <= joint; ++i) speed += fan::vec2(std::cos(now.a[i]), -std::sin(now.a[i])) * (LEN * now.w[i]);
      const fan::vec2 f = (mouse - joint_position(now, joint)) * 30.f - speed * 0.8f;
      return { joint, std::clamp(f.x, -12.f, 12.f), std::clamp(f.y, -12.f, 12.f) };
    }
    void grab_nearest() {
      float nearest = std::numeric_limits<float>::max();
      for (int i = 0; i <= R; ++i) {
        const float far = (joint_position(now, i) - mouse).length();
        if (far < nearest) { nearest = far; joint = i; }
      }
    }

    void advance() {
      action = std::clamp(use_learned ? learned.decide(now) : calculated.decide(now), -1.f, 1.f);
      before = now;
      step(now, action, hand());
      held = balanced(now) ? held + STEP : 0.f;
    }

    state_t between(float f) const {
      state_t s = now;
      s.x = std::lerp(before.x, now.x, f);
      for (int i = 0; i < R; ++i) s.a[i] = std::lerp(before.a[i], now.a[i], f);
      return s;
    }

    std::string status() const {
      if (!ready) return "Its files in five_rods are missing";
      if (held > 0.3f) return std::format("Balanced: {:.1f} s", held);
      return (use_learned ? learned.stage : calculated.stage).swinging ? "Swinging up" : "Calming down";
    }
  };

  struct demo_t {
    std::array<cart_t, 4> carts;
    fan::time::fixed_step_t clock{ STEP };
    int driver = 0;                              // 0 learned, 1 calculated
    bool was_down = false;                       // the mouse button in the last frame

    demo_t() {
      for (std::size_t i = 0; i < carts.size(); ++i) carts[i].load(int(i) + 1);
      restart();
    }

    void restart() {
      for (auto& c : carts) { c.use_learned = driver == 0; c.place(); }
      clock.reset();
    }

    void play(float dt) {
      for (int n = clock.advance(dt); n > 0; --n) {
        for (auto& c : carts) if (c.ready) c.advance();
      }
    }

    void draw(cart_t& c, int number, fan::vec2 from, fan::vec2 size) {
      auto* list = gui::get_window_draw_list();
      auto& io = gui::get_io();
      const float font = gui::get_font_size(), head = font * 2.f;
      list->add_rect_filled(from, from + size, ink(CARD), font * 0.4f);
      list->add_text(from + fan::vec2(font * 0.7f, font * 0.5f), ink(WHITE), std::format("Cart {}", number).c_str());
      list->add_text(from + fan::vec2(font * 4.5f, font * 0.5f), ink(c.held > 0.3f ? GREEN : GREY), c.status().c_str());
      if (!c.ready) return;

      const float reach = RAIL + 0.2f, rods_reach = R * LEN + 0.1f;
      const float scale = std::min(size.x / (2.f * reach + 0.4f), (size.y - head) / (2.f * rods_reach));
      const fan::vec2 middle = from + fan::vec2(size.x * 0.5f, head + (size.y - head) * 0.5f);
      auto at = [&](fan::vec2 p) { return middle + fan::vec2(p.x, -p.y) * scale; };

      const fan::vec2 mouse(io.MousePos);
      c.mouse = fan::vec2(mouse.x - middle.x, middle.y - mouse.y) / scale;
      const bool inside = mouse.x >= from.x && mouse.y >= from.y && mouse.x < from.x + size.x && mouse.y < from.y + size.y;
      if (!io.MouseDown[0]) c.joint = -1;
      else if (!was_down && inside && !gui::is_any_popup_open()) c.grab_nearest();

      const state_t s = c.between(float(clock.accumulated / clock.step));
      list->add_line(at({ -reach, 0 }), at({ reach, 0 }), ink(GREY, 0.25f), scale * 0.03f);
      for (float side : { -reach, reach }) list->add_line(at({ side, 0.14f }), at({ side, -0.14f }), ink(RED), scale * 0.05f);
      list->add_rect_filled(at({ s.x - 0.19f, 0.09f }), at({ s.x + 0.19f, -0.09f }), ink(GREY), scale * 0.03f);
      // how hard the cart is pushed
      list->add_line(at({ s.x, -0.19f }), at({ s.x + c.action * 0.5f, -0.19f }), ink(GREEN), scale * 0.035f);
      fan::vec2 joint(s.x, 0);
      for (int i = 0; i < R; ++i) {
        const fan::vec2 end = cart_t::joint_position(s, i);
        list->add_line(at(joint), at(end), ink(ROD[i]), scale * 0.045f);
        list->add_circle_filled(at(end), scale * 0.06f, ink(ROD[i]), 0);
        joint = end;
      }
      if (c.joint >= 0) list->add_line(at(cart_t::joint_position(s, c.joint)), mouse, ink(WHITE, 0.5f), 2.f);
    }

    void frame(float dt) {
      play(dt);
      if (auto window = gui::fullscreen_window("##five_rods")) {
        const float font = gui::get_font_size();
        gui::title("Five rods", 1.5f);
        gui::text_disabled("Pull any rod or cart with the mouse.");
        gui::spacing();
        const char* drivers[] = { "Learned", "Calculated" };
        gui::set_next_item_width(font * 18.f);
        if (const int clicked = gui::segmented("##driver", drivers, 2, driver); clicked >= 0) {
          driver = clicked;
          restart();
        }
        if (gui::button("Start again")) restart();
        gui::spacing();
        const fan::vec2 from = gui::get_cursor_screen_pos(), room = gui::get_content_region_avail();
        const int columns = 2, rows = int(carts.size()) / columns;
        const float gap = font * 0.6f;
        const fan::vec2 size((room.x - gap * (columns - 1)) / columns, (room.y - gap * (rows - 1)) / rows);
        for (int i = 0; i < int(carts.size()); ++i) {
          draw(carts[i], i + 1, from + fan::vec2((size.x + gap) * (i % columns), (size.y + gap) * (i / columns)), size);
        }
        was_down = gui::get_io().MouseDown[0];
      }
    }

    int standing(float seconds) const {
      return int(std::count_if(carts.begin(), carts.end(), [&](const cart_t& c) { return c.held > seconds; }));
    }
  };

  demo_t* g_demo = nullptr;                      // for the tests below
}

int main() {
  fan::graphics::engine_t engine;
  engine.set_window_name("Five rods");
  engine.set_clear_color(fan::graphics::gui::screen_color(0x12161f));
  rods::demo_t demo;
  rods::g_demo = &demo;
  engine.loop([&] { demo.frame(std::clamp(float(engine.get_delta_time()), 0.f, 0.1f)); });
  return 0;
}

FAN_TEST_CASE("learned carts stand up and get up again") {
  auto& demo = *rods::g_demo;
  for (auto& c : demo.carts) t.require(c.ready, "files are missing");
  co_await t.until([&] { return demo.standing(3.f) == 4; }, 60 * 60);
  co_await t.screenshot("learned_standing");
  co_await t.hold_mouse(fan::vec2(0.35f, 0.45f), 60);
  t.check(demo.carts[0].held == 0, "the mouse pulls the first cart over");
  t.check(demo.standing(3.f) == 3, "and only that one");
  co_await t.screenshot("learned_pulled");
  co_await t.until([&] { return demo.standing(3.f) == 4; }, 60 * 60);
}

FAN_TEST_CASE("calculated carts stand up") {
  auto& demo = *rods::g_demo;
  demo.driver = 1;
  demo.restart();
  co_await t.until([&] { return demo.standing(3.f) == 4; }, 60 * 60);
  co_await t.screenshot("calculated_standing");
}

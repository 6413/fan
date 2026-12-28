// The same panel twice: with fan's own small gui (own_gui.h) and with ImGui, both changing the same values.
// Make the window narrow like a phone to see both adapt. Ctrl + / - changes the text size of both.
#include <fan/utils/utility.h>
#include <coroutine>   // for the test, has to come before import std
#include "own_gui_font.h"

import std;
import fan;

#include <fan/test/test.h>
#include "own_gui.h"

namespace gui = fan::graphics::gui;

fan::graphics::engine_t* g_engine = nullptr;

struct demo_t {
  own_gui::ui_t ui;
  bool learning = true, show_tries = true;
  int effort = 25, drops = 0;
  double practiced = 0, best = 0;
  bool show_imgui = true;
  float own_ms = 0, imgui_ms = 0;                // smoothed, what the calls of each take
  int bench_own = -1, bench_imgui = -1;          // copies while measuring, -1: the normal demo
  double bench_ms = 0;                           // the calls of all frames since it was set to 0
  bool was_narrow = false, went_down = false;
  fan::vec3 placed_for = 0;                      // window and text size the panels were placed for

  void forget() { practiced = best = 0; }

  std::string speed() const { return learning ? std::format("{}x real time", effort * 40) : "paused"; }

  static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void speed_panel() {
    ui.window("Speed", [&] {
      ui.value("Own gui", std::format("{:.3f} ms", own_ms));
      ui.value("ImGui panel", show_imgui ? std::format("{:.3f} ms", imgui_ms) : "off");
      ui.value("Pieces drawn", std::format("{}", ui.drawn().first));
      ui.value("Changed", std::format("{}", ui.drawn().second));
      ui.toggle("Show the ImGui panel", show_imgui);
    });
  }

  void own_panel() {
    ui.window("Own gui", [&] {
      ui.value("Practiced", std::format("{:.1f} hours", practiced));
      ui.value("Attempts", std::format("{}", int(practiced * 700) + drops));
      ui.value("Learning speed", speed());
      ui.value("Longest balance", std::format("{:.1f} s", best));
      ui.toggle("Keep learning", learning);
      ui.toggle("Show practice tries", show_tries);
      if (learning) ui.slider("effort", effort, 5, 85, "{}%");
      ui.row({}, [&] {
        if (ui.button("Drop it again")) ++drops;
        if (ui.button("Forget everything")) forget();
      });
      ui.hint("Hold the mouse to pull the tip");
    });
  }

  void imgui_panel(fan::vec2 pos, bool place, const char* name = "ImGui") {
    if (place) gui::set_next_window_pos(pos, gui::cond_always);
    gui::begin(name, nullptr, gui::window_flags_always_auto_resize);
    auto row = [](const char* name, const std::string& value) {
      gui::text_disabled(name);
      gui::same_line(gui::get_font_size() * 9.f);
      gui::text(value);
    };
    row("Practiced", std::format("{:.1f} hours", practiced));
    row("Attempts", std::format("{}", int(practiced * 700) + drops));
    row("Learning speed", speed());
    row("Longest balance", std::format("{:.1f} s", best));
    gui::checkbox("Keep learning", &learning);
    gui::checkbox("Show practice tries", &show_tries);
    if (learning) {
      gui::set_next_item_width(gui::get_font_size() * 11.f);
      const int least = 5, most = 85;
      gui::slider_scalar("effort", gui::get_imgui_data_type<int>(), &effort, &least, &most, "%d%%");
    }
    if (gui::button("Drop it again")) ++drops;
    gui::same_line();
    if (gui::button("Forget everything")) forget();
    gui::text_disabled("Hold the mouse to pull the tip");
    gui::end();
  }

  // copies of the panel in a grid that fits a window of 1600 * 900
  void bench_frame(float dt) {
    if (learning) practiced += dt * effort * 0.01;
    float text_size = gui::get_font_size();
    if (bench_own == 0 && ui.drawn().first) ui.frame({}, [] {});   // nothing of it stays on screen
    double began = now_ms();
    if (bench_own > 0) {
      ui.frame({ .width = fan::window::get_size().x, .text_size = text_size, .dt = dt }, [&] {
        for (int done = 0; done < bench_own; done += 6) ui.row({ .equal = true }, [&] {
          for (int i = 0; i < 6; ++i) ui.column({}, [&] { if (done + i < bench_own) own_panel(); });
        });
      });
    }
    for (int i = 0; i < bench_imgui; ++i) {
      imgui_panel(fan::vec2(i % 6 * 265.f, i / 6 * 290.f), true, bench_names[i].c_str());
    }
    bench_ms += now_ms() - began;
  }
  std::array<std::string, 18> bench_names = [] {
    std::array<std::string, 18> names;
    for (int i = 0; i < 18; ++i) names[i] = std::format("ImGui##{}", i);
    return names;
  }();

  void frame(float dt) {
    if (bench_own >= 0) return bench_frame(dt);
    if (learning) {
      practiced += dt * effort * 0.01;
      best = std::min(practiced * 4., 60.);
    }
    float text_size = gui::get_font_size();
    fan::vec2 window = fan::window::get_size();
    float margin = window.x < text_size * 18.f ? text_size / 3.f : text_size;    // a phone has no room to spare
    float width = std::min(text_size * 16.f, window.x - margin * 2.f);
    bool narrow = window.x < width * 2.f + margin * 3.f;

    // both can be dragged, a new window or text size puts them back
    fan::vec3 place_for(window, text_size);
    bool place = place_for != placed_for;
    placed_for = place_for;
    if (place) ui.moved = 0;

    // in the browser a finger's tap goes down and up within one frame: only the callback in main sees it
    bool down = fan::window::is_mouse_down() || fan::window::is_mouse_clicked();
    bool tap = std::exchange(went_down, false) && !down;
    own_gui::pointer_t pointer{ .pos = fan::window::get_mouse_position(), .down = down, .tap = tap, .blocked = gui::want_io() };
    using fan::window::is_key_clicked;
    bool shift = fan::window::is_key_down(fan::key_left_shift), tab = is_key_clicked(fan::key_tab);
    own_gui::keys_t keys{ .next = tab && !shift, .previous = tab && shift, .press = is_key_clicked(fan::key_enter),
      .less = is_key_clicked(fan::key_left), .more = is_key_clicked(fan::key_right) };

    double began = now_ms();
    ui.frame({ .pos = margin, .width = width, .text_size = text_size, .pointer = pointer, .dt = dt, .drag_inside = window,
      .wheel = float(g_engine->window.take_wheel()), .keys = keys }, [&] { own_panel(); speed_panel(); });
    double middle = now_ms();
    if (narrow != was_narrow) show_imgui = !narrow;   // no room beside: it can be switched on, over the own one
    was_narrow = narrow;
    if (show_imgui) imgui_panel(narrow ? fan::vec2(margin * 0.5f, window.y * 0.5f) : fan::vec2(margin * 2.f + ui.size.x, margin), place || narrow);
    own_ms = fan::math::lerp(own_ms, float(middle - began), 0.02f);
    imgui_ms = fan::math::lerp(imgui_ms, float(now_ms() - middle), 0.02f);
  }
};

demo_t* g_demo = nullptr;                        // for the tests below

int main() {
  fan::graphics::engine_t engine;
  engine.get_clear_color() = own_gui::look(0x12161f);
  demo_t demo;
  g_engine = &engine;
  g_demo = &demo;
  auto on_click = engine.window.on_mouse_click(fan::mouse_left, [&](const auto&) { demo.went_down = true; });
  engine.loop([&] { demo.frame(std::clamp(float(engine.get_delta_time()), 0.f, 0.05f)); });
  return 0;
}

FAN_TEST_CASE("own gui works") {
  auto& d = *g_demo;
  auto at = [&](const char* label, float along = 0.5f) { return d.ui.find(label, along) / fan::window::get_size(); };
  co_await t.frames(40);
  co_await t.screenshot("wide");
  co_await t.look();
  // both panels, one pixel after the other: the same places and colours. By brightness: ImGui's letters have coloured edges
  {
    fan::vec2 window = fan::window::get_size(), own(24, 24), other(24 * 2 + d.ui.size.x, 24);
    int all = 0, unlike = 0, below_title = 38;
    for (int y = below_title; y < 402; ++y) for (int x = 0; x < int(d.ui.size.x); ++x) {
      auto a = t.pixel((own + fan::vec2(x, y) + 0.5f) / window), b = t.pixel((other + fan::vec2(x, y) + 0.5f) / window);
      ++all;
      unlike += std::abs(a.r + a.g + a.b - b.r - b.g - b.b) / 3.f > 0.25f;
    }
    std::printf("  pixels clearly unlike ImGui's: %.2f %%\n", 100. * unlike / all);
    t.check(unlike < all / 50, "looks like the ImGui panel");
  }

  co_await t.click(at("Drop it again"));
  co_await t.frames(2);
  t.check(d.drops == 1, "the button was pressed once");
  t.mouse_move(at("Drop it again"));
  co_await t.frames(2);
  t.key_down(fan::mouse_left);                   // a finger's tap, both within one frame
  t.key_up(fan::mouse_left);
  co_await t.frames(20);
  t.check(d.drops == 2, "a tap within one frame presses once");
  co_await t.click(at("Show practice tries"));
  co_await t.frames(2);
  t.check(!d.show_tries, "the switch turned off");
  co_await t.hold_mouse(at("effort", 0.8f), 5);
  co_await t.frames(2);
  t.check(d.effort > 60 && d.effort < 76, "the slider follows the pointer");

  float tall = d.ui.size.y;
  co_await t.click(at("Keep learning"));
  co_await t.frames(4);
  t.check(!d.learning && d.ui.size.y < tall, "the panel is getting shorter");
  float moving = d.ui.find("Drop it again").y;
  co_await t.screenshot("moving");
  co_await t.frames(40);
  t.check(d.ui.find("Drop it again").y < moving - 1.f, "the buttons slide up, they don't jump");
  co_await t.click(at("Keep learning"));

  fan::vec2 title(100, 40), effort_at = d.ui.find("effort", 0.5f);
  int effort = d.effort;
  t.mouse_move(title / fan::window::get_size());
  co_await t.frames(2);
  t.key_down(fan::mouse_left);
  co_await t.frames(2);
  t.mouse_move((title + fan::vec2(100, 0)) / fan::window::get_size());
  co_await t.frames(2);
  t.key_up(fan::mouse_left);
  co_await t.frames(2);
  t.check((d.ui.moved - fan::vec2(100, 0)).length() < 2.f, "the panel was dragged");
  co_await t.hold_mouse(at("effort", 0.3f), 5);
  co_await t.frames(2);
  t.check(d.effort != effort && (d.ui.find("effort") - effort_at - fan::vec2(100, 0)).length() < 2.f, "the slider doesn't drag the panel");
  co_await t.screenshot("dragged");

  effort = d.effort;
  float knob_at = d.ui.find("effort").y;
  for (int i = 0; i < 3; ++i) co_await t.press(fan::key_tab);
  co_await t.screenshot("keyboard");
  co_await t.press(fan::key_right);
  co_await t.frames(2);
  t.check(d.effort > effort, "the arrow key turns the slider");
  co_await t.press(fan::key_tab);
  int drops = d.drops;
  co_await t.press(fan::key_enter);
  co_await t.frames(2);
  t.check(d.drops == drops + 1, "Enter presses the button");

  g_engine->window.set_size(fan::vec2i(400, 850));
  co_await t.frames(40);
  co_await t.screenshot("phone");
  g_engine->window.set_size(fan::vec2i(400, 500));   // too low for both panels
  co_await t.frames(40);
  knob_at = d.ui.find("effort").y;
  t.mouse_move(at("effort"));
  co_await t.scroll(-3);
  co_await t.frames(3);
  t.check(d.ui.find("effort").y < knob_at - 20.f, "the wheel scrolls");
  co_await t.screenshot("scrolled");
  g_engine->window.set_size(fan::vec2i(250, 850));
  co_await t.frames(40);
  co_await t.screenshot("very_narrow");
}

// what a frame costs with copies of the panel, the engine's own share is the first line
FAN_TEST_CASE("speed") {
  auto& d = *g_demo;
  g_engine->set_vsync(false);
  gui::set_font_scale(0.5f);
  struct { const char* name; int own, imgui; bool moving; } runs[] = {
    { "nothing", 0, 0, true }, { "own 1", 1, 0, true }, { "imgui 1", 0, 1, true }, { "own 18", 18, 0, true }, { "imgui 18", 0, 18, true },
    { "own 18 still", 18, 0, false }, { "imgui 18 still", 0, 18, false }, { "nothing again", 0, 0, true },
  };
  for (auto& r : runs) {
    d.bench_own = r.own;
    d.bench_imgui = r.imgui;
    d.learning = true;
    co_await t.frames(30);
    d.learning = r.moving;
    co_await t.frames(90);
    if (r.own == 18 && r.moving) co_await t.screenshot("bench_own");
    if (r.imgui == 18 && r.moving) co_await t.screenshot("bench_imgui");
    std::vector<double> frames;
    d.bench_ms = 0;
    double before = demo_t::now_ms();
    for (int i = 0; i < 1000; ++i) {
      co_await t.frames(1);
      double now = demo_t::now_ms();
      frames.push_back(now - before);
      before = now;
    }
    std::ranges::sort(frames);
    std::printf("  %-16s calls %.4f ms, whole frame median %.4f ms, pieces %d changed %d\n", r.name, d.bench_ms / 1000, frames[500],
      d.ui.drawn().first, d.ui.drawn().second);
  }
}

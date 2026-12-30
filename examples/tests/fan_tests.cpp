// fan's own tests, and how a program is tested with fan. Build with FAN_TEST, run from a folder with fan's shaders:
//   fan_tests_test.exe --test
#include <coroutine>
import std;
import fan;

#include <fan/test/test.h>

using namespace fan::graphics;

// a very small game
struct game_t {
  void update(f32_t dt) {
    if (fan::window::is_key_down(fan::key_d)) { x += 200.f * dt; }
    if (fan::window::is_key_clicked(fan::key_e)) { shop = !shop; }
    if (!shop) {
      return;
    }
    gui::begin("Shop");
    if (gui::button("Buy fuel")) { ++fuel; }
    gui::input_text("name", &name);
    gui::end();
  }
  f32_t x = 0;
  int fuel = 0;
  bool shop = false;
  std::string name;
} game;

// moved through with a gamepad
struct pad_menu_t {
  bool shown = false, music = false;
  int played = 0, quit = 0, other = 0, volume = 50;

  void draw() {
    gui::set_gamepad_navigation(shown);
    if (!shown) { return; }
    gui::set_next_window_pos(fan::vec2(40, 40));
    gui::begin("Pad menu", nullptr, gui::window_flags_always_auto_resize);
    if (gui::button("Play")) { ++played; }
    gui::checkbox("Music", &music);
    gui::slider("Volume", &volume, 0, 100);
    if (gui::button("Quit")) { ++quit; }
    gui::end();
    gui::set_next_window_pos(fan::vec2(40, 400));
    gui::begin("Pad other", nullptr, gui::window_flags_always_auto_resize);
    if (gui::button("Other")) { ++other; }
    gui::end();
  }
} pad_menu;

// large text in a button of a fixed size
bool small_button = false;
void draw_small_button() {
  if (!small_button) { return; }
  gui::set_next_window_pos(fan::vec2(100, 100));
  gui::set_next_window_size(fan::vec2(300, 300));
  gui::begin("Small button");
  gui::set_cursor_pos(fan::vec2(100, 150));
  gui::button("8", fan::vec2(60, 60), 24.f);
  gui::end();
}

// keys in rows
struct key_grid_t {
  bool shown = false;
  std::string clicked;
  std::vector<f32_t> ends; // where the grid ended in each frame

  void draw() {
    if (!shown) { return; }
    gui::set_next_window_pos(fan::vec2(100, 100));
    gui::begin("Keys", nullptr, gui::window_flags_always_auto_resize);
    if (auto key = gui::button_grid({"k1", "k2", "k3", "k4", "k5", "k6"}, 2, fan::vec2(60, 60), 24.f)) { clicked += *key; }
    ends.push_back(gui::get_cursor_pos().y);
    gui::end();
  }
} key_grid;

// one window with four graphs
struct graphs_t {
  static constexpr int count = 200;
  std::vector<f32_t> xs, waves[3], bars = { 3, 7, 4, 9, 6, 2, 8, 5 };
  bool shown = false, hovered = false;
  fan::vec2 pos[4], size[4], mouse, left_top, right_bottom;   // the first graph's mouse and corners in its own numbers

  graphs_t() {
    for (int i = 0; i < count; ++i) {
      xs.push_back(i * 0.05f);
      for (int k = 0; k < 3; ++k) { waves[k].push_back(std::sin(xs[i] * (1 + k * 0.5f)) * (3 - k)); }
    }
  }
  void draw() {
    if (!shown) {
      return;
    }
    namespace plot = gui::plot;
    fan::vec2 window = fan::window::get_size(), each = (window - fan::vec2(80, 110)) / 2.f;
    gui::set_next_window_pos(0.f);
    gui::set_next_window_size(window);
    gui::begin("Graphs", nullptr, gui::window_flags_no_resize);
    int n = 0;
    auto graph = [&](const char* title, int flags, auto&& inside) {
      if (n % 2) { gui::same_line(); }
      if (plot::begin_plot(title, each, flags)) {
        inside();
        pos[n] = plot::get_plot_pos();
        size[n] = plot::get_plot_size();
        plot::end_plot();
      }
      ++n;
    };
    graph("Waves", 0, [&] {
      plot::setup_axes("seconds", "height");
      plot::plot_line("slow", xs, waves[0]);
      plot::plot_line("middle", xs, waves[1]);
      plot::plot_line("quick", xs, waves[2]);
      hovered = plot::is_plot_hovered();
      mouse = plot::get_plot_mouse_pos();
      left_top = plot::pixels_to_plot(plot::get_plot_pos());
      right_bottom = plot::pixels_to_plot(plot::get_plot_pos() + plot::get_plot_size());
    });
    graph("Bars", plot::flags_no_legend, [&] {
      const char* names[] = { "low", "half", "full" };
      plot::setup_axes("day", "");
      plot::setup_axis_limits(plot::axis_x1, -1, 8);
      plot::setup_axis_limits(plot::axis_y1, 0, 10);
      plot::setup_axis_ticks(plot::axis_y1, 0, 10, 3, names);
      plot::plot_bars("bars", bars);
      plot::annotation(3, 9, fan::colors::white, fan::vec2(10, -10), true, "most");
    });
    graph("##points", 0, [&] {
      plot::setup_axis_format(plot::axis_x1, "%.1f s");
      plot::plot_scatter("points", waves[1], 0.05, 0);
      plot::set_next_marker_style(plot::marker_square, 5);
      plot::plot_scatter("squares", waves[2], 0.05, 0);
    });
    graph("Filled", plot::flags_no_mouse_text, [&] {
      plot::setup_axes("", "", plot::axis_flags_auto_fit, plot::axis_flags_auto_fit);
      plot::set_next_fill_style(fan::colors::white, 0.2f);
      plot::plot_shaded("area", xs, waves[0]);
      plot::plot_line("line", xs, waves[0]);
      plot::tag_y(1, fan::colors::white, "one");
      plot::plot_text("text", 5, 0);
    });
    gui::end();
  }
} graphs;

#include "gui_widgets.h"
#include "gui_tooltip_caret.h"

int main() {
  engine_t engine;
  gui::set_default_style();
  engine.loop([&] {
    game.update(engine.get_delta_time());
    graphs.draw();
    widgets.draw();
    pad_menu.draw();
    draw_small_button();
    key_grid.draw();
    tooltip_change.draw();
    caret_fields.draw();
  });
}

FAN_TEST_CASE("holding d moves a second's way in 60 frames") {
  co_await t.hold(fan::key_d, 60);
  t.check(std::abs(game.x - 200.f) < 5.f, std::to_string(game.x));
}

FAN_TEST_CASE("a press is one click") {
  co_await t.press(fan::key_e);
  t.check(game.shop);
  co_await t.press(fan::key_e);
  t.check(!game.shop);
}

FAN_TEST_CASE("gui is clicked by its text") {
  co_await t.press(fan::key_e);
  co_await t.click("Buy fuel");
  t.check(game.fuel == 1, std::to_string(game.fuel));
  co_await t.click("Buy fuel");
  t.check(game.fuel == 2, std::to_string(game.fuel));
  co_await t.click("name");
  co_await t.text("h\xc3\xa4h");
  t.check(game.name == "h\xc3\xa4h", game.name);
  t.check(!t.sees("Sell"));
  co_await t.screenshot("shop");
}

FAN_TEST_CASE("a gamepad moves through the gui") {
  namespace core = gui::core;
  auto& m = pad_menu;
  m.shown = true;
  co_await t.frames(5);
  auto hold = [&](core::key_t key, bool down) { gui::get_io().add_key_event(key, down); };
  #define pad(key) hold(core::key, true); co_await t.frames(3); hold(core::key, false); co_await t.frames(3)
  // the last window opened has the focus, R1 goes to the other
  pad(key_gamepad_dpad_down);
  pad(key_gamepad_face_down);
  t.check(m.other == 1 && m.played == 0, "A presses the focused button");
  pad(key_gamepad_r1);
  pad(key_gamepad_face_down);
  t.check(m.played == 1 && m.other == 1, "R1 goes to the other window");
  pad(key_gamepad_dpad_down);
  pad(key_gamepad_face_down);
  t.check(m.music && m.played == 1, "down, then A: a switch, played " + std::to_string(m.played) + " volume " + std::to_string(m.volume) + " quit " + std::to_string(m.quit) + " other " + std::to_string(m.other));
  pad(key_gamepad_dpad_down);
  pad(key_gamepad_dpad_right);
  t.check(m.volume == 50, "a slider only moves once it is taken");
  pad(key_gamepad_face_down);
  pad(key_gamepad_dpad_right);
  t.check(m.volume > 50 && m.volume < 60, "a slider moves " + std::to_string(m.volume));
  int volume = m.volume;
  co_await t.screenshot("gamepad");
  pad(key_gamepad_face_right);
  pad(key_gamepad_dpad_down);
  if (m.quit == 0) { pad(key_gamepad_face_down); }
  t.check(m.quit == 1 && m.volume == volume, "B lets the slider go, down goes on to the last");
  pad(key_gamepad_l1);
  pad(key_gamepad_face_down);
  t.check(m.other == 2, "L1 goes back");
  m.shown = false;
  co_await t.frames(3);
  pad(key_gamepad_face_down);
  t.check(m.other == 2 && m.played == 1, "turned off, it presses nothing");
  #undef pad
}

FAN_TEST_CASE("graphs") {
  graphs.shown = true;
  co_await t.frames(20);
  co_await t.screenshot("graphs");
  auto& g = graphs;
  auto at = [&](f32_t x, f32_t y) { return (g.pos[0] + g.size[0] * fan::vec2(x, y)) / fan::window::get_size(); };
  auto close = [](f64_t a, f64_t b) { return std::abs(a - b) < 0.05; };
  t.check(close(g.left_top.x, 0) && close(g.right_bottom.x, 9.95) && close(g.left_top.y, 3) && close(g.right_bottom.y, -3), "fits all points at the start");
  for (int i = 0; i < 4; ++i) { t.check(g.size[i].x > 200 && g.size[i].y > 100, "graph " + std::to_string(i) + " has room"); }
  // colours of the three lines
  co_await t.look();
  const fan::color back = t.pixel(at(0.01f, 0.99f));
  t.check(t.pixels_unlike(back) > 5000, "something is drawn");

  t.mouse_move(at(0.25f, 0.5f));
  co_await t.frames(3);
  t.check(g.hovered && close(g.mouse.x, 9.95 / 4) && close(g.mouse.y, 0), "the mouse in the graph's numbers");
  co_await t.scroll(1);
  co_await t.frames(3);
  f32_t wide = g.right_bottom.x - g.left_top.x;
  t.check(wide < 9.5f && close(g.mouse.x, 9.95 / 4), "the wheel zooms around the mouse");
  co_await t.screenshot("graphs_zoomed");
  // pulled with the middle button
  f32_t left = g.left_top.x;
  t.key_down(fan::mouse_middle);
  co_await t.frames(2);
  t.mouse_move(at(0.5f, 0.5f));
  co_await t.frames(2);
  t.key_up(fan::mouse_middle);
  co_await t.frames(2);
  t.check(close(g.left_top.x, left - wide / 4) && close(g.right_bottom.x - g.left_top.x, wide), "pulling moves it");
  // a double click fits everything again
  co_await t.click(at(0.5f, 0.5f));
  co_await t.click(at(0.5f, 0.5f));
  co_await t.frames(5);
  t.check(close(g.left_top.x, 0) && close(g.right_bottom.x, 9.95), "a double click shows all of it");
  // a box with the right button zooms to it
  t.mouse_move(at(0.25f, 0.25f));
  co_await t.frames(2);
  t.key_down(fan::mouse_right);
  co_await t.frames(2);
  t.mouse_move(at(0.75f, 0.75f));
  co_await t.frames(2);
  co_await t.screenshot("graphs_box");
  t.key_up(fan::mouse_right);
  co_await t.frames(3);
  t.check(close(g.left_top.x, 9.95 * 0.25) && close(g.right_bottom.x, 9.95 * 0.75) && close(g.left_top.y, 1.5), "a box zooms to it");
}

FAN_TEST_CASE("timers go by the test's clock") {
  std::uint64_t start = fan::time::now();
  co_await fan::co_sleep(1000);
  f64_t seconds = (fan::time::now() - start) / 1e9;
  t.check(std::abs(seconds - 1.0) < 0.05, std::to_string(seconds));
}

FAN_TEST_CASE("random numbers repeat") {
  // the first ones of this type after the start, always from the same seed
  std::mt19937_64 same(1337);
  std::uniform_int_distribution<std::int64_t> distribution(0, 1000000);
  bool equal = true;
  for (int i = 0; i < 5; ++i) {
    equal &= fan::random::value<std::int64_t>(0, 1000000) == distribution(same);
  }
  t.check(equal);
  co_await t.frames(1);
}

//------------------------------------------------------- every shape: drawn, every property changed, drawn again, gone

template <typename t_t>
static fan::event::task_t test_shape(t_t& t, std::string name, std::function<shapes::shape_t()> make) {
  co_await t.look();
  const auto background = t.pixel(fan::vec2(0.5f, 0.5f));
  t.check(t.pixels_unlike(background) == 0, "the empty window isn't one color");

  auto shape = make();
  co_await t.frames(20);
  co_await t.screenshot("shape_" + name);
  t.check(t.pixels_unlike(background) > 100, "nothing is drawn");

  const auto view = *fan::graphics::ctx().orthographic_render_view;
  auto step = [&](std::string_view what, auto&& change) -> fan::event::task_t {
    // printed first, so a crash is behind the last line
    std::cout << "  " << what << std::endl;
    change();
    co_await t.frames(2);
  };
  if (name == "line") {
    // a line has two ends instead of a position
    co_await step("ends", [&] { shape.set_line(fan::vec2(320, 300), fan::vec2(400, 380)); });
    t.check(shape.get_src().x == 320 && shape.get_dst().y == 380, "get_src and get_dst after set_line");
  }
  else {
    auto center = shape.get_position();
    co_await step("position", [&] { shape.set_position(fan::vec2(center) + 40.f); });
    t.check(std::abs(shape.get_position().x - center.x - 40.f) < 0.1f, "get_position after set_position");
    co_await step("depth", [&] { shape.set_position(fan::vec3(fan::vec2(center), 7)); });
    t.check(shape.get_position().z == 7, "get_position().z");
  }
  if (name == "sprite" || name == "unlit_sprite" || name == "particles") {
    auto image = fan::graphics::image_create(fan::color(0, 1, 0, 1));
    co_await step("image", [&] { shape.set_image(image); });
    t.check(shape.get_image() == image, "get_image after set_image");
    co_await t.screenshot("shape_" + name + "_green");
    t.check(t.pixels_where([](const fan::color& c) { return c.g > 0.2f && c.r < 0.1f && c.b < 0.1f; }) > 100, "the new image isn't drawn");
  }
  co_await step("color", [&] { shape.set_color(fan::color(1, 0.5f, 0, 1)); });
  co_await step("camera", [&] { shape.set_camera(view.camera); });
  t.check(shape.get_camera() == view.camera, "get_camera");
  co_await step("viewport", [&] { shape.set_viewport(view.viewport); });
  t.check(shape.get_viewport() == view.viewport, "get_viewport");
  co_await step("static", [&] { shape.set_static(); });
  co_await step("dynamic", [&] { shape.set_dynamic(); });
  co_await step("copy", [&] { auto copy = shape; });
  co_await step("hide", [&] { shape.set_visible(false); });
  co_await t.look();
  t.check(t.pixels_unlike(background) == 0, "it is drawn while hidden");
  co_await step("show", [&] { shape.set_visible(true); });
  co_await t.look();
  t.check(t.pixels_unlike(background) > 100, "nothing is drawn after the changes");
  co_await step("remove", [&] { shape = shapes::shape_t(); });
  co_await t.look();
  t.check(t.pixels_unlike(background) == 0, "it is drawn after it was removed");
}

static const fan::vec3 middle = fan::vec3(300, 300, 1);

FAN_TEST_CASE("shape rectangle") {
  co_await test_shape(t, "rectangle", [] { return rectangle_t(middle, fan::vec2(50), fan::colors::red); });
}
FAN_TEST_CASE("shape circle") {
  co_await test_shape(t, "circle", [] { return circle_t(middle, 50, fan::colors::red); });
}
FAN_TEST_CASE("shape line") {
  co_await test_shape(t, "line", [] { return line_t(middle, middle + fan::vec3(100, 50, 0), fan::colors::red, 8.f); });
}
FAN_TEST_CASE("shape capsule") {
  co_await test_shape(t, "capsule", [] { return capsule_t(middle, fan::vec2(0, 0), fan::vec2(0, 60), 30, fan::colors::red); });
}
FAN_TEST_CASE("shape sprite") {
  co_await test_shape(t, "sprite", [] { return sprite_t(middle, fan::vec2(50), fan::graphics::ctx().default_texture); });
}
FAN_TEST_CASE("shape unlit sprite") {
  co_await test_shape(t, "unlit_sprite", [] { return unlit_sprite_t(middle, fan::vec2(50), fan::graphics::ctx().default_texture); });
}
FAN_TEST_CASE("shape polygon") {
  co_await test_shape(t, "polygon", [] {
    return triangles_polygon(polygon_fill(circle_outline(50), fan::colors::red, fan::colors::blue), middle);
  });
}
FAN_TEST_CASE("shape gradient") {
  co_await test_shape(t, "gradient", [] {
    return gradient_t(middle, fan::vec2(50), {fan::colors::red, fan::colors::blue, fan::colors::green, fan::colors::white});
  });
}
FAN_TEST_CASE("shape grid") {
  co_await test_shape(t, "grid", [] { return grid_t(grid_properties_t{.position = middle, .size = fan::vec2(100), .grid_size = fan::vec2(5), .color = fan::colors::red}); });
}
FAN_TEST_CASE("shape particles") {
  co_await test_shape(t, "particles", [] {
    shapes::particles_t::properties_t p;
    p.position = middle;
    p.count = 50;
    p.start_size = fan::vec2(20);
    p.end_size = fan::vec2(20);
    p.begin_color = fan::colors::white;
    p.end_color = fan::colors::white;
    p.image = fan::graphics::ctx().default_texture;
    return shapes::shape_t(p);
  });
}
FAN_TEST_CASE("texture pack keeps its pictures when one is added") {
  auto folder = std::filesystem::temp_directory_path() / "fan_pack_test";
  std::filesystem::create_directories(folder);
  std::string file = (folder / "test.ftp").string();
  std::filesystem::remove(file);
  // each picture goes in on its own, into what the earlier ones left in the file
  auto add = [&](const std::string& name, const fan::color& c) {
    std::vector<std::uint8_t> pixels;
    for (int i = 0; i < 32 * 32; ++i) {
      for (f32_t v : {c.r, c.g, c.b, 1.f}) { pixels.push_back(std::uint8_t(v * 255)); }
    }
    std::string path = (folder / (name + ".png")).string();
    fan::image::write(path, pixels.data(), fan::vec2i(32), 4);
    texture_pack::internal_t pack;
    pack.open({.preferred_pack_size = 256});
    pack.load_compiled(file.c_str());
    t.check(!pack.push_texture(path, {.image_name = name}), "could not add " + name);
    pack.process();
    pack.save_compiled(file);
  };
  add("red", fan::colors::red);
  add("green", fan::colors::green);
  add("blue", fan::colors::blue);

  texture_pack_t pack(file);
  std::vector<unlit_sprite_t> sprites;
  for (auto name : {"red", "green", "blue"}) {
    texture_pack::ti_t picture;
    t.require(!pack.qti(name, &picture), std::string(name) + " is not in the pack");
    sprites.push_back(unlit_sprite_t{{.position = fan::vec3(200.f + sprites.size() * 200, 300, 1), .size = 60}});
    sprites.back().load_tp(&picture);
  }
  co_await t.frames(3);
  co_await t.look();
  fan::vec2 window = fan::window::get_size();
  for (int i = 0; i < 3; ++i) {
    fan::color c = t.pixel(fan::vec2(200.f + i * 200, 300) / window);
    t.check(c[i] > 0.8f && c[(i + 1) % 3] < 0.2f && c[(i + 2) % 3] < 0.2f, "picture " + std::to_string(i) + " has the wrong colour");
  }
  co_await t.screenshot("texture_pack");
  std::filesystem::remove_all(folder);
}
FAN_TEST_CASE("a button's text stays in its middle with large text") {
  const f32_t scale = gui::get_font_scale();
  gui::set_font_scale(2.f);
  small_button = true;
  co_await t.frames(5);
  co_await t.look();
  co_await t.screenshot("small_button");
  fan::vec2 window = fan::window::get_size(), sum = 0;
  int count = 0;
  for (int y = 0; y < 60; ++y) {
    for (int x = 0; x < 60; ++x) {
      if (t.pixel(fan::vec2(200 + x, 250 + y) / window).r > 0.7f) { sum += fan::vec2(x, y); ++count; }
    }
  }
  t.require(count > 50, "no text");
  fan::vec2 middle = sum / f32_t(count);
  t.check(std::abs(middle.x - 30) < 6 && std::abs(middle.y - 30) < 8, "the text is at " + middle.to_string());
  gui::set_font_scale(scale);
  small_button = false;
}
FAN_TEST_CASE("a grid of buttons draws all of them when one is clicked") {
  key_grid.shown = true;
  co_await t.frames(5);
  key_grid.ends.clear();
  co_await t.click("k3");
  co_await t.frames(3);
  t.check(key_grid.clicked == "k3", "clicked: " + key_grid.clicked);
  auto [low, high] = std::ranges::minmax(key_grid.ends);
  t.check(low == high, "the grid ended at " + std::to_string(low) + " and " + std::to_string(high));
  key_grid.shown = false;
}

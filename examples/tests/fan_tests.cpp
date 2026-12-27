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

int main() {
  engine_t engine;
  engine.loop([&] {
    game.update(engine.get_delta_time());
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

import std;
import fan;

using namespace fan::graphics;

int main() {
  engine_t engine;
  int clicks = 0;
  f32_t value = 0.5f;
  bool flag = true;
  std::string name = "fan";
  fan::color color = fan::colors::red;
  engine.loop([&] {
    gui::begin("shared ui");
    gui::text("same gui:: code, vulkan natively, webgpu in the browser");
    if (gui::button("click")) {
      ++clicks;
    }
    gui::same_line();
    gui::text("clicks: " + std::to_string(clicks));
    gui::drag("value", &value);
    gui::checkbox("flag", &flag);
    gui::input_text("name", &name);
    gui::color_edit4("color", &color);
    gui::end();
  });
}
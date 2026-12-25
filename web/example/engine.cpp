// a desktop program as it is, in the browser: web/build.py web/example/engine.cpp --engine
#include <fan/utils/utility.h>

import std;
import fan;

using namespace fan::graphics;

int main() {
  engine_t engine;
  engine.set_window_name("engine");
  std::atomic<int> ticks = 0;
  fan::event::thread_create([&] {
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      ++ticks;
    }
  });
  std::string text;
  int frames = 0;
  engine.loop([&] {
    if (auto w = gui::window("test")) {
      gui::text("ticks: " + std::to_string(ticks));
      gui::button("a button");
      gui::input_text("text", &text);
    }
    if (++frames % 60 == 0) {
      fan::print("frames", frames, "ticks", ticks.load(), "window", engine.window.get_size());
    }
  });
}

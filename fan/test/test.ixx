module;

#if defined(FAN_TEST)
  #include <coroutine>
#endif

export module fan.test;

#if defined(FAN_TEST)

export import fan.test.mode;

import std;

import fan.types;
import fan.types.vector;
import fan.types.color;
import fan.window;
import fan.event.types;

export namespace fan::test {
  // What a test can do, FAN_TEST_CASE calls it t. Positions are parts of the window: 0,0 its top left, 1,1 its bottom right
  struct context_t {
    using where_t = std::source_location;

    fan::event::task_t frames(int count = 1);

    // keyboard keys and mouse buttons
    void key_down(int key);
    void key_up(int key);
    fan::event::task_t press(int key);
    fan::event::task_t hold(int key, int frames);
    fan::event::task_t text(std::string utf8);

    void mouse_move(const fan::vec2& at);
    // by pixels, also for a game that holds the mouse
    void mouse_move_by(const fan::vec2& pixels);
    fan::event::task_t scroll(f32_t notches);
    fan::event::task_t click(fan::vec2 at);
    fan::event::task_t hold_mouse(fan::vec2 at, int frames);
    // a gui item by the text on it. Waits until it is drawn
    fan::event::task_t click(std::string label, where_t where = where_t::current());
    fan::event::task_t click(const char* label, where_t where = where_t::current());
    fan::event::task_t hold_mouse(std::string label, int frames, where_t where = where_t::current());
    // drawn in the last frames
    bool sees(std::string_view label) const;

    // a failed check is reported and the test goes on, after a failed require it ends
    bool check(bool ok, std::string_view what = "", where_t where = where_t::current());
    void require(bool ok, std::string_view what = "", where_t where = where_t::current());
    // ends the test when it doesn't happen in time
    fan::event::task_t until(std::function<bool()> condition, int max_frames = 600, where_t where = where_t::current());

    // the frame drawn next, for pixel() and pixels_unlike()
    fan::event::task_t look();
    fan::color pixel(const fan::vec2& at) const;
    // how many pixels differ from the color by more than 'tolerance' in some channel
    std::size_t pixels_unlike(const fan::color& color, f32_t tolerance = 0.02f) const;
    std::size_t pixels_where(const std::function<bool(const fan::color&)>& condition) const;
    // look(), saved as fan_tests/<name>.webp
    fan::event::task_t screenshot(std::string name);

    int failures = 0;
    int frame = 0;
    fan::window_t* window = nullptr;
  };

  using function_t = fan::event::task_t(*)(context_t&);
  bool add(std::string_view name, function_t function);

  // the engine calls these: before it opens anything (--test and --test-list end the program there), and every frame
  void begin();
  void on_frame(fan::window_t& window);
}

#endif

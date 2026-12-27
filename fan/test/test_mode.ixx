module;

export module fan.test.mode;

// What the rest of fan needs to know about a test: is one running, its clock, its input. Only std is imported, so
// fan.time and fan.window can use it. The tests themselves: fan/test/test.h
#if defined(FAN_TEST)

import std;

export namespace fan::test {
  // every frame of a test takes this long for the program, however fast the frames are really drawn
  constexpr double frame_seconds = 1.0 / 60.0;
  constexpr std::uint64_t frame_ns = 1000000000ull / 60;
  constexpr std::uint64_t random_seed = 1337;

  struct options_t {
    bool list = false;      // --test-list
    bool run_all = false;   // --test [part of a name]: starts this program again for every test
    std::string filter;
    std::string one;        // --test-one <name>: what --test starts
    std::string play;       // --play "hold d 60; shot a"
    bool show = false;      // --show: the window can be seen, at normal speed
  };
  const options_t& options();
  const std::vector<std::string>& command_line();

  // this process plays a test (or --play)
  bool active();
  // the window stays hidden
  bool hidden();

  // the clock fan::time::now() gives during a test: it stands still within a frame
  std::uint64_t now();
  void next_frame();

  // input that comes with the window's next events
  std::vector<std::function<void()>>& pending_input();
  // GLFW doesn't know the keys and the position a test made up
  bool& key_held(int key);
  struct point_t { double x = -1, y = -1; };
  point_t& mouse();

  // the frame drawn next is copied here, RGBA rows from the top
  struct picture_t {
    int width = 0, height = 0;
    std::vector<std::uint8_t> pixels;
  };
  bool& picture_wanted();
  picture_t& picture();
}

#endif

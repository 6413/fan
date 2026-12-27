module;

#if defined(FAN_TEST)
  #if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #define NOMINMAX
    #include <Windows.h>
    #include <shellapi.h>
    #pragma comment(lib, "Shell32.lib")
  #endif
#endif

module fan.test.mode;

#if defined(FAN_TEST)

import std;

namespace fan::test {
  const std::vector<std::string>& command_line() {
    static const std::vector<std::string> args = [] {
      std::vector<std::string> r;
    #if defined(_WIN32)
      int count = 0;
      if (wchar_t** wide = CommandLineToArgvW(GetCommandLineW(), &count)) {
        for (int i = 0; i < count; ++i) {
          int size = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
          std::string s(size > 0 ? size - 1 : 0, '\0');
          WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, s.data(), size, nullptr, nullptr);
          r.push_back(std::move(s));
        }
        LocalFree(wide);
      }
    #else
      std::ifstream file("/proc/self/cmdline", std::ios::binary);
      for (std::string s; std::getline(file, s, '\0');) {
        r.push_back(s);
      }
    #endif
      return r;
    }();
    return args;
  }

  const options_t& options() {
    static const options_t parsed = [] {
      options_t o;
      auto& args = command_line();
      auto value = [&](std::size_t& i) {
        return i + 1 < args.size() && !args[i + 1].starts_with("--") ? args[++i] : std::string();
      };
      for (std::size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--test-list") { o.list = true; }
        else if (args[i] == "--test") { o.run_all = true; o.filter = value(i); }
        else if (args[i] == "--test-one") { o.one = value(i); }
        else if (args[i] == "--play") { o.play = value(i); }
        else if (args[i] == "--show") { o.show = true; }
      }
      return o;
    }();
    return parsed;
  }

  bool active() {
    static const bool on = !options().one.empty() || !options().play.empty();
    return on;
  }
  bool hidden() { return active() && !options().show; }

  static std::atomic<std::uint64_t> clock_ns = 1000000000000ull;
  std::uint64_t now() { return clock_ns.load(std::memory_order_relaxed); }
  void next_frame() {
    clock_ns.fetch_add(frame_ns, std::memory_order_relaxed);
    if (options().show) {
      static auto next = std::chrono::steady_clock::now();
      next = std::max(next + std::chrono::nanoseconds(frame_ns), std::chrono::steady_clock::now());
      std::this_thread::sleep_until(next);
    }
  }

  std::vector<std::function<void()>>& pending_input() {
    static std::vector<std::function<void()>> events;
    return events;
  }
  bool& key_held(int key) {
    static std::array<bool, 1024> held{};
    return held[key >= 0 && key < (int)held.size() ? key : held.size() - 1];
  }
  point_t& mouse() {
    static point_t position;
    return position;
  }
  bool& picture_wanted() {
    static bool wanted = false;
    return wanted;
  }
  picture_t& picture() {
    static picture_t last;
    return last;
  }
}

#endif

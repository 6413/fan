module;

#if defined(FAN_TEST)
  #include <coroutine>
  #include <cstdio>
  #include <cstdlib>
  #if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #define NOMINMAX
    #include <Windows.h>
  #else
    #include <signal.h>
    #include <spawn.h>
    #include <sys/wait.h>
    #include <unistd.h>
  #endif
  #if defined(FAN_GUI)
    #include <fan/imgui/imgui.h>
    #include <fan/imgui/imgui_internal.h>
  #endif
  #ifndef GLFW_INCLUDE_NONE
    #define GLFW_INCLUDE_NONE
  #endif
  #include <GLFW/glfw3.h>
#endif

module fan.test;

#if defined(FAN_TEST)

import std;

import fan.window.input;
import fan.graphics.common_context;
import fan.graphics.webp;

namespace fan::test {
  struct test_t {
    std::string name;
    function_t function;
  };
  static std::vector<test_t>& tests() {
    static std::vector<test_t> all;
    return all;
  }
  bool add(std::string_view name, function_t function) {
    tests().push_back({std::string(name), function});
    return true;
  }

  // ends a test, after what went wrong was reported
  struct stop_test_t {};

  // a test that waits for something that never comes: ten minutes of the game
  constexpr int max_test_frames = 60 * 60 * 10;
  // the real time a test's process may take
  constexpr int max_test_seconds = 180;

  static void say(const std::string& line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
  }
  static std::string place(const std::source_location& where) {
    return std::filesystem::path(where.file_name()).filename().string() + ":" + std::to_string(where.line());
  }

  //------------------------------------------------------- gui items

  struct item_t {
    fan::vec2 min = 0, max = 0;
    std::string label;
    int frame = -100;
  };
  static std::unordered_map<std::uint32_t, item_t>& items() {
    static std::unordered_map<std::uint32_t, item_t> all;
    return all;
  }
  static int gui_frame() {
  #if defined(FAN_GUI)
    return ImGui::GetCurrentContext() ? ImGui::GetFrameCount() : 0;
  #else
    return 0;
  #endif
  }
  static const item_t* find_item(std::string_view label) {
    const item_t* found = nullptr;
    for (auto& [id, item] : items()) {
      if (item.label.empty() || item.frame + 2 < gui_frame()) {
        continue;
      }
      std::string_view shown = std::string_view(item.label).substr(0, item.label.find("##"));
      // the first from the top when several have the text
      if ((item.label == label || shown == label) && (!found || std::pair(item.min.y, item.min.x) < std::pair(found->min.y, found->min.x))) {
        found = &item;
      }
    }
    return found;
  }

  //------------------------------------------------------- input

  // the callbacks GLFW itself would call: the gui's, which passes the event on to fan's
  template <typename callback_t, typename set_t, typename... args_t>
  static void call(GLFWwindow* w, set_t set, args_t... args) {
    callback_t callback = set(w, nullptr);
    set(w, callback);
    if (callback) {
      callback(w, args...);
    }
  }
  static int held_modifiers() {
    int mods = 0;
    if (key_held(GLFW_KEY_LEFT_SHIFT) || key_held(GLFW_KEY_RIGHT_SHIFT)) { mods |= GLFW_MOD_SHIFT; }
    if (key_held(GLFW_KEY_LEFT_CONTROL) || key_held(GLFW_KEY_RIGHT_CONTROL)) { mods |= GLFW_MOD_CONTROL; }
    if (key_held(GLFW_KEY_LEFT_ALT) || key_held(GLFW_KEY_RIGHT_ALT)) { mods |= GLFW_MOD_ALT; }
    if (key_held(GLFW_KEY_LEFT_SUPER) || key_held(GLFW_KEY_RIGHT_SUPER)) { mods |= GLFW_MOD_SUPER; }
    return mods;
  }
  static void send_key(GLFWwindow* w, int key, bool down) {
    pending_input().push_back([=] {
      key_held(key) = down;
      int action = down ? GLFW_PRESS : GLFW_RELEASE;
      if (key <= GLFW_MOUSE_BUTTON_LAST) {
        call<GLFWmousebuttonfun>(w, glfwSetMouseButtonCallback, key, action, held_modifiers());
      }
      else {
        call<GLFWkeyfun>(w, glfwSetKeyCallback, key, glfwGetKeyScancode(key), action, held_modifiers());
      }
    });
  }
  static void send_mouse(GLFWwindow* w, fan::vec2d position, bool relative) {
    pending_input().push_back([=] {
      auto& m = mouse();
      m = relative ? point_t{m.x + position.x, m.y + position.y} : point_t{position.x, position.y};
      call<GLFWcursorposfun>(w, glfwSetCursorPosCallback, m.x, m.y);
    });
  }

  void context_t::key_down(int key) { send_key(*window, key, true); }
  void context_t::key_up(int key) { send_key(*window, key, false); }
  void context_t::mouse_move(const fan::vec2& at) {
    fan::vec2 size = window->get_size();
    send_mouse(*window, fan::vec2d(at.x * size.x, at.y * size.y), false);
  }
  void context_t::mouse_move_by(const fan::vec2& pixels) { send_mouse(*window, fan::vec2d(pixels.x, pixels.y), true); }

  fan::event::task_t context_t::frames(int count) {
    for (int i = 0; i < count; ++i) {
      co_await fan::graphics::co_next_frame();
    }
  }
  fan::event::task_t context_t::hold(int key, int count) {
    key_down(key);
    co_await frames(count);
    key_up(key);
    // up arrives with the next frame, one more so a press right after this is a new one
    co_await frames(2);
  }
  fan::event::task_t context_t::press(int key) { co_await hold(key, 2); }

  fan::event::task_t context_t::text(std::string utf8) {
    for (std::size_t i = 0; i < utf8.size();) {
      unsigned char c = utf8[i++];
      int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : 0;
      unsigned int code = more == 0 ? c : c & (0x3f >> more);
      for (; more > 0 && i < utf8.size(); --more) {
        code = code << 6 | (utf8[i++] & 0x3f);
      }
      GLFWwindow* w = *window;
      pending_input().push_back([=] { call<GLFWcharfun>(w, glfwSetCharCallback, code); });
      co_await frames(1);
    }
    co_await frames(1);
  }
  fan::event::task_t context_t::scroll(f32_t notches) {
    GLFWwindow* w = *window;
    pending_input().push_back([=] { call<GLFWscrollfun>(w, glfwSetScrollCallback, 0.0, (double)notches); });
    co_await frames(2);
  }

  fan::event::task_t context_t::hold_mouse(fan::vec2 at, int count) {
    mouse_move(at);
    // the gui has to see the mouse over an item before the press
    co_await frames(2);
    co_await hold(fan::mouse_left, count);
  }
  fan::event::task_t context_t::click(fan::vec2 at) { co_await hold_mouse(at, 2); }
  fan::event::task_t context_t::click(std::string label, where_t where) { co_await hold_mouse(std::move(label), 2, where); }
  fan::event::task_t context_t::click(const char* label, where_t where) { co_await hold_mouse(std::string(label), 2, where); }

  fan::event::task_t context_t::hold_mouse(std::string label, int count, where_t where) {
    for (int i = 0; i < 300 && !find_item(label); ++i) {
      co_await frames(1);
    }
    const item_t* item = find_item(label);
    if (!item) {
      std::string seen;
      for (auto& [id, other] : items()) {
        if (!other.label.empty() && other.frame + 2 >= gui_frame()) {
          seen += (seen.empty() ? "" : ", ") + other.label;
        }
      }
      require(false, "no gui item \"" + label + "\", there are: " + (seen.empty() ? "none" : seen), where);
    }
    fan::vec2 at = (item->min + item->max) / 2.f / fan::vec2(window->get_size());
    require(at.x >= 0 && at.y >= 0 && at.x <= 1 && at.y <= 1, "\"" + label + "\" is outside the window", where);
    co_await hold_mouse(at, count);
  }
  bool context_t::sees(std::string_view label) const { return find_item(label) != nullptr; }

  //------------------------------------------------------- checks

  bool context_t::check(bool ok, std::string_view what, where_t where) {
    if (!ok) {
      ++failures;
      say("  failed at " + place(where) + ", frame " + std::to_string(frame) + (what.empty() ? "" : ": ") + std::string(what));
    }
    return ok;
  }
  void context_t::require(bool ok, std::string_view what, where_t where) {
    if (!check(ok, what, where)) {
      throw stop_test_t{};
    }
  }
  fan::event::task_t context_t::until(std::function<bool()> condition, int max_frames, where_t where) {
    for (int i = 0; !condition(); ++i) {
      require(i < max_frames, "didn't happen in " + std::to_string(max_frames) + " frames", where);
      co_await frames(1);
    }
  }

  //------------------------------------------------------- pictures

  fan::event::task_t context_t::look() {
    picture_wanted() = true;
    // a frame can be skipped, when the swap chain is made again
    for (int i = 0; i < 30 && picture_wanted(); ++i) {
      co_await frames(1);
    }
    require(!picture_wanted(), "the frame couldn't be copied");
  }
  fan::color context_t::pixel(const fan::vec2& at) const {
    auto& p = picture();
    if (p.pixels.empty()) {
      return fan::color(0, 0, 0, 0);
    }
    int x = std::clamp((int)(at.x * p.width), 0, p.width - 1);
    int y = std::clamp((int)(at.y * p.height), 0, p.height - 1);
    const std::uint8_t* c = &p.pixels[((std::size_t)y * p.width + x) * 4];
    return fan::color(c[0] / 255.f, c[1] / 255.f, c[2] / 255.f, c[3] / 255.f);
  }
  std::size_t context_t::pixels_unlike(const fan::color& color, f32_t tolerance) const {
    auto& p = picture().pixels;
    const f32_t want[] = {color.r * 255.f, color.g * 255.f, color.b * 255.f};
    std::size_t count = 0;
    for (std::size_t i = 0; i + 3 < p.size(); i += 4) {
      for (int c = 0; c < 3; ++c) {
        if (std::abs(p[i + c] - want[c]) > tolerance * 255.f) {
          ++count;
          break;
        }
      }
    }
    return count;
  }
  std::size_t context_t::pixels_where(const std::function<bool(const fan::color&)>& condition) const {
    auto& p = picture().pixels;
    std::size_t count = 0;
    for (std::size_t i = 0; i + 3 < p.size(); i += 4) {
      count += condition(fan::color(p[i] / 255.f, p[i + 1] / 255.f, p[i + 2] / 255.f, 1));
    }
    return count;
  }
  fan::event::task_t context_t::screenshot(std::string name) {
    co_await look();
    auto& p = picture();
    std::filesystem::create_directories("fan_tests");
    for (char& c : name) {
      if (std::string_view("\\/:*?\"<>| ").contains(c)) { c = '_'; }
    }
    std::string path = "fan_tests/" + name + ".webp";
    std::uint8_t* encoded = nullptr;
    std::size_t size = fan::webp::encode_lossless_rgba(p.pixels.data(), fan::vec2(p.width, p.height), &encoded);
    std::ofstream(path, std::ios::binary).write((const char*)encoded, size);
    fan::webp::free_image(encoded);
    check(size != 0, "couldn't save " + path);
    say("  picture " + path);
  }

  //------------------------------------------------------- --play

  static fan::event::task_t play(context_t& t) {
    std::stringstream script(options().play);
    for (std::string step; std::getline(script, step, ';');) {
      std::stringstream in(step);
      std::string command;
      if (!(in >> command)) {
        continue;
      }
      std::string rest;
      std::getline(in >> std::ws, rest);
      std::vector<std::string> words;
      std::stringstream split(rest);
      for (std::string w; split >> w;) { words.push_back(w); }

      auto number = [&](std::size_t i, double fallback) {
        double v = fallback;
        if (i < words.size()) { std::from_chars(words[i].data(), words[i].data() + words[i].size(), v); }
        return v;
      };
      auto is_number = [&](std::size_t i) {
        double v;
        return i < words.size() && std::from_chars(words[i].data(), words[i].data() + words[i].size(), v).ec == std::errc();
      };
      auto key = [&] {
        int k = words.empty() ? -1 : fan::key_name_to_code(words[0]);
        t.require(k >= 0, "no key in \"" + step + "\"");
        return k;
      };

      if (command == "wait") { co_await t.frames((int)number(0, 1)); }
      else if (command == "down") { t.key_down(key()); }
      else if (command == "up") { t.key_up(key()); }
      else if (command == "press") { co_await t.press(key()); }
      else if (command == "hold") { co_await t.hold(key(), (int)number(1, 60)); }
      else if (command == "text") { co_await t.text(rest); }
      else if (command == "scroll") { co_await t.scroll((f32_t)number(0, 1)); }
      else if (command == "move") { t.mouse_move(fan::vec2(number(0, 0.5), number(1, 0.5))); co_await t.frames(2); }
      // click 0.5 0.6 [frames], or click Purchase
      else if (command == "click" && is_number(0) && is_number(1)) {
        co_await t.hold_mouse(fan::vec2(number(0, 0), number(1, 0)), (int)number(2, 2));
      }
      else if (command == "click") { co_await t.click(rest); }
      else if (command == "shot") { co_await t.screenshot(rest.empty() ? "play" : rest); }
      else {
        t.require(false, "unknown step \"" + step + "\". There are: wait, down, up, press, hold, text, scroll, move, click, shot");
      }
    }
  }

  //------------------------------------------------------- one test

  static context_t context;
  static bool finished = false;

  // the program's own exit code says nothing about the test
  static void at_exit() {
    if (!finished) {
      say("  failed: the program ended before the test, frame " + std::to_string(context.frame));
    }
    if (!finished || context.failures != 0) {
      std::fflush(nullptr);
      std::_Exit(1);
    }
  }

  static fan::event::task_t drive(function_t function) {
    try {
      co_await function(context);
    }
    catch (const stop_test_t&) {}
    catch (const std::exception& e) {
      context.check(false, std::string("exception: ") + e.what());
    }
    catch (...) {
      context.check(false, "exception");
    }
    finished = true;
    // the program closes as when its window is closed, a crash there counts too
    context.window->set_should_close(true);
  }

  void on_frame(fan::window_t& window) {
    if (!active()) {
      return;
    }
    context.window = &window;
    // the first frames load fonts and pictures
    constexpr int first = 3;
    if (++context.frame == first) {
      function_t function = play;
      if (!options().one.empty()) {
        auto it = std::ranges::find(tests(), options().one, &test_t::name);
        if (it == tests().end()) {
          say("  failed: there is no test \"" + options().one + "\"");
          std::fflush(nullptr);
          std::_Exit(1);
        }
        function = it->function;
      }
      static fan::event::task_t running = drive(function);
    }
    if (!finished && context.frame > max_test_frames) {
      say("  failed: still running after " + std::to_string(max_test_frames) + " frames");
      std::fflush(nullptr);
      std::_Exit(1);
    }
  }

  //------------------------------------------------------- --test

  struct result_t {
    bool started = false;
    bool timed_out = false;
    std::uint32_t code = 0;
  };
#if defined(_WIN32)
  static std::wstring wide(const std::string& s) {
    int size = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring r(size, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), r.data(), size);
    return r;
  }
  static result_t run_process(const std::vector<std::string>& args) {
    wchar_t program[4096];
    GetModuleFileNameW(nullptr, program, 4096);
    std::wstring line = L"\"" + std::wstring(program) + L"\"";
    for (auto& a : args) {
      line += L" \"";
      std::size_t slashes = 0;
      for (wchar_t c : wide(a)) {
        if (c == L'"') { line.append(slashes + 1, L'\\'); }
        slashes = c == L'\\' ? slashes + 1 : 0;
        line += c;
      }
      line.append(slashes, L'\\');
      line += L"\"";
    }
    // a crash ends the test instead of opening a window
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    result_t r;
    if (!CreateProcessW(program, line.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &startup, &process)) {
      return r;
    }
    r.started = true;
    if (WaitForSingleObject(process.hProcess, max_test_seconds * 1000) == WAIT_TIMEOUT) {
      r.timed_out = true;
      TerminateProcess(process.hProcess, 1);
      WaitForSingleObject(process.hProcess, 5000);
    }
    DWORD code = 1;
    GetExitCodeProcess(process.hProcess, &code);
    r.code = code;
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return r;
  }
#else
  static result_t run_process(const std::vector<std::string>& args) {
    std::string program = std::filesystem::read_symlink("/proc/self/exe").string();
    std::vector<char*> argv{program.data()};
    std::vector<std::string> copy = args;
    for (auto& a : copy) { argv.push_back(a.data()); }
    argv.push_back(nullptr);
    result_t r;
    pid_t pid;
    if (posix_spawn(&pid, program.c_str(), nullptr, nullptr, argv.data(), environ) != 0) {
      return r;
    }
    r.started = true;
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(max_test_seconds);
    int status = 0;
    while (waitpid(pid, &status, WNOHANG) == 0) {
      if (std::chrono::steady_clock::now() > end) {
        r.timed_out = true;
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    // a signal as the shell shows it
    r.code = WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status);
    return r;
  }
#endif

  static int run_all() {
    int count = 0;
    std::vector<std::string> failed;
    for (auto& test : tests()) {
      if (!test.name.contains(options().filter)) {
        continue;
      }
      ++count;
      say("[ test ] " + test.name);
      std::vector<std::string> args = {"--test-one", test.name};
      if (options().show) { args.push_back("--show"); }
      auto start = std::chrono::steady_clock::now();
      result_t r = run_process(args);
      auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      bool ok = r.started && !r.timed_out && r.code == 0;
      if (!r.started) { say("  failed: the program couldn't be started again"); }
      else if (r.timed_out) { say("  failed: not done after " + std::to_string(max_test_seconds) + " s"); }
      else if (r.code > 1) { say(std::format("  failed: it crashed, exit code 0x{:X}. The stack is in fan_log.txt if the crash handler is on", r.code)); }
      say(std::format("[ {} ] {} ({:.1f} s)", ok ? " ok " : "FAIL", test.name, seconds));
      if (!ok) { failed.push_back(test.name); }
    }
    say(std::format("{} of {} tests passed", count - failed.size(), count));
    for (auto& name : failed) { say("  FAIL " + name); }
    if (count == 0) { say("no test has \"" + options().filter + "\" in its name"); }
    return failed.empty() && count != 0 ? 0 : 1;
  }

  void begin() {
    if (options().list) {
      for (auto& test : tests()) { say(test.name); }
      std::_Exit(0);
    }
    if (options().run_all) {
      int code = run_all();
      std::fflush(nullptr);
      std::_Exit(code);
    }
    if (active()) {
      std::srand((unsigned)random_seed);
      std::atexit(at_exit);
    #if defined(_WIN32)
      SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    #endif
    }
  }
}

// ImGui tells its test engine every item it makes (IMGUI_ENABLE_TEST_ENGINE), here that is us
#if defined(FAN_GUI) && defined(IMGUI_ENABLE_TEST_ENGINE)
extern "C++" {
  void ImGuiTestEngineHook_ItemAdd(ImGuiContext*, ImGuiID id, const ImRect& bb, const ImGuiLastItemData*) {
    if (id == 0) {
      return;
    }
    auto& item = fan::test::items()[id];
    fan::vec2 origin(ImGui::GetMainViewport()->Pos.x, ImGui::GetMainViewport()->Pos.y);
    item.min = fan::vec2(bb.Min.x, bb.Min.y) - origin;
    item.max = fan::vec2(bb.Max.x, bb.Max.y) - origin;
    item.frame = ImGui::GetFrameCount();
  }
  void ImGuiTestEngineHook_ItemInfo(ImGuiContext*, ImGuiID id, const char* label, ImGuiItemStatusFlags) {
    if (id != 0 && label) {
      fan::test::items()[id].label = label;
    }
  }
  void ImGuiTestEngineHook_Log(ImGuiContext*, const char*, ...) {}
  const char* ImGuiTestEngine_FindItemDebugLabel(ImGuiContext*, ImGuiID id) {
    auto it = fan::test::items().find(id);
    return it == fan::test::items().end() || it->second.label.empty() ? nullptr : it->second.label.c_str();
  }
}
#endif

#endif

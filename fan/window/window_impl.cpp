module;

#if defined (FAN_WINDOW)

#include <fan/utils/utility.h>

#if defined(fan_compiler_gcc)
  // fixes collision with GLFW3 headers while doing import std;
  #ifndef _GCC_MAX_ALIGN_T
    #define _GCC_MAX_ALIGN_T
  #endif
#endif

#include <vulkan/vulkan.h>
#if defined(fan_platform_windows)
  #define WIN32_LEAN_AND_MEAN
  #define NOMINMAX
  #include <Windows.h>
  #include <dwmapi.h>
  #include <shellapi.h>
  #pragma comment(lib, "Shell32.lib")
  #pragma comment(lib, "Dwmapi.lib")
  #define GLFW_EXPOSE_NATIVE_WIN32
  #define GLFW_EXPOSE_NATIVE_WGL
  #define GLFW_NATIVE_INCLUDE_NONE
#endif
#ifndef GLFW_INCLUDE_NONE
  #define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#if defined(fan_platform_unix)
  #include <stdio.h> // popen
  #if defined(fan_platform_linux)
    #include <fcntl.h>
    #include <unistd.h>
    #include <errno.h>
    #include <sys/ioctl.h>
    #include <linux/hidraw.h>
  #endif
  #include <X11/Xlib.h>
  #if defined(__HAVE_WAYLAND)
    #include <dbus/dbus.h>
    #include <unistd.h>
  #endif
#endif

#endif

module fan.window;

#if defined (FAN_WINDOW)

//import fan.print;
import fan.print.error;
#if defined(fan_platform_linux)
#include <fan/window/steam_controller.h>
#endif
#if defined(FAN_TEST)
import fan.test.mode;
#endif

namespace fan {

  global_key_t::~global_key_t() {
    close();
  }

  bool global_key_t::open(int key, std::function<void()> pressed) {
    close();
  #if defined(fan_platform_windows)
    UINT code = MapVirtualKeyW((UINT)glfwGetKeyScancode(key), MAPVK_VSC_TO_VK_EX);
    if (!code) {
      return false;
    }
    static const wchar_t* class_name = [] {
      WNDCLASSW c {};
      c.lpfnWndProc = [](HWND window, UINT message, WPARAM w, LPARAM l) -> LRESULT {
        if (message == WM_HOTKEY) {
          auto* self = (global_key_t*)GetWindowLongPtrW(window, GWLP_USERDATA);
          if (self && self->on_press) {
            auto call = self->on_press; // it may close this
            call();
          }
          return 0;
        }
        return DefWindowProcW(window, message, w, l);
      };
      c.hInstance = GetModuleHandleW(nullptr);
      c.lpszClassName = L"fan_global_key";
      RegisterClassW(&c);
      return c.lpszClassName;
    }();
    HWND window = CreateWindowExW(0, class_name, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!window) {
      return false;
    }
    // Windows compares the modifiers exactly: one for each mix of them. The key alone has to work, the rest may be taken
    if (!RegisterHotKey(window, 1, MOD_NOREPEAT, code)) {
      DestroyWindow(window);
      return false;
    }
    for (UINT modifiers = 1; modifiers < 16; ++modifiers) {
      RegisterHotKey(window, 1 + (int)modifiers, modifiers | MOD_NOREPEAT, code);
    }
    SetWindowLongPtrW(window, GWLP_USERDATA, (LONG_PTR)this);
    on_press = std::move(pressed);
    handle = window;
    return true;
  #else
    (void)key;
    (void)pressed;
    return false;
  #endif
  }

  void global_key_t::close() {
  #if defined(fan_platform_windows)
    if (handle) {
      for (int id = 1; id <= 16; ++id) {
        UnregisterHotKey((HWND)handle, id);
      }
      DestroyWindow((HWND)handle);
    }
  #endif
    handle = nullptr;
    on_press = nullptr;
  }

  static int& glfw_ref_count() {
    static int count = 0;
    return count;
  }

  void init_manager_t::initialize() {
    if (glfw_ref_count()++ == 0) {
      glfwSetErrorCallback([](int error, const char* description) {
      #if defined(GLFW_FEATURE_UNAVAILABLE)
        if (error == GLFW_FEATURE_UNAVAILABLE) { return; }
      #endif
        // the clipboard holding no text (an image, files) is not an error: reading it gives nothing. Ctrl+V in any
        // text field asks for it, throwing here ended the program
        if (error == GLFW_FORMAT_UNAVAILABLE) { return; }
        fan::throw_error("GLFW error " + std::to_string(error) + ": " + description);
      });
      glfwInit();
    }
  }

  void init_manager_t::uninitialize() {
    if (glfw_ref_count() > 0 && --glfw_ref_count() == 0) {
      glfwTerminate();
    }
  }

  init_manager_t::cleaner_t::cleaner_t() {
    init_manager_t::initialize();
  }

  init_manager_t::cleaner_t::~cleaner_t() {
    init_manager_t::uninitialize();
  }

  init_manager_t::cleaner_t& init_manager_t::cleaner() {
    static cleaner_t instance;
    return instance;
  }
}

#if defined(FAN_TEST)
// GLFW's own answer knows only the real keyboard. The gui's glfw file asks here too
extern "C++" int fan_test_get_key(GLFWwindow* w, int key) {
  return fan::test::active() ? (fan::test::key_held(key) ? GLFW_PRESS : GLFW_RELEASE) : glfwGetKey(w, key);
}
#endif

namespace fan::window {
  void mouse_button_callback(GLFWwindow* wnd, int button, int action, int mods) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);
    window->key_states[button] = action;
    auto it = window->m_buttons_callback.GetNodeFirst();

    while (it != window->m_buttons_callback.dst) {
      fan::window_t::buttons_data_t cbd;
      cbd.window = window;
      cbd.button = button;
      cbd.state = action;
      cbd.position = window->get_mouse_position();
      window->m_buttons_callback[it](cbd);

      it = it.Next(&window->m_buttons_callback);
    }
  }

  void keyboard_keys_callback(GLFWwindow* wnd, int key, int scancode, int action, int mods) {
    if (key == -1) {
      return;
    }

    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);
    window->key_states[key] = action;

    {
      auto it = window->m_keys_callback.GetNodeFirst();

      while (it != window->m_keys_callback.dst) {
        fan::window_t::keys_data_t cbd;
        cbd.window = window;
        cbd.key = key;
        cbd.state = static_cast<fan::keyboard_state_t>(action);
        cbd.scancode = scancode;
        window->m_keys_callback[it](cbd);
        it = it.Next(&window->m_keys_callback);
      }
    }
    {
      auto it = window->m_key_callback.GetNodeFirst();

      while (it != window->m_key_callback.dst) {

        fan::window_t::key_data_t cbd;
        cbd.window = window;
        window->m_key_callback[it](cbd);
        it = it.Next(&window->m_key_callback);
      }
    }
  }

  void text_callback(GLFWwindow* wnd, unsigned int codepoint) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);
    window->char_pressed = codepoint;
    auto it = window->m_text_callback.GetNodeFirst();

    while (it != window->m_text_callback.dst) {
      fan::window_t::text_data_t cbd;
      cbd.window = window;
      cbd.character = codepoint;
      cbd.state = fan::keyboard_state::press;
      window->m_text_callback[it](cbd);

      it = it.Next(&window->m_text_callback);
    }
  }

  void mouse_position_callback(GLFWwindow* wnd, double xpos, double ypos) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);
    {
      auto it = window->m_mouse_position_callback.GetNodeFirst();

      fan::window_t::mouse_move_data_t cbd;
      cbd.window = window;
      cbd.position = fan::vec2d(xpos, ypos);

      while (it != window->m_mouse_position_callback.dst) {
        window->m_mouse_position_callback[it](cbd);

        it = it.Next(&window->m_mouse_position_callback);
      }
    }
    if (window->previous_mouse_position.x == -0xfff && window->previous_mouse_position.y == -0xfff) {
      window->previous_mouse_position = fan::vec2d(xpos, ypos);
    }
    {
      fan::window_t::mouse_motion_data_t cbd;
      cbd.window = window;
      cbd.motion = fan::vec2d(xpos, ypos) - window->previous_mouse_position;
      auto it = window->m_mouse_motion_callback.GetNodeFirst();
      while (it != window->m_mouse_motion_callback.dst) {
        window->m_mouse_motion_callback[it](cbd);

        it = it.Next(&window->m_mouse_motion_callback);
      }
    }
    window->previous_mouse_position = fan::vec2d(xpos, ypos);
  }

  void close_callback(GLFWwindow* wnd) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);
    auto it = window->m_close_callback.GetNodeFirst();

    while (it != window->m_close_callback.dst) {
      fan::window_t::close_data_t cbd;
      cbd.window = window;
      window->m_close_callback[it](cbd);

      it = it.Next(&window->m_close_callback);
    }
  }

  void resize_callback(GLFWwindow* wnd, int width, int height) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);

    auto it = window->m_resize_callback.GetNodeFirst();
    while (it != window->m_resize_callback.dst) {
      fan::window_t::resize_data_t cbd;
      cbd.window = window;
      cbd.size = fan::vec2i(width, height);
      window->m_resize_callback[it](cbd);

      it = it.Next(&window->m_resize_callback);
    }
  }

  void move_callback(GLFWwindow* wnd, int xpos, int ypos) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);

    auto it = window->m_move_callback.GetNodeFirst();
    while (it != window->m_move_callback.dst) {
      fan::window_t::move_data_t cbd;
      cbd.window = window;
      cbd.position = fan::vec2i(xpos, ypos);
      window->m_move_callback[it](cbd);
      it = it.Next(&window->m_move_callback);
    }
  }


  void scroll_callback(GLFWwindow* wnd, double xoffset, double yoffset) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);

    auto it = window->m_buttons_callback.GetNodeFirst();

    int button = yoffset < 0 ? fan::input::mouse_scroll_down : fan::input::mouse_scroll_up;

    window->key_states[button] = (int)fan::mouse_state::press;
    window->wheel_turned += yoffset;

    while (it != window->m_buttons_callback.dst) {
      fan::window_t::buttons_data_t cbd;
      cbd.window = window;
      cbd.button = button;
      cbd.state = fan::mouse_state::press;
      cbd.position = window->get_mouse_position();
      window->m_buttons_callback[it](cbd);

      it = it.Next(&window->m_buttons_callback);
    }
  }

  void window_focus_callback(GLFWwindow* wnd, int focused) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);
    for (int i = 0; i < GLFW_KEY_LAST; i++) {
      if (window->key_states[i] != -1) {
        window->key_states[i] = GLFW_RELEASE;
      }
    }
  }

  void drop_callback(GLFWwindow* wnd, int count, const char** paths) {
    fan::window_t* window = (fan::window_t*)glfwGetWindowUserPointer(wnd);
    auto it = window->m_drop_callback.GetNodeFirst();

    std::vector<std::string> file_paths;
    for (int i = 0; i < count; ++i) {
      file_paths.push_back(paths[i]);
    }

    while (it != window->m_drop_callback.dst) {
      fan::window_t::drop_data_t cbd;
      cbd.window = window;
      cbd.paths = file_paths;
      window->m_drop_callback[it](cbd);

      it = it.Next(&window->m_drop_callback);
    }
  }
}

#if defined(FAN_WEB_ENGINE)
extern "C" void fan_web_keep_screen_on(int on);
#endif
namespace fan {

  void window_t::open() {
    open(properties_t());
  }

  void window_t::open(std::uint64_t flags) {
    fan::init_manager_t::initialize();
    properties_t props;
    props.flags = flags;
    open(props);
  }

  void window_t::open(const properties_t& props) {
    this->flags = props.flags;
    std::fill(key_states, key_states + std::size(key_states), -1);
    std::fill(prev_key_states, prev_key_states + std::size(prev_key_states), -1);

    fan::vec2i window_size = props.size;
    if (window_size.x == -1 && window_size.y == -1) {
      window_size = resolutions[current_resolution];
    }

  #if FAN_DEBUG >= fan_debug_high
    glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GLFW_TRUE);
  #endif

    if (m_antialiasing_samples > 0) {
      glfwWindowHint(GLFW_SAMPLES, m_antialiasing_samples);
    }

    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);

    if (flags & flags::transparent) {
      glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
      glfwWindowHint(GLFW_TRANSPARENT_FRAMEBUFFER, GLFW_TRUE);
    }

    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    const GLFWvidmode* mode = glfwGetVideoMode(monitor);

    int mx, my;
    glfwGetMonitorPos(monitor, &mx, &my);

    int w = window_size.x;
    int h = window_size.y;
    int x = mx;
    int y = my;
    GLFWmonitor* use_mon = nullptr;

    if (props.open_mode == mode::windowed) {
      // kept inside the work area of the monitor the saved spot is on, so a window left on a second monitor opens
      // there again. A spot on no monitor (one unplugged since) centres it on the primary
      int ax = mx, ay = my, aw = mode->width, ah = mode->height;
      glfwGetMonitorWorkarea(monitor, &ax, &ay, &aw, &ah);
      bool placed = false;
      if (props.position.x != -1 && props.position.y != -1) {
        int count = 0;
        GLFWmonitor** monitors = glfwGetMonitors(&count);
        // the window's middle decides, else its corner (a window hanging off its monitor)
        fan::vec2i probes[] = {
          fan::vec2i(props.position.x + w / 2, props.position.y + h / 2),
          fan::vec2i(props.position.x, props.position.y),
        };
        for (const fan::vec2i& probe : probes) {
          for (int i = 0; i < count && !placed; ++i) {
            int wx, wy, ww, wh;
            glfwGetMonitorWorkarea(monitors[i], &wx, &wy, &ww, &wh);
            if (probe.x >= wx && probe.x < wx + ww && probe.y >= wy && probe.y < wy + wh) {
              ax = wx; ay = wy; aw = ww; ah = wh;
              placed = true;
            }
          }
          if (placed) {
            break;
          }
        }
      }
      if (placed) {
        x = props.position.x;
        y = props.position.y;
      }
      else {
        x = ax + (aw - w) / 2;
        y = ay + (ah - h) / 2;
      }

      // the position is the inside of the window: on Windows the title bar is above it
    #if defined(fan_platform_windows)
      int title = 31;
    #else
      int title = 0;
    #endif
      w = std::max(1, std::min(w, aw));
      h = std::max(1, std::min(h, ah - title));
      x = std::min(std::max(x, ax), ax + aw - w);
      y = std::min(std::max(y, ay + title), ay + ah - h);
    }
    else if (props.open_mode == mode::fullscreen) {
      x = 0;
      y = 0;
      w = mode->width;
      h = mode->height;
      use_mon = monitor;
    }
    else if (props.open_mode == mode::borderless) {
      glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
      w = mode->width;
      h = mode->height;
      x = mx;
      y = my;
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfw_window = glfwCreateWindow(w, h, props.name.c_str(), use_mon, nullptr);
  #if defined(fan_platform_unix)
    // a full screen window minimized itself whenever something else took the focus for a moment, like wl-paste
    // reading the clipboard on GNOME (it opens a window of its own to do that)
    if (glfw_window) {
      glfwSetWindowAttrib(glfw_window, GLFW_AUTO_ICONIFY, GLFW_FALSE);
    }
  #endif

    if (glfw_window == nullptr) {
      glfwTerminate();
    #if !defined(__wasm__)
      fan::throw_error("failed to create window:", glfwGetError(NULL));
    #endif
    }

    if (glfw_window) {
#if defined(fan_platform_windows)
      HWND hwnd = glfwGetWin32Window(glfw_window);
      SetClassLongPtr(hwnd, GCLP_HBRBACKGROUND, reinterpret_cast<LONG_PTR>(GetStockObject(BLACK_BRUSH)));
      BOOL dark_mode = TRUE;
      DwmSetWindowAttribute(hwnd, 20, &dark_mode, sizeof(dark_mode));
#endif

      if (use_mon) {
        glfwSetWindowMonitor(glfw_window, use_mon, 0, 0, w, h, GLFW_DONT_CARE);
      }
    }

    if (use_mon == nullptr) {
      glfwSetWindowPos(glfw_window, x, y);
      // maximized on the monitor it was just put on; the size and spot above are what restoring it goes back to
      if (props.open_mode == mode::windowed && props.maximized) {
        glfwMaximizeWindow(glfw_window);
      }
    }

    glfwSetWindowUserPointer(glfw_window, this);

  #if defined(fan_platform_windows)
    apply_window_theme();
    if (flags & flags::topmost) {
      set_topmost();
    }
    if (flags & flags::click_through) {
      make_click_through();
    }
  #endif

    glfwSetMouseButtonCallback(glfw_window, fan::window::mouse_button_callback);
    glfwSetKeyCallback(glfw_window, fan::window::keyboard_keys_callback);
    glfwSetCharCallback(glfw_window, fan::window::text_callback);
    glfwSetWindowPosCallback(glfw_window, fan::window::move_callback);
    glfwSetWindowSizeCallback(glfw_window, fan::window::resize_callback);
    glfwSetWindowCloseCallback(glfw_window, fan::window::close_callback);
    glfwSetCursorPosCallback(glfw_window, fan::window::mouse_position_callback);
    glfwSetScrollCallback(glfw_window, fan::window::scroll_callback);
    glfwSetDropCallback(glfw_window, fan::window::drop_callback);
  #if !defined(__wasm__)
    glfwInitHint(GLFW_JOYSTICK_HAT_BUTTONS, GLFW_TRUE);
  #endif
    display_mode = props.open_mode;
  }

  void window_t::close() {
    if (glfw_window) {
      glfwMakeContextCurrent(nullptr);
      glfwDestroyWindow(glfw_window);
      glfw_window = nullptr;
      fan::init_manager_t::uninitialize();
    }
  }

  void window_t::make_context_current() {
    glfwMakeContextCurrent(*this);
  }

  void window_t::handle_key_states() {
    if (key_states[fan::mouse_scroll_up] == GLFW_PRESS) {
      key_states[fan::mouse_scroll_up] = GLFW_RELEASE;
    }
    if (key_states[fan::mouse_scroll_down] == GLFW_PRESS) {
      key_states[fan::mouse_scroll_down] = GLFW_RELEASE;
    }
    for (std::size_t i = 0; i < std::size(key_states); ++i) {
      int curr = key_states[i];
      int prev = prev_key_states[i];
      if (curr == GLFW_PRESS) {
        if (prev == GLFW_PRESS || prev == GLFW_REPEAT) {
          key_states[i] = GLFW_REPEAT;
        }
        else {
          key_states[i] = GLFW_PRESS;
        }
      }
      else if (curr == GLFW_RELEASE) {
        if (prev == GLFW_PRESS || prev == GLFW_REPEAT) {
          key_states[i] = GLFW_RELEASE;
        }
        else {
          key_states[i] = -1;
        }
      }
    }

    int present = glfwJoystickPresent(GLFW_JOYSTICK_1);
    if (present) {
      int button_count;
      const unsigned char* buttons = glfwGetJoystickButtons(GLFW_JOYSTICK_1, &button_count);
      // the pad belongs to the window in front: a game played beside this one pressed Start here too (opened the
      // settings). Not focused, every button counts as up
      bool pad_focused = glfwGetWindowAttrib(glfw_window, GLFW_FOCUSED) == GLFW_TRUE;

      for (int i = fan::gamepad_a; i <= fan::gamepad_left; ++i) {
        int index = i - fan::gamepad_a;
        if (index >= button_count) {
          continue;
        }

        int prev = prev_key_states[i];
        int physical = pad_focused ? buttons[index] : GLFW_RELEASE;

        if (physical == GLFW_PRESS) {
          if (prev == GLFW_PRESS || prev == GLFW_REPEAT) {
            key_states[i] = GLFW_REPEAT;
          }
          else {
            key_states[i] = GLFW_PRESS;
          }
        }
        else {
          if (prev == GLFW_PRESS || prev == GLFW_REPEAT) {
            key_states[i] = GLFW_RELEASE;
          }
          else {
            key_states[i] = -1;
          }
        }
      }
    }
    {
      auto it = m_mouse_down_callbacks.GetNodeFirst();
      while (it != m_mouse_down_callbacks.dst) {
        m_mouse_down_callbacks.StartSafeNext(it);

        for (int b = 0; b < 3; ++b) {
          int st = key_states[b];
          if (st == fan::keyboard_state::press || st == fan::keyboard_state::repeat) {
            buttons_data_t cbd;
            cbd.window = this;
            cbd.position = get_mouse_position();
            cbd.button = b;
            cbd.state = st;
            m_mouse_down_callbacks[it](cbd);
          }
        }

        it = m_mouse_down_callbacks.EndSafeNext();
      }
    }
    {
      auto it = m_key_down_callbacks.GetNodeFirst();
      while (it != m_key_down_callbacks.dst) {
        m_key_down_callbacks.StartSafeNext(it);

        for (int k = fan::key_first; k <= fan::input_last; ++k) {
          int st = key_states[k];
          if (st == fan::keyboard_state::press || st == fan::keyboard_state::repeat) {
            fan::window_t::keys_data_t cbd;
            cbd.window = this;
            cbd.scancode = fan::window::input::convert_fan_to_scancode(k);
            cbd.key = k;
            cbd.state = (decltype(cbd.state))st;
            m_key_down_callbacks[it](cbd);
          }
        }

        it = m_key_down_callbacks.EndSafeNext();
      }
    }
  }


  std::uint32_t window_t::handle_events() {
    f64_t current_frame_time = glfwGetTime();
    m_delta_time = current_frame_time - last_frame_time;
    /*if (m_delta_time >= 0.3) {
    #if FAN_DEBUG >= 4
        fan::print_impl("framerate too low, overriding delta time");
    #endif
        m_delta_time = 1.0 / 256.0;
    }*/
    last_frame_time = current_frame_time;
  #if defined(FAN_TEST)
    if (fan::test::active()) {
      fan::test::next_frame();
      m_delta_time = fan::test::frame_seconds;
    }
  #endif

    std::memcpy(prev_key_states, key_states, sizeof(key_states));
    char_pressed = 0;
    glfwPollEvents();
  #if defined(FAN_TEST)
    for (auto& event : std::exchange(fan::test::pending_input(), {})) {
      event();
    }
  #endif
    handle_key_states();
    return 0;
  }

  window_t::key_handle_t window_t::add_key_callback(int key, keyboard_state_t st,
    std::function<void(const key_data_t&)> fn) {
    using handle_t = window_t::key_handle_t;
    using fn_t = typename handle_t::fn_t;
    using add_fn = typename handle_t::add_fn;
    using rem_fn = typename handle_t::remove_fn;

    add_fn add = [key, st](window_t* w, fn_t cb) {
      auto nr = w->m_key_callback.NewNodeLast();
      w->m_key_callback[nr] = [cb, key, st](const key_data_t& d) {
        if (d.window->key_state(key) == st) {
          cb(d.window, d);
        }
      };
      return nr;
    };
    rem_fn remove = [](window_t* w, key_callback_NodeReference_t nr) {
      w->m_key_callback.unlrec(nr);
    };
    return handle_t(
      this,
      std::move(add),
      std::move(remove),
      [fn](window_t*, const key_data_t& d) { fn(d); }
    );
  }

  window_t::buttons_handle_t window_t::on_mouse_click(std::uint16_t button, buttons_cb_t fn) {
    return add_buttons_callback([=](const buttons_data_t& d) {
      if (d.button == button && d.state == fan::mouse_state::press) {
        fn(d);
      }
    });
  }

  window_t::mouse_down_handle_t window_t::on_mouse_down(std::uint16_t button, buttons_cb_t fn) {
    using handle_t = window_t::mouse_down_handle_t;
    using fn_t = typename handle_t::fn_t;
    using add_fn = typename handle_t::add_fn;
    using rem_fn = typename handle_t::remove_fn;

    add_fn add = [button](window_t* w, fn_t cb) {
      auto nr = w->m_mouse_down_callbacks.NewNodeLast();
      w->m_mouse_down_callbacks[nr] = [cb, button](const buttons_data_t& d) {
        int ks = d.window->key_state(button);
        if (ks == fan::mouse_state::press || ks == fan::mouse_state::repeat) {
          cb(d.window, d);
        }
      };
      return nr;
    };
    rem_fn remove = [](window_t* w, mouse_down_callbacks_NodeReference_t nr) {
      w->m_mouse_down_callbacks.unlrec(nr);
    };
    return handle_t(
      this,
      std::move(add),
      std::move(remove),
      [fn](window_t*, const buttons_data_t& d) { fn(d); }
    );
  }

  window_t::buttons_handle_t window_t::on_mouse_up(std::uint16_t button, buttons_cb_t fn) {
    return add_buttons_callback([=](const buttons_data_t& d) {
      if (d.button == button && d.state == fan::mouse_state::release) {
        fn(d);
      }
    });
  }

  window_t::key_handle_t window_t::on_key_click(int key, key_cb_t fn) {
    return add_key_callback(key, fan::keyboard_state::press, fn);
  }

  window_t::key_handle_t window_t::on_key_down(int key, key_cb_t fn) {
    return add_key_callback(key, fan::keyboard_state::repeat, fn);
  }

  window_t::key_handle_t window_t::on_key_up(int key, key_cb_t fn) {
    return add_key_callback(key, fan::keyboard_state::release, fn);
  }

  window_t::mouse_move_handle_t window_t::on_mouse_move(mouse_move_cb_t fn) {
    return add_mouse_move_callback(fn);
  }

  window_t::resize_handle_t window_t::on_resize(resize_cb_t fn) {
    return add_resize_callback(fn);
  }

  window_t::drop_handle_t window_t::on_drop(drop_cb_t fn) {
    using handle_t = window_t::drop_handle_t;
    using fn_t = typename handle_t::fn_t;
    using add_fn = typename handle_t::add_fn;
    using rem_fn = typename handle_t::remove_fn;

    add_fn add = [fn](window_t* w, fn_t cb) {
      auto nr = w->m_drop_callback.NewNodeLast();
      w->m_drop_callback[nr] = fn;
      return nr;
    };
    rem_fn remove = [](window_t* w, drop_callback_NodeReference_t nr) {
      w->m_drop_callback.unlrec(nr);
    };

    return handle_t(
      this,
      std::move(add),
      std::move(remove),
      [fn](window_t*, const drop_data_t& d) { fn(d); }
    );
  }

  fan::vec2i window_t::get_size() const {
    fan::vec2i window_size;
    glfwGetWindowSize(glfw_window, &window_size.x, &window_size.y);
    return window_size;
  }
  fan::vec2 window_t::get_pixel_scale() const {
    fan::vec2i size = get_size(), pixels;
    glfwGetFramebufferSize(glfw_window, &pixels.x, &pixels.y);
    return size.x > 0 && size.y > 0 && pixels.x > 0 && pixels.y > 0 ? fan::vec2(pixels) / fan::vec2(size) : fan::vec2(1);
  }

  void window_t::set_size(const fan::vec2i& window_size) {
    glfwSetWindowSize(glfw_window, window_size.x, window_size.y);
  }

  fan::vec2 window_t::get_position() const {
    int xpos, ypos;
    glfwGetWindowPos(glfw_window, &xpos, &ypos);
    return fan::vec2(xpos, ypos);
  }

  bool window_t::is_maximized() const {
    return glfw_window && glfwGetWindowAttrib(glfw_window, GLFW_MAXIMIZED) == GLFW_TRUE;
  }

  bool window_t::is_minimized() const {
    return glfw_window && glfwGetWindowAttrib(glfw_window, GLFW_ICONIFIED) == GLFW_TRUE;
  }

  void window_t::minimize() {
    if (glfw_window) {
      glfwIconifyWindow(glfw_window);
    }
  }

  void window_t::set_position(const fan::vec2& position) {
  #if defined(fan_platform_windows)
    GLFWmonitor* m = get_current_monitor();
    int mx, my;
    glfwGetMonitorPos(m, &mx, &my);
    int l, top, r, b;
    glfwGetWindowFrameSize(glfw_window, &l, &top, &r, &b);
    if (top == 0) top = 31;
    fan::vec2 clamped = position;
    if (clamped.y < my + top) clamped.y = my + top;
    glfwSetWindowPos(glfw_window, clamped.x, clamped.y);
  #else
    glfwSetWindowPos(glfw_window, position.x, position.y);
  #endif
  }

  GLFWmonitor* window_t::get_current_monitor() {
    int window_x, window_y, window_width, window_height;
    glfwGetWindowPos(glfw_window, &window_x, &window_y);
    glfwGetWindowSize(glfw_window, &window_width, &window_height);

    int monitor_count;
    GLFWmonitor** monitors = glfwGetMonitors(&monitor_count);

    GLFWmonitor* best_monitor = nullptr;
    int best_area = 0;

    for (int i = 0; i < monitor_count; i++) {
      const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
      int monitor_x, monitor_y;
      glfwGetMonitorPos(monitors[i], &monitor_x, &monitor_y);

      int overlap_x = std::max(0, std::min(window_x + window_width, monitor_x + mode->width) - std::max(window_x, monitor_x));
      int overlap_y = std::max(0, std::min(window_y + window_height, monitor_y + mode->height) - std::max(window_y, monitor_y));
      int overlap_area = overlap_x * overlap_y;

      if (overlap_area > best_area) {
        best_area = overlap_area;
        best_monitor = monitors[i];
      }
    }

    return best_monitor ? best_monitor : glfwGetPrimaryMonitor();
  }

  fan::vec2 window_t::get_primary_monitor_resolution() {
    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    const GLFWvidmode* mode = glfwGetVideoMode(monitor);
    return { mode->width, mode->height };
  }

  fan::vec2 window_t::get_current_monitor_resolution() {
    GLFWmonitor* monitor = get_current_monitor();
    const GLFWvidmode* mode = glfwGetVideoMode(monitor);
    return { mode->width, mode->height };
  }

  void window_t::save_windowed_state() {
    if (display_mode != (std::uint8_t)mode::windowed) {
      return;
    }
    windowed_maximized = glfwGetWindowAttrib(glfw_window, GLFW_MAXIMIZED) == GLFW_TRUE;
    glfwGetWindowPos(glfw_window, &windowed_position.x, &windowed_position.y);
    glfwGetWindowSize(glfw_window, &windowed_size.x, &windowed_size.y);
    windowed_saved = windowed_size.x > 0 && windowed_size.y > 0;
  }

  void window_t::set_windowed() {
    if (compact) {
      set_compact(false);
      return;
    }
    // back to the window as it was before borderless or full screen: its place, its size, maximized or not. It was
    // given its current size (the whole monitor) before
    if (windowed_saved && display_mode != (std::uint8_t)mode::windowed) {
      glfwSetWindowAttrib(glfw_window, GLFW_DECORATED, GLFW_TRUE);
      glfwSetWindowMonitor(glfw_window, nullptr, windowed_position.x, windowed_position.y, windowed_size.x, windowed_size.y, GLFW_DONT_CARE);
      if (windowed_maximized) {
        glfwMaximizeWindow(glfw_window);
      }
      display_mode = mode::windowed;
      return;
    }
    GLFWmonitor* m = get_current_monitor();
    const GLFWvidmode* vm = glfwGetVideoMode(m);

    fan::vec2i size = get_size();

    int mx, my;
    glfwGetMonitorPos(m, &mx, &my);

    glfwSetWindowAttrib(glfw_window, GLFW_DECORATED, GLFW_TRUE);
    glfwPollEvents();

    int l, top, r, b;
    glfwGetWindowFrameSize(glfw_window, &l, &top, &r, &b);
    if (top == 0) top = 31;

    // shrink if too large to fit with title bar
    size.y = std::min(size.y, vm->height - top);
    size.x = std::min(size.x, vm->width);

    // center
    int x = mx + (vm->width - size.x) / 2;
    int y = my + (vm->height - size.y) / 2;

    x = std::clamp(x, mx, mx + vm->width - size.x);
    y = std::clamp(y, my + top, my + vm->height - size.y);

    glfwSetWindowMonitor(
      glfw_window,
      nullptr,
      x,
      y,
      size.x,
      size.y,
      vm->refreshRate
    );

    display_mode = mode::windowed;
  }

  void window_t::set_compact(bool on, fan::vec2i size) {
    if (on == compact) {
      return;
    }
    if (on) {
      if (display_mode != (std::uint8_t)mode::windowed) {
        set_windowed();
      }
      save_windowed_state();
      if (windowed_maximized) {
        glfwRestoreWindow(glfw_window);
      }
      compact = true;
      // Wayland doesn't let a program move its own window: there it keeps its frame, the compositor moves and sizes it
      if (!is_wayland()) {
        glfwSetWindowAttrib(glfw_window, GLFW_DECORATED, GLFW_FALSE);
      }
      glfwSetWindowAttrib(glfw_window, GLFW_FLOATING, GLFW_TRUE);
      int wx = 0, wy = 0, ww = 0, wh = 0;
      glfwGetMonitorWorkarea(get_current_monitor(), &wx, &wy, &ww, &wh);
      size.x = std::min(size.x, ww);
      size.y = std::min(size.y, wh);
      int margin = 16;
      glfwSetWindowMonitor(glfw_window, nullptr, wx + ww - size.x - margin, wy + wh - size.y - margin, size.x, size.y, GLFW_DONT_CARE);
      return;
    }
    compact = false;
    glfwSetWindowAttrib(glfw_window, GLFW_FLOATING, GLFW_FALSE);
    glfwSetWindowAttrib(glfw_window, GLFW_DECORATED, GLFW_TRUE);
    if (windowed_saved) {
      glfwSetWindowMonitor(glfw_window, nullptr, windowed_position.x, windowed_position.y, windowed_size.x, windowed_size.y, GLFW_DONT_CARE);
      if (windowed_maximized) {
        glfwMaximizeWindow(glfw_window);
      }
    }
  }

  void window_t::set_fullscreen() {
    if (display_mode == (std::uint8_t)mode::fullscreen) {
      return;
    }
    set_compact(false);

    save_windowed_state();
    GLFWmonitor* monitor = get_current_monitor();
    const GLFWvidmode* vm = glfwGetVideoMode(monitor);

    glfwSetWindowMonitor(
      glfw_window,
      monitor,
      0,
      0,
      vm->width,
      vm->height,
      vm->refreshRate
    );

    glfwSetWindowAttrib(glfw_window, GLFW_DECORATED, GLFW_FALSE);

    display_mode = (std::uint8_t)mode::fullscreen;
  }

  void window_t::set_borderless() {
    if (display_mode == (std::uint8_t)mode::borderless) {
      return;
    }
    set_compact(false);

    save_windowed_state();
    GLFWmonitor* monitor = get_current_monitor();
    const GLFWvidmode* vm = glfwGetVideoMode(monitor);

  #if defined(fan_platform_unix)
    // Linux: the window manager's own full screen, at the monitor's current mode (no mode switch). A window moved
    // and sized to the monitor's pixels came out wrong: Wayland doesn't let a program place its window, and its
    // sizes are scaled ones, so the picture was stretched or cut, and a maximized window kept its old size
    if (windowed_maximized) {
      glfwRestoreWindow(glfw_window);
    }
    glfwSetWindowMonitor(glfw_window, monitor, 0, 0, vm->width, vm->height, vm->refreshRate);
  #else
    glfwSetWindowAttrib(glfw_window, GLFW_DECORATED, GLFW_FALSE);

    int mx, my;
    glfwGetMonitorPos(monitor, &mx, &my);

    glfwSetWindowMonitor(
      glfw_window,
      nullptr,
      mx,
      my,
      vm->width,
      vm->height,
      vm->refreshRate
    );
  #endif


    display_mode = (std::uint8_t)mode::borderless;
  }


  void window_t::set_cursor(int flag) {
    glfwSetInputMode(*this, GLFW_CURSOR, flag == 0 ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
  }

  void window_t::set_raw_mouse(bool on) {
    if (glfwRawMouseMotionSupported()) {
      glfwSetInputMode(*this, GLFW_RAW_MOUSE_MOTION, on ? GLFW_TRUE : GLFW_FALSE);
    }
  }

  void window_t::toggle_cursor() {
    bool disabled = !is_cursor_enabled();
    set_cursor(disabled);
  }
  bool window_t::is_cursor_enabled() const {
    return glfwGetInputMode(*this, GLFW_CURSOR) != GLFW_CURSOR_DISABLED;
  }

  void window_t::set_display_mode(int mode) {
  #if defined(FAN_TEST)
    // full screen shows the window
    if (fan::test::hidden()) {
      return;
    }
  #endif
    switch (mode) {
    case mode::windowed: {
      set_windowed();
      break;
    }
    case mode::fullscreen: {
      set_fullscreen();
      break;
    }
    case mode::borderless: {
      set_borderless();
      break;
    }
    default: {
      fan::throw_error("invalid mode");
      break;
    }
    }
  }

  fan::vec2d window_t::get_mouse_position() const {
  #if defined(FAN_TEST)
    if (fan::test::active()) {
      return fan::vec2d(fan::test::mouse().x, fan::test::mouse().y);
    }
  #endif
    fan::vec2d mouse_pos;
    glfwGetCursorPos(glfw_window, &mouse_pos.x, &mouse_pos.y);
    return mouse_pos;
  }

  int window_t::key_state(int key) const {
    return key_states[key];
  }

  bool window_t::key_pressed(int key, int press) const {
  #if defined(FAN_TEST)
    return fan_test_get_key(glfw_window, key) == press;
  #else
    return glfwGetKey(glfw_window, key) == press;
  #endif
  }

  static int used_gamepad = GLFW_JOYSTICK_1;

#if defined(fan_platform_linux)
  // Valve's controllers by their raw messages, read when the gamepad is asked for
  struct steam_pads_t {
    using clock_t = std::chrono::steady_clock;
    struct pad_t {
      std::string path;
      steam_controller::kind_e kind;
      int fd = -1;
      bool here = false;
      fan::gamepad_state_t state;
      clock_t::time_point told, heard;
    };
    std::vector<pad_t> pads;
    bool forbidden = false;
    clock_t::time_point looked;

    static void tell(pad_t& pad, const steam_controller::command_t& c) {
      ioctl(pad.fd, HIDIOCSFEATURE(c.size), c.bytes);
    }
    void look() {
      auto now = clock_t::now();
      if (now - looked < std::chrono::seconds(2)) {
        return;
      }
      looked = now;
      forbidden = false;
      std::error_code ec;
      for (std::filesystem::directory_iterator it("/sys/class/hidraw", ec), end; !ec && it != end; it.increment(ec)) {
        std::string path = "/dev/" + it->path().filename().string();
        if (std::any_of(pads.begin(), pads.end(), [&](const pad_t& pad) { return pad.path == path; })) {
          continue;
        }
        std::ifstream about(it->path() / "device/uevent");
        unsigned bus = 0, vendor = 0, product = 0;
        for (std::string line; std::getline(about, line); ) {
          if (line.starts_with("HID_ID=") && std::sscanf(line.c_str() + 7, "%x:%x:%x", &bus, &vendor, &product) == 3) {
            break;
          }
        }
        auto kind = steam_controller::kind_of(vendor, product);
        if (kind == steam_controller::kind_e::none) {
          continue;
        }
        std::ifstream in(it->path() / "device/report_descriptor", std::ios::binary);
        std::string descriptor((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (!steam_controller::is_controller_interface((const std::uint8_t*)descriptor.data(), descriptor.size())) {
          continue;
        }
        int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) {
          forbidden |= errno == EACCES || errno == EPERM;
          continue;
        }
        pads.push_back({.path = path, .kind = kind, .fd = fd});
      }
    }
    void read() {
      look();
      auto now = clock_t::now();
      for (auto& pad : pads) {
        std::uint8_t data[128];
        ssize_t n;
        // a few at most, so a flood of them holds nothing up
        for (int i = 0; i < 64 && (n = ::read(pad.fd, data, sizeof(data))) != 0; ++i) {
          if (n < 0) {
            if (errno != EAGAIN && errno != EINTR) {
              ::close(pad.fd);
              pad.fd = -1;
            }
            break;
          }
          auto said = steam_controller::read(pad.kind, data, (std::size_t)n, pad.state);
          if (said == steam_controller::said_e::nothing) {
            continue;
          }
          pad.here = said == steam_controller::said_e::state;
          if (!pad.here) {
            pad.state = {};
            pad.told = {};
          }
          else if (now - pad.heard > std::chrono::seconds(1)) {
            pad.told = {}; // it slept or is a new one at the same receiver
          }
          pad.heard = now;
        }
        // said again now and then: they fall back on their own, and Steam may have changed it
        if (pad.fd >= 0 && pad.here && now - pad.heard < std::chrono::seconds(1) && now - pad.told > std::chrono::seconds(3)) {
          pad.told = now;
          tell(pad, steam_controller::no_keys(pad.kind));
          tell(pad, steam_controller::no_mouse(pad.kind));
        }
      }
      std::erase_if(pads, [](const pad_t& pad) { return pad.fd < 0; });
    }
    void release() {
      for (auto& pad : pads) {
        if (pad.told != clock_t::time_point {}) {
          tell(pad, steam_controller::keys_again(pad.kind));
          tell(pad, steam_controller::mouse_again(pad.kind));
        }
        ::close(pad.fd);
      }
      pads.clear();
      looked = {};
    }
    ~steam_pads_t() { release(); }
  };
  static steam_pads_t steam_pads;
#endif
  static constexpr int steam_gamepad = GLFW_JOYSTICK_LAST + 1, last_gamepad = steam_gamepad + 7;

  static bool read_gamepad(int id, fan::gamepad_state_t& state) {
    state = {};
    if (id >= steam_gamepad) {
    #if defined(fan_platform_linux)
      std::size_t at = id - steam_gamepad;
      if (at < steam_pads.pads.size() && steam_pads.pads[at].here) {
        state = steam_pads.pads[at].state;
        return true;
      }
    #endif
      return false;
    }
    GLFWgamepadstate pad;
    if (!glfwJoystickIsGamepad(id) || !glfwGetGamepadState(id, &pad)) {
      return false;
    }
    using pad_t = fan::gamepad_state_t;
    static constexpr std::pair<int, std::uint16_t> buttons[] = {
      {GLFW_GAMEPAD_BUTTON_A, pad_t::a}, {GLFW_GAMEPAD_BUTTON_B, pad_t::b}, {GLFW_GAMEPAD_BUTTON_X, pad_t::x}, {GLFW_GAMEPAD_BUTTON_Y, pad_t::y},
      {GLFW_GAMEPAD_BUTTON_LEFT_BUMPER, pad_t::left_shoulder}, {GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER, pad_t::right_shoulder},
      {GLFW_GAMEPAD_BUTTON_BACK, pad_t::back}, {GLFW_GAMEPAD_BUTTON_START, pad_t::start}, {GLFW_GAMEPAD_BUTTON_GUIDE, pad_t::guide},
      {GLFW_GAMEPAD_BUTTON_LEFT_THUMB, pad_t::left_stick}, {GLFW_GAMEPAD_BUTTON_RIGHT_THUMB, pad_t::right_stick},
      {GLFW_GAMEPAD_BUTTON_DPAD_UP, pad_t::up}, {GLFW_GAMEPAD_BUTTON_DPAD_RIGHT, pad_t::right},
      {GLFW_GAMEPAD_BUTTON_DPAD_DOWN, pad_t::down}, {GLFW_GAMEPAD_BUTTON_DPAD_LEFT, pad_t::left}
    };
    for (auto [from, to] : buttons) {
      state.buttons |= pad.buttons[from] == GLFW_PRESS ? to : 0;
    }
    auto trigger = [&](int axis) { return (std::uint8_t)std::lround(std::clamp((pad.axes[axis] + 1.f) / 2.f, 0.f, 1.f) * 255.f); };
    auto stick = [&](int axis, f32_t way) { return (std::int16_t)std::lround(std::clamp(pad.axes[axis] * way, -1.f, 1.f) * 32767.f); };
    state.left_trigger = trigger(GLFW_GAMEPAD_AXIS_LEFT_TRIGGER);
    state.right_trigger = trigger(GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER);
    state.left_x = stick(GLFW_GAMEPAD_AXIS_LEFT_X, 1.f);
    state.left_y = stick(GLFW_GAMEPAD_AXIS_LEFT_Y, -1.f);
    state.right_x = stick(GLFW_GAMEPAD_AXIS_RIGHT_X, 1.f);
    state.right_y = stick(GLFW_GAMEPAD_AXIS_RIGHT_Y, -1.f);
    return true;
  }

  void window_t::release_gamepad() {
  #if defined(fan_platform_linux)
    steam_pads.release();
  #endif
  }

  bool window_t::get_gamepad(fan::gamepad_state_t& state) const {
  #if defined(fan_platform_linux)
    steam_pads.read();
  #endif
    bool found = read_gamepad(used_gamepad, state);
    if (found && state.is_used()) {
      return true;
    }
    for (int id = GLFW_JOYSTICK_1; id <= last_gamepad; ++id) {
      fan::gamepad_state_t other;
      if (id != used_gamepad && read_gamepad(id, other) && (!found || other.is_used())) {
        used_gamepad = id;
        state = other;
        found = true;
        if (other.is_used()) {
          break;
        }
      }
    }
    return found;
  }

  std::string window_t::gamepad_names() const {
    std::string names;
    for (int id = GLFW_JOYSTICK_1; id <= GLFW_JOYSTICK_LAST; ++id) {
      if (glfwJoystickIsGamepad(id)) {
        const char* name = glfwGetGamepadName(id);
        names += (names.empty() ? "" : ", ") + std::string(name ? name : "?") + (id == used_gamepad ? " (in use)" : "");
      }
    #if !defined(FAN_WEB_ENGINE)
      else if (glfwJoystickPresent(id)) {
        const char* name = glfwGetJoystickName(id), *kind = glfwGetJoystickGUID(id);
        names += (names.empty() ? "" : ", ") + std::string(name ? name : "?") + " (not known, " + (kind ? kind : "") + ")";
      }
    #endif
    }
  #if defined(fan_platform_linux)
    for (std::size_t i = 0; i < steam_pads.pads.size(); ++i) {
      if (steam_pads.pads[i].here) {
        names += (names.empty() ? "" : ", ") + std::string("Steam's controller, read here") + (steam_gamepad + (int)i == used_gamepad ? " (in use)" : "");
      }
    }
    if (steam_pads.forbidden) {
      names += (names.empty() ? "" : ", ") + std::string("Steam's controller, not allowed to read it (the udev rules of steam-devices are missing)");
    }
  #endif
    return names;
  }

  fan::vec2 window_t::get_gamepad_axis(int key) const {
    fan::vec2 axis = 0;

    if (glfwGetWindowAttrib(glfw_window, GLFW_FOCUSED) != GLFW_TRUE) {
      return axis; // the pad is the focused window's
    }
    int axes_count;
    const float* axes = glfwGetJoystickAxes(GLFW_JOYSTICK_1, &axes_count);
    if (!axes || axes_count == 0) {
      return axis;
    }

    auto norm_trigger = [](f32_t v) {
      if (v <= -1.f) {
        return 0.f;
      }
      return (v + 1.f) * 0.5f;
    };

    switch (key) {
    case fan::gamepad_left_thumb:
    {
      if (axes_count > 1) {
        axis.x = axes[0];
        axis.y = axes[1];
      }
      break;
    }
    case fan::gamepad_right_thumb:
    {
      if (axes_count > 3) {
        axis.x = axes[2];
        axis.y = axes[3];
      }
      break;
    }
    case fan::gamepad_l2:
    {
      if (axes_count > 4) {
        axis.x = norm_trigger(axes[4]);
      }
      break;
    }
    case fan::gamepad_r2:
    {
      if (axes_count > 5) {
        axis.x = norm_trigger(axes[5]);
      }
      break;
    }
    }

    return axis;
  }

  std::uint8_t window_t::get_antialiasing() const {
    return m_antialiasing_samples;
  }
  void window_t::set_antialiasing(int samples) {
    if (samples < 0) {
      samples = 0;
    }

    m_antialiasing_samples = samples;

    if (glfw_window != nullptr) {
      fan::throw_error_impl("Call before making window");
    }
  }
  void window_t::set_name(const std::string& name) {
    glfwSetWindowTitle(glfw_window, name.c_str());
  }
  void window_t::set_icon(const fan::image::info_t& icon_info) {
    GLFWimage icon;
    icon.width = icon_info.size.x;
    icon.height = icon_info.size.y;
    icon.pixels = (decltype(icon.pixels))icon_info.data;
    glfwSetWindowIcon(glfw_window, 1, &icon);
  }

  void window_t::swap_buffers() {
    glfwSwapBuffers(glfw_window);
  }

  void window_t::set_should_close(bool flag) {
    glfwSetWindowShouldClose(*this, flag);
  }
  bool window_t::should_close() const {
    return glfwWindowShouldClose(*this);
  }

  GLFWglproc window_t::get_proc_address(const std::string_view func_name) {
    return glfwGetProcAddress(func_name.data());
  }

  void window_t::set_error_callback(GLFWerrorfun callback) {
    glfwSetErrorCallback(callback);
  }

  void window_t::show() {
  #if defined(FAN_TEST)
    // Wayland draws only into a window that is shown
    if (fan::test::hidden() && !is_wayland()) {
      return;
    }
  #endif
    glfwShowWindow(*this);
  }

  void window_t::hide() {
    flags |= flags::hidden;
    glfwHideWindow(*this);
  }

  bool window_t::is_focused() {
    return glfwGetWindowAttrib(*this, GLFW_FOCUSED) == GLFW_TRUE;
  }
  void window_t::set_focus_on_show(bool focus) {
    glfwSetWindowAttrib(*this, GLFW_FOCUS_ON_SHOW, focus ? GLFW_TRUE : GLFW_FALSE);
  }

  bool window_t::is_wayland() const {
  #if GLFW_VERSION_MAJOR > 3 || (GLFW_VERSION_MAJOR == 3 && GLFW_VERSION_MINOR >= 4)
    return glfwGetPlatform() == GLFW_PLATFORM_WAYLAND;
  #else
    return false;
  #endif
  }

#if defined(fan_platform_unix) && defined(__HAVE_WAYLAND)
  // KWin runs a small script given to it over D-Bus, that is its way to move windows from outside
  namespace kwin {
    // a connection of its own: the screen capture uses the shared one in another thread
    struct bus_t {
      DBusConnection* bus = dbus_bus_get_private(DBUS_BUS_SESSION, nullptr);
      bus_t() {
        if (bus) {
          dbus_connection_set_exit_on_disconnect(bus, FALSE);
        }
      }
      bus_t(const bus_t&) = delete;
      bus_t& operator=(const bus_t&) = delete;
      ~bus_t() {
        if (bus) {
          dbus_connection_close(bus);
          dbus_connection_unref(bus);
        }
      }
      // the number it answers with (0 without one), nothing when it did not work
      std::optional<int> call(const std::string& path, const char* interface, const char* method, std::initializer_list<std::string> texts = {}, const char* to = "org.kde.KWin") {
        if (!bus) {
          return {};
        }
        DBusMessage* message = dbus_message_new_method_call(to, path.c_str(), interface, method);
        if (!message) {
          return {};
        }
        dbus_message_set_auto_start(message, FALSE);
        DBusMessageIter in;
        dbus_message_iter_init_append(message, &in);
        for (const std::string& text : texts) {
          const char* p = text.c_str();
          dbus_message_iter_append_basic(&in, DBUS_TYPE_STRING, &p);
        }
        DBusMessage* answer = dbus_connection_send_with_reply_and_block(bus, message, 500, nullptr);
        dbus_message_unref(message);
        if (!answer) {
          return {};
        }
        int number = 0;
        DBusMessageIter out;
        if (dbus_message_iter_init(answer, &out)) {
          if (int type = dbus_message_iter_get_arg_type(&out); type == DBUS_TYPE_INT32) {
            dbus_int32_t value = 0;
            dbus_message_iter_get_basic(&out, &value);
            number = value;
          }
          else if (type == DBUS_TYPE_BOOLEAN) {
            dbus_bool_t value = FALSE;
            dbus_message_iter_get_basic(&out, &value);
            number = value;
          }
        }
        dbus_message_unref(answer);
        return number;
      }
    };
    static std::string script_name() {
      return "fan_window_place_" + std::to_string(getpid());
    }
    // KDE 6 and 5 name things differently
    static constexpr const char* script = R"((function () {
  const six = typeof workspace.windowList === 'function';
  const all = () => Array.from(six ? workspace.windowList() : workspace.clientList());
  const active = () => six ? workspace.activeWindow : workspace.activeClient;
  const activate = w => { if (six) workspace.activeWindow = w; else workspace.activeClient = w; };
  const added = six ? workspace.windowAdded : workspace.clientAdded;
  const activated = six ? workspace.windowActivated : workspace.clientActivated;
  const is_new = w => w && w.pid === new_process && w.normalWindow;
  const old = all().find(w => w.pid === old_process && w.normalWindow);
  if (!old) return;
  const near = (a, b) => Math.abs(a - b) < 2;
  const g = old.frameGeometry, area = workspace.clientArea(KWin.MaximizeArea, old);
  const place = { x: g.x, y: g.y, width: g.width, height: g.height };
  const maximized = near(g.x, area.x) && near(g.y, area.y) && near(g.width, area.width) && near(g.height, area.height);
  const full = old.fullScreen, minimized = old.minimized;
  const screen = six ? old.output : old.screen, desktops = six ? old.desktops : old.desktop;
  // had another window the focus, it keeps it
  let other = active();
  if (other && (other.pid === old_process || other.pid === new_process)) other = null;
  const give_back = w => {
    if (!other || !is_new(w)) return;
    const back = other;
    other = null;
    activate(back);
  };
  let done = false;
  const put = w => {
    if (done || !is_new(w)) return;
    done = true;
    if (six) w.desktops = desktops; else w.desktop = desktops;
    if ((six ? w.output : w.screen) !== screen) workspace.sendClientToScreen(w, screen);
    if (full) w.fullScreen = true;
    else if (maximized) w.setMaximize(true, true);
    else {
      w.setMaximize(false, false);
      w.frameGeometry = place;
    }
    if (minimized) w.minimized = true;
    give_back(active());
  };
  added.connect(put);
  activated.connect(give_back);
  all().forEach(put);
})();
)";
  }

  bool window_t::can_take_place() const {
    if (!is_wayland()) {
      return false;
    }
    static const bool there = kwin::bus_t().call("/org/freedesktop/DBus", "org.freedesktop.DBus", "NameHasOwner", {"org.kde.KWin"},
      "org.freedesktop.DBus").value_or(0) != 0;
    return there;
  }

  bool window_t::take_place_of(int process) {
    if (process <= 0 || !can_take_place()) {
      return false;
    }
    const char* folder = std::getenv("XDG_RUNTIME_DIR");
    if (!folder || !*folder) {
      return false;
    }
    std::string name = kwin::script_name(), file = std::string(folder) + "/" + name + ".js";
    {
      std::ofstream out(file, std::ios::trunc);
      out << "const old_process = " << process << ", new_process = " << getpid() << ";\n" << kwin::script;
      out.close();
      if (!out) {
        return false;
      }
    }
    kwin::bus_t bus;
    int id = bus.call("/Scripting", "org.kde.kwin.Scripting", "loadScript", {file, name}).value_or(-1);
    bool runs = id >= 0 && (bus.call("/Scripting/Script" + std::to_string(id), "org.kde.kwin.Script", "run") ||
      bus.call("/" + std::to_string(id), "org.kde.kwin.Script", "run")); // KDE 5
    std::error_code ec;
    std::filesystem::remove(file, ec);
    if (!runs) {
      bus.call("/Scripting", "org.kde.kwin.Scripting", "unloadScript", {name});
    }
    return runs;
  }

  void window_t::end_take_place() {
    if (can_take_place()) {
      kwin::bus_t().call("/Scripting", "org.kde.kwin.Scripting", "unloadScript", {kwin::script_name()});
    }
  }
#else
  bool window_t::can_take_place() const { return false; }
  bool window_t::take_place_of(int) { return false; }
  void window_t::end_take_place() {}
#endif

  bool window_t::keep_screen_on(bool on, const std::string& reason) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
  #if defined(FAN_WEB_ENGINE)
    fan_web_keep_screen_on(on);
    return true;
  #elif defined(fan_platform_windows)
    // the program's own request: SetThreadExecutionState is one of the calling thread, and glfw uses that
    static HANDLE request = INVALID_HANDLE_VALUE;
    if (request != INVALID_HANDLE_VALUE) {
      CloseHandle(request); // ends it
      request = INVALID_HANDLE_VALUE;
    }
    if (!on) {
      return true;
    }
    std::wstring wide(reason.begin(), reason.end());
    REASON_CONTEXT context {};
    context.Version = POWER_REQUEST_CONTEXT_VERSION;
    context.Flags = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
    context.Reason.SimpleReasonString = wide.data();
    request = PowerCreateRequest(&context);
    return request != INVALID_HANDLE_VALUE && PowerSetRequest(request, PowerRequestDisplayRequired) &&
      PowerSetRequest(request, PowerRequestSystemRequired);
  #elif defined(fan_platform_unix) && defined(__HAVE_WAYLAND)
    // the desktop forgets it when the connection ends, also after a crash
    static std::unique_ptr<kwin::bus_t> held;
    held.reset();
    if (!on) {
      return true;
    }
    held = std::make_unique<kwin::bus_t>();
    if (held->call("/org/freedesktop/ScreenSaver", "org.freedesktop.ScreenSaver", "Inhibit", {"fan", reason}, "org.freedesktop.ScreenSaver")) {
      return true;
    }
    held.reset();
    return false;
  #else
    return !on;
  #endif
  }

  int window_t::get_refresh_rate() {
    int rate = 0;
    if (is_wayland()) {
      int count = 0;
      GLFWmonitor** monitors = glfwGetMonitors(&count);
      for (int i = 0; i < count; ++i) {
        if (const GLFWvidmode* vm = glfwGetVideoMode(monitors[i])) {
          rate = std::max(rate, vm->refreshRate);
        }
      }
    }
    else if (GLFWmonitor* monitor = get_current_monitor()) {
      if (const GLFWvidmode* vm = glfwGetVideoMode(monitor)) {
        rate = vm->refreshRate;
      }
    }
    return rate > 0 ? rate : 60;
  }

#if defined(fan_platform_windows)
  //---------------------------Windows specific code---------------------------

  HWND window_t::get_win32_handle() {
    return glfwGetWin32Window(glfw_window);
  }

  void window_t::set_topmost() {
    SetWindowPos(get_win32_handle(), HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
  }
  void window_t::make_click_through() {
    auto handle = get_win32_handle();
    LONG exStyle = GetWindowLong(handle, GWL_EXSTYLE);
    SetWindowLong(handle, GWL_EXSTYLE, exStyle | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW);
  }

  void window_t::initialize_dark_mode() {
    if (dark_mode_initialized) {
      return;
    }

    // Get Windows build number
    typedef BOOL(WINAPI* fn_rtl_get_nt_version_numbers)(LPDWORD major, LPDWORD minor, LPDWORD build);
    auto rtl_get_nt_version_numbers = reinterpret_cast<fn_rtl_get_nt_version_numbers>(
      GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetNtVersionNumbers"));

    if (rtl_get_nt_version_numbers) {
      DWORD major, minor;
      rtl_get_nt_version_numbers(&major, &minor, &g_build_number);
      g_build_number &= ~0xF0000000;
    }

    // Load dark mode functions from uxtheme.dll
    if (g_build_number >= 17763) { // Windows 10 1809+
      HMODULE uxtheme = LoadLibraryExW(L"uxtheme.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
      if (uxtheme) {
        _should_apps_use_dark_mode = reinterpret_cast<fn_should_apps_use_dark_mode>(
          GetProcAddress(uxtheme, MAKEINTRESOURCEA(132)));
        _is_dark_mode_allowed_for_window = reinterpret_cast<fn_is_dark_mode_allowed_for_window>(
          GetProcAddress(uxtheme, MAKEINTRESOURCEA(137)));
      }

      // Load SetWindowCompositionAttribute from user32.dll
      HMODULE user32 = GetModuleHandleW(L"user32.dll");
      if (user32) {
        _set_window_composition_attribute = reinterpret_cast<fn_set_window_composition_attribute>(
          GetProcAddress(user32, "SetWindowCompositionAttribute"));
      }
    }

    dark_mode_initialized = true;
  }
  bool window_t::is_high_contrast() const {
    HIGHCONTRASTW high_contrast = {sizeof(high_contrast)};
    if (SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof(high_contrast), &high_contrast, FALSE)) {
      return high_contrast.dwFlags & HCF_HIGHCONTRASTON;
    }
    return false;
  }

  void window_t::apply_window_theme() {
    if (!glfw_window) {
      return;
    }

    initialize_dark_mode();

    HWND hwnd = get_win32_handle();
    if (!hwnd) {
      return;
    }

    BOOL is_dark = FALSE;

    // Check if dark mode should be applied
    if (_is_dark_mode_allowed_for_window &&
      _should_apps_use_dark_mode &&
      _is_dark_mode_allowed_for_window(hwnd) &&
      _should_apps_use_dark_mode() &&
      !is_high_contrast()) {
      is_dark = TRUE;
    }

    // Apply dark mode based on Windows build number
    if (g_build_number < 18362) {
      // Windows 10 versions before 1903
      SetPropW(hwnd, L"UseImmersiveDarkModeColors",
        reinterpret_cast<HANDLE>(static_cast<INT_PTR>(is_dark)));
    }
    else if (_set_window_composition_attribute) {
      // Windows 10 1903+ and Windows 11
      WINDOWCOMPOSITIONATTRIBDATA composition_data = {
          WCA_USEDARKMODECOLORS,
          &is_dark,
          sizeof(is_dark)
      };
      _set_window_composition_attribute(hwnd, &composition_data);
    }
  }
  //---------------------------Windows specific code---------------------------
#endif
}

bool fan::window_t::is_key_clicked(int key) {
  if (key < 0 || key > fan::input_last) return false;
  return key_states[key] == fan::keyboard_state::press &&
    prev_key_states[key] != fan::keyboard_state::press;
}
bool fan::window_t::is_key_down(int key) {
  if (key < 0 || key > fan::input_last) return false;
  return key_states[key] == fan::keyboard_state::press ||
    key_states[key] == fan::keyboard_state::repeat;
}
bool fan::window_t::is_key_released(int key) {
  if (key < 0 || key > fan::input_last) return false;
  return key_states[key] != fan::keyboard_state::press &&
    prev_key_states[key] == fan::keyboard_state::press;
}

bool fan::window_t::is_mouse_clicked(int button) {
  if (button < fan::mouse_first || button > fan::mouse_last) return false;
  return key_states[button] == fan::keyboard_state::press &&
         prev_key_states[button] != fan::keyboard_state::press;
}
bool fan::window_t::is_mouse_down(int button) {
  if (button < fan::mouse_first || button > fan::mouse_last) return false;
  return key_states[button] == fan::keyboard_state::press ||
    key_states[button] == fan::keyboard_state::repeat;
}
#if defined(FAN_WEB_ENGINE)
extern "C" bool fan_web_touched();
#endif
bool fan::window::is_touch_used() {
#if defined(FAN_WEB_ENGINE)
  return fan_web_touched();
#else
  return false;
#endif
}
bool fan::window_t::is_gamepad_button_down(int key) {
  int jid = 0;
  if (!glfwJoystickPresent(jid) || glfwGetWindowAttrib(glfw_window, GLFW_FOCUSED) != GLFW_TRUE) return false;

  int count;
  const unsigned char* buttons = glfwGetJoystickButtons(jid, &count);
  if (!buttons) return false;

  int idx = key - fan::gamepad_a;
  if (idx < 0 || idx >= count) return false;

  return buttons[idx] == GLFW_PRESS;
}
bool fan::window_t::is_gamepad_axis_active(int key) {
  fan::vec2 axis = get_gamepad_axis(key);
  if (key == fan::gamepad_l2 || key == fan::gamepad_r2) {
    return axis.x > gamepad_axis_deadzone;
  }
  return axis.length() > gamepad_axis_deadzone;
}
fan::vec2 fan::window_t::get_current_gamepad_axis(int key) {
  return get_gamepad_axis(key);
}
char fan::window_t::get_char_pressed() const {
  return char_pressed < 128 ? static_cast<char>(char_pressed) : 0;
}

std::string fan::window_t::get_clipboard() const {
  const char* text = glfwGetClipboardString(glfw_window);
  return text ? text : "";
}

void fan::window_t::set_clipboard(const std::string& text) {
  glfwSetClipboardString(glfw_window, text.c_str());
}

#if defined(FAN_WEB_ENGINE)
extern "C" void fan_web_open(const char* path);
#endif
void fan::open_with_system(const std::string& path) {
#if defined(fan_platform_windows)
  std::wstring wide(MultiByteToWideChar(CP_UTF8, 0, path.data(), (int)path.size(), nullptr, 0), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.data(), (int)path.size(), wide.data(), (int)wide.size());
  ShellExecuteW(nullptr, L"open", wide.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#elif defined(FAN_WEB_ENGINE)
  fan_web_open(path.c_str());
#elif !defined(FAN_WASM)
  // single quotes around the path, a quote in it closed and escaped
  std::string quoted = "'";
  for (char c : path) {
    quoted += c == '\'' ? std::string("'\\''") : std::string(1, c);
  }
  std::system(("xdg-open " + quoted + "' >/dev/null 2>&1 &").c_str());
#endif
}

#if defined(FAN_WEB_ENGINE)
extern "C" std::vector<std::uint8_t>* fan_web_take_clipboard_image();
extern "C" void fan_web_copy_image(const char* png_path);

std::vector<std::uint8_t> fan::get_clipboard_image() {
  std::unique_ptr<std::vector<std::uint8_t>> image(fan_web_take_clipboard_image());
  return std::move(*image);
}
bool fan::set_clipboard_image(const std::string& png_path) {
  fan_web_copy_image(png_path.c_str());
  return true;
}
#elif !defined(fan_platform_windows) && !defined(FAN_WASM)
// Wayland's wl-paste and wl-copy, or xclip on X11: glfw only does text
std::vector<std::uint8_t> fan::get_clipboard_image() {
  for (const char* command : {"wl-paste --no-newline --type image/png 2>/dev/null", "xclip -selection clipboard -t image/png -o 2>/dev/null"}) {
    std::FILE* pipe = popen(command, "r");
    if (!pipe) {
      continue;
    }
    std::vector<std::uint8_t> image;
    std::uint8_t part[1 << 16];
    for (std::size_t got; (got = std::fread(part, 1, sizeof(part), pipe)) != 0;) {
      image.insert(image.end(), part, part + got);
    }
    // a clipboard without a picture is a failure and no output, something else is not a png
    static constexpr std::uint8_t signature[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (pclose(pipe) == 0 && image.size() > sizeof(signature) && std::memcmp(image.data(), signature, sizeof(signature)) == 0) {
      return image;
    }
  }
  return {};
}
// those programs stay in the background holding the picture (both fork by themselves), so this returns right away
bool fan::set_clipboard_image(const std::string& png_path) {
  // single quotes around the path, a quote in it closed and escaped
  std::string quoted = "'";
  for (char c : png_path) {
    quoted += c == '\'' ? std::string("'\\''") : std::string(1, c);
  }
  quoted += "'";
  std::string command = std::getenv("WAYLAND_DISPLAY") ? "wl-copy --type image/png < " + quoted + " 2>/dev/null" :
    "xclip -selection clipboard -t image/png -i " + quoted + " 2>/dev/null";
  return std::system(command.c_str()) == 0;
}
#endif

fan::vec2i fan::get_primary_screen_resolution() {
  fan::init_manager_t::initialize();
  
  GLFWmonitor* monitor = glfwGetPrimaryMonitor();
  const GLFWvidmode* mode = monitor ? glfwGetVideoMode(monitor) : nullptr;
  fan::vec2i res = mode ? fan::vec2i(mode->width, mode->height) : fan::vec2i(0, 0);
  
  fan::init_manager_t::uninitialize();
  
  return res;
}

fan::window_t::buttons_handle_t fan::window_t::add_buttons_callback(
  std::function<void(const buttons_data_t&)> fn)
{
  using handle_t = buttons_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_buttons_callback.NewNodeLast();
    w->m_buttons_callback[nr] = [cb](const buttons_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, buttons_callback_NodeReference_t nr) {
    if (w->m_buttons_callback.NodeList.Current) w->m_buttons_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const buttons_data_t& d){ fn(d); }
  );
}

fan::window_t::keys_handle_t fan::window_t::add_keys_callback(
  std::function<void(const keys_data_t&)> fn)
{
  using handle_t = keys_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_keys_callback.NewNodeLast();
    w->m_keys_callback[nr] = [cb](const keys_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, keys_callback_NodeReference_t nr) {
    if (w->m_keys_callback.NodeList.Current) w->m_keys_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const keys_data_t& d){ fn(d); }
  );
}

fan::window_t::text_handle_t fan::window_t::add_text_callback(
  std::function<void(const text_data_t&)> fn)
{
  using handle_t = text_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_text_callback.NewNodeLast();
    w->m_text_callback[nr] = [cb](const text_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, text_callback_NodeReference_t nr) {
    if (w->m_text_callback.NodeList.Current) w->m_text_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const text_data_t& d){ fn(d); }
  );
}

fan::window_t::move_handle_t fan::window_t::add_move_callback(
  std::function<void(const move_data_t&)> fn)
{
  using handle_t = move_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_move_callback.NewNodeLast();
    w->m_move_callback[nr] = [cb](const move_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, move_callback_NodeReference_t nr) {
    if (w->m_move_callback.NodeList.Current) w->m_move_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const move_data_t& d){ fn(d); }
  );
}

fan::window_t::resize_handle_t fan::window_t::add_resize_callback(
  std::function<void(const resize_data_t&)> fn)
{
  using handle_t = resize_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_resize_callback.NewNodeLast();
    w->m_resize_callback[nr] = [cb](const resize_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, resize_callback_NodeReference_t nr) {
    if (w->m_resize_callback.NodeList.Current) w->m_resize_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const resize_data_t& d){ fn(d); }
  );
}

fan::window_t::close_handle_t fan::window_t::add_close_callback(
  std::function<void(const close_data_t&)> fn)
{
  using handle_t = close_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_close_callback.NewNodeLast();
    w->m_close_callback[nr] = [cb](const close_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, close_callback_NodeReference_t nr) {
    if (w->m_close_callback.NodeList.Current) w->m_close_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const close_data_t& d){ fn(d); }
  );
}

fan::window_t::mouse_move_handle_t fan::window_t::add_mouse_move_callback(
  std::function<void(const mouse_move_data_t&)> fn)
{
  using handle_t = mouse_move_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_mouse_position_callback.NewNodeLast();
    w->m_mouse_position_callback[nr] = [cb](const mouse_move_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, mouse_position_callback_NodeReference_t nr) {
    if (w->m_mouse_position_callback.NodeList.Current) w->m_mouse_position_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const mouse_move_data_t& d){ fn(d); }
  );
}

fan::window_t::mouse_motion_handle_t fan::window_t::add_mouse_motion_callback(
  std::function<void(const mouse_motion_data_t&)> fn)
{
  using handle_t = mouse_motion_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_mouse_motion_callback.NewNodeLast();
    w->m_mouse_motion_callback[nr] = [cb](const mouse_motion_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, mouse_motion_callback_NodeReference_t nr) {
    if (w->m_mouse_motion_callback.NodeList.Current) w->m_mouse_motion_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const mouse_motion_data_t& d){ fn(d); }
  );
}

fan::window_t::key_down_handle_t fan::window_t::add_key_down_callback(
  std::function<void(const keys_data_t&)> fn)
{
  using handle_t = key_down_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_key_down_callbacks.NewNodeLast();
    w->m_key_down_callbacks[nr] = [cb](const keys_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, key_down_callbacks_NodeReference_t nr) {
    if (w->m_key_down_callbacks.NodeList.Current) w->m_key_down_callbacks.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const keys_data_t& d){ fn(d); }
  );
}

fan::window_t::mouse_down_handle_t fan::window_t::add_mouse_down_callback(
  std::function<void(const buttons_data_t&)> fn)
{
  using handle_t = mouse_down_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_mouse_down_callbacks.NewNodeLast();
    w->m_mouse_down_callbacks[nr] = [cb](const buttons_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, mouse_down_callbacks_NodeReference_t nr) {
    if (w->m_mouse_down_callbacks.NodeList.Current) w->m_mouse_down_callbacks.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const buttons_data_t& d){ fn(d); }
  );
}

fan::window_t::drop_handle_t fan::window_t::add_drop_callback(
  std::function<void(const drop_data_t&)> fn)
{
  using handle_t = drop_handle_t;
  using fn_t     = typename handle_t::fn_t;
  using add_fn   = typename handle_t::add_fn;
  using rem_fn   = typename handle_t::remove_fn;

  add_fn add = [](window_t* w, fn_t cb) {
    auto nr = w->m_drop_callback.NewNodeLast();
    w->m_drop_callback[nr] = [cb](const drop_data_t& d){ cb(nullptr, d); };
    return nr;
  };

  rem_fn remove = [](window_t* w, drop_callback_NodeReference_t nr) {
    if (w->m_drop_callback.NodeList.Current) w->m_drop_callback.unlrec(nr);
  };

  return handle_t(
    this,
    std::move(add),
    std::move(remove),
    [fn](window_t*, const drop_data_t& d){ fn(d); }
  );
}

#endif

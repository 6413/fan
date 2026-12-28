module;

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define GLFW_INCLUDE_NONE
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#else
#include <GLFW/glfw3.h>
#endif

module fan.graphics.gui.core;

import std;

#if defined(FAN_TEST)
extern "C++" int fan_test_get_key(GLFWwindow* window, int key);
#endif

namespace fan::graphics::gui::core {

#if defined(FAN_TEST) // the keys a test holds
#define glfwGetKey fan_test_get_key
#endif

  static struct glfw_state_t {
    GLFWwindow* window;
    double time;
    bool mouse_inside;
    fan::vec2 last_mouse_pos{};
    GLFWcursor* cursors[mouse_cursor_count];
    int cursor_shown; // -1: hidden, -2: not known
    bool pad_used; // its buttons were told last frame
    GLFWwindowfocusfun focus; // set by others before
    GLFWcursorposfun cursor_pos;
    GLFWcursorenterfun cursor_enter;
    GLFWmousebuttonfun mouse_button;
    GLFWscrollfun scroll;
    GLFWkeyfun key;
    GLFWcharfun char_;
#if defined(_WIN32)
    WNDPROC window_proc;
#endif
  } s;

  static key_t to_gui_key(int key) {
    if (key >= GLFW_KEY_0 && key <= GLFW_KEY_9) { return (key_t)(key_0 + (key - GLFW_KEY_0)); }
    if (key >= GLFW_KEY_A && key <= GLFW_KEY_Z) { return (key_t)(key_a + (key - GLFW_KEY_A)); }
    if (key >= GLFW_KEY_F1 && key <= GLFW_KEY_F24) { return (key_t)(key_f1 + (key - GLFW_KEY_F1)); }
    if (key >= GLFW_KEY_KP_0 && key <= GLFW_KEY_KP_9) { return (key_t)(key_keypad0 + (key - GLFW_KEY_KP_0)); }
    switch (key) {
      case GLFW_KEY_TAB: return key_tab;
      case GLFW_KEY_LEFT: return key_left_arrow;
      case GLFW_KEY_RIGHT: return key_right_arrow;
      case GLFW_KEY_UP: return key_up_arrow;
      case GLFW_KEY_DOWN: return key_down_arrow;
      case GLFW_KEY_PAGE_UP: return key_page_up;
      case GLFW_KEY_PAGE_DOWN: return key_page_down;
      case GLFW_KEY_HOME: return key_home;
      case GLFW_KEY_END: return key_end;
      case GLFW_KEY_INSERT: return key_insert;
      case GLFW_KEY_DELETE: return key_delete;
      case GLFW_KEY_BACKSPACE: return key_backspace;
      case GLFW_KEY_SPACE: return key_space;
      case GLFW_KEY_ENTER: return key_enter;
      case GLFW_KEY_ESCAPE: return key_escape;
      case GLFW_KEY_APOSTROPHE: return key_apostrophe;
      case GLFW_KEY_COMMA: return key_comma;
      case GLFW_KEY_MINUS: return key_minus;
      case GLFW_KEY_PERIOD: return key_period;
      case GLFW_KEY_SLASH: return key_slash;
      case GLFW_KEY_SEMICOLON: return key_semicolon;
      case GLFW_KEY_EQUAL: return key_equal;
      case GLFW_KEY_LEFT_BRACKET: return key_left_bracket;
      case GLFW_KEY_BACKSLASH: return key_backslash;
      case GLFW_KEY_RIGHT_BRACKET: return key_right_bracket;
      case GLFW_KEY_GRAVE_ACCENT: return key_grave_accent;
      case GLFW_KEY_CAPS_LOCK: return key_caps_lock;
      case GLFW_KEY_SCROLL_LOCK: return key_scroll_lock;
      case GLFW_KEY_NUM_LOCK: return key_num_lock;
      case GLFW_KEY_PRINT_SCREEN: return key_print_screen;
      case GLFW_KEY_PAUSE: return key_pause;
      case GLFW_KEY_KP_DECIMAL: return key_keypad_decimal;
      case GLFW_KEY_KP_DIVIDE: return key_keypad_divide;
      case GLFW_KEY_KP_MULTIPLY: return key_keypad_multiply;
      case GLFW_KEY_KP_SUBTRACT: return key_keypad_subtract;
      case GLFW_KEY_KP_ADD: return key_keypad_add;
      case GLFW_KEY_KP_ENTER: return key_keypad_enter;
      case GLFW_KEY_KP_EQUAL: return key_keypad_equal;
      case GLFW_KEY_LEFT_SHIFT: return key_left_shift;
      case GLFW_KEY_LEFT_CONTROL: return key_left_ctrl;
      case GLFW_KEY_LEFT_ALT: return key_left_alt;
      case GLFW_KEY_LEFT_SUPER: return key_left_super;
      case GLFW_KEY_RIGHT_SHIFT: return key_right_shift;
      case GLFW_KEY_RIGHT_CONTROL: return key_right_ctrl;
      case GLFW_KEY_RIGHT_ALT: return key_right_alt;
      case GLFW_KEY_RIGHT_SUPER: return key_right_super;
      case GLFW_KEY_MENU: return key_menu;
    }
    return key_none;
  }

  // GLFW tells the key's place on a US keyboard, shortcuts want the letter on it (Ctrl+Z on a German one)
  static int key_by_letter(int key, int scancode) {
#if !defined(__EMSCRIPTEN__)
    if (key >= GLFW_KEY_KP_0 && key <= GLFW_KEY_KP_EQUAL) { return key; }
    GLFWerrorfun was = glfwSetErrorCallback(NULL);
    const char* name = glfwGetKeyName(key, scancode);
    glfwSetErrorCallback(was);
    (void)glfwGetError(NULL);
    if (!name || !name[0] || name[1]) { return key; }
    const char c = name[0];
    if (c >= 'a' && c <= 'z') { return GLFW_KEY_A + (c - 'a'); }
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || strchr("`-=[]\\,;'./", c)) { // the key's number is the letter's
      return c;
    }
#endif
    (void)scancode;
    return key;
  }

  static void on_modifiers(GLFWwindow* w) {
    io_t& io = get_io();
    auto down = [&](int a, int b) { return glfwGetKey(w, a) == GLFW_PRESS || glfwGetKey(w, b) == GLFW_PRESS; };
    io.add_key_event(mod_ctrl, down(GLFW_KEY_LEFT_CONTROL, GLFW_KEY_RIGHT_CONTROL));
    io.add_key_event(mod_shift, down(GLFW_KEY_LEFT_SHIFT, GLFW_KEY_RIGHT_SHIFT));
    io.add_key_event(mod_alt, down(GLFW_KEY_LEFT_ALT, GLFW_KEY_RIGHT_ALT));
    io.add_key_event(mod_super, down(GLFW_KEY_LEFT_SUPER, GLFW_KEY_RIGHT_SUPER));
  }
  static void on_button(GLFWwindow* w, int button, int action, int mods) {
    if (s.mouse_button) { s.mouse_button(w, button, action, mods); }
    on_modifiers(w);
    get_io().add_mouse_button_event(button, action == GLFW_PRESS);
  }
  static void on_scroll(GLFWwindow* w, double x, double y) {
    if (s.scroll) { s.scroll(w, x, y); }
    get_io().add_mouse_wheel_event((float)x, (float)y);
  }
  static void on_key(GLFWwindow* w, int key, int scancode, int action, int mods) {
    if (s.key) { s.key(w, key, scancode, action, mods); }
    if (action != GLFW_PRESS && action != GLFW_RELEASE) { return; }
    on_modifiers(w);
    get_io().add_key_event(to_gui_key(key_by_letter(key, scancode)), action == GLFW_PRESS);
  }
  static void on_char(GLFWwindow* w, unsigned int c) {
    if (s.char_) { s.char_(w, c); }
    get_io().add_input_character(c);
  }
  static void on_focus(GLFWwindow* w, int focused) {
    if (s.focus) { s.focus(w, focused); }
    get_io().add_focus_event(focused != 0);
  }
  static void on_move(GLFWwindow* w, double x, double y) {
    if (s.cursor_pos) { s.cursor_pos(w, x, y); }
    s.last_mouse_pos = fan::vec2((float)x, (float)y);
    get_io().add_mouse_pos_event((float)x, (float)y);
  }
  static void on_enter(GLFWwindow* w, int entered) {
    if (s.cursor_enter) { s.cursor_enter(w, entered); }
    io_t& io = get_io();
    if (entered) { io.add_mouse_pos_event(s.last_mouse_pos.x, s.last_mouse_pos.y); }
    else if (s.mouse_inside) {
      s.last_mouse_pos = io.MousePos;
      io.add_mouse_pos_event(-FLT_MAX, -FLT_MAX);
    }
    s.mouse_inside = entered != 0;
  }

#if defined(_WIN32)
  // GLFW does not tell a finger from a mouse
  static LRESULT CALLBACK window_proc(HWND window, UINT msg, WPARAM w, LPARAM l) {
    if ((msg >= WM_MOUSEMOVE && msg <= WM_MBUTTONDBLCLK) || (msg >= WM_XBUTTONDOWN && msg <= WM_XBUTTONDBLCLK) ||
        msg == WM_NCMOUSEMOVE) {
      const LPARAM extra = ::GetMessageExtraInfo() & 0xFFFFFF80;
      get_io().add_mouse_source_event(extra == 0xFF515700   ? mouse_source_pen
                                      : extra == 0xFF515780 ? mouse_source_touch_screen
                                                            : mouse_source_mouse);
    }
    return ::CallWindowProcW(s.window_proc, window, msg, w, l);
  }
#endif

  void glfw_init(GLFWwindow* window) {
    s = glfw_state_t();
    s.window = window;
    s.cursor_shown = -2;
    get_io().BackendFlags |= backend_flags_has_mouse_cursors | backend_flags_has_set_mouse_pos;
    platform_io_t& platform = get_platform_io();
    platform.platform_set_clipboard_text_fn = [](context_t*, const char* text) { glfwSetClipboardString(NULL, text); };
    platform.platform_get_clipboard_text_fn = [](context_t*) { return glfwGetClipboardString(NULL); };

    static const struct {
      int gui, glfw;
    } cursors[] = {
      {mouse_cursor_arrow, GLFW_ARROW_CURSOR},
      {mouse_cursor_text_input, GLFW_IBEAM_CURSOR},
      {mouse_cursor_hand, GLFW_HAND_CURSOR},
      {mouse_cursor_resize_ns, GLFW_VRESIZE_CURSOR},
      {mouse_cursor_resize_ew, GLFW_HRESIZE_CURSOR},
#if defined(GLFW_RESIZE_NESW_CURSOR)
      {mouse_cursor_resize_all, GLFW_RESIZE_ALL_CURSOR},
      {mouse_cursor_resize_nesw, GLFW_RESIZE_NESW_CURSOR},
      {mouse_cursor_resize_nwse, GLFW_RESIZE_NWSE_CURSOR},
      {mouse_cursor_not_allowed, GLFW_NOT_ALLOWED_CURSOR},
#endif
    };
    GLFWerrorfun was = glfwSetErrorCallback(NULL); // not every system has all of them
    for (auto& c : cursors) { s.cursors[c.gui] = glfwCreateStandardCursor(c.glfw); }
    glfwSetErrorCallback(was);
#if !defined(__EMSCRIPTEN__)
    (void)glfwGetError(NULL);
#endif

    s.focus = glfwSetWindowFocusCallback(window, on_focus);
    s.cursor_enter = glfwSetCursorEnterCallback(window, on_enter);
    s.cursor_pos = glfwSetCursorPosCallback(window, on_move);
    s.mouse_button = glfwSetMouseButtonCallback(window, on_button);
    s.scroll = glfwSetScrollCallback(window, on_scroll);
    s.key = glfwSetKeyCallback(window, on_key);
    s.char_ = glfwSetCharCallback(window, on_char);

    viewport_t* viewport = get_main_viewport();
    viewport->platform_handle = window;
#if defined(_WIN32)
    HWND handle = glfwGetWin32Window(window);
    viewport->platform_handle_raw = handle;
    s.window_proc = (WNDPROC)::GetWindowLongPtrW(handle, GWLP_WNDPROC);
    ::SetWindowLongPtrW(handle, GWLP_WNDPROC, (LONG_PTR)window_proc);
#endif
  }

  void glfw_shutdown() {
    glfwSetWindowFocusCallback(s.window, s.focus);
    glfwSetCursorEnterCallback(s.window, s.cursor_enter);
    glfwSetCursorPosCallback(s.window, s.cursor_pos);
    glfwSetMouseButtonCallback(s.window, s.mouse_button);
    glfwSetScrollCallback(s.window, s.scroll);
    glfwSetKeyCallback(s.window, s.key);
    glfwSetCharCallback(s.window, s.char_);
    for (GLFWcursor* cursor : s.cursors) {
      if (cursor) { glfwDestroyCursor(cursor); }
    }
#if defined(_WIN32)
    ::SetWindowLongPtrW(glfwGetWin32Window(s.window), GWLP_WNDPROC, (LONG_PTR)s.window_proc);
#endif
    s = glfw_state_t();
  }

  // only while the gui is moved with it, a game's own buttons stay the game's
  static void read_gamepad(bool focused) {
    context_t& g = *get_current_context();
    io_t& io = g.io;
    g.nav_gamepad = (io.ConfigFlags & config_flags_nav_enable_gamepad) != 0 || g.nav_gamepad_asked;
    g.nav_gamepad_asked = false;
    GLFWgamepadstate pad = {};
    bool found = false;
    for (int id = GLFW_JOYSTICK_1; g.nav_gamepad && focused && !found && id <= GLFW_JOYSTICK_LAST; id++) {
      found = glfwJoystickIsGamepad(id) && glfwGetGamepadState(id, &pad);
    }
    if (!found) {
      if (!s.pad_used) { return; }
      pad = {}; // all let go
    }
    s.pad_used = found;
    auto button = [&](key_t key, int which) { io.add_key_event(key, pad.buttons[which] == GLFW_PRESS); };
    // the left stick is the d-pad too, the way it is pushed most
    const float x = pad.axes[GLFW_GAMEPAD_AXIS_LEFT_X], y = pad.axes[GLFW_GAMEPAD_AXIS_LEFT_Y];
    const bool sideways = std::fabs(x) > std::fabs(y);
    auto way = [&](key_t key, int which, float pushed) {
      io.add_key_event(key, pad.buttons[which] == GLFW_PRESS || pushed > 0.5f);
    };
    way(key_gamepad_dpad_left, GLFW_GAMEPAD_BUTTON_DPAD_LEFT, sideways ? -x : 0.0f);
    way(key_gamepad_dpad_right, GLFW_GAMEPAD_BUTTON_DPAD_RIGHT, sideways ? x : 0.0f);
    way(key_gamepad_dpad_up, GLFW_GAMEPAD_BUTTON_DPAD_UP, sideways ? 0.0f : -y);
    way(key_gamepad_dpad_down, GLFW_GAMEPAD_BUTTON_DPAD_DOWN, sideways ? 0.0f : y);
    button(key_gamepad_face_down, GLFW_GAMEPAD_BUTTON_A);
    button(key_gamepad_face_right, GLFW_GAMEPAD_BUTTON_B);
    button(key_gamepad_l1, GLFW_GAMEPAD_BUTTON_LEFT_BUMPER);
    button(key_gamepad_r1, GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER);
    const float scroll = pad.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y];
    io.add_key_event(key_gamepad_r_stick_up, scroll < -0.4f);
    io.add_key_event(key_gamepad_r_stick_down, scroll > 0.4f);
  }

  void glfw_new_frame() {
    io_t& io = get_io();
    int w, h, pixels_w, pixels_h;
    glfwGetWindowSize(s.window, &w, &h);
    glfwGetFramebufferSize(s.window, &pixels_w, &pixels_h);
    io.DisplaySize = fan::vec2((float)w, (float)h);
    if (w > 0 && h > 0) { io.DisplayFramebufferScale = fan::vec2((float)pixels_w / w, (float)pixels_h / h); }

    const double now = max_of(glfwGetTime(), s.time + 0.00001);
    io.DeltaTime = s.time > 0.0 ? (float)(now - s.time) : 1.0f / 60.0f;
    s.time = now;

#if defined(__EMSCRIPTEN__)
    const bool focused = true;
#else
    const bool focused = glfwGetWindowAttrib(s.window, GLFW_FOCUSED) != 0;
#endif
#if !defined(FAN_GUI_WGPU) // emscripten's own GLFW knows no gamepads
    read_gamepad(focused);
#endif
    if (focused && io.WantSetMousePos) { glfwSetCursorPos(s.window, io.MousePos.x, io.MousePos.y); }
    io.WantSetMousePos = false;
    if (focused && !s.mouse_inside) // GLFW tells no moves then
    {
      double x, y;
      glfwGetCursorPos(s.window, &x, &y);
      s.last_mouse_pos = fan::vec2((float)x, (float)y);
      io.add_mouse_pos_event((float)x, (float)y);
    }

    if ((io.ConfigFlags & config_flags_no_mouse_cursor_change) ||
        glfwGetInputMode(s.window, GLFW_CURSOR) == GLFW_CURSOR_DISABLED) {
      s.cursor_shown = -2;
      return;
    }
    const mouse_cursor_t want = get_mouse_cursor();
    const int show = want == mouse_cursor_none || io.MouseDrawCursor ? -1 : want;
    if (show == s.cursor_shown) { return; }
    s.cursor_shown = show;
    if (show >= 0) { glfwSetCursor(s.window, s.cursors[show] ? s.cursors[show] : s.cursors[mouse_cursor_arrow]); }
    glfwSetInputMode(s.window, GLFW_CURSOR, show >= 0 ? GLFW_CURSOR_NORMAL : GLFW_CURSOR_HIDDEN);
  }
}
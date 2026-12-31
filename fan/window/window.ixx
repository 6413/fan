module;
#if defined (FAN_WINDOW)
// /SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup for no console in windows

#include <fan/utils/utility.h>

#if defined(fan_compiler_gcc)
  // fixes collision with GLFW3 headers while doing import std;
	#ifndef _GCC_MAX_ALIGN_T
		#define _GCC_MAX_ALIGN_T
	#endif
#endif

#if defined(fan_platform_windows)
  #define WIN32_LEAN_AND_MEAN
  #define NOMINMAX
  #include <Windows.h>
  #define GLFW_EXPOSE_NATIVE_WIN32
  #define GLFW_EXPOSE_NATIVE_WGL
  #define GLFW_NATIVE_INCLUDE_NONE
#endif
#ifndef GLFW_INCLUDE_NONE
  #define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#endif

export module fan.window;

#if defined (FAN_WINDOW)

import std;

import fan.types;
import fan.utility;
import fan.memory;
import fan.graphics.image_load;
import fan.window.input_common;
import fan.window.input;

export import fan.types.vector;

export namespace fan {

  struct init_manager_t {
    static void initialize();
    static void uninitialize();

    struct cleaner_t {
      cleaner_t();
      ~cleaner_t();
    };

    static cleaner_t& cleaner();
  };
}

namespace fan {
  namespace window {
    void mouse_button_callback(GLFWwindow* wnd, int button, int action, int mods);
    void keyboard_keys_callback(GLFWwindow* wnd, int key, int scancode, int action, int mods);
    void text_callback(GLFWwindow* wnd, unsigned int codepoint);
    void move_callback(GLFWwindow* wnd, int x, int y);
    void resize_callback(GLFWwindow* wnd, int width, int height);
    void close_callback(GLFWwindow* wnd);
    void mouse_position_callback(GLFWwindow* wnd, double xpos, double ypos);
    void scroll_callback(GLFWwindow* wnd, double xoffset, double yoffset);
    void window_focus_callback(GLFWwindow* wnd, int focused);
    void drop_callback(GLFWwindow* wnd, int count, const char** paths);
  }
}

export namespace fan {
  namespace window {
    // the browser: a finger touched the page. There a sideways swipe drags and an up-down one is the wheel
    bool is_touch_used();
  }
  struct resolutions_t {
    struct res_t {
      constexpr operator fan::vec2() const { return size; }
      constexpr operator fan::vec2i() const { return size; }
      constexpr operator const char*() const { return label; }
      fan::vec2i size; const char* label; 
    };
    static constexpr res_t r800x600   = {{800,  600},  "800x600"};
    static constexpr res_t r1024x768  = {{1024, 768},  "1024x768"};
    static constexpr res_t r1280x720  = {{1280, 720},  "1280x720"};
    static constexpr res_t r1280x800  = {{1280, 800},  "1280x800"};
    static constexpr res_t r1280x900  = {{1280, 900},  "1280x900"};
    static constexpr res_t r1280x1024 = {{1280, 1024}, "1280x1024"};
    static constexpr res_t r1360x768  = {{1360, 768},  "1360x768"};
    static constexpr res_t r1440x900  = {{1440, 900},  "1440x900"};
    static constexpr res_t r1600x900  = {{1600, 900},  "1600x900"};
    static constexpr res_t r1600x1024 = {{1600, 1024}, "1600x1024"};
    static constexpr res_t r1680x1050 = {{1680, 1050}, "1680x1050"};
    static constexpr res_t r1920x1080 = {{1920, 1080}, "1920x1080"};
    static constexpr res_t r2560x1440 = {{2560, 1440}, "2560x1440"};

    static constexpr const res_t& r720p  = r1280x720;
    static constexpr const res_t& r1080p = r1920x1080;
    static constexpr const res_t& r1440p = r2560x1440;

    static constexpr res_t all[] = {
      r800x600, r1024x768, r1280x720, r1280x800, r1280x900, r1280x1024,
      r1360x768, r1440x900, r1600x900, r1600x1024, r1680x1050, r1920x1080, r2560x1440
    };
    constexpr const res_t& operator[](std::size_t i) const { return all[i]; }
    static constexpr std::size_t size() { return std::size(all); }
  }constexpr resolutions;

  // One key that works whatever window is in front, a full screen game too, and whatever Ctrl, Shift, Alt or Windows
  // keys are down with it. Nobody else gets the key meanwhile. Open it on the window's thread: pressed is called there,
  // from the window's event handling. Windows only so far, open says false elsewhere or when a program has the key
  struct global_key_t {
    global_key_t() = default;
    global_key_t(const global_key_t&) = delete;
    global_key_t& operator=(const global_key_t&) = delete;
    ~global_key_t();
    bool open(int key, std::function<void()> pressed);
    void close();
    bool is_open() const { return handle != nullptr; }
  private:
    void* handle = nullptr; // a window of its own that nobody sees, the presses come to it
    std::function<void()> on_press;
  };

  struct window_t {

    struct mode{
      enum {
        not_set,
        windowed,
        borderless,
        fullscreen,
        count
      };
    };

    // the program decides where its window is, how big, and whether it stays over the others: a page in a browser does not
  #if defined(FAN_WEB_ENGINE)
    static constexpr bool moves_itself = false;
  #else
    static constexpr bool moves_itself = true;
  #endif

    static constexpr const char* default_window_name = "window";
    static constexpr fan::vec2i default_window_size = fan::vec2i(800, 600);
    static constexpr int default_size_mode = mode::windowed;

    int current_resolution = 8;

    struct flags {
      static constexpr std::uint64_t no_mouse = 1 << 0;
      static constexpr std::uint64_t no_resize = 1 << 1;
      static constexpr std::uint64_t mode = 1 << 2;
      static constexpr std::uint64_t borderless = 1 << 3;
      static constexpr std::uint64_t fullscreen = 1 << 4;
      static constexpr std::uint64_t undecorated = 1 << 5;
      static constexpr std::uint64_t transparent = 1 << 6;
      static constexpr std::uint64_t hidden = 1 << 7;
      static constexpr std::uint64_t topmost = 1 << 8;
      static constexpr std::uint64_t click_through = 1 << 9;
    };

    struct buttons_data_t {
      fan::window_t* window;
      std::uint16_t button;
      fan::vec2 position;
      int state;
    };
    using buttons_cb_t = std::function<void(const buttons_data_t&)>;

    struct keys_data_t {
      fan::window_t* window;
      int key;
      fan::keyboard_state_t state;
      std::uint16_t scancode;
    };
    using keys_cb_t = std::function<void(const keys_data_t&)>;

    struct key_data_t {
      fan::window_t* window;
    };
    using key_cb_t = std::function<void(const key_data_t&)>;

    struct text_data_t {
      fan::window_t* window;
      std::uint32_t character;
      fan::keyboard_state_t state;
    };
    using text_cb_t = std::function<void(const text_data_t&)>;

    struct mouse_move_data_t {
      fan::window_t* window;
      fan::vec2d position;
    };
    using mouse_move_cb_t = std::function<void(const mouse_move_data_t&)>;

    struct mouse_motion_data_t {
      fan::window_t* window;
      fan::vec2d motion;
    };
    using mouse_motion_cb_t = std::function<void(const mouse_motion_data_t&)>;

    struct close_data_t {
      fan::window_t* window;
    };
    using close_cb_t = std::function<void(const close_data_t&)>;

    struct resize_data_t {
      fan::window_t* window;
      fan::vec2i size;
    };
    using resize_cb_t = std::function<void(const resize_data_t&)>;

    struct move_data_t {
      fan::window_t* window;
      fan::vec2i position;
    };
    using move_cb_t = std::function<void(const move_data_t&)>;

    struct drop_data_t {
      fan::window_t* window;
      std::vector<std::string> paths;
    };
    using drop_cb_t = std::function<void(const drop_data_t&)>;

    #define BLL_set_prefix buttons_callback
    #define BLL_set_NodeDataType buttons_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix keys_callback
    #define BLL_set_NodeDataType keys_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix key_callback
    #define BLL_set_NodeDataType key_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix text_callback
    #define BLL_set_NodeDataType text_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix move_callback
    #define BLL_set_NodeDataType move_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix resize_callback
    #define BLL_set_NodeDataType resize_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix close_callback
    #define BLL_set_NodeDataType close_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix mouse_position_callback
    #define BLL_set_NodeDataType mouse_move_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix mouse_motion_callback
    #define BLL_set_NodeDataType mouse_motion_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix mouse_down_callbacks
    #define BLL_set_NodeDataType buttons_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix key_down_callbacks
    #define BLL_set_NodeDataType keys_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define BLL_set_prefix drop_callback
    #define BLL_set_NodeDataType drop_cb_t
    #include "cb_list_builder_settings.h"
    #include <BLL/BLL.h>

    #define FAN_DEFINE_CB_RAII(NAME, STORAGE, NODE_REF, PARAM_TYPE)                         \
      using NAME##_handle_t = raii_nr_t<NODE_REF, window_t, const PARAM_TYPE&>;              \
                                                                                            \
      NAME##_handle_t add_##NAME##_callback(                                                \
        std::function<void(const PARAM_TYPE&)> fn)                                          \
      {                                                                                     \
        using handle_t = NAME##_handle_t;                                                   \
        using fn_t     = typename handle_t::fn_t;                                           \
        using add_fn   = typename handle_t::add_fn;                                         \
        using rem_fn   = typename handle_t::remove_fn;                                      \
                                                                                            \
        add_fn add = [](window_t* w, fn_t cb) {                                             \
          auto nr = w->STORAGE.NewNodeLast();                                               \
          w->STORAGE[nr] = [cb](const PARAM_TYPE& d){ cb(nullptr, d); };                    \
          return nr;                                                                        \
        };                                                                                  \
                                                                                            \
        rem_fn remove = [](window_t* w, NODE_REF nr) {                                      \
          if (w->STORAGE.NodeList.Current) w->STORAGE.unlrec(nr);                           \
        };                                                                                  \
                                                                                            \
        return handle_t(                                                                    \
          this,                                                                             \
          std::move(add),                                                                   \
          std::move(remove),                                                                \
          [fn](window_t*, const PARAM_TYPE& d){ fn(d); }                                    \
        );                                                                                  \
      }

    // Note that buttons callback, the button state will never be repeat, instead use on_button_down
    using buttons_handle_t = raii_nr_t<buttons_callback_NodeReference_t, window_t, const buttons_data_t&>;
    buttons_handle_t add_buttons_callback(std::function<void(const buttons_data_t&)> fn);
    using keys_handle_t = raii_nr_t<keys_callback_NodeReference_t, window_t, const keys_data_t&>;
    keys_handle_t add_keys_callback(std::function<void(const keys_data_t&)> fn);
    using text_handle_t = raii_nr_t<text_callback_NodeReference_t, window_t, const text_data_t&>;
    text_handle_t add_text_callback(std::function<void(const text_data_t&)> fn);
    using move_handle_t = raii_nr_t<move_callback_NodeReference_t, window_t, const move_data_t&>;
    move_handle_t add_move_callback(std::function<void(const move_data_t&)> fn);
    using resize_handle_t = raii_nr_t<resize_callback_NodeReference_t, window_t, const resize_data_t&>;
    resize_handle_t add_resize_callback(std::function<void(const resize_data_t&)> fn);
    using close_handle_t = raii_nr_t<close_callback_NodeReference_t, window_t, const close_data_t&>;
    close_handle_t add_close_callback(std::function<void(const close_data_t&)> fn);
    using mouse_move_handle_t = raii_nr_t<mouse_position_callback_NodeReference_t, window_t, const mouse_move_data_t&>;
    mouse_move_handle_t add_mouse_move_callback(std::function<void(const mouse_move_data_t&)> fn);
    using mouse_motion_handle_t = raii_nr_t<mouse_motion_callback_NodeReference_t, window_t, const mouse_motion_data_t&>;
    mouse_motion_handle_t add_mouse_motion_callback(std::function<void(const mouse_motion_data_t&)> fn);

    using key_down_handle_t = raii_nr_t<key_down_callbacks_NodeReference_t, window_t, const keys_data_t&>;
    key_down_handle_t add_key_down_callback(std::function<void(const keys_data_t&)> fn);
    using mouse_down_handle_t = raii_nr_t<mouse_down_callbacks_NodeReference_t, window_t, const buttons_data_t&>;
    mouse_down_handle_t add_mouse_down_callback(std::function<void(const buttons_data_t&)> fn);

    using drop_handle_t = raii_nr_t<drop_callback_NodeReference_t, window_t, const drop_data_t&>;
    drop_handle_t add_drop_callback(std::function<void(const drop_data_t&)> fn);

    using key_handle_t = raii_nr_t<key_callback_NodeReference_t, window_t, const key_data_t&>;
    using text_callback_handle_t = raii_nr_t<text_callback_NodeReference_t, window_t, const text_data_t&>;

    using button_data_t = buttons_data_t;
    using mouse_down_data_t = buttons_data_t;
    using mouse_up_data_t = buttons_data_t;
    using mouse_click_data_t = buttons_data_t;
    using key_down_data_t = key_data_t;
    using key_up_data_t = key_data_t;
    using key_click_data_t = key_data_t;

    struct properties_t {
      fan::vec2i size = default_window_size;
      fan::vec2i position = fan::vec2i(-1, -1);
      std::string name = default_window_name;
      std::uint64_t flags = 0;
      int open_mode = mode::windowed;
      // windowed only: opens maximized, size and position are what un-maximizing gives
      bool maximized = false;
      int opengl_major = 0; // 0 = auto-detect max supported via dummy window
      int opengl_minor = 0;
    };

    void open();
    void open(std::uint64_t flags);
    void open(const properties_t& props);
    void close();
    void make_context_current();
    // How far the wheel turned since the last call, 1 is a notch of a mouse's, up is positive. A touchpad turns it a
    // little with every frame, as a button that is one long press
    f64_t take_wheel() { return std::exchange(wheel_turned, 0.0); }

    void handle_key_states(); // can be 1 or 2 aka press or repeat
    std::uint32_t handle_events();

    // Note key state in this cb will give keyboard repeat delay, if you want instant call on key down, use on_key_down
    key_handle_t add_key_callback(int key, keyboard_state_t st, std::function<void(const key_data_t&)> fn);
    buttons_handle_t on_mouse_click(std::uint16_t button, buttons_cb_t fn);
    mouse_down_handle_t on_mouse_down(std::uint16_t button, buttons_cb_t fn);
    buttons_handle_t on_mouse_up(std::uint16_t button, buttons_cb_t fn);
    key_handle_t on_key_click(int key, key_cb_t fn);
    key_handle_t on_key_down(int key, key_cb_t fn);
    key_handle_t on_key_up(int key, key_cb_t fn);
    mouse_move_handle_t on_mouse_move(mouse_move_cb_t fn);
    resize_handle_t on_resize(resize_cb_t fn);
    window_t::drop_handle_t on_drop(std::function<void(const drop_data_t&)> fn);
    fan::vec2i get_size() const;
    // the screen's pixels for one of get_size's units: not 1 with a scaled display on Wayland, or in a zoomed page
    fan::vec2 get_pixel_scale() const;
    void set_size(const fan::vec2i& window_size);
    fan::vec2 get_position() const;
    void set_position(const fan::vec2& position);
    bool is_maximized() const;
    // minimized on Windows puts the window at -32000,-32000: not a position to remember
    bool is_minimized() const;
    void minimize();
    GLFWmonitor* get_current_monitor();
    fan::vec2 get_primary_monitor_resolution();
    fan::vec2 get_current_monitor_resolution();
    void set_windowed();
    void set_fullscreen();
    void set_borderless();
    // mini player: a small undecorated window kept above other windows, in the work area's bottom right corner.
    // Turning it off goes back to the window as it was. display_mode stays windowed meanwhile
    void set_compact(bool on, fan::vec2i size = fan::vec2i(480, 270));
    bool compact = false;
    void set_cursor(int flag);
    void toggle_cursor();
    // the mouse's own steps while the cursor is disabled, without the system's acceleration (where the system can)
    void set_raw_mouse(bool on);
    bool is_cursor_enabled() const;
    // the window is in a page: the pointer leaves it at the edges, who steers something with it has to disable the cursor
    static constexpr bool pointer_needs_lock() {
    #if defined(__EMSCRIPTEN__)
      return true;
    #else
      return false;
    #endif
    }
    void set_display_mode(int mode);
    fan::vec2d get_mouse_position() const;
    int key_state(int key) const;
    bool key_pressed(int key, int press = fan::keyboard_state::press) const;
    fan::vec2 get_gamepad_axis(int key) const;
    // Called every few ms while a finished frame waits for the screen, on the drawing thread: input that shouldn't wait
    // for the next one. The gamepad and a held mouse's position are fresh then, nothing may be drawn. Only a browser
    // does, some draw 30 times a second
    std::function<void()> while_waiting;
    // The same for the keys and buttons of a held mouse, each once and in its order among the mouse's movements (the
    // position is up to there). The next frame sees them as always too
    std::function<void(int key, bool mouse_button, bool down)> key_while_waiting;
    // how long the last frame took the drawing thread, without the wait for the screen. 0: not known, only a browser tells
    f32_t frame_work_ms = 0;
    // A frame begins just before the screen wants it, not right after the last one: what it shows is newer by most of a
    // refresh. Where only a browser knows when that is, on a desktop it changes nothing
    bool late_frames = false;
    // when the last frame was drawn on the screen, steady_clock's ns. 0: not known
    std::uint64_t frame_drawn_ns = 0;
    // The one of a known kind that is played with, also while another window is in front. False: there is none. With
    // several (Steam adds one of its own that may stay silent) the last one used, the first until one is
    bool get_gamepad(fan::gamepad_state_t& state) const;
    // On Linux Valve's controllers are read without Steam: they stop being a mouse and keyboard with the first call,
    // until this
    void release_gamepad();
    // the names of all of them, the one in use marked, and of those that can't be used
    std::string gamepad_names() const;
    std::uint8_t get_antialiasing() const;
    void set_antialiasing(int samples);
    void set_name(const std::string& name);
    void set_icon(const fan::image::info_t& icon_info);
    void swap_buffers();

    void set_should_close(bool flag);
    bool should_close() const;

    GLFWglproc get_proc_address(const std::string_view func_name);

    void set_error_callback(GLFWerrorfun callback);

    void show();
    // off the screen until flags::hidden is taken away again, the program draws on
    void hide();
    // false: showing the window (the engine does it at the first frame) doesn't take the focus from another program
    void set_focus_on_show(bool focus);
    // the window has the keyboard focus (false while another program is in front)
    bool is_focused();
    bool is_wayland() const;
    // the screen saver, the lock after some idle time and the screen's going dark wait until it is called with false or
    // the program ends. reason: some desktops show it. False: this desktop has no way to ask (Linux without
    // org.freedesktop.ScreenSaver on D-Bus, or built without D-Bus)
    static bool keep_screen_on(bool on, const std::string& reason = "a video plays");
    // Wayland opens a window where the desktop likes. KDE's window manager can be asked to put this one, once it shows,
    // where the window of another process is: the same screen, desktop, place and size, and the focus stays where it
    // was. Called before the window is shown, end_take_place a few seconds after. False on every other desktop
    bool can_take_place() const;
    bool take_place_of(int process);
    void end_take_place();
    // the screen's refresh rate (draws a second) the window is on. Wayland doesn't tell where a window is: the
    // fastest screen there, so pacing to it never shows a frame late
    int get_refresh_rate();

#if defined(fan_platform_windows)
    //---------------------------Windows specific code---------------------------

  private:
    enum WINDOWCOMPOSITIONATTRIB { WCA_USEDARKMODECOLORS = 26 };
    struct WINDOWCOMPOSITIONATTRIBDATA {
      WINDOWCOMPOSITIONATTRIB Attrib;
      PVOID pvData;
      SIZE_T cbData;
    };
    typedef BOOL(WINAPI* fn_should_apps_use_dark_mode)();
    typedef BOOL(WINAPI* fn_is_dark_mode_allowed_for_window)(HWND hWnd);
    typedef BOOL(WINAPI* fn_set_window_composition_attribute)(HWND hWnd, WINDOWCOMPOSITIONATTRIBDATA* data);
    
    fn_should_apps_use_dark_mode _should_apps_use_dark_mode = nullptr;
    fn_is_dark_mode_allowed_for_window _is_dark_mode_allowed_for_window = nullptr;
    fn_set_window_composition_attribute _set_window_composition_attribute = nullptr;
    DWORD g_build_number = 0;
    bool dark_mode_initialized = false;

    void initialize_dark_mode();
    bool is_high_contrast() const;

  public:
    HWND get_win32_handle();
    void set_topmost();
    void make_click_through();
    void apply_window_theme();
    //---------------------------Windows specific code---------------------------
#endif

    bool is_key_clicked(int key);
    bool is_key_down(int key);
    bool is_key_released(int key);
    bool is_mouse_clicked(int button);
    bool is_mouse_down(int button);
    bool is_mouse_released(int button);
    bool is_gamepad_button_down(int key);
    bool is_gamepad_axis_active(int key);
    fan::vec2 get_current_gamepad_axis(int key);

    template <typename... keys_t>
    bool are_keys_down(keys_t... keys) {
      return (... && is_key_down(keys));
    }

    char get_char_pressed() const;

    std::string get_clipboard() const;
    void set_clipboard(const std::string& text);

    double last_frame_time = glfwGetTime();
    f64_t m_delta_time = 1.0 / 256.0;
    std::uint32_t m_frame_counter = 0;

    buttons_callback_t m_buttons_callback;
    keys_callback_t m_keys_callback;
    key_callback_t m_key_callback;
    text_callback_t m_text_callback;
    move_callback_t m_move_callback;
    resize_callback_t m_resize_callback;
    close_callback_t m_close_callback;
    mouse_position_callback_t m_mouse_position_callback;
    mouse_motion_callback_t m_mouse_motion_callback;
    mouse_down_callbacks_t m_mouse_down_callbacks;
    key_down_callbacks_t m_key_down_callbacks;
    drop_callback_t m_drop_callback;

    std::uint64_t flags = 0;
    std::uint8_t m_antialiasing_samples = 0;

    operator GLFWwindow* () {
      return glfw_window;
    }
    operator GLFWwindow* const () const {
      return glfw_window;
    }

    f64_t wheel_turned = 0;
    int prev_key_states[fan::input_last + 1]{};
    int key_states[fan::input_last + 1]{};
    f32_t gamepad_axis_deadzone = 0.12f;
    GLFWwindow* glfw_window = nullptr;

    fan::vec2d previous_mouse_position = -0xfff;

    fan::vec2 drag_delta_start = -1;
    std::uint8_t display_mode = (std::uint8_t)mode::windowed;
    // the window before borderless or full screen, what set_windowed() goes back to
    bool windowed_saved = false;
    bool windowed_maximized = false;
    fan::vec2i windowed_position = 0;
    fan::vec2i windowed_size = 0;
    void save_windowed_state();

    std::uint32_t char_pressed = 0;
  };

  fan::vec2i get_primary_screen_resolution();
  // Opens a file, a folder or a link (utf-8) with the program the system has for it. In the browser a link opens in a new
  // tab and a file is downloaded; there are no folders to show
  void open_with_system(const std::string& path);
#if !defined(fan_platform_windows) && (!defined(FAN_WASM) || defined(FAN_WEB_ENGINE))
  // A picture on the clipboard, the bytes of a png. Empty when there is none. On Linux a clipboard program is asked for
  // it (wl-paste, xclip), in the browser it is what the last paste brought. Can take a while: not for the drawing thread
  std::vector<std::uint8_t> get_clipboard_image();
  bool set_clipboard_image(const std::string& png_path);
#endif
}

#endif
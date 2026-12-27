module;

export module fan.window.input_inject;

#if defined(FAN_WINDOW)

import std;

import fan.window.input_common;

export namespace fan::window {
  struct input_injector_t {
    enum class backend_e : std::uint8_t {
      none,
      win32,
      x11,
      uinput
    };

    input_injector_t() = default;
    input_injector_t(const input_injector_t&) = delete;
    input_injector_t& operator=(const input_injector_t&) = delete;
    ~input_injector_t();

    bool open();
    void close();
    bool is_open() const;
    backend_e get_backend() const;
    const char* get_backend_name() const;

    void set_desktop(std::int32_t x, std::int32_t y, std::int32_t width, std::int32_t height);
    bool move(std::int32_t x, std::int32_t y);
    // like a mouse: a game that reads the movement itself gets all of it, the pointer stays on the desktop set above
    // A pointer that shows goes exactly pointer_scale times that far, without the system's own speed and acceleration
    bool move_relative(std::int32_t dx, std::int32_t dy, double pointer_scale = 1.0);
    void keep_on_desktop();
    bool button(std::uint8_t button, bool state);
    bool key(std::uint16_t scancode, bool state);
    void release_all();

    static std::uint16_t scancode_to_evdev(std::uint16_t scancode);

    backend_e backend = backend_e::none;
    void* x11_display = nullptr;
    int uinput_pointer = -1;
    int uinput_keyboard = -1;
    std::int32_t desktop_x = 0;
    std::int32_t desktop_y = 0;
    std::int32_t desktop_width = 0;
    std::int32_t desktop_height = 0;
    std::int32_t last_x = 0;
    std::int32_t last_y = 0;
    // where move_relative put the pointer, with what is less than a pixel
    double pointer_x = 0, pointer_y = 0;
    bool pointer_put = false;
    int pointer_taken = 0; // times in a row it was somewhere else at the next movement
    std::chrono::steady_clock::time_point pointer_free_at {};
    std::vector<std::uint16_t> held_keys;
    std::vector<std::uint8_t> held_buttons;
  };

  // An Xbox 360 gamepad that is not there, games see it as a real one. On Windows it needs the ViGEmBus driver
  // (github.com/nefarius/ViGEmBus), nowhere else yet. Any thread
  struct virtual_gamepad_t {
    virtual_gamepad_t() = default;
    virtual_gamepad_t(const virtual_gamepad_t&) = delete;
    virtual_gamepad_t& operator=(const virtual_gamepad_t&) = delete;
    ~virtual_gamepad_t();

    // plugs it in when it is not. False: no driver, looked for again a few seconds later
    bool set(const fan::gamepad_state_t& state);
    void close(); // unplugs it
    bool is_open() const;
    std::uint64_t quiet_ms() const; // since the last set

  private:
    bool open();

    mutable std::mutex mutex;
    void* device = nullptr;
    std::uint32_t serial = 0;
    std::chrono::steady_clock::time_point set_at {}, retry_at {};
  };
}

#endif
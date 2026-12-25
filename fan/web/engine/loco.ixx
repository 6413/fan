module;

#include <fan/utils/utility.h>
#include <cstdint>

// fan.graphics.loco for the browser: the engine a program opens and calls process_frame on, with the desktop's names.
// The drawing thread is the program's own, as on the desktop: a frame is made there and handed to the page's thread,
// which shows it with the browser's next one
export module fan.graphics.loco;

import std;
import fan.types;
import fan.types.vector;
import fan.types.color;
import fan.time;
import fan.console;
import fan.window;
import fan.window.input;
import fan.window.input_action;
import fan.graphics.image_load;
import fan.graphics.common_context;
import fan.graphics.shapes;
import fan.graphics.input_subsystem;
import fan.graphics.gui.base;
import fan.graphics.gui.text_logger;

export struct loco_t;

struct global_loco_t {
  loco_t* loco = nullptr;
  operator loco_t* () { return loco; }
  global_loco_t& operator=(loco_t* l) {
    loco = l;
    return *this;
  }
  loco_t* operator->() { return loco; }
};
export global_loco_t& gloco();

export namespace fan::graphics {
  struct vram_usage_t {
    std::uint64_t used = 0;
    std::uint64_t budget = 0;
    std::uint64_t total = 0;
    std::uint64_t card_used = 0;
  };
  // a page isn't told
  bool get_vram_usage(vram_usage_t& out) { return false; }

  enum class post_process_mode_e { none, bloom, blur, bloom_blur };

  struct renderer_state_t {
    fan::color clear_color = {0.f, 0.f, 0.f, 1.f};
    lighting_t lighting;
    bool render_shapes_top = false;
  };
  struct gui_state_t {
    void* settings_menu = nullptr;
    fan::console_t console;
    bool render_console = false;
    bool render_debug_memory = false;
    bool show_fps = false;
    bool render_settings_menu = false;
    bool settings_key_used = false;
    bool allow_docking = true;
    bool gui_initialized = false;
    bool enable_overlay = true;
    gui::text_logger_t text_logger;
    gui_draw_cb_t gui_draw_cb;
    std::uint32_t frame_count = 0;
    std::uint32_t last_fps = 0;
    fan::time::timer fps_timer {false};
  };
}

export struct loco_t {
  fan::init_manager_t::cleaner_t _cleaner;
  struct properties_t {
    bool render_shapes_top = false;
    bool vsync = true;
    fan::vec2 window_position = -1;
    fan::vec2 window_size = -1;
    bool window_maximized = false;
    std::uint64_t window_flags = 0;
    int window_open_mode = fan::window_t::mode::windowed;
    std::uint8_t samples = 0;
    fan::graphics::post_process_mode_e post_process_mode = fan::graphics::post_process_mode_e::none;
    f32_t blur_amount = 0.08f;
    f32_t blur_filter_radius = 0.02f;
    bool blur_focus_enabled = false;
    bool blur_focus_follow_mouse = false;
    fan::vec2 blur_focus_position = fan::vec2(0.5f, 0.5f);
    f32_t blur_focus_radius = 0.25f;
    f32_t blur_focus_falloff = 0.15f;
  } open_props;
  struct post_process_settings_t {
    std::optional<fan::color> clear_color;
    std::optional<fan::color> ambient_color;
    std::optional<fan::graphics::post_process_mode_e> mode;
    std::optional<f32_t> bloom_strength;
    std::optional<f32_t> bloom_threshold;
    std::optional<f32_t> bloom_knee;
    std::optional<f32_t> bloom_smooth_rate;
    std::optional<f32_t> bloom_luma_scale;
    std::optional<f32_t> bloom_adaptation_blend;
    std::optional<fan::vec3> bloom_tint;
    std::optional<f32_t> bloom_filter_radius;
    std::optional<f32_t> blur_amount;
    std::optional<f32_t> blur_filter_radius;
    std::optional<bool> blur_focus_enabled;
    std::optional<f32_t> gamma;
    std::optional<f32_t> exposure;
    std::optional<f32_t> contrast;
  };

  std::int32_t target_fps = 0;
  bool init_gloco;
  fan::window_t window;

  loco_t();
  loco_t(const properties_t& p);
  ~loco_t();
  loco_t(const loco_t&) = delete;
  loco_t& operator=(const loco_t&) = delete;

  bool should_close() { return window.should_close(); }
  // true when the window was closed
  bool process_frame(const std::function<void()>& cb);
  bool process_frame() { return process_frame([] {}); }
  void loop(const std::function<void()>& cb) {
    while (!process_frame(cb)) {}
  }

  fan::graphics::image_t image_load(const std::string& path, const std::source_location& from = std::source_location::current()) {
    return fan::graphics::image_t(path, from);
  }
  fan::graphics::image_t image_load(const std::string& path, const fan::graphics::image_load_properties_t& p,
    const std::source_location& from = std::source_location::current()) {
    return fan::graphics::image_t(path, p, from);
  }
  fan::graphics::image_t image_load(const fan::image::info_t& info) { return fan::graphics::image_t(info); }
  fan::graphics::image_t image_load(const fan::image::info_t& info, const fan::graphics::image_load_properties_t& p) {
    return fan::graphics::image_t(info, p);
  }
  void image_unload(fan::graphics::image_t image) { image.unload(); }
  bool is_image_valid(fan::graphics::image_t image) { return image.valid(); }

  fan::graphics::context_camera_t& camera_get(fan::graphics::camera_nr_t nr);
  void camera_move(fan::graphics::context_camera_t&, f32_t = 1000.f, f32_t = 12) {}
  void camera_move(f32_t = 1000.f, f32_t = 12) {}
  void camera_set_perspective(fan::graphics::camera_nr_t nr, f32_t fov, const fan::vec2& window_size);
  void viewport_set(fan::graphics::viewport_nr_t nr, const fan::vec2& position, const fan::vec2& size);
  void viewport_set(const fan::vec2&, const fan::vec2&) {}

  void set_window_name(const std::string& name) { window.set_name(name); }
  void set_window_icon(const fan::image::info_t& info) { window.set_icon(info); }

  bool is_mouse_clicked(int button = fan::mouse_left) { return clicked(button); }
  bool is_mouse_down(int button = fan::mouse_left) { return down(button); }
  bool is_mouse_released(int button = fan::mouse_left) { return window.key_state(button) == (int)fan::mouse_state::release; }
  bool is_key_clicked(int key) { return clicked(key); }
  bool is_key_down(int key) { return down(key); }
  bool is_key_released(int key) { return window.key_state(key) == (int)fan::keyboard_state::release; }
  fan::vec2 get_raw_mouse_position() const { return window.get_mouse_position(); }
  fan::vec2 get_mouse_position() const;
  bool is_active(std::string_view action, int state = fan::window::input_action_t::press) { return input.input_action.is_active(action, state); }
  bool is_toggled(std::string_view action) { return input.input_action.is_toggled(action); }
  bool is_clicked(std::string_view action) { return input.input_action.is_clicked(action); }
  // the program used this frame's settings key (Esc) itself, the settings menu doesn't toggle on it
  void use_settings_key() { gui.settings_key_used = true; }
  void* get_settings_menu() { return gui.settings_menu; }
  fan::console_t& get_console() { return gui.console; }

  // the browser paces the frames, always with the screen
  bool& get_vsync() { return vsync; }
  void set_vsync(bool on) { vsync = on; }
  void set_vsync_without_waiting(bool) {}
  void set_target_fps(std::int32_t fps, bool = true) { target_fps = fps; }
  f64_t& get_delta_time() { return window.m_delta_time; }

  void set_settings(const post_process_settings_t& p) {
    if (p.clear_color) renderer_state.clear_color = *p.clear_color;
    if (p.ambient_color) renderer_state.lighting.set_target(*p.ambient_color, 0.f);
  }
  fan::graphics::lighting_t& get_lighting() { return renderer_state.lighting; }
  fan::color& get_clear_color() { return renderer_state.clear_color; }
  void set_culling_enabled(bool) {}
  void set_clear_color(const fan::color& c) { renderer_state.clear_color = c; }
  fan::window::input_action_t& get_input_action() { return input.input_action; }

  // no post processing here, the settings menu keeps its values
  f32_t* get_bloom_filter_radius_ptr() { return &unused; }
  f32_t* get_bloom_threshold_ptr() { return &unused; }
  f32_t* get_bloom_knee_ptr() { return &unused; }
  f32_t* get_bloom_smooth_rate_ptr() { return &unused; }
  f32_t* get_bloom_luma_scale_ptr() { return &unused; }
  f32_t* get_bloom_adaptation_blend_ptr() { return &unused; }
  f32_t* get_bloom_strength_ptr() { return &unused; }
  f32_t* get_gamma_ptr() { return &unused; }
  f32_t* get_exposure_ptr() { return &unused; }
  f32_t* get_contrast_ptr() { return &unused; }
  fan::vec3* get_bloom_tint_ptr() { return &unused_tint; }

  using resize_handle_t = fan::window_t::resize_handle_t;
  resize_handle_t on_resize(fan::window_t::resize_cb_t cb) { return window.on_resize(std::move(cb)); }

  fan::graphics::camera_list_t camera_list;
  fan::graphics::shader_list_t shader_list;
  fan::graphics::image_list_t image_list;
  fan::graphics::viewport_list_t viewport_list;
  fan::graphics::context_functions_t context_functions;
  fan::graphics::context_t context;
  fan::graphics::renderer_state_t renderer_state;
  fan::graphics::gui_state_t gui;
  fan::graphics::input_subsystem_t input;
  fan::graphics::update_callback_t m_update_callback;
  std::vector<std::function<void()>> single_queue;
  fan::graphics::render_view_t orthographic_render_view;
  fan::graphics::render_view_t perspective_render_view;
  fan::graphics::image_t default_texture;
  fan::time::timer start_time;
  f32_t time = 0;

private:
  bool clicked(int key) { return window.key_state(key) == (int)fan::keyboard_state::press; }
  bool down(int key) {
    int state = window.key_state(key);
    return state == (int)fan::keyboard_state::press || state == (int)fan::keyboard_state::repeat;
  }
  void draw_gui();
  void show();

  bool vsync = true;
  f32_t unused = 0;
  fan::vec3 unused_tint = 1;
  struct page_t;
  std::unique_ptr<page_t> page;
};

export namespace fan::graphics {
  using engine_t = loco_t;
}

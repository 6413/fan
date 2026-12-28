module;

#if defined(FAN_GUI)
#endif

export module fan.graphics.gui.settings_menu;

#if defined (FAN_WINDOW)

import std;

#if defined(FAN_GUI)

import fan.types;
import fan.types.vector;
import fan.types.color;
#if defined(FAN_JSON)
import fan.types.json;
#endif
import fan.time;
import fan.window;
import fan.graphics.gui.types;
import fan.graphics.gui.keybinds_menu;

export namespace fan::graphics::gui {
  struct settings_config_t {
    struct display_settings_t {
      int display_mode = 1;
      int target_fps = 165;
      int resolution_index = -1;
      fan::vec2i window_position = -1;
      fan::vec2i custom_resolution = fan::vec2i(-1, -1);
      // window_position and custom_resolution stay the un-maximized ones while this is set
      bool maximized = false;
      int renderer = 0;
    };
    struct performance_settings_t {
      bool vsync = true;
      bool show_fps = false;
      bool show_profiler = false;
      bool track_heap = false;
      bool track_opengl_calls = false;
    };
    struct debug_settings_t {
      bool frustum_culling_enabled = true;
      bool visualize_culling = false;
      fan::vec2 culling_padding = 0.0f;
      f32_t settings_bg_alpha = 0.99f;
      int fill_mode = 0;
    };
    struct audio_settings_t {
      f32_t volume = 1.0f;
    };
    // the gui text size and the font files, an empty path is the built-in font
    struct interface_settings_t {
      f32_t font_scale = 1.f;
      // how solid the letters are: their edges' coverage times this (gui::set_font_weight), 1 as the font is
      f32_t font_weight = 1.f;
      // ClearType-style text (gui::set_font_subpixel), where the gpu can draw it
      bool font_subpixel = true;
      // the screen's colour stripes go blue, green, red
      bool font_subpixel_bgr = false;
      std::string font_paths[3];
    };
    struct post_processing_t {
      int mode = 0;
      fan::color clear_color = fan::color(0.f, 0.f, 0.f, 1.f);
      fan::color ambient_color = fan::color(0.1f, 0.1f, 0.1f, 1.f);
      f32_t bloom_strength = 0.0445f;
      f32_t bloom_threshold = 1.0f;
      f32_t bloom_knee = 0.1f;
      f32_t bloom_filter_radius = 0.1f;
      f32_t bloom_smooth_rate = 5.0f;
      f32_t bloom_luma_scale = 3.0f;
      f32_t bloom_adaptation_blend = 0.0f;
      fan::vec3 bloom_tint{1.f, 1.f, 1.f};
      f32_t blur_amount = 0.08f;
      f32_t blur_filter_radius = 0.02f;
      bool blur_focus_enabled = false;
      bool blur_focus_follow_mouse = false;
      fan::vec2 blur_focus_position = fan::vec2(0.5f, 0.5f);
      f32_t blur_focus_radius = 0.25f;
      f32_t blur_focus_falloff = 0.15f;
      f32_t gamma = 1.0f;
      f32_t exposure = 1.0f;
      f32_t contrast = 1.0f;
    };
#if defined(FAN_JSON)
    void load_from_json(const fan::json& j) ;
    fan::json to_json() const;
#endif
    std::string config_save_path = "fan_settings.json";
    display_settings_t display;
    performance_settings_t performance;
    debug_settings_t debug;
    audio_settings_t audio;
    interface_settings_t interface_;
    post_processing_t post_processing;
  };
  struct settings_menu_t {
    typedef void(*page_function_t)(settings_menu_t*, const fan::vec2&, const fan::vec2&);
    struct page_t {
      bool toggle = false;
      std::string name;
      page_function_t render_page_left;
      page_function_t render_page_right;
      f32_t split_ratio = 0.5f;
    };
    settings_menu_t();
    ~settings_menu_t();
    void init_runtime();
    static bool draw_toggle_row(const char* label, bool* enabled);
    static void draw_sub_row(const char* sublabel, auto widget_fn, f32_t sublabel_indent = 24.f, f32_t subwidget_indent = 0.f);
    static void begin_menu_left(const char* name, const fan::vec2& pos, const fan::vec2& size);
    static void end_menu_left();
    static void menu_graphics_left(settings_menu_t* menu, const fan::vec2& pos, const fan::vec2& size);
    static void menu_graphics_right(settings_menu_t* menu, const fan::vec2& pos, const fan::vec2& size);
    static void menu_audio_left(settings_menu_t* menu, const fan::vec2& pos, const fan::vec2& size);
    static void menu_audio_right(settings_menu_t* menu, const fan::vec2& pos, const fan::vec2& size);
    void query_current_resolution();
    void on_window_resize(const fan::vec2i& new_size);
    void apply_config(bool construct, bool runtime);
    void mark_dirty();
    void update();
    void handle_text_size_keys(); // Ctrl + and Ctrl - make the text bigger and smaller, Ctrl 0 back to normal: every program, saved as Text size
    void change_target_fps(int dir);
    void render_display_mode();
    void render_target_fps();
    void render_resolution_dropdown();
    void render_separator_full_width(f32_t y_offset = 0.f);
    void render_interface_settings();
    // a font picked for one of the gui fonts, it loads on the next start
    void set_font_file(int type, const std::string& path);
    void render_settings_left(const fan::vec2& pos, const fan::vec2& size);
    void render_settings_right(const fan::vec2& pos, const fan::vec2& size, f32_t min_x);
    fan::vec2 render_settings_top(f32_t min_x);
    static f32_t top_height(); // the title and the pages' names
    void render();
    void reset_page_selection();
    int text_size_keys_held = 0;
    // the old default look, for programs whose own theme was made on top of its spacing
    static void set_settings_theme();
    bool load();
    void save();
    static constexpr int wnd_flags =
      fan::graphics::gui::window_flags_no_move |
      fan::graphics::gui::window_flags_no_collapse |
      fan::graphics::gui::window_flags_no_resize |
      fan::graphics::gui::window_flags_no_title_bar;
    static constexpr fan::color title_color = fan::color::from_rgba(0x948c80ff) * 1.5f;
    static constexpr int fps_values[] = {0, 30, 60, 144, 165, 240, 244};
    static constexpr std::int64_t save_delay_ms = 250;
    inline static f32_t bg_alpha = 0.99f;
    inline static bool hide_bg = false;
    fan::graphics::gui::keybind_menu_t keybind_menu;
    settings_config_t config;
    std::deque<page_t> pages;
    fan::time::timer save_timer;
    fan::window_t::resize_handle_t resize_handle;
    fan::window_t::move_handle_t move_handle;
    // which font row the mouse is over this frame, -1 for none: a .ttf or .otf dropped on the window goes there
    int font_drop_type = -1;
    int current_page = 0;
    int last_frame = -2; // the gui frame the menu was last drawn in
    int current_resolution = 0;
    f32_t min_x = 40.f;
    bool is_dirty = false;
  };
}
#endif

#endif
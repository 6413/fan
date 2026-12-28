module;

#if defined (FAN_WINDOW)

#if defined(FAN_GUI)
  #ifndef GLFW_INCLUDE_NONE
    #define GLFW_INCLUDE_NONE
  #endif
  #include <GLFW/glfw3.h>
#endif

#include <fan/utils/utility.h>

#if defined(FAN_WASM)
  #include <webgpu/webgpu.h>
#else
  #include <vulkan/vulkan.h>
#endif

// clang with the MSVC STL: std::convertible_to is not visible through import std here otherwise
#if defined(_MSC_VER) && defined(__clang__)
  #include <concepts>
#endif

#endif

export module fan.graphics.gui.base;

#if defined (FAN_WINDOW)

import std;

#if defined(FAN_GUI)

#if defined (FAN_AUDIO)
  import fan.audio;
#endif

import fan.types;
export import fan.i18n;
import fan.window.input;
import fan.graphics.gui.core;
import fan.graphics.gui.gizmo;
import fan.graphics.gui.types;
import fan.types.vector;
import fan.types.color;
import fan.types.matrix;
import fan.types.compile_time_string;
import fan.utility;
import fan.math;
import fan.math.intersection;
import fan.formatter;
import fan.graphics.common_context;

// between gui.base's own files
namespace fan::graphics::gui {
  void update_fonts();
  void set_dark_style();
  void scale_plot_lines(f32_t times);
  namespace plot {
    void set_default_plot_style(std::vector<fan::color> lines, const fan::color& back, const fan::color& legend, const fan::color& text, const fan::color& grid);
  }
}

export namespace fan::graphics::gui {

  inline constexpr std::size_t default_font_size_index = 9;
  inline constexpr f32_t font_sizes[] = {
    4, 5, 6, 7, 8, 9, 10, 11, 12, 14,
    16, 18, 20, 22, 24, 28,
    32, 36, 48, 60, 72
  };

  namespace font {
    enum type_t { regular, bold, mono, count };
  }

  inline auto& get_font_paths() {
    static std::array<std::string, font::count> paths = {
      "fonts/Rosehand/Rosehand-Regular.ttf",
      "fonts/Rosehand/Rosehand-Bold.ttf",
      "fonts/JetBrainsMono/JetBrainsMono-Regular.ttf"
    };
    return paths;
  }

  // custom font files, picked by the app and loaded at the next init_fonts
  void set_font_path(font::type_t type, const std::string& path);
  // loads the fonts again from the paths now set, before the next frame: a picked font shows at once
  void reload_fonts();
  // goes up when the fonts were made again: a text measured before that can be wider now
  std::uint32_t fonts_generation();
  // about how many letters the last drawn frame had (everything taken from the font's texture). Goes through all of it: for measuring
  std::uint32_t drawn_letters();
  // the same, window by window
  std::vector<std::pair<std::string, std::uint32_t>> drawn_letters_by_window();
  // heavier or lighter letters without another font: the coverage of their edges times weight (1 as the font is,
  // 1.3 about as solid as Windows' own text). Reloads the fonts when it changes
  void set_font_weight(f32_t weight);
  f32_t get_font_weight();
  // subpixel (ClearType-like) text, the coloured letter edges of Windows' own text. Only where the gpu can draw it
  // (Vulkan with dual-source blending, subpixel_supported); reloads the fonts when it changes
  void set_font_subpixel(bool enabled);
  bool get_font_subpixel();
  // ClearType-style text for a screen whose stripes go blue, green, red
  void set_font_subpixel_bgr(bool bgr);
  bool get_font_subpixel_bgr();
  bool subpixel_supported();
  // the program does something of its own with Ctrl + wheel where the mouse is, called every frame that it does.
  // In a browser it zooms the page anywhere else
  void use_ctrl_wheel();
  f32_t get_font_scale();
  void set_font_scale(f32_t scale);

  topmost_window_data_t& topmost_data();
  void enforce_topmost();

  // for print
  inline std::ostream& operator<<(std::ostream& os, const str_view_t& label) {
    return os << static_cast<std::string_view>(label);
  }
  template<typename T>
  constexpr data_type_t get_imgui_data_type() {
    if constexpr (std::is_same_v<T, std::int8_t>) return ImGuiDataType_S8;
    else if constexpr (std::is_same_v<T, std::uint8_t>) return ImGuiDataType_U8;
    else if constexpr (std::is_same_v<T, std::int16_t>) return ImGuiDataType_S16;
    else if constexpr (std::is_same_v<T, std::uint16_t>) return ImGuiDataType_U16;
    else if constexpr (std::is_same_v<T, std::int32_t> || std::is_same_v<T, int>) return ImGuiDataType_S32;
    else if constexpr (std::is_same_v<T, std::uint32_t>) return ImGuiDataType_U32;
    else if constexpr (std::is_same_v<T, std::int64_t>) return ImGuiDataType_S64;
    else if constexpr (std::is_same_v<T, std::uint64_t>) return ImGuiDataType_U64;
    else if constexpr (std::is_same_v<T, f32_t>) return ImGuiDataType_Float;
    else if constexpr (std::is_same_v<T, double>) return ImGuiDataType_Double;
    else static_assert(!sizeof(T), "Unsupported type for ImGui");
  }

  void push_style_color(col_t index, const fan::color& col);
  void pop_style_color(int n = 1);

  void push_style_var(style_var_t index, f32_t val);
  void push_style_var(style_var_t index, const fan::vec2& val);
  void pop_style_var(int n = 1);

  bool button(str_view_t label, const fan::vec2& size = fan::vec2(0, 0));
  bool button(str_view_t label, const fan::vec2& size, f32_t font_size, font::type_t type = font::regular);
  struct button_centered_args_t {
    fan::vec2 size = fan::vec2(0, 0);
    fan::vec2i affects_axis = fan::vec2i(1, 1);
    fan::vec2 offset = 0.f;
  };
  bool button_centered(str_view_t label, const button_centered_args_t& args = {});


  bool button_fill(str_view_t label);

  f32_t calc_button_width(str_view_t label);

  bool invisible_button(str_view_t label, const fan::vec2& size = fan::vec2(0, 0));
  bool invisible_button(const fan::vec2& size = fan::vec2(0, 0));

  bool arrow_button(str_view_t label, dir_t dir);
  
  struct text_style_t {
    fan::color color = fan::colors::white;
    fan::color outline_color = fan::colors::black;
    f32_t font_size = 0.f;
    fan::vec2 pos = std::numeric_limits<f32_t>::max();
    fan::vec2 offset = 0.f;
    fan::vec2 text_offset = 0.f;
    fan::vec2 window_offset = std::numeric_limits<f32_t>::max();
    align_e align = align_e::left;
    bool outlined = false;
    bool wrapped = false;
    bool overlay = false;
  };

  /// <summary>
  /// Draws the specified text, with its position influenced by other GUI elements.
  /// </summary>
  /// <param name="color">The color of the text.</param>
  /// <param name="text">The text args to draw.</param>
  template <typename first_t, typename ...args_t>
  requires (!std::is_same_v<std::decay_t<first_t>, text_style_t>)
  void text(const fan::color& color, const first_t& first, const args_t&... args) {
    gui::push_style_color(col_text, color);
    std::string txt = fan::format_args(first, args...);
    ImGui::TextUnformatted(txt.c_str());
    gui::pop_style_color();
  }

  /// <summary>
  /// Draws text constructed from multiple arguments with default white color.
  /// </summary>
  /// <param name="args">Arguments to be concatenated with spaces.</param>
  template <typename first_t, typename ...args_t>
  requires (!std::is_same_v<std::decay_t<first_t>, text_style_t> &&
            !std::is_same_v<std::decay_t<first_t>, fan::color> &&
            (!std::is_same_v<std::decay_t<args_t>, text_style_t> && ...))
  void text(const first_t& first, const args_t&... args) {
    text(fan::colors::white, first, args...);
  }

  void text_disabled(std::string_view text);

  void text(std::string_view str, const text_style_t& style = {});
  void text_outlined(std::string_view str, text_style_t style = {});
  // every text drawn from now on gets an outline (thickness in pixels, 0 turns it off)
  void set_text_outline(f32_t thickness, const fan::color& color = fan::colors::black);
  // the outline as a shadow down right instead of a ring around the letters
  void set_text_outline_shadow(bool shadow);
  // no outline until the matching pop: text on a solid field (a button) reads without one
  void push_text_outline_off();
  void pop_text_outline_off();
  void text_wrapped(std::string_view str, text_style_t style = {});

  template <typename... args_t>
  void text(const text_style_t& style, const args_t&... args) {
    text(fan::format_args(args...), style);
  }

  template <typename... args_t>
  void text_outlined(const text_style_t& style, const args_t&... args) {
    text_outlined(fan::format_args(args...), style);
  }

  void text_box(
    std::string_view text,
    const fan::vec2& size = fan::vec2(0, 0),
    const fan::color& text_color = fan::colors::white,
    const fan::color& bg_color = fan::color()
  );

  void text_box_at(
    std::string_view text,
    const fan::vec2& pos,
    const fan::vec2& size = fan::vec2(0, 0),
    const fan::color& text_color = fan::colors::white,
    const fan::color& bg_color = fan::color()
  );

  f32_t calc_item_width();
  f32_t get_item_width();

  bool input_text(str_view_t label, std::string* buf, input_text_flags_t flags = 0, input_text_callback_t callback = nullptr, void* user_data = nullptr);
  bool input_text(std::string* buf, input_text_flags_t flags = 0, input_text_callback_t callback = nullptr, void* user_data = nullptr);

  bool input_text_multiline(str_view_t label, std::string* buf, const fan::vec2& size = fan::vec2(0, 0), input_text_flags_t flags = 0, input_text_callback_t callback = nullptr, void* user_data = nullptr);
  bool input_text_multiline(std::string* buf, const fan::vec2& size = fan::vec2(0, 0), input_text_flags_t flags = 0, input_text_callback_t callback = nullptr, void* user_data = nullptr);

  bool input_float(str_view_t label, f32_t* v, f32_t step = 0.0f, f32_t step_fast = 0.0f, const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float(str_view_t label, fan::vec2* v, const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float(str_view_t label, fan::vec3* v, const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float(str_view_t label, fan::vec4* v, const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float(f32_t* v, f32_t step = 0.0f, f32_t step_fast = 0.0f, const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float(fan::vec2* v, const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float(fan::vec3* v, const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float(fan::vec4* v, const char* format = "%.3f", input_text_flags_t flags = 0);

  bool input_int(str_view_t label, int* v, int step = 1, int step_fast = 100, input_text_flags_t flags = 0);
  bool input_int(str_view_t label, fan::vec2i* v, input_text_flags_t flags = 0);
  bool input_int(str_view_t label, fan::vec3i* v, input_text_flags_t flags = 0);
  bool input_int(str_view_t label, fan::vec4i* v, input_text_flags_t flags = 0);
  bool input_int(int* v, int step = 1, int step_fast = 100, input_text_flags_t flags = 0);
  bool input_int(fan::vec2i* v, input_text_flags_t flags = 0);
  bool input_int(fan::vec3i* v, input_text_flags_t flags = 0);
  bool input_int(fan::vec4i* v, input_text_flags_t flags = 0);

  bool color_edit3(str_view_t label, fan::color* color, color_edit_flags_t flags = 0);
  bool color_edit3(str_view_t label, fan::vec3* color, color_edit_flags_t flags = 0);
  bool color_edit3(fan::color* color, color_edit_flags_t flags = 0);
  bool color_edit3(fan::vec3* color, color_edit_flags_t flags = 0);
  bool color_edit4(str_view_t label, fan::color* color, color_edit_flags_t flags = 0);
  bool color_edit4(fan::color* color, color_edit_flags_t flags = 0);

  fan::vec2 get_window_pos();
  fan::vec2 get_window_size();

  void set_next_window_pos(const fan::vec2& position, cond_t cond = cond_none, const fan::vec2& pivot = 0);
  void set_next_window_size(const fan::vec2& size, cond_t cond = cond_none);
  // 0 every frame: a window that never scrolls, also not to something in it that gets the keyboard
  void set_next_window_scroll(fan::vec2 scroll);

  void set_next_window_bg_alpha(f32_t a);

  void set_window_font_scale(f32_t scale);

  bool is_mouse_dragging(int button = 0, f32_t threshold = -1.0f);

  bool is_item_deactivated_after_edit();

  void set_mouse_cursor(cursor_t type);

  style_t& get_style();
  fan::vec2 get_frame_padding();

  fan::color get_color(col_t idx);
  std::uint32_t get_color_u32(col_t idx);

  void separator();
  void spacing();

  io_t& get_io();

  template <typename... Args>
  bool tree_node_ex(void* id, tree_node_flags_t flags, const char* fmt, Args&&... args) {
    return ImGui::TreeNodeEx(id, flags, fmt, std::forward<Args>(args)...);
  }

  bool tree_node_ex(str_view_t label, tree_node_flags_t flags = 0);

  void tree_pop();

  bool tree_node(str_view_t label);

  bool is_item_toggled_open();

  void dummy(const fan::vec2& size);

  void fill_width();
  void fill_width_except(str_view_t next_label);
  f32_t fill_width_between(f32_t left_w, f32_t right_w);
  f32_t calc_item_spacing_x();
  void spacing(f32_t px);

  draw_list_t* get_window_draw_list();
  draw_list_t* get_foreground_draw_list();
  draw_list_t* get_background_draw_list();

  window_data_t* get_current_window();
  // finds window by name
  window_data_t* find_window(const fan::str_view_t name);

  bool combo(str_view_t label, int* current_item, const char* const items[], int items_count, int popup_max_height_in_items = -1);

  
  bool combo(str_view_t label, int* current_item, const char* items_separated_by_zeros, int popup_max_height_in_items = -1);

  bool combo(str_view_t label, int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data, int items_count, int popup_max_height_in_items = -1);

  bool combo(str_view_t id, int* current, int count, auto&& getter) {
    using F = std::decay_t<decltype(getter)>;
    return ImGui::Combo(id, current, [](void* d, int i) -> const char* { return (*static_cast<F*>(d))(i); }, static_cast<void*>(&getter), count);
  }

  bool combo(int* current_item, const char* const items[], int items_count, int popup_max_height_in_items = -1);
  bool combo(int* current_item, const char* items_separated_by_zeros, int popup_max_height_in_items = -1);
  bool combo(int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data, int items_count, int popup_max_height_in_items = -1);

  bool checkbox(str_view_t label, bool* v);
  bool checkbox(bool* v);


  bool list_box(str_view_t label, int* current_item, const char* const items[], int items_count, int height_in_items = -1);

  bool list_box(str_view_t label, int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data, int items_count, int height_in_items = -1);

  bool toggle_button(str_view_t label, bool* v);

  fan::vec2 get_position_bottom_corner(std::string_view text = {}, std::uint32_t reverse_yoffset = 0);

  void send_drag_drop_item(str_view_t id, const std::wstring& path, str_view_t popup = "");

  void receive_drag_drop_target(str_view_t id, std::function<void(std::string)> receive_func);
  void receive_drag_drop_target(str_view_t id, std::function<void(const std::vector<std::string>&)> receive_func, char separator = ';');

  bool slider_scalar(str_view_t label, data_type_t data_type, void* p_data, const void* p_min, const void* p_max, const char* format = NULL, slider_flags_t flags = 0);
  // the mouse stops at these values on the next slider, each has a small mark. Shift goes past them, Ctrl+click types any
  void set_next_slider_stops(std::span<const f32_t> stops);
  // sliders without a visible label show their value right of them, not on the bar (a look, as in the Lantern launcher)
  void set_slider_value_beside(bool beside);
  bool get_slider_value_beside();
  // checkboxes drawn as on/off switches with a round knob (a look, as in the Lantern launcher)
  void set_switch_checkboxes(bool switches);
  // a switch that is on; alpha 0: a grey made from the text colour
  void set_switch_color(const fan::color& color);
  // pill buttons, one-piece dropdowns with a chevron, underlined text fields, hover that fades (the Lantern look)
  void set_soft_widgets(bool soft);
  bool get_soft_widgets();
  // the look every program starts with: flat charcoal windows with round corners, pill buttons, switches. Change
  // get_style() afterwards for another one
  void set_default_style();
  // spacing and round corners grow with the text size (set_font_scale). On with set_default_style, off for a program
  // that brings its own look
  void set_scaling_style(bool scaling);
  bool get_scaling_style();
  int get_frame_count(); // gui frames drawn so far
  // right after begin, every frame: the window fades in when it appears. false: only what is in it does
  void fade_in_window(bool with_background = true);
  // how fast the gui's animations go: 1 as usual, 2 twice as fast, 0 none. Once set, popups fade in too
  void set_animation_speed(f32_t times);
  f32_t get_animation_speed();
  // the tab bar being drawn, for what tab_underline remembers; tabs drawn by hand share the id scope they are in
  ImGuiID tab_line_id();
  bool slider_scalar_n(str_view_t label, data_type_t data_type, void* p_data, int components, const void* p_min, const void* p_max, const char* format = NULL, slider_flags_t flags = 0);

  bool drag_scalar(str_view_t label, data_type_t data_type, void* p_data, f32_t v_speed = 1.0f, const void* p_min = NULL, const void* p_max = NULL, const char* format = NULL, slider_flags_t flags = 0);
  bool drag_scalar_n(str_view_t label, data_type_t data_type, void* p_data, int components, f32_t v_speed = 1.0f, const void* p_min = NULL, const void* p_max = NULL, const char* format = NULL, slider_flags_t flags = 0);

  struct font_scope_t {
    font_scope_t() = default;
    font_scope_t(f32_t size, font::type_t type = font::regular);
    font_scope_t& operator=(font_scope_t&& o) noexcept;
    ~font_scope_t();
    bool active = false;
  };
  
  struct crisp_font_scope_t {
    crisp_font_scope_t(f32_t base_size, f32_t ideal_scale, font::type_t type = font::regular);
    ~crisp_font_scope_t();
    f32_t actual_scale = 1.0f;
  };

  struct zoom_scope_t {
    zoom_scope_t(f32_t& zoom_factor, f32_t base_font_size, f32_t auto_scale, f32_t speed = 0.1f, f32_t user_max = 5.f);
  };

  void image(
    texture_id_t texture,
    const fan::vec2& size,
    const fan::vec2& uv0 = fan::vec2(0, 0),
    const fan::vec2& uv1 = fan::vec2(1, 1),
    const fan::color& tint_col = fan::colors::white,
    const fan::color& border_col = fan::color(0, 0, 0, 0)
  );

  void image(
    fan::graphics::image_t img,
    const fan::vec2& size,
    const fan::vec2& uv0 = fan::vec2(0, 0),
    const fan::vec2& uv1 = fan::vec2(1, 1),
    const fan::color& tint_col = fan::color(1, 1, 1, 1),
    const fan::color& border_col = fan::color(0, 0, 0, 0)
  );

  bool image_button(
    str_view_t str_id,
    fan::graphics::image_t img,
    const fan::vec2& size = fan::vec2{0.f, 0.f},
    const fan::vec2& uv0 = fan::vec2(0, 0),
    const fan::vec2& uv1 = fan::vec2(1, 1),
    int frame_padding = -1,
    const fan::color& bg_col = fan::color(0, 0, 0, 0),
    const fan::color& tint_col = fan::color(1, 1, 1, 1)
  );
  bool image_button(
    fan::graphics::image_t img,
    const fan::vec2& size = fan::vec2{0.f, 0.f},
    const fan::vec2& uv0 = fan::vec2(0, 0),
    const fan::vec2& uv1 = fan::vec2(1, 1),
    int frame_padding = -1,
    const fan::color& bg_col = fan::color(0, 0, 0, 0),
    const fan::color& tint_col = fan::color(1, 1, 1, 1)
  );

  bool image_text_button(
    fan::graphics::image_t img,
    std::string_view text,
    const fan::color& color,
    const fan::vec2& size,
    const fan::vec2& uv0 = fan::vec2(0, 0),
    const fan::vec2& uv1 = fan::vec2(1, 1),
    int frame_padding = -1,
    const fan::color& bg_col = fan::color(0, 0, 0, 0),
    const fan::color& tint_col = fan::color(1, 1, 1, 1)
  );

  bool image_button(
    str_view_t str_id,
    texture_id_t texture,
    const fan::vec2& size,
    const fan::vec2& uv0 = fan::vec2(0, 0),
    const fan::vec2& uv1 = fan::vec2(1, 1),
    const fan::color& bg_col = fan::color(0, 0, 0, 0),
    const fan::color& tint_col = fan::colors::white
  );

  bool item_add(const rect_t& bb, id_t id, const rect_t* nav_bb = NULL, item_flags_t extra_flags = 0);

  int is_key_clicked(key_t key, bool repeat = true);
  int get_pressed_key();
  wcharacter_t get_char_pressed();

  void set_next_window_class(const class_t* c);

  bool begin_drag_drop_source();
  bool set_drag_drop_payload(str_view_t type, const void* data, std::size_t sz, cond_t cond = cond_none);

  void end_drag_drop_source();

  bool begin_drag_drop_target();

  const payload_t* accept_drag_drop_payload(str_view_t type);

  void end_drag_drop_target();

  const payload_t* get_drag_drop_payload();

  bool begin_popup(str_view_t id, window_flags_t flags = 0);

  bool begin_popup_modal(str_view_t id, window_flags_t flags = 0);

  void end_popup();

  void open_popup(str_view_t id);

  void close_current_popup();

  bool is_popup_open(str_view_t id);
  bool is_any_popup_open();

  void begin_disabled(bool disabled = true);
  void end_disabled();

  id_t get_id(str_view_t str_id);
  id_t get_id(int id);

  storage_t* get_state_storage();

  f32_t get_line_height_with_spacing();

  void dock_space_over_viewport(id_t dockspace_id = 0, const gui::viewport_t* viewport = NULL, int flags = 0, const void* window_class = NULL);

  bool is_mouse_hovering_rect(const fan::vec2& min, const fan::vec2& max, bool clip = true);

  context_t* get_context();

  bool& is_gui_initialized() {
    static bool g_gui_initialized = false;
    return g_gui_initialized;
  }

#if defined(FAN_WASM)
  void init(GLFWwindow* window, WGPUDevice device, WGPUTextureFormat render_target_format);
#else
  void init(
    GLFWwindow* window,
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    std::uint32_t queue_family,
    VkQueue graphics_queue,
    VkDescriptorPool descriptor_pool,
    VkRenderPass render_pass,
    std::uint32_t image_count,
    std::uint32_t min_image_count,
    VkSampleCountFlagBits msaa_samples,
    void (*check_vk_result)(int)
  );

  void init_graphics_context(
    GLFWwindow* window,
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    std::uint32_t queue_family,
    VkQueue graphics_queue,
    VkDescriptorPool descriptor_pool,
    VkRenderPass render_pass,
    std::uint32_t image_count,
    std::uint32_t min_image_count,
    VkSampleCountFlagBits msaa_samples,
    void (*check_vk_result)(int)
  );
#endif

  void init_fonts();
  // merges fonts/twemoji into the gui fonts; call before the engine creates its gui
  // the current font draws this character (an emoji the font was built with, for example)
  bool has_glyph(std::uint32_t codepoint);
  void load_emojis();

#if defined(FAN_WASM)
  void shutdown_graphics_context();
#else
  void shutdown_graphics_context(VkDevice device);
#endif

  void shutdown_window_context();
  void destroy();

  void new_frame();
  // a popup was open when this frame began: an Escape pressed now was for it
  bool escape_used_by_popup();
  void end_frame();

#if defined(FAN_WASM)
  void render(WGPURenderPassEncoder pass);
#else
  typedef void (*ImGuiFrameRenderFunc)(void* context, VkResult, fan::color);

  void render(
    bool render_shapes_top
    ,
    void* context,
    const fan::color& clear_color,
    VkResult& image_error,
    VkCommandBuffer& cmd_buffer,
    ImGuiFrameRenderFunc render_func
  );
#endif

  void profile_heap(void* (*dynamic_malloc)(std::size_t, void*), void (*dynamic_free)(void*, void*));

  bool begin(str_view_t window_name, bool* p_open = 0, window_flags_t window_flags = 0);
  void end();

  bool begin_child(str_view_t window_name, const fan::vec2& size = fan::vec2(0, 0), child_window_flags_t child_window_flags = 0, window_flags_t window_flags = 0);
  void end_child();

  bool begin_tab_item(str_view_t label, bool* p_open = 0, window_flags_t window_flags = 0);
  void end_tab_item();

  bool begin_tab_bar(str_view_t tab_bar_name, window_flags_t window_flags = 0);
  void end_tab_bar();

  bool begin_main_menu_bar();
  void end_main_menu_bar();

  bool begin_menu_bar();
  void end_menu_bar();

  bool begin_menu(str_view_t label, bool enabled = true);
  void end_menu();

  void begin_group();
  void end_group();

  void table_setup_column(str_view_t label, table_column_flags_t flags = 0, f32_t init_width_or_weight = 0.0f, id_t user_id = 0);

  void table_headers_row();
  bool table_set_column_index(int column_n);
  f32_t table_get_column_offset(int column_n = -1);
  f32_t table_get_cell_width(f32_t init_width = 0.f);

  bool collapsing_header(str_view_t label, bool* p_open = nullptr, tree_node_flags_t flags = 0);

  void push_clip_rect(const fan::vec2& min, const fan::vec2& max, bool intersect_with_current_clip_rect);
  void pop_clip_rect();

  bool button_behavior(const gui::rect_t& bb, gui::id_t id, bool* out_hovered, bool* out_held, int flags = 0);

  void rect_with_border(
    const fan::vec2& size = 0.f,
    const fan::color border_color = -1.f,
    f32_t border_thickness = 1.f,
    f32_t rounding = 0.f
  );

  gui::table_data_t* get_current_table();


  bool menu_item(str_view_t label, std::string_view shortcut = {}, bool selected = false, bool enabled = true);

  bool begin_combo(str_view_t label, std::string_view preview_value, int flags = 0);

  void end_combo();

  /// <summary>
  /// RAII containers for gui windows.
  /// </summary>
  struct window_t {
    window_t(str_view_t window_name, bool* p_open = 0, window_flags_t window_flags = 0);

    ~window_t();

    explicit operator bool() const;

    bool is_open;
  };

  /// <summary>
  /// RAII containers for gui child windows.
  /// </summary>
  struct child_window_t {
    child_window_t(str_view_t window_name, const fan::vec2& size = fan::vec2(0, 0), child_window_flags_t window_flags = 0);

    ~child_window_t();

    explicit operator bool() const;

    bool is_open;
  };

  /// <summary>
  /// RAII containers for gui tables.
  /// </summary>
  struct table_t {
    table_t(str_view_t str_id, int columns, table_flags_t flags = 0, const fan::vec2& outer_size = fan::vec2(0.0f, 0.0f), f32_t inner_width = 0.0f);

    ~table_t();

    explicit operator bool() const;

    bool is_open;
  };

  void set_item_default_focus();

  void same_line(f32_t offset_from_start_x = 0.f, f32_t spacing_w = -1.f);
  void new_line();
  void align_text_to_frame_padding();

  viewport_rect_t get_viewport_rect();
  viewport_t* get_main_viewport();

  void set_viewport(fan::graphics::viewport_t viewport);
  void set_viewport(const fan::graphics::render_view_t& render_view = fan::graphics::get_orthographic_render_view());
  void set_viewport_fit(const fan::graphics::render_view_t& render_view = fan::graphics::get_orthographic_render_view());

  f32_t get_frame_height();
  f32_t get_text_line_height_with_spacing();

  fan::vec2 get_mouse_pos();

  bool selectable(str_view_t label, bool selected = false, selectable_flag_t flags = 0, const fan::vec2& size = fan::vec2(0, 0));

  bool selectable(str_view_t label, bool* p_selected, selectable_flag_t flags = 0, const fan::vec2& size = fan::vec2(0, 0));
  bool is_mouse_double_clicked(int button = 0);

  fan::vec2 get_content_region_avail();
  fan::vec2 get_content_region_max();
  fan::vec2 get_item_rect_min();
  fan::vec2 get_item_rect_max();

  void item_size(const fan::vec2& s);
  void item_size(const rect_t& bb, f32_t text_baseline_y = -1.0f);

  void push_item_width(f32_t item_width);
  void pop_item_width();

  void set_cursor_screen_pos(const fan::vec2& pos);

  void push_id(str_view_t str_id);
  void push_id(int int_id);
  void push_id(const void* ptr_id);

  void pop_id();

  void set_next_item_width(f32_t width);

  void push_text_wrap_pos(f32_t local_pos = 0);
  void pop_text_wrap_pos();

  bool is_item_hovered(hovered_flag_t flags = 0);
  bool is_any_item_hovered();
  bool is_any_item_active();
  bool is_item_clicked(int mouse_button = 0);
  bool is_item_held(int mouse_button = 0);

  void begin_tooltip();
  void end_tooltip();

  void set_tooltip(std::string_view tooltip);

  void tooltip_on_hover(std::string_view text, const fan::color& color = fan::colors::white);

  bool begin_table(str_view_t str_id, int columns, table_flags_t flags = 0, const fan::vec2& outer_size = fan::vec2(0.0f, 0.0f), f32_t inner_width = 0.0f);

  void end_table();

  void table_next_row(table_row_flags_t row_flags = 0, f32_t min_row_height = 0.0f);
  bool table_next_column();

  void columns(int count = 1, const char* id = nullptr, bool borders = true);

  void next_column();

  template <typename T>
  void table_cell(T&& v) {
    if constexpr (std::is_arithmetic_v<std::remove_cvref_t<T>>)
      gui::text(std::to_string(v));
    else
      gui::text(std::forward<T>(v));
  }

  template <typename... Columns>
  void table_row(Columns&&... cols) {
    gui::table_next_row();
    (( gui::table_next_column(), table_cell(std::forward<Columns>(cols)) ), ...);
  }

  void clear_active_id();


  void push_font(font_t* font);
  void pop_font();

  void set_font(f32_t size);

  font_t* get_font();
  font_t* get_font(f32_t font_size, font::type_t type = font::regular);
  f32_t get_font_size();
  f32_t get_text_line_height();

  void indent(f32_t indent_w = 0.0f);
  void unindent(f32_t indent_w = 0.0f);

  fan::vec2 calc_text_size(std::string_view text, const char* text_end = NULL, bool hide_text_after_double_hash = false, f32_t wrap_width = -1.0f);

  fan::vec2 get_text_size(std::string_view text, const char* text_end = NULL, bool hide_text_after_double_hash = false, f32_t wrap_width = -1.0f);

  fan::vec2 text_size(std::string_view text, const char* text_end = NULL, bool hide_text_after_double_hash = false, f32_t wrap_width = -1.0f);

  fan::vec2 calc_input_size(std::string_view text);

  void set_cursor_pos_x(f32_t pos);
  void set_cursor_pos_y(f32_t pos);
  void set_cursor_pos(const fan::vec2& pos);

  fan::vec2 get_cursor_pos();
  f32_t get_cursor_pos_x();
  f32_t get_cursor_pos_y();

  fan::vec2 get_cursor_screen_pos();
  fan::vec2 get_cursor_start_pos();

  bool is_window_hovered(hovered_flag_t hovered_flags = 0);
  bool is_window_focused();

  void set_next_window_focus();

  void set_window_focus(str_view_t name);

  int render_window_flags();

  fan::vec2 get_window_content_region_min();
  fan::vec2 get_window_content_region_max();

  f32_t get_column_width(int index = -1);
  void set_column_width(int index, f32_t width);

  bool is_item_active();
  bool is_item_edited();

  bool want_io();
  bool& force_want_io_for_frame();

  void set_want_io(
    bool flag = ImGui::GetIO().WantCaptureMouse ||
      ImGui::GetIO().WantCaptureKeyboard ||
      ImGui::GetIO().WantTextInput,
    bool op_or = false
  );

  void set_keyboard_focus_here(int offset = 0);

  fan::vec2 get_mouse_drag_delta(int button = 0, f32_t lock_threshold = -1.0f);
  void reset_mouse_drag_delta(int button = 0);

  void set_scroll_x(f32_t scroll_x);
  void set_scroll_y(f32_t scroll_y);

  void set_scroll_here_y();

  f32_t get_scroll_x();
  f32_t get_scroll_y();
  f32_t get_scroll_max_y();

  struct window {
    window(str_view_t title, fan::graphics::gui::window_flags_t flags);
    window(str_view_t title, bool* p_open, fan::graphics::gui::window_flags_t flags = 0);
    window(str_view_t title, f32_t alpha = 0.98f);

    explicit operator bool() const;

  private:
    fan::graphics::gui::window_t wnd;
  };

  struct child_window {
    child_window(str_view_t id, const fan::vec2& size = {0, 0}, bool border = false, window_flags_t flags = 0);
    ~child_window();

    explicit operator bool() const;
  private:
    bool visible;
  };

  struct hud {
    hud(str_view_t name, bool* p_open = 0);
    operator bool() const;
  private:
    window wnd;
  };

  struct hud_interactive {
    hud_interactive(str_view_t name, f32_t transparency = 0.f, bool* p_open = 0);
    operator bool() const;
  private:
    window wnd;
  };

  struct hud_interactive_custom {
    hud_interactive_custom(str_view_t name, f32_t transparency = 0.f, bool* p_open = 0);
    operator bool() const;
    private:
    window wnd;
  };

  struct table {
    table(str_view_t str_id, int columns,
      table_flags_t flags = 0,
      const fan::vec2& outer_size = fan::vec2(0.0f, 0.0f),
      f32_t inner_width = 0.0f);
    operator bool() const;
  private:
    table_t tbl;
  };
  
  gui::window fullscreen_window(str_view_t id, window_flags_t extra_flags = 0);

  gui::window centered_window(
    str_view_t id,
    fan::vec2 size,
    bool* open = nullptr,
    window_flags_t extra_flags = 0
  );

  gui::window overlay_window(str_view_t id, fan::vec2 size, f32_t alpha = 0.7f);

  struct scale_context_t {
    scale_context_t() = default;
    scale_context_t(const fan::vec2& current_size, const fan::vec2& design_size);

    f32_t scale(f32_t val) const;
    fan::vec2 scale(const fan::vec2& val) const;

    f32_t factor = 1.f;
  };

  struct style_scope_t {
    style_scope_t() = default;
    style_scope_t(gui::col_t idx, const fan::color& col);
    style_scope_t(gui::style_var_t idx, f32_t val);
    style_scope_t(gui::style_var_t idx, const fan::vec2& val);

    style_scope_t(const style_scope_t&) = delete;
    style_scope_t& operator=(const style_scope_t&) = delete;
    style_scope_t(style_scope_t&&) noexcept;
    style_scope_t& operator=(style_scope_t&&) noexcept;

    style_scope_t& color(gui::col_t idx, const fan::color& col);
    style_scope_t& var(gui::style_var_t idx, f32_t val);
    style_scope_t& var(gui::style_var_t idx, const fan::vec2& val);

    ~style_scope_t();

    int color_count = 0, var_count = 0;
  };

  style_scope_t make_invisible_input_style();


  struct floating_toolbar {
    floating_toolbar(str_view_t name, const fan::vec2& size, f32_t bottom_offset = 20.f);

    explicit operator bool() const {
      return wnd.has_value() && static_cast<bool>(*wnd);
    }

  private:
    gui::style_scope_t style_scope;
    std::optional<gui::window> wnd;
  };
  
  struct scale_window_t {
    scale_window_t(str_view_t title, window_flags_t flags = 0);
    ~scale_window_t();

    explicit operator bool() const;

    window_t wnd;
    style_scope_t style_scope;
  };

  struct fit_window_t {
    fit_window_t(str_view_t title, const fan::vec2& design_size, window_flags_t flags = 0);
    ~fit_window_t();

    explicit operator bool() const;

    window_t wnd;
    style_scope_t style_scope;
  };

  template <typename container_t, typename mapper_t>
  bool combo_mapped(str_view_t label, int* current, const container_t& items, mapper_t mapper) {
    const char* labels[256];
    int count = 0;

    for (const auto& item : items) {
      labels[count++] = mapper(item);
    }

    return gui::combo(label, current, labels, count);
  }

  template<typename T>
  constexpr const char* get_default_format() {
    if constexpr (std::is_integral_v<T>) {
      if constexpr (std::is_signed_v<T>) {
        return "%d";
      }
      else {
        return "%u";
      }
    }
    else {
      // two decimals are plenty to read; the value keeps its own precision (not rounded to what is shown)
      return "%.2f";
    }
  }

  template<typename T>
  bool slider(str_view_t label, T* v, auto v_min, auto v_max, slider_flags_t flags = 0) {
    if constexpr (get_component_count<T>() == 1) {
      T min_val = static_cast<T>(v_min);
      T max_val = static_cast<T>(v_max);
      return slider_scalar(label, get_imgui_data_type<T>(), static_cast<void*>(v), &min_val, &max_val, get_default_format<T>(), flags);
    }
    else {
      using component_type = component_type_t<T>;
      component_type min_val = static_cast<component_type>(v_min);
      component_type max_val = static_cast<component_type>(v_max);
      return slider_scalar_n(label, get_imgui_data_type<component_type>(), static_cast<void*>(v->data()), get_component_count<T>(), &min_val, &max_val, get_default_format<component_type>(), flags);
    }
  }

  template<typename T>
  bool slider(str_view_t label, T* v, auto v_min, auto v_max, std::span<const f32_t> stops, slider_flags_t flags = 0) {
    set_next_slider_stops(stops);
    return slider(label, v, v_min, v_max, flags);
  }

  template<typename T>
  bool slider(str_view_t label, T* v, slider_flags_t flags = 0) {
    if constexpr (std::is_integral_v<T> || std::is_integral_v<component_type_t<T>>) {
      return slider(label, v, 0, 100, flags);
    }
    else {
      return slider(label, v, 0.0, 1.0, flags);
    }
  }

  template<typename T>
  requires (!std::convertible_to<T*, str_view_t>)
  bool slider(T* v, auto v_min, auto v_max, slider_flags_t flags = 0) {
    push_id(v);
    bool changed = slider("##", v, v_min, v_max, flags);
    pop_id();
    return changed;
  }

  template<typename T>
  requires (!std::convertible_to<T*, str_view_t>)
  bool slider(T* v, slider_flags_t flags = 0) {
    push_id(v);
    bool changed = slider("##", v, flags);
    pop_id();
    return changed;
  }

  template<typename T>
  bool drag(str_view_t label, T* v, f32_t v_speed = 0.1f, f32_t v_min = std::numeric_limits<f32_t>::quiet_NaN(), f32_t v_max = std::numeric_limits<f32_t>::quiet_NaN(), slider_flags_t flags = 0) {
    if constexpr (get_component_count<T>() == 1) {
      if (std::is_integral<T>::value) { v_speed = std::max(v_speed, 1.f); }
      T min_val;
      T max_val;

      if constexpr (std::is_floating_point_v<T>) {
        min_val = static_cast<T>(v_min);
        max_val = static_cast<T>(v_max);
      }
      else {
        constexpr f32_t safe_min = static_cast<f32_t>(std::numeric_limits<T>::min());
        constexpr f32_t safe_max = static_cast<f32_t>(std::numeric_limits<T>::max());

        min_val =
          (v_min <= safe_min) ? std::numeric_limits<T>::min() :
          (v_min >= safe_max) ? std::numeric_limits<T>::max() :
          static_cast<T>(v_min);

        max_val =
          (v_max <= safe_min) ? std::numeric_limits<T>::min() :
          (v_max >= safe_max) ? std::numeric_limits<T>::max() :
          static_cast<T>(v_max);
      }

      bool has_min = !std::isnan(v_min);
      bool has_max = !std::isnan(v_max);

      if (has_min && has_max && min_val > max_val) {
        std::swap(min_val, max_val);
      }

      return drag_scalar(label, get_imgui_data_type<T>(), v, v_speed, has_min ? &min_val : nullptr, has_max ? &max_val : nullptr, get_default_format<T>(), (has_min || has_max) ? flags | gui::slider_flags_always_clamp : flags);
    }
    else {
      using component_type = component_type_t<T>;

      if (std::is_integral<component_type>::value) { v_speed = std::max(v_speed, 1.f); }
      component_type speed_val = static_cast<component_type>(v_speed);
      component_type min_val;
      component_type max_val;

      if constexpr (std::is_floating_point_v<component_type>) {
        min_val = static_cast<component_type>(v_min);
        max_val = static_cast<component_type>(v_max);
      }
      else {
        constexpr f32_t safe_min = static_cast<f32_t>(std::numeric_limits<component_type>::min());
        constexpr f32_t safe_max = static_cast<f32_t>(std::numeric_limits<component_type>::max());

        min_val =
          (v_min <= safe_min) ? std::numeric_limits<component_type>::min() :
          (v_min >= safe_max) ? std::numeric_limits<component_type>::max() :
          static_cast<component_type>(v_min);

        max_val =
          (v_max <= safe_min) ? std::numeric_limits<component_type>::min() :
          (v_max >= safe_max) ? std::numeric_limits<component_type>::max() :
          static_cast<component_type>(v_max);
      }

      bool has_min = !std::isnan(v_min);
      bool has_max = !std::isnan(v_max);

      if (has_min && has_max && min_val > max_val) {
        std::swap(min_val, max_val);
      }

      return drag_scalar_n(label, get_imgui_data_type<component_type>(), v->data(), get_component_count<T>(), speed_val, has_min ? &min_val : nullptr, has_max ? &max_val : nullptr, get_default_format<component_type>(), (has_min || has_max) ? flags | gui::slider_flags_always_clamp : flags);
    }
  }
  template<typename T>
  bool drag(T* v, f32_t v_speed = 0.1f, f32_t v_min = std::numeric_limits<f32_t>::quiet_NaN(), f32_t v_max = std::numeric_limits<f32_t>::quiet_NaN(), slider_flags_t flags = 0) {
    push_id(v);
    bool changed = drag("##", v, v_speed, v_min, v_max, flags);
    pop_id();
    return changed;
  }
  template <typename T = f32_t, FAN_UNIQUE_CALL>
  gui::ret_t<T> drag(f32_t v_speed = 0.1f, f32_t v_min = std::numeric_limits<f32_t>::quiet_NaN(), f32_t v_max = std::numeric_limits<f32_t>::quiet_NaN(), slider_flags_t flags = 0) {
    static T val{};
    return gui::ret_t{val, drag(&val, v_speed, v_min, v_max, flags)};
  }
  std::optional<fan::str_view_t> button_grid(
    std::initializer_list<fan::str_view_t> labels,
    int columns,
    fan::vec2 size,
    f32_t font_size,
    font::type_t font_type = font::regular
  );
  template <typename label_fn_t, typename enabled_fn_t, typename on_click_t>
  void button_row(std::ranges::range auto&& data, label_fn_t&& label_fn, enabled_fn_t&& enabled_fn, const fan::vec2& size, on_click_t&& on_click) {
    int i = 0;
    for (auto&& item : data) {
      if (i) { same_line(); }
      bool enabled = enabled_fn(item);
      if (!enabled) { begin_disabled(); }
      auto label = label_fn(item);
      if (button(label, size) && enabled) { on_click(i); }
      if (!enabled) { end_disabled(); }
      ++i;
    }
  }

  template <typename on_click_t>
  void button_row(std::ranges::range auto&& labels, const fan::vec2& size, f32_t font_size, on_click_t&& on_click) {
    int i = 0;
    for (auto&& lbl : labels) {
      if (i) { same_line(); }
      if (button(lbl, size, font_size)) { on_click(i, lbl); }
      ++i;
    }
  }

  template <typename on_click_t>
  void button_row(std::initializer_list<fan::str_view_t> labels, const fan::vec2& size, f32_t font_size, on_click_t&& on_click) {
    button_row(std::span(labels), size, font_size, std::forward<on_click_t>(on_click));
  }
  void healthbar(int value, int max, fan::vec2 size, const fan::color& fill = fan::colors::green, const fan::color& bg = fan::color(0.2f, 0.2f, 0.2f, 1.f));
  void healthbar_labeled(
    fan::str_view_t label,
    int value, int max,
    fan::vec2 size,
    const fan::color& label_color = fan::colors::white,
    const fan::color& fill = fan::colors::green,
    const fan::color& bg = fan::color(0.2f, 0.2f, 0.2f, 1.f)
  );

  void disabled_button_row(const std::string* labels, const bool* enabled, int count, fan::vec2 size, std::function<void(int)> on_click);
  void disabled_button_row(
    std::span<const fan::str_view_t> labels,
    std::span<const bool> enabled,
    fan::vec2 size,
    std::function<void(int)> on_click
  );

  void table_row_edit(const char* label, std::string& buf, auto on_enter) {
    gui::table_next_row();
    gui::table_next_column(); gui::text(label);
    gui::table_next_column(); gui::set_next_item_width(-1);
    gui::push_id(label);
    if (gui::input_text("##v", &buf, gui::input_text_flags_enter_returns_true))
      try { on_enter(); }
    catch (...) {}
    gui::pop_id();
  }

  void table_row_edit(const char* label, std::string& bufu, std::string& bufs, auto on_u, auto on_s) {
    gui::table_next_row();
    gui::table_next_column(); gui::text(label);
    gui::push_id(label);
    gui::table_next_column(); gui::set_next_item_width(-1);
    if (gui::input_text("##u", &bufu, gui::input_text_flags_enter_returns_true))
      try { on_u(); }
    catch (...) {}
    gui::table_next_column(); gui::set_next_item_width(-1);
    if (gui::input_text("##s", &bufs, gui::input_text_flags_enter_returns_true))
      try { on_s(); }
    catch (...) {}
    gui::pop_id();
  }

  void window_anchor_top_left(const fan::vec2& offset = 0.f);
  void window_anchor_top_center(const fan::vec2& offset = 0.f);
  void window_anchor_top_right(const fan::vec2& offset = 0.f);
  void window_anchor_center_left(const fan::vec2& offset = 0.f);
  void window_anchor_center(const fan::vec2& offset = 0.f);
  void window_anchor_center_right(const fan::vec2& offset = 0.f);
  void window_anchor_bottom_left(const fan::vec2& offset = 0.f);
  void window_anchor_bottom_center(const fan::vec2& offset = 0.f);
  void window_anchor_bottom_right(const fan::vec2& offset = 0.f);

  void anchor_top_left(const fan::vec2& offset = 0.f);
  void anchor_top_center(const fan::vec2& offset = 0.f);
  void anchor_top_right(const fan::vec2& offset = 0.f);
  void anchor_center_left(const fan::vec2& offset = 0.f);
  void anchor_screen_center(const fan::vec2& offset = 0.f);
  void anchor_center_right(const fan::vec2& offset = 0.f);
  void anchor_bottom_left(const fan::vec2& offset = 0.f);
  void anchor_bottom_center(const fan::vec2& offset = 0.f);
  void anchor_bottom_right(const fan::vec2& offset = 0.f);
  void anchor_center(const fan::vec2& window_size, const fan::vec2& item_size = 0.f, int item_count = 1);
  fan::vec2 get_display_size();

  void align_center_x(f32_t item_width);

  void window_move_title_bar_only();

  fan::vec2 image_fit(fan::graphics::image_t img, fan::vec2 avail);
  void image_centered_fit(fan::graphics::image_t img, f32_t reserved_height = 0.f);
  
  void add_image(draw_list_t* draw_list, texture_id_t tex, const fan::vec2& min, const fan::vec2& max);

  void add_image(draw_list_t* draw_list, texture_id_t tex, const fan::vec2& min, const fan::vec2& max);
  void add_rect(draw_list_t* draw_list, const fan::vec2& min, const fan::vec2& max, u32_t col, f32_t rounding = 0.0f, int flags = 0, f32_t thickness = 1.0f);
  f32_t get_mouse_wheel();

  struct grid_state_t {
    f32_t zoom = 1.0f;
    std::unordered_set<int> selected;
    fan::vec2i min_rect = 0x7FFFFFFF;
    fan::vec2i max_rect = -1;
    fan::vec2 min_rect_draw = 0x7FFFFFFF;
    fan::vec2 max_rect_draw = -1;
    bool is_selecting = false;
  };

  template <typename render_cb_t>
  void grid(str_view_t id, grid_state_t& state, int total_items, int columns, f32_t base_cell_size, fan::vec2 item_spacing, render_cb_t&& render_cb) {
    if (columns <= 0 || total_items <= 0) {
      return;
    }
    gui::push_id(id);
    if (gui::is_window_hovered() && fan::window::is_key_down(fan::key_left_control)) {
      state.zoom = fan::math::clamp(state.zoom * (1.f + gui::get_mouse_wheel() * 0.08f), 0.01f, 8.f);
    }
    if (gui::is_window_hovered() && gui::is_mouse_dragging(fan::mouse_middle)) {
      fan::vec2 md = gui::get_mouse_drag_delta(fan::mouse_middle);
      gui::reset_mouse_drag_delta(fan::mouse_middle);
      gui::set_scroll_x(gui::get_scroll_x() - md.x);
      gui::set_scroll_y(gui::get_scroll_y() - md.y);
    }
    int rows = (total_items + columns - 1) / columns;
    f32_t cell_size = std::max(base_cell_size * state.zoom, 1.f);
    fan::vec2 sprite_size(cell_size);
    fan::vec2 spacing = item_spacing * state.zoom;
    fan::vec2 step = sprite_size + spacing;
    fan::vec2 initial_pos = gui::get_cursor_screen_pos();
    auto* draw_list = gui::get_window_draw_list();
    bool l_click = fan::window::is_mouse_clicked(0);
    bool l_drag = fan::window::is_mouse_down(0) && gui::is_mouse_dragging(0);
    bool r_click = fan::window::is_mouse_clicked(1);
    bool r_drag = fan::window::is_mouse_down(1) && gui::is_mouse_dragging(1);
    bool ctrl = fan::window::is_key_down(fan::key_left_control);
    for (int i = 0; i < total_items; ++i) {
      fan::vec2i grid_idx(i % columns, i / columns);
      fan::vec2 cpos = initial_pos + fan::vec2(grid_idx) * step;
      gui::set_cursor_screen_pos(cpos);
      gui::invisible_button(std::string("##" + std::to_string(i)).c_str(), sprite_size);
      bool selected = state.selected.contains(i);
      render_cb(i, cpos, sprite_size, selected);
      if (selected) {
        gui::add_rect(draw_list, cpos + 2.f, cpos + sprite_size - 2.f, 0xff0077ff, 0, 0, 3.f);
      }
      if (!state.is_selecting && fan::math::d2::aabb_point_inside(cpos, gui::get_mouse_pos() - sprite_size / 2.f, sprite_size / 2.f)) {
        gui::add_rect(draw_list, cpos + 2.f, cpos + sprite_size - 2.f, 0xff0077ff, 0, 0, 3.f);
      }
      if (gui::is_item_hovered(gui::hovered_flags_rect_only)) {
        if (l_drag) {
          state.min_rect_draw = state.min_rect_draw.min(cpos);
          state.max_rect_draw = state.max_rect_draw.max(cpos);
          state.min_rect = state.min_rect.min(grid_idx);
          state.max_rect = state.max_rect.max(grid_idx);
          state.is_selecting = true;
        }
        else if (l_click && !ctrl) {
          state.selected.clear();
          state.selected.insert(i);
        }
        else if (l_click && ctrl) {
          if (selected) {
            state.selected.erase(i);
          }
          else {
            state.selected.insert(i);
          }
        }
        if (r_click || r_drag) {
          state.selected.erase(i);
        }
      }
    }
    fan::vec2 cur_grid = ((gui::get_mouse_pos() - initial_pos) / step).floor();
    if (state.is_selecting) {
      fan::vec2 max_draw = (state.max_rect_draw + sprite_size).min(initial_pos + cur_grid * step + sprite_size);
      if (state.min_rect.x != 0x7FFFFFFF && state.max_rect.x != -1) {
        gui::add_rect(draw_list, state.min_rect_draw, max_draw, 0xff0077ff);
      }
      if (fan::window::is_mouse_released(0)) {
        state.is_selecting = false;
        state.min_rect = 0x7FFFFFFF;
        state.max_rect = -1;
        state.min_rect_draw = 0x7FFFFFFF;
        state.max_rect_draw = -1;
      }
    }
    if (state.min_rect.x != 0x7FFFFFFF && state.max_rect.x != -1) {
      for (int y = state.min_rect.y; y <= std::min((int)state.max_rect.y, (int)cur_grid.y); ++y) {
        for (int x = state.min_rect.x; x <= std::min((int)state.max_rect.x, (int)cur_grid.x); ++x) {
          int idx = y * columns + x;
          if (idx >= 0 && idx < total_items) {
            state.selected.insert(idx);
          }
        }
      }
    }
    gui::set_cursor_screen_pos(initial_pos);
    gui::dummy(fan::vec2(columns * step.x - spacing.x, rows * step.y - spacing.y));
    gui::pop_id();
  }

  fan::vec2 calc_grid_bounds(int total_items, int columns, f32_t base_cell_size, fan::vec2 item_spacing, f32_t zoom);

  template <typename T>
  bool single_image_selector(str_view_t id, grid_state_t& state, const std::vector<T>& images, int& selected_index, int columns = -1, f32_t base_cell_size = 64.f, fan::vec2 item_spacing = fan::vec2(8.f)) {
    if (images.empty()) return false;

    int prev = selected_index;
    if (state.selected.empty()) {
      state.selected.insert(selected_index);
    }
    if (state.selected.size() > 1) {
      state.selected.clear();
      state.selected.insert(selected_index);
    }

    int cols = columns <= 0 ? images.size() : columns;

    gui::grid(id, state, images.size(), cols, base_cell_size, item_spacing, [&](int i, fan::vec2 cpos, fan::vec2 sprite_size, bool selected) {
      auto* draw_list = gui::get_window_draw_list();
      gui::texture_id_t tex = (gui::texture_id_t)fan::graphics::image_get_handle(images[i]);
      
      fan::vec2 img_size = images[i].get_size();
      f32_t scale = std::min(sprite_size.x / img_size.x, sprite_size.y / img_size.y);
      fan::vec2 render_size = img_size * scale;
      fan::vec2 render_pos = cpos + (sprite_size - render_size) / 2.f;

      gui::add_image(draw_list, tex, render_pos, render_pos + render_size);
    });

    if (!state.selected.empty()) {
      selected_index = *state.selected.begin();
    }
    return selected_index != prev;
  }
  // ---- small reusable widgets ---------------------------------------------------------------------------------

  // a title cut to fit width pixels, so a long one doesn't push its neighbours around
  inline std::string fit_title(std::string title, f32_t width) {
    if (gui::calc_text_size(title).x <= width) {
      return title;
    }
    while (title.size() > 1 && gui::calc_text_size(title + "...").x > width) {
      // a whole UTF-8 character at a time: its continuation bytes, then the byte that starts it
      unsigned char c;
      do {
        c = (unsigned char)title.back();
        title.pop_back();
      } while (!title.empty() && (c & 0xC0) == 0x80);
    }
    return title + "...";
  }

  inline f32_t pill_button_width(std::string_view text) {
    f32_t height = gui::get_frame_height();
    return height * 0.62f + (text.empty() ? 0.f : 8.f) + gui::calc_text_size(text).x + 30.f;
  }

  // the width badge() and level_badge() take for this text
  inline f32_t badge_width(std::string_view text) {
    return gui::calc_text_size(std::string(text)).x + 14.f;
  }

  // a small rounded label, like HOST or LIVE, on the current line. min_width: at least this wide, the text centred,
  // so badges in a column line up
  inline void badge(std::string_view text, std::uint32_t fill, std::uint32_t ink, f32_t min_width = 0.f) {
    std::string label(text);
    fan::vec2 size = gui::calc_text_size(label);
    fan::vec2 pad(std::max(14.f, gui::get_font_size() * 0.7f), std::max(2.f, gui::get_font_size() * 0.12f));
    // the pill reaches half its extra height above and below the text's line, the text in its middle
    fan::vec2 at = gui::get_cursor_screen_pos() - fan::vec2(0, pad.y * 0.5f);
    fan::vec2 box = size + pad;
    box.x = std::max(box.x, min_width);
    gui::get_window_draw_list()->AddRectFilled(at, at + box, fill, box.y * 0.5f);
    gui::get_window_draw_list()->AddText(at + fan::vec2((box.x - size.x) * 0.5f, pad.y * 0.5f), ink, label.c_str());
    gui::dummy(fan::vec2(box.x, size.y));
  }

  // a badge whose fill is a level meter: level (0..1) of its width is filled with the meter colour
  inline void level_badge(std::string_view text, f32_t level, std::uint32_t fill, std::uint32_t meter, std::uint32_t ink, f32_t min_width = 0.f) {
    std::string label(text);
    fan::vec2 size = gui::calc_text_size(label);
    fan::vec2 pad(std::max(14.f, gui::get_font_size() * 0.7f), std::max(2.f, gui::get_font_size() * 0.12f));
    // the pill reaches half its extra height above and below the text's line, the text in its middle
    fan::vec2 at = gui::get_cursor_screen_pos() - fan::vec2(0, pad.y * 0.5f);
    fan::vec2 box = size + pad;
    box.x = std::max(box.x, min_width);
    auto* list = gui::get_window_draw_list();
    list->AddRectFilled(at, at + box, fill, box.y * 0.5f);
    if (level > 0.f) {
      list->PushClipRect(at, at + fan::vec2(box.x * std::min(level, 1.f), box.y), true);
      list->AddRectFilled(at, at + box, meter, box.y * 0.5f);
      list->PopClipRect();
    }
    list->AddText(at + fan::vec2((box.x - size.x) * 0.5f, pad.y * 0.5f), ink, label.c_str());
    gui::dummy(fan::vec2(box.x, size.y));
  }

  // The colours of the hand-drawn widgets below (sections, rows, switches, icon buttons), in the gui's colour space
  // like ImGui's own. A program with themes sets them; the defaults are a blue on dark
  struct widget_palette_t {
    std::uint32_t accent = 0xffff5919u;
    std::uint32_t accent_hover = 0xffff7a33u;
    std::uint32_t accent_text = 0xffff9e6au;     // an icon or a title in the accent, lighter so it reads on dark
    std::uint32_t text = 0xffc8c8c8u;
    std::uint32_t text_hot = 0xffffffffu;        // text under the mouse
    std::uint32_t label = 0xffa89999u;           // a setting's name
    std::uint32_t surface = 0xff0f0907u;         // a plain button
    std::uint32_t surface_hover = 0xff3a170cu;
    std::uint32_t surface_held = 0xff61210fu;
    std::uint32_t accent_surface = 0xff2a1009u;  // a button that stands out
    std::uint32_t accent_surface_hover = 0xff4a1a0du;
    std::uint32_t track = 0xff141312u;           // a switch that is off
    std::uint32_t track_hover = 0xff221f1eu;
  };
  inline widget_palette_t widget_palette;
  inline fan::color palette_color(std::uint32_t c) {
    return fan::color((c & 0xff) / 255.f, ((c >> 8) & 0xff) / 255.f, ((c >> 16) & 0xff) / 255.f, (c >> 24) / 255.f);
  }

  // moves value toward target, fast first and then slower, at the gui's animation speed. Where it is now
  inline f32_t approach(f32_t& value, f32_t target, f32_t speed = 14.f, f32_t close = 0.002f) {
    f32_t times = gui::get_animation_speed();
    value = times > 0.f ? value + (target - value) * std::min(1.f, gui::get_io().DeltaTime * speed * times) : target;
    if (std::fabs(target - value) < close) {
      value = target;
    }
    return value;
  }
  // a value of a widget on its way to target, kept with the window by the widget's id: 0 to 1 in about a tenth of a
  // second, the first time it is there at once
  inline f32_t slide_to(ImGuiID id, f32_t target) {
    return approach(*ImGui::GetStateStorage()->GetFloatRef(id ^ 0x51de51deu, target), target, 18.f, 0.004f);
  }
  inline f32_t slide_to(const char* id, f32_t target) {
    return slide_to(ImGui::GetID(id), target);
  }
  // a size or a place
  inline fan::vec2 slide_to(const char* id, const fan::vec2& target) {
    ImGuiID key = ImGui::GetID(id);
    return fan::vec2(slide_to(key + 1, target.x), slide_to(key + 2, target.y));
  }
  inline fan::color slide_to(const char* id, const fan::color& target) {
    ImGuiID key = ImGui::GetID(id);
    return fan::color(slide_to(key + 3, target.r), slide_to(key + 4, target.g), slide_to(key + 5, target.b), slide_to(key + 6, target.a));
  }
  // a colour with less of its alpha, for what fades in
  inline std::uint32_t faded(std::uint32_t color, f32_t k) {
    return (color & 0x00ffffffu) | ((std::uint32_t)((f32_t)(color >> 24) * std::clamp(k, 0.f, 1.f)) << 24);
  }
  inline std::uint32_t mix_color(std::uint32_t a, std::uint32_t b, f32_t k) {
    std::uint32_t out = 0;
    for (int shift = 0; shift < 32; shift += 8) {
      f32_t x = (f32_t)((a >> shift) & 0xffu), y = (f32_t)((b >> shift) & 0xffu);
      out |= (std::uint32_t)std::lround(x + (y - x) * std::clamp(k, 0.f, 1.f)) << shift;
    }
    return out;
  }

  // Search text of a settings panel. While it is not empty, settings_row and settings_switch skip the ones whose name
  // (or hint) does not have it, and the panel's section titles hide, so only the matches are left
  inline std::string settings_filter;
  inline bool settings_filtering() {
    return !settings_filter.empty();
  }
  inline bool settings_filter_hides(std::string_view label, std::string_view extra = {}) {
    if (settings_filter.empty()) {
      return false;
    }
    auto has = [](std::string_view text, std::string_view word) {
      if (auto hidden = text.find("##"); hidden != std::string_view::npos) {
        text = text.substr(0, hidden);
      }
      return std::search(text.begin(), text.end(), word.begin(), word.end(), [](char a, char b) {
        return std::tolower((unsigned char)a) == std::tolower((unsigned char)b);
      }) != text.end();
    };
    return !has(label, settings_filter) && (extra.empty() || !has(extra, settings_filter));
  }

  // a section title: small, in the accent, with a thin line under it
  inline void settings_section(const char* title) {
    title = fan::tr(title);
    if (settings_filtering()) {
      return;
    }
    gui::dummy(fan::vec2(0, 6.f));
    gui::text(palette_color(widget_palette.accent_text), title);
    fan::vec2 at = gui::get_cursor_screen_pos() - fan::vec2(0, 4.f);
    gui::get_window_draw_list()->AddLine(at, at + fan::vec2(gui::get_content_region_avail().x, 0), (widget_palette.accent & 0x00ffffffu) | 0x50000000u, 1.f);
    gui::dummy(fan::vec2(0, 1.f));
  }

  // the lines a text takes to fit room
  inline std::vector<std::string> wrap_to_width(const std::string& text, f32_t room) {
    std::vector<std::string> lines;
    for (std::size_t at = 0; at < text.size();) {
      std::size_t end = text.size();
      while (gui::calc_text_size(text.substr(at, end - at)).x > room) {
        std::size_t space = text.rfind(' ', end - 1);
        if (space == std::string::npos || space <= at) {
          break; // one long word
        }
        end = space;
      }
      lines.push_back(text.substr(at, end - at));
      at = end + 1;
    }
    return lines;
  }

  // One setting: its name at the left, the control filling the rest of the row. A narrow panel puts the name above
  template <typename F>
  void settings_row(const char* label, F&& control) {
    label = fan::tr(label);
    if (settings_filter_hides(label)) {
      return;
    }
    f32_t start = gui::get_cursor_pos_x();
    f32_t width = gui::get_content_region_avail().x;
    f32_t label_width = gui::calc_text_size(fan::tr("Resolution")).x + 14.f;
    // a name longer than its column (Notification sounds) goes above the control, not under it
    bool label_too_long = gui::calc_text_size(label).x + 10.f > label_width;
    gui::push_id(label);
    if (label_too_long || width - label_width < 190.f) {
      gui::text(palette_color(widget_palette.label), label);
    }
    else {
      gui::align_text_to_frame_padding();
      gui::text(palette_color(widget_palette.label), label);
      gui::same_line();
      gui::set_cursor_pos_x(start + label_width);
    }
    gui::push_item_width(-1);
    control();
    gui::pop_item_width();
    gui::pop_id();
  }

  // grey text that breaks at the edge of its panel, a long hint must not run out of it
  // faint text in the middle of the window, on as many lines as it needs, each one in the middle
  // the lines a text takes to fit the window's width
  inline std::vector<std::string> wrap_to_window(const std::string& text) {
    return gui::wrap_to_width(text, gui::get_window_size().x - gui::get_cursor_start_pos().x * 2.f);
  }
  // in the middle of the window, on more lines when it is too narrow
  inline void text_centered_wrapped(const std::string& text, bool disabled = false) {
    for (const auto& line : gui::wrap_to_window(text)) {
      gui::set_cursor_pos_x(std::max(gui::get_cursor_start_pos().x, (gui::get_window_size().x - gui::calc_text_size(line).x) * 0.5f));
      disabled ? gui::text_disabled(line) : gui::text(line);
    }
  }
  inline void text_centered_disabled(const std::string& text) { gui::text_centered_wrapped(text, true); }
  inline void text_wrapped_disabled(const std::string& text) {
    // A popup has no width yet on the frame that measures it: broken there, each word had a line of its own, and the
    // popup was placed for that height, at the top edge of the window instead of beside the button. A usual width then
    f32_t room = gui::get_font_size() * 20.f;
    bool measuring = ImGui::IsWindowAppearing() && gui::get_content_region_avail().x < gui::get_font_size() * 4.f;
    gui::push_text_wrap_pos(measuring ? gui::get_cursor_pos_x() + std::min(room, gui::calc_text_size(text).x + 1.f) : 0.f);
    gui::text_disabled(text);
    gui::pop_text_wrap_pos();
  }

  inline void render_vertical_splitter(const char* id, f32_t content_height,
    f32_t& unclamped_width, f32_t& clamped_width,
    f32_t min_width, f32_t max_width, bool& is_resizing) {
    gui::push_style_color(gui::col_button, fan::vec4(0.5f, 0.5f, 0.5f, 0.3f));
    gui::push_style_color(gui::col_button_hovered, fan::vec4(0.7f, 0.7f, 0.7f, 0.5f));
    gui::push_style_color(gui::col_button_active, fan::vec4(0.8f, 0.8f, 0.8f, 0.7f));

    f32_t hitbox_width = 8.0f;
    f32_t splitter_width = 2.0f;
    f32_t visual_offset = (hitbox_width - splitter_width) * 0.5f;

    if (gui::invisible_button(id, fan::vec2(hitbox_width, content_height))) {}

    if (gui::is_item_active() && gui::is_mouse_dragging(0)) {
      unclamped_width -= gui::get_io().MouseDelta.x;
      clamped_width = std::clamp(unclamped_width, min_width, max_width);
      is_resizing = true;
      gui::set_mouse_cursor(gui::mouse_cursor_resize_ew);
    }
    else if (is_resizing && !gui::is_mouse_dragging(0)) {
      is_resizing = false;
    }

    if (gui::is_item_hovered()) {
      gui::set_mouse_cursor(gui::mouse_cursor_resize_ew);
    }

    fan::vec2 splitter_pos = gui::get_item_rect_min();
    splitter_pos.x += visual_offset;
    fan::vec2 splitter_max = fan::vec2(splitter_pos.x + splitter_width, splitter_pos.y + content_height);

    gui::get_window_draw_list()->AddRectFilled(
      splitter_pos, splitter_max,
      gui::is_item_hovered() ? gui::get_color_u32(gui::col_button_hovered) : gui::get_color_u32(gui::col_button)
    );

    gui::pop_style_color(3);
  }

  // an on/off switch with its name at the left, the whole row is clickable
  inline bool settings_switch(const char* label, bool* value, const char* tooltip = nullptr,
    std::uint32_t accent = 0, std::uint32_t accent_hover = 0) {
    label = fan::tr(label);
    tooltip = tooltip ? fan::tr(tooltip) : nullptr;
    if (settings_filter_hides(label, tooltip ? std::string_view(tooltip) : std::string_view{})) {
      return false;
    }
    // 0: the palette's
    accent = accent ? accent : widget_palette.accent;
    accent_hover = accent_hover ? accent_hover : widget_palette.accent_hover;
    f32_t height = gui::get_frame_height();
    // a popup is 0 wide on the frame it opens: a 0 wide button is an ImGui assert, the crash on opening Phone upload.
    // There at least the label and the switch, the popup then grows to fit it. Anywhere else the row's own width: a
    // long label is shortened, the switch stays inside the panel instead of being cut off at its edge
    f32_t avail = gui::get_content_region_avail().x;
    f32_t width = avail > height * 3.f ? avail : std::max(avail, gui::calc_text_size(label).x + height * 2.f + 24.f);
    f32_t track_height = height * 0.62f;
    f32_t track_width = track_height * 1.85f;
    // a name too long for the row goes on under itself, the row grows
    std::vector<std::string> lines {label};
    if (gui::calc_text_size(label).x > width - track_width - 14.f) {
      lines = gui::wrap_to_width(label, width - track_width - 14.f);
      height += gui::get_font_size() * (lines.size() - 1);
    }
    fan::vec2 at = gui::get_cursor_screen_pos();
    gui::push_id(label);
    bool clicked = gui::invisible_button("##switch", fan::vec2(width, height));
    ImGuiID switch_id = ImGui::GetItemID();
    gui::pop_id();
    bool hovered = gui::is_item_hovered();
    if (clicked) {
      *value = !*value;
    }
    if (hovered && tooltip) {
      gui::set_tooltip(tooltip);
    }
    auto* list = gui::get_window_draw_list();
    f32_t line_y = (height - gui::get_font_size() * lines.size()) * 0.5f;
    for (const auto& line : lines) {
      // one word longer than the row is still cut
      std::string shown = gui::fit_title(line, width - track_width - 14.f);
      if (hovered && !tooltip && shown != line) {
        gui::set_tooltip(label);
      }
      list->AddText(at + fan::vec2(0, line_y), hovered ? widget_palette.text_hot : widget_palette.text, shown.c_str());
      line_y += gui::get_font_size();
    }
    fan::vec2 track = at + fan::vec2(width - track_width - 2.f, (height - track_height) * 0.5f);
    f32_t on = slide_to(switch_id, *value ? 1.f : 0.f);
    list->AddRectFilled(track, track + fan::vec2(track_width, track_height), hovered ? widget_palette.track_hover : widget_palette.track, track_height * 0.5f);
    if (on > 0.f) {
      std::uint32_t lit = hovered ? accent_hover : accent;
      list->AddRectFilled(track, track + fan::vec2(track_width, track_height),
        (lit & 0x00ffffffu) | ((std::uint32_t)((lit >> 24) * on) << 24), track_height * 0.5f);
    }
    f32_t knob_x = track_height * 0.5f + (track_width - track_height) * on;
    list->AddCircleFilled(track + fan::vec2(knob_x, track_height * 0.5f), track_height * 0.5f - 2.5f, *value ? 0xffffffffu : 0xffb0b0b0u);
    return clicked;
  }

  // a title with a separator under it, for panels that use the plain look
  inline void simple_section(const char* title) {
    gui::spacing();
    gui::text(palette_color(widget_palette.accent_text), title);
    gui::separator();
  }

  // the half-extent of a picture fitted into an area, keeping its aspect (16:9 until one is decoded)
  inline fan::vec2 fit_size(fan::vec2 available_area, fan::vec2 decoded_size, f32_t default_aspect = 16.f / 9.f) {
    f32_t aspect = decoded_size.x > 0 && decoded_size.y > 0 ? decoded_size.x / decoded_size.y : default_aspect;
    fan::vec2 full = (available_area.x / available_area.y > aspect)
      ? fan::vec2(available_area.y * aspect, available_area.y)
      : fan::vec2(available_area.x, available_area.x / aspect);
    return full / 2;
  }

  // a slider in a settings row that writes the value back when the edit ends
  template <typename F>
  void saved_slider(const char* label, const char* id, f32_t* value, f32_t max, F&& on_commit) {
    gui::settings_row(label, [&] {
      gui::slider(id, value, 0.f, max, gui::slider_flags_always_clamp);
      if (gui::is_item_deactivated_after_edit()) {
        on_commit();
      }
    });
  }

  // A colour for the draw list that follows the window's fade. Widgets drawn with the draw list don't get the style
  // alpha by themselves, so a bar that fades out would leave them at full strength
  inline std::uint32_t with_style_alpha(std::uint32_t color) {
    f32_t alpha = gui::get_style().Alpha;
    if (alpha >= 1.f) {
      return color;
    }
    return (color & 0x00ffffffu) | ((std::uint32_t)((f32_t)(color >> 24) * std::max(alpha, 0.f)) << 24);
  }

  // The tab strip drawn over a bar: labels, the selected index and a click callback. No app state is kept here.
  template <typename Fade, typename Click>
  void nav_tabs(gui::draw_list_t* list, std::initializer_list<const char*> labels, int selected,
    f32_t frame_height, f32_t y_offset, std::uint32_t accent, Fade&& fade, Click&& click) {
    int index = 0;
    for (const char* label : labels) {
      bool active = selected == index;
      fan::vec2 text = gui::calc_text_size(label);
      fan::vec2 at = gui::get_cursor_screen_pos();
      bool clicked = gui::invisible_button(label, fan::vec2(text.x + 24.f, frame_height));
      bool hovered = gui::is_item_hovered();
      std::uint32_t color = active ? 0xffffffffu : hovered ? 0xffd0d0d0u : 0xff6e6e6eu;
      list->AddText(at + fan::vec2(12.f, (frame_height - gui::get_font_size()) * 0.5f), fade(color), label);
      if (active) {
        list->AddRectFilled(at + fan::vec2(12.f, frame_height - 3.f), at + fan::vec2(text.x + 12.f, frame_height - 1.f), fade(accent), 1.f);
      }
      gui::same_line(0, 2.f);
      if (clicked && !active) {
        click(index);
      }
      ++index;
    }
  }

  enum class icon_button_style_t { plain, danger, accent, overlay };

  // A square or pill button whose icon is drawn by the caller, so the engine needs no app icons.
  inline fan::vec2 icon_center(fan::vec2 c, f32_t size); // further down, with the icons
  template <typename DrawIcon>
  bool icon_button(const char* id, std::string_view tooltip, f32_t size, icon_button_style_t style, DrawIcon&& draw_icon) {
    if (size <= 0.f) {
      size = gui::get_frame_height();
    }
    size = std::round(size);
    fan::vec2 at = gui::get_cursor_screen_pos();
    at = fan::vec2(std::round(at.x), std::round(at.y)); // whole pixels, a box in between has blurry edges
    bool clicked = gui::invisible_button(id, fan::vec2(size, size));
    bool hovered = gui::is_item_hovered();
    bool held = gui::is_item_active();
    auto* list = gui::get_window_draw_list();
    fan::vec2 c = at + fan::vec2(size, size) * 0.5f;
    const auto& p = widget_palette;
    f32_t hot = slide_to(ImGui::GetItemID(), hovered || held ? 1.f : 0.f);
    std::uint32_t icon_color = mix_color(p.accent_text, p.text_hot, hot);
    f32_t rounding = size * 0.28f;
    switch (style) {
      case icon_button_style_t::plain:
        // only the icon until the mouse is on it
        if (hot > 0.f) {
          list->AddRectFilled(at, at + fan::vec2(size, size), with_style_alpha(faded(held ? 0x24ffffffu : 0x14ffffffu, hot)), rounding);
        }
        break;
      case icon_button_style_t::danger:
        list->AddRectFilled(at, at + fan::vec2(size, size), with_style_alpha(held ? 0xff0c0c70u : hovered ? 0xff0a0a52u : 0xff05051au), rounding);
        icon_color = hovered ? 0xffffffffu : 0xff6a6affu;
        break;
      case icon_button_style_t::accent:
        list->AddRectFilled(at, at + fan::vec2(size, size), with_style_alpha((p.accent_hover & 0x00ffffffu) | (held ? 0x50000000u : hovered ? 0x40000000u : 0x28000000u)), rounding);
        icon_color = hovered ? p.text_hot : p.accent_hover;
        break;
      case icon_button_style_t::overlay:
        list->AddCircleFilled(icon_center(c, size * 0.56f), size * 0.5f, with_style_alpha(hovered ? 0xb4000000u : 0x64000000u), 0);
        icon_color = hovered ? 0xffffffffu : 0xffe0e0e0u;
        break;
    }
    icon_color = with_style_alpha(icon_color);
    draw_icon(list, c, size * (style == icon_button_style_t::overlay ? 0.56f : 0.56f), icon_color,
      style == icon_button_style_t::overlay);
    if (hovered && !tooltip.empty()) {
      gui::set_tooltip(fan::tr(std::string(tooltip)));
    }
    return clicked;
  }

  template <typename DrawIcon>
  bool pill_button(const char* id, std::string_view text, std::uint32_t color, std::uint32_t hover_color,
    bool enabled, f32_t width, f32_t height, DrawIcon&& draw_icon) {
    if (height <= 0.f) {
      height = gui::get_frame_height();
    }
    if (width <= 0.f) {
      width = gui::pill_button_width(text);
    }
    fan::vec2 at = gui::get_cursor_screen_pos();
    bool clicked = gui::invisible_button(id, fan::vec2(width, height));
    bool hovered = gui::is_item_hovered(gui::hovered_flags_allow_when_disabled);
    auto* list = gui::get_window_draw_list();
    std::uint32_t fill = with_style_alpha(!enabled ? 0xff141414u : hovered ? hover_color : color);
    list->AddRectFilled(at, at + fan::vec2(width, height), fill, height * 0.5f);
    f32_t icon_size = height * 0.62f;
    f32_t content = icon_size + (text.empty() ? 0.f : 8.f) + gui::calc_text_size(text).x;
    fan::vec2 start = at + fan::vec2((width - content) * 0.5f, 0);
    std::uint32_t ink = with_style_alpha(enabled ? 0xffffffffu : 0xff606060u);
    draw_icon(list, start + fan::vec2(icon_size * 0.5f, height * 0.5f), icon_size * 0.8f, ink, false);
    std::string label(text);
    gui::push_text_outline_off(); // on its own solid fill
    list->AddText(start + fan::vec2(icon_size + 8.f, (height - gui::get_font_size()) * 0.5f), ink, label.c_str());
    gui::pop_text_outline_off();
    return clicked && enabled;
  }

  // ---- colours by name -----------------------------------------------------------------------------------------
  // The gui draws in linear light: a white of alpha 0x0c shows as a clear grey, not as 5% of white. These are the
  // steps that look right over dark, so a widget names what a colour is for instead of guessing a number
  namespace tone {
    inline constexpr std::uint32_t field = 0x02ffffffu;        // inside an input
    inline constexpr std::uint32_t hover = 0x0cffffffu;        // a row or a tab under the mouse
    inline constexpr std::uint32_t line = 0x12ffffffu;         // a line between two parts
    inline constexpr std::uint32_t button_hover = 0x14ffffffu; // an icon button under the mouse
    inline constexpr std::uint32_t border = 0x1cffffffu;       // the edge of a field
    inline constexpr std::uint32_t button_held = 0x24ffffffu;
    inline constexpr std::uint32_t white = 0xffffffffu;
  }
  // a colour for the draw list
  inline std::uint32_t pack_color(const fan::color& c) {
    auto part = [](f32_t v) { return (std::uint32_t)(std::clamp(v, 0.f, 1.f) * 255.f + 0.5f); };
    return part(c.r) | (part(c.g) << 8) | (part(c.b) << 16) | (part(c.a) << 24);
  }
  // a colour as it looks on screen, the 0xrrggbb a colour picker shows, taken into the gui's linear light
  inline fan::color screen_color(std::uint32_t rrggbb, f32_t alpha = 1.f) {
    auto part = [](std::uint32_t v) { return std::pow((v & 0xff) / 255.f, 2.2f); };
    return fan::color(part(rrggbb >> 16), part(rrggbb >> 8), part(rrggbb), alpha);
  }

  // ---- text sizes ----------------------------------------------------------------------------------------------
  // text times as big as it is now, until the scope ends
  struct text_scale_t : font_scope_t {
    text_scale_t(f32_t times, font::type_t type = font::regular) :
      font_scope_t(gui::get_font_size() * times / std::max(gui::get_font_scale(), 0.5f), type) {}
  };
  // a line of big bold text, over a dialog or a section
  inline void title(std::string_view text, f32_t times = 1.2f) {
    text_scale_t big(times, font::bold);
    gui::text(std::string(text));
  }

  // ---- pictures with round corners -------------------------------------------------------------------------------
  inline void draw_image_rounded(gui::draw_list_t* list, fan::graphics::image_t image, fan::vec2 min, fan::vec2 max, f32_t rounding) {
    list->AddImageRounded((gui::texture_id_t)fan::graphics::image_get_handle(image), min, max,
      fan::vec2(0, 0), fan::vec2(1, 1), 0xffffffffu, rounding);
  }
  // on the current line, like image(). A round picture: rounding half its size
  inline void image_rounded(fan::graphics::image_t image, fan::vec2 size, f32_t rounding = 8.f) {
    fan::vec2 at = gui::get_cursor_screen_pos();
    draw_image_rounded(gui::get_window_draw_list(), image, at, at + size, rounding);
    gui::dummy(size);
  }
  // a filled box in the row, a bar or a coloured patch. Given another size or colour it glides there by itself
  inline void box(const char* id, const fan::vec2& size, const fan::color& color, f32_t rounding = 8.f) {
    fan::vec2 at = gui::get_cursor_screen_pos();
    fan::vec2 shown = slide_to(id, size);
    gui::get_window_draw_list()->AddRectFilled(at, at + shown, with_style_alpha(pack_color(slide_to(id, color))), rounding);
    gui::dummy(shown);
  }

  // ---- icons, drawn with lines and shapes so they stay sharp at any size ------------------------------------
  // (colours are linear, the window shows them through sRGB: small numbers look lighter on screen)
  enum class icon_e { gear, fullscreen, exit_fullscreen, plus, server, leave, join, refresh, send_file, eye, monitor, stop, chat, copy, download, users, close, reply, pin, edit, trash, speaker, speaker_muted, mic, mic_muted, chip, palette, lock, camera, phone, headset, link, gamepad };

  inline f32_t icon_line(f32_t size) {
    return size * 0.09f < 1.75f ? 1.5f : std::round(size * 0.09f);
  }
  // where an icon asked for at c really has its middle: on whole pixels, the nearest that keep its lines sharp. A
  // circle behind an icon goes here too, at c itself it was up to a pixel off the icon
  inline fan::vec2 icon_center(fan::vec2 c, f32_t size) {
    // a line of 2 has its middle between two pixels, one of 3 on the middle of one. Else upright lines spread over
    // one pixel more, half lit, and look blurry
    if ((int)icon_line(size) % 2) {
      return fan::vec2(std::floor(c.x) + 0.5f, std::floor(c.y) + 0.5f);
    }
    return fan::vec2(std::round(c.x), std::round(c.y));
  }
  // an icon in a box of `size` around `c`. grow makes every line and dot thicker, for a dark outline drawn under it
  inline void draw_icon(gui::draw_list_t* list, icon_e icon, fan::vec2 c, f32_t size, std::uint32_t color, f32_t grow = 0.f) {
    f32_t h = size * 0.5f;
    f32_t t = icon_line(size) + grow * 2.f;
    c = icon_center(c, size);
    auto P = [&](f32_t x, f32_t y) { return c + fan::vec2(std::round(x * h), std::round(y * h)); };
    // round ends, as one shape: lines that meet join without a notch
    auto line = [&](fan::vec2 a, fan::vec2 b, f32_t thickness = -1.f) {
      f32_t r = (thickness < 0 ? t : thickness + grow * 2.f) * 0.5f;
      f32_t angle = std::atan2(b.y - a.y, b.x - a.x);
      constexpr f32_t half_pi = 1.57079633f;
      list->PathArcTo(b, r, angle - half_pi, angle + half_pi, 8);
      list->PathArcTo(a, r, angle + half_pi, angle + half_pi * 3.f, 8);
      list->PathFillConvex(color);
    };
    auto dot = [&](fan::vec2 at, f32_t radius) { list->AddCircleFilled(at, radius + grow, color, 0); };
    // an open path with round ends
    auto stroke = [&](f32_t thickness) {
      auto first = list->_Path.front();
      auto last = list->_Path.back();
      list->PathStroke(color, 0, thickness);
      list->AddCircleFilled(first, thickness * 0.5f, color, 0);
      list->AddCircleFilled(last, thickness * 0.5f, color, 0);
    };
    // a rounded box on the same pixels as the lines (AddRect sits half a pixel off)
    auto box = [&](fan::vec2 a, fan::vec2 b, f32_t rounding, f32_t thickness) {
      list->PathRect(a, b, rounding);
      list->PathStroke(color, 1, thickness);
    };
    auto arrow_head = [&](fan::vec2 tip, fan::vec2 dir) {
      fan::vec2 side(-dir.y, dir.x);
      line(tip, tip - dir * (h * 0.42f) + side * (h * 0.38f));
      line(tip, tip - dir * (h * 0.42f) - side * (h * 0.38f));
    };
    switch (icon) {
      case icon_e::gear: {
        list->AddCircle(c, h * 0.5f, color, 0, h * 0.28f + grow * 2.f);
        for (int i = 0; i < 8; ++i) {
          f32_t a = i * 3.14159265f / 4.f;
          fan::vec2 d(std::cos(a), std::sin(a));
          line(c + d * (h * 0.55f), c + d * (h * 0.82f), h * 0.27f);
        }
        break;
      }
      case icon_e::fullscreen:
      case icon_e::exit_fullscreen: {
        bool out = icon == icon_e::fullscreen;
        for (int sx = -1; sx <= 1; sx += 2) {
          for (int sy = -1; sy <= 1; sy += 2) {
            fan::vec2 corner = out ? P(sx * 0.82f, sy * 0.82f) : P(sx * 0.3f, sy * 0.3f);
            f32_t len = h * 0.45f * (out ? -1.f : 1.f);
            line(corner, corner + fan::vec2(sx * len, 0));
            line(corner, corner + fan::vec2(0, sy * len));
          }
        }
        break;
      }
      case icon_e::plus:
        line(P(-0.75f, 0), P(0.75f, 0));
        line(P(0, -0.75f), P(0, 0.75f));
        break;
      case icon_e::server:
        box(P(-0.82f, -0.8f), P(0.82f, -0.1f), h * 0.15f, t);
        box(P(-0.82f, 0.1f), P(0.82f, 0.8f), h * 0.15f, t);
        dot(P(0.45f, -0.45f), h * 0.11f);
        dot(P(0.45f, 0.45f), h * 0.11f);
        break;
      case icon_e::leave:
        line(P(-0.05f, -0.82f), P(-0.8f, -0.82f));
        line(P(-0.8f, -0.82f), P(-0.8f, 0.82f));
        line(P(-0.8f, 0.82f), P(-0.05f, 0.82f));
        line(P(-0.3f, 0), P(0.88f, 0));
        arrow_head(P(0.88f, 0), fan::vec2(1, 0));
        break;
      case icon_e::join:
        line(P(0.05f, -0.82f), P(0.8f, -0.82f));
        line(P(0.8f, -0.82f), P(0.8f, 0.82f));
        line(P(0.8f, 0.82f), P(0.05f, 0.82f));
        line(P(-0.88f, 0), P(0.35f, 0));
        arrow_head(P(0.35f, 0), fan::vec2(1, 0));
        break;
      case icon_e::refresh: {
        f32_t r = h * 0.68f;
        f32_t a0 = 3.14159265f * 0.15f, a1 = 3.14159265f * 1.72f;
        list->PathArcTo(c, r, a0, a1, 24);
        stroke(t);
        fan::vec2 e = c + fan::vec2(std::cos(a1), std::sin(a1)) * r;
        fan::vec2 tangent(-std::sin(a1), std::cos(a1));
        fan::vec2 normal(std::cos(a1), std::sin(a1));
        list->AddTriangleFilled(e + tangent * (h * 0.38f), e + normal * (h * 0.34f + grow), e - normal * (h * 0.34f + grow), color);
        break;
      }
      case icon_e::send_file:
        list->PathLineTo(P(-0.62f, -0.88f));
        list->PathLineTo(P(0.22f, -0.88f));
        list->PathLineTo(P(0.62f, -0.48f));
        list->PathLineTo(P(0.62f, 0.88f));
        list->PathLineTo(P(-0.62f, 0.88f));
        list->PathStroke(color, 1, t);
        line(P(0, 0.52f), P(0, -0.28f));
        arrow_head(P(0, -0.28f), fan::vec2(0, -1));
        break;
      case icon_e::eye:
        list->PathLineTo(P(-0.95f, 0));
        list->PathBezierQuadraticCurveTo(P(0, -1.2f), P(0.95f, 0), 20);
        list->PathBezierQuadraticCurveTo(P(0, 1.2f), P(-0.95f, 0), 20);
        list->_Path.pop_back(); // the same point as the first
        list->PathStroke(color, 1, t);
        dot(c, h * 0.27f);
        break;
      case icon_e::monitor:
        box(P(-0.9f, -0.78f), P(0.9f, 0.42f), h * 0.12f, t);
        line(P(0, 0.42f), P(0, 0.72f));
        line(P(-0.42f, 0.78f), P(0.42f, 0.78f));
        line(P(0, 0.18f), P(0, -0.48f));
        arrow_head(P(0, -0.48f), fan::vec2(0, -1));
        break;
      case icon_e::stop:
        list->AddRectFilled(P(-0.5f, -0.5f), P(0.5f, 0.5f), color, h * 0.12f);
        break;
      case icon_e::copy:
        // two sheets: the front one whole, the back one's top and right edges
        box(P(-0.8f, -0.4f) - fan::vec2(grow, grow), P(0.3f, 0.9f) + fan::vec2(grow, grow), h * 0.18f, t);
        line(P(-0.35f, -0.85f), P(0.75f, -0.85f));
        line(P(0.75f, -0.85f), P(0.75f, 0.45f));
        break;
      case icon_e::chat:
        // a speech bubble with its tail down-left and three dots
        box(P(-0.85f, -0.72f) - fan::vec2(grow, grow), P(0.85f, 0.42f) + fan::vec2(grow, grow), h * 0.32f, t);
        line(P(-0.42f, 0.42f), P(-0.62f, 0.86f));
        line(P(-0.62f, 0.86f), P(-0.02f, 0.42f));
        dot(P(-0.4f, -0.15f), h * 0.1f);
        dot(P(0.f, -0.15f), h * 0.1f);
        dot(P(0.4f, -0.15f), h * 0.1f);
        break;
      case icon_e::reply:
        // an arrow turning back: left along the top, then down and round to the right
        line(P(-0.62f, -0.2f), P(0.15f, -0.2f));
        list->AddBezierQuadratic(P(0.15f, -0.2f), P(0.82f, -0.2f), P(0.82f, 0.45f), color, t + grow * 2.f, 12);
        arrow_head(P(-0.7f, -0.2f), fan::vec2(-1, 0));
        break;
      case icon_e::link: {
        // two links of a chain on the diagonal, open towards each other, and the bar that holds them
        fan::vec2 along(0.7071f, -0.7071f);
        constexpr f32_t pi = 3.14159265f;
        for (f32_t side : {-1.f, 1.f}) {
          fan::vec2 middle = c + along * (side * h * 0.46f), open = along * (-side * h * 0.2f);
          f32_t from = side < 0.f ? pi * 0.25f : pi * 1.25f, r = h * 0.4f;
          list->PathLineTo(middle + fan::vec2(std::cos(from), std::sin(from)) * r + open);
          list->PathArcTo(middle, r, from, from + pi, 12);
          list->PathLineTo(middle + fan::vec2(std::cos(from + pi), std::sin(from + pi)) * r + open);
          stroke(t);
        }
        line(c - along * (h * 0.36f), c + along * (h * 0.36f));
        break;
      }
      case icon_e::pin:
        // a push pin: round head, short body, needle
        dot(P(0.22f, -0.38f), h * 0.36f);
        line(P(0.05f, -0.1f), P(-0.45f, 0.4f), t * 1.5f);
        line(P(-0.45f, 0.4f), P(-0.8f, 0.8f), t * 0.7f);
        break;
      case icon_e::edit:
        // a pencil on the diagonal, with its tip at the lower left
        line(P(-0.3f, 0.3f), P(0.62f, -0.62f), t * 2.2f);
        list->AddTriangleFilled(P(-0.82f, 0.82f), P(-0.58f, 0.22f), P(-0.22f, 0.58f), color);
        break;
      case icon_e::trash:
        // lid with a handle, and a bin under it
        line(P(-0.72f, -0.48f), P(0.72f, -0.48f));
        line(P(-0.24f, -0.48f), P(-0.24f, -0.74f));
        line(P(-0.24f, -0.74f), P(0.24f, -0.74f));
        line(P(0.24f, -0.74f), P(0.24f, -0.48f));
        box(P(-0.5f, -0.3f) - fan::vec2(grow, grow), P(0.5f, 0.82f) + fan::vec2(grow, grow), h * 0.12f, t);
        line(P(-0.16f, -0.02f), P(-0.16f, 0.6f));
        line(P(0.16f, -0.02f), P(0.16f, 0.6f));
        break;
      case icon_e::close:
        // a cross of two lines, centred in its box and drawn as shapes, so it stays sharp at any size
        line(P(-0.5f, -0.5f), P(0.5f, 0.5f));
        line(P(0.5f, -0.5f), P(-0.5f, 0.5f));
        break;
      case icon_e::users:
        // a head over rounded shoulders
        dot(P(0, -0.42f), h * 0.3f);
        list->PathLineTo(P(-0.78f, 0.82f));
        list->PathBezierQuadraticCurveTo(P(-0.78f, 0.1f), P(0, 0.1f));
        list->PathBezierQuadraticCurveTo(P(0.78f, 0.1f), P(0.78f, 0.82f));
        stroke(t);
        break;
      case icon_e::download: {
        // an arrow down into an open tray: an update to get
        line(P(0, -0.85f), P(0, 0.38f));
        arrow_head(P(0, 0.38f), fan::vec2(0, 1));
        list->PathLineTo(P(-0.86f, 0.12f));
        list->PathLineTo(P(-0.86f, 0.86f));
        list->PathLineTo(P(0.86f, 0.86f));
        list->PathLineTo(P(0.86f, 0.12f));
        stroke(t * 1.25f);
        break;
      }
      case icon_e::speaker:
      case icon_e::speaker_muted: {
        // a speaker box with its cone opening to the right, and sound leaving it
        list->PathLineTo(P(-0.85f, -0.22f));
        list->PathLineTo(P(-0.45f, -0.22f));
        list->PathLineTo(P(0.02f, -0.62f));
        list->PathLineTo(P(0.02f, 0.62f));
        list->PathLineTo(P(-0.45f, 0.22f));
        list->PathLineTo(P(-0.85f, 0.22f));
        list->PathStroke(color, 1, t);
        if (icon == icon_e::speaker_muted) {
          line(P(0.3f, -0.32f), P(0.82f, 0.32f));
          line(P(0.3f, 0.32f), P(0.82f, -0.32f));
        }
        else {
          list->PathArcTo(P(0.12f, 0), h * 0.36f, -0.9f, 0.9f, 12);
          stroke(t);
          list->PathArcTo(P(0.12f, 0), h * 0.66f, -0.75f, 0.75f, 16);
          stroke(t);
        }
        break;
      }
      case icon_e::mic:
      case icon_e::mic_muted: {
        // a capsule head, a holder around its bottom and a small stand
        box(P(-0.28f, -0.85f), P(0.28f, -0.05f), h * 0.28f, t);
        list->PathArcTo(P(0, 0.05f), h * 0.5f, 0.f, 3.14159265f, 16);
        stroke(t);
        line(P(0, 0.55f), P(0, 0.82f));
        line(P(-0.32f, 0.82f), P(0.32f, 0.82f));
        if (icon == icon_e::mic_muted) {
          line(P(-0.62f, -0.62f), P(0.62f, 0.62f));
        }
        break;
      }
      case icon_e::chip: {
        box(P(-0.5f, -0.5f) - fan::vec2(grow, grow), P(0.5f, 0.5f) + fan::vec2(grow, grow), h * 0.12f, t);
        box(P(-0.18f, -0.18f), P(0.18f, 0.18f), h * 0.05f, t * 0.8f);
        for (int i = -1; i <= 1; ++i) {
          f32_t p = i * 0.33f;
          line(P(p, -0.82f), P(p, -0.5f));
          line(P(p, 0.5f), P(p, 0.82f));
          line(P(-0.82f, p), P(-0.5f, p));
          line(P(0.5f, p), P(0.82f, p));
        }
        break;
      }
      case icon_e::palette:
        list->AddCircle(c, h * 0.8f, color, 0, t);
        dot(P(-0.3f, -0.26f), h * 0.13f);
        dot(P(0.04f, -0.4f), h * 0.13f);
        dot(P(0.34f, -0.08f), h * 0.13f);
        dot(P(-0.06f, 0.34f), h * 0.13f);
        break;
      case icon_e::lock: {
        box(P(-0.6f, -0.05f), P(0.6f, 0.85f), h * 0.12f, t);
        list->PathArcTo(P(0, -0.05f), h * 0.42f, 3.14159265f, 2.f * 3.14159265f, 16);
        stroke(t);
        dot(P(0, 0.36f), h * 0.1f);
        line(P(0, 0.36f), P(0, 0.52f), t * 0.8f);
        break;
      }
      case icon_e::camera: {
        // a camcorder body and the cone of its lens
        box(P(-0.85f, -0.4f), P(0.25f, 0.4f), h * 0.16f, t);
        list->AddTriangleFilled(P(0.25f, -0.35f), P(0.85f, 0), P(0.25f, 0.35f), color);
        dot(P(-0.55f, 0), h * 0.1f);
        break;
      }
      case icon_e::headset: {
        // a headset: the band over the head and an ear cup on each side (the voice chat)
        list->PathArcTo(P(0, 0.1f), h * 0.72f, 3.14159265f, 2.f * 3.14159265f, 20);
        stroke(t);
        list->AddRectFilled(P(-0.86f, 0.0f) - fan::vec2(grow, grow), P(-0.5f, 0.62f) + fan::vec2(grow, grow), color, h * 0.12f);
        list->AddRectFilled(P(0.5f, 0.0f) - fan::vec2(grow, grow), P(0.86f, 0.62f) + fan::vec2(grow, grow), color, h * 0.12f);
        break;
      }
      case icon_e::gamepad: {
        // a controller: its body, the cross on the left and two buttons on the right
        box(P(-0.92f, -0.5f), P(0.92f, 0.5f), h * 0.45f, t);
        line(P(-0.62f, 0.f), P(-0.2f, 0.f), t * 0.8f);
        line(P(-0.41f, -0.21f), P(-0.41f, 0.21f), t * 0.8f);
        dot(P(0.28f, 0.16f), h * 0.11f);
        dot(P(0.56f, -0.14f), h * 0.11f);
        break;
      }
      case icon_e::phone: {
        // a phone: a rounded screen and its speaker line
        box(P(-0.36f, -0.85f), P(0.36f, 0.85f), h * 0.18f, t);
        line(P(-0.15f, 0.6f), P(0.15f, 0.6f), t * 0.8f);
        dot(P(0, -0.62f), h * 0.06f);
        break;
      }
    }
  }

  // with a dark edge, for icons over the picture, which can be anything from black to white
  inline void draw_icon_outlined(gui::draw_list_t* list, icon_e icon, fan::vec2 c, f32_t size, std::uint32_t color) {
    draw_icon(list, icon, c, size, gui::with_style_alpha(0xc8000000u), 1.6f);
    draw_icon(list, icon, c, size, color);
  }

  // a square button with an icon and a tooltip
  inline bool icon_button(const char* id, icon_e icon, std::string_view tooltip, f32_t size = 0.f, icon_button_style_t style = icon_button_style_t::plain) {
    return gui::icon_button(id, tooltip, size, style, [=](gui::draw_list_t* list, fan::vec2 c, f32_t s,
      std::uint32_t color, bool outlined) {
      if (outlined) {
        draw_icon_outlined(list, icon, c, s, color);
      }
      else {
        draw_icon(list, icon, c, s, color);
      }
    });
  }

  inline bool pill_button(const char* id, icon_e icon, std::string_view text, std::uint32_t color, std::uint32_t hover_color,
    bool enabled = true, f32_t width = 0.f, f32_t height = 0.f) {
    return gui::pill_button(id, text, color, hover_color, enabled, width, height,
      [=](gui::draw_list_t* list, fan::vec2 c, f32_t s, std::uint32_t ink, bool) {
        draw_icon(list, icon, c, s, ink);
      });
  }

  // ---- tabs, fields and buttons -----------------------------------------------------------------------------------
  // tabs without a box: the open one white with a line in the accent under it, the others dim. push before
  // begin_tab_bar and before each begin_tab_item, pop right after each
  inline int push_flat_tab(bool open) {
    fan::color clear(0.f, 0.f, 0.f, 0.f);
    fan::color hover(1.f, 1.f, 1.f, 0.05f);
    gui::push_style_color(gui::col_tab, clear);
    gui::push_style_color(gui::col_tab_hovered, hover);
    gui::push_style_color(gui::col_tab_selected, clear);
    gui::push_style_color(gui::col_tab_selected_overline, clear);
    gui::push_style_color(gui::col_tab_dimmed, clear);
    gui::push_style_color(gui::col_tab_dimmed_selected, clear);
    gui::push_style_color(gui::col_text, open ? fan::color(1.f, 1.f, 1.f, 1.f) : fan::color(0.5f, 0.5f, 0.52f, 1.f));
    return 7;
  }
  // a search box: a magnifying glass, and what it searches while it is empty. True while it is typed in
  inline bool search_field(const char* id, std::string* text, const char* hint) {
    f32_t font = gui::get_font_size();
    fan::vec2 at = gui::get_cursor_screen_pos();
    fan::vec2 padding(font * 1.75f, gui::get_style().FramePadding.y);
    auto* list = gui::get_window_draw_list();
    // the field itself is drawn here, rounded: the input's own frame is off
    fan::vec2 size(gui::calc_item_width(), gui::get_font_size() + padding.y * 2.f);
    f32_t round = std::min(size.y * 0.5f, 14.f);
    list->AddRectFilled(at, at + size, gui::with_style_alpha(tone::field), round);
    gui::push_style_var(gui::style_var_frame_padding, padding);
    gui::push_style_var(gui::style_var_frame_border_size, 0.f);
    gui::push_style_color(gui::col_frame_bg, fan::color(0.f, 0.f, 0.f, 0.f));
    gui::input_text(id, text);
    gui::pop_style_color();
    gui::pop_style_var(2);
    bool active = gui::is_item_active();
    list->AddRect(at, at + size, gui::with_style_alpha(active ? (widget_palette.accent_hover & 0x00ffffffu) | 0xc0000000u : tone::border), round, 0, 1.f);
    std::uint32_t dim = gui::get_color_u32(gui::col_text_disabled);
    std::uint32_t ink = active ? gui::get_color_u32(gui::col_text) : dim;
    fan::vec2 c = at + fan::vec2(font * 0.9f, padding.y + font * 0.46f);
    f32_t r = font * 0.28f;
    f32_t thick = std::max(1.5f, font * 0.08f);
    list->AddCircle(c, r, ink, 20, thick);
    list->AddLine(c + fan::vec2(r * 0.75f), c + fan::vec2(r * 1.75f), ink, thick);
    if (text->empty() && !active) {
      list->AddText(at + padding, dim, gui::fit_title(hint, size.x - padding.x - font * 0.5f).c_str());
    }
    return active;
  }
  // a short accent line under an icon button: what it opens is open
  inline void active_mark(fan::vec2 min, fan::vec2 max) {
    f32_t half = (max.x - min.x) * 0.16f;
    f32_t x = (min.x + max.x) * 0.5f;
    gui::get_window_draw_list()->AddRectFilled(fan::vec2(x - half, max.y - 2.f), fan::vec2(x + half, max.y + 1.f),
      gui::with_style_alpha(gui::widget_palette.accent_hover), 1.5f);
  }
  // the accent to fill something with: a light accent is made darker until white words on it read well
  inline fan::color accent_fill() {
    fan::color c = gui::palette_color(gui::widget_palette.accent);
    f32_t light = c.r * 0.2126f + c.g * 0.7152f + c.b * 0.0722f;
    f32_t scale = light > 0.17f ? 0.17f / light : 1.f;
    return fan::color(c.r * scale, c.g * scale, c.b * scale, 1.f);
  }
  inline bool filled_button(const char* label, fan::color c, fan::vec2 size) {
    gui::push_style_color(gui::col_button, c);
    gui::push_style_color(gui::col_button_hovered, fan::color(c.r * 0.8f, c.g * 0.8f, c.b * 0.8f, 1.f));
    gui::push_style_color(gui::col_button_active, fan::color(c.r * 0.6f, c.g * 0.6f, c.b * 0.6f, 1.f));
    gui::push_style_color(gui::col_text, fan::color(1.f, 1.f, 1.f, 1.f));
    bool clicked = gui::button(label, size);
    gui::pop_style_color(4);
    return clicked;
  }
  // the one button of a dialog that goes on: filled in the accent
  inline bool primary_button(const char* label, fan::vec2 size = 0) {
    return filled_button(label, accent_fill(), size);
  }
  // one that can't be taken back, or hands something out: red
  inline bool danger_button(const char* label, fan::vec2 size = 0) {
    return filled_button(label, fan::color(0.45f, 0.035f, 0.035f, 1.f), size);
  }
  // ---- dialogs ----------------------------------------------------------------------------------------------------
  // A question or a small form in the middle of the window, everything behind it dark. open_dialog(id) once, then each
  // frame, in the same window: if (begin_dialog(...)) { fields; switch (dialog_buttons(...)); end_dialog(); }
  // close_current_popup() closes it. width 0: a usual one, never wider than the window
  void open_dialog(str_view_t id);
  bool begin_dialog(str_view_t id, icon_e icon, const std::string& title, const std::string& text = {}, bool danger = false, f32_t width = 0.f);
  void end_dialog();
  enum class dialog_answer_e { none, yes, no };
  // the two buttons at its bottom right. Enter is yes (not with danger, that one is clicked), Esc is no. no can be null
  dialog_answer_e dialog_buttons(const char* yes, const char* no, bool can_yes = true, bool danger = false);

  // ---- notices ----------------------------------------------------------------------------------------------------
  // A line that comes down at the top of the window for a moment: what was done, or why it was not. From any thread.
  // The same one again stays longer instead of coming twice. English text is translated when it is drawn
  enum class notice_e { info, done, problem };
  void notify(const std::string& text, notice_e kind = notice_e::info, const std::string& detail = {});

  // a line in the lower right corner that stays until it is answered: if (begin_corner_card(...)) { buttons, on one
  // line; end_corner_card(); }. left 0 to 1 is a line along its bottom that runs out, for a countdown. Below 0: none
  // As wide as its texts and the buttons (their labels), no wider than it has to be
  bool begin_corner_card(str_view_t id, icon_e icon, const std::string& title, const std::string& text = {}, f32_t left = -1.f,
    const std::vector<std::string>& buttons = {});
  void end_corner_card();

  // ---- small parts ------------------------------------------------------------------------------------------------
  // an icon in a soft round patch
  void draw_icon_patch(gui::draw_list_t* list, icon_e icon, fan::vec2 middle, f32_t size, std::uint32_t ink);
  // a dark oval without an edge, under words that lie straight on a picture. half: to where it has faded out
  void draw_soft_shade(gui::draw_list_t* list, fan::vec2 middle, fan::vec2 half, f32_t strength);
  // What a list or a view shows while it has nothing: an icon, what is so, what to do about it and a button for that,
  // in the middle of the room that is left. True when the button was pressed
  bool empty_state(icon_e icon, const std::string& title, const std::string& text = {}, const char* button = nullptr);
  // keys as they look on a keyboard, "Ctrl + M" is two of them
  f32_t key_caps_width(const std::string& keys);
  void key_caps(const std::string& keys);
  // a dot with a ring that spreads from it now and then: this is live
  void draw_live_dot(gui::draw_list_t* list, fan::vec2 middle, f32_t radius, std::uint32_t color);
  // a round button over a list, its middle at the bottom at `bottom`, with an arrow down: to the newest
  bool jump_down_button(const char* id, const std::string& text, fan::vec2 bottom, bool accent);

  inline void tab_underline(fan::vec2 min, fan::vec2 max) {
    f32_t inset = std::min(gui::get_font_size() * 0.35f, (max.x - min.x) * 0.25f);
    f32_t thick = std::max(2.f, std::round(gui::get_font_size() * 0.1f));
    // it slides over from the tab open before. From the window's edge: a window that moves takes it along
    ImGuiID id = tab_line_id();
    f32_t window_x = gui::get_window_pos().x;
    f32_t left = window_x + slide_to(id, min.x + inset - window_x);
    f32_t right = window_x + slide_to(id + 1, max.x - inset - window_x);
    gui::get_window_draw_list()->AddRectFilled(fan::vec2(left, max.y - thick), fan::vec2(right, max.y),
      gui::widget_palette.accent_hover, thick * 0.5f);
  }
  // ---- the settings menu's look -----------------------------------------------------------------------------------
  // dark and flat, the accent only on what is chosen. For as long as it lives, whatever style the program has
  struct settings_look_t {
    settings_look_t() {
      auto shade = [](f32_t v, f32_t a = 1.f) { f32_t l = std::pow(v, 2.2f); return fan::color(l, l, l, a); };
      auto color = [this](col_t index, const fan::color& c) { gui::push_style_color(index, c); ++colors; };
      auto var = [this](style_var_t index, const auto& v) { gui::push_style_var(index, v); ++vars; };
      color(col_text, shade(0.93f));
      color(col_text_disabled, shade(0.64f));
      color(col_window_bg, shade(0.085f));
      color(col_child_bg, fan::color(0.f, 0.f, 0.f, 0.f));
      color(col_popup_bg, shade(0.1f, 0.98f));
      color(col_border, fan::color(1.f, 1.f, 1.f, 0.11f));
      color(col_frame_bg, shade(0.055f, 0.6f));
      color(col_frame_bg_hovered, shade(0.14f, 0.72f));
      color(col_frame_bg_active, shade(0.17f, 0.8f));
      color(col_button, shade(0.2f, 0.55f));
      color(col_button_hovered, shade(0.28f, 0.7f));
      color(col_button_active, shade(0.36f, 0.85f));
      color(col_header, shade(0.3f, 0.9f));
      color(col_header_hovered, shade(0.24f, 0.85f));
      color(col_header_active, shade(0.36f));
      color(col_check_mark, shade(0.95f));
      color(col_slider_grab, shade(0.85f));
      color(col_slider_grab_active, shade(1.f));
      color(col_separator, fan::color(1.f, 1.f, 1.f, 0.09f));
      color(col_scrollbar_bg, fan::color(0.f, 0.f, 0.f, 0.f));
      color(col_scrollbar_grab, shade(0.3f, 0.8f));
      color(col_scrollbar_grab_hovered, shade(0.4f));
      color(col_scrollbar_grab_active, shade(0.5f));
      color(col_table_header_bg, fan::color(0.f, 0.f, 0.f, 0.f));
      color(col_table_border_strong, fan::color(1.f, 1.f, 1.f, 0.08f));
      color(col_table_border_light, fan::color(1.f, 1.f, 1.f, 0.05f));
      var(style_var_window_border_size, 0.f);
      var(style_var_popup_border_size, 1.f);
      var(style_var_frame_border_size, 1.f);
      var(style_var_popup_rounding, 12.f);
      var(style_var_frame_rounding, 9.f);
      var(style_var_grab_rounding, 9.f);
      var(style_var_scrollbar_rounding, 9.f);
      var(style_var_frame_padding, fan::vec2(14.f, 7.f));
      var(style_var_item_spacing, fan::vec2(8.f, 10.f));
      var(style_var_item_inner_spacing, fan::vec2(8.f, 8.f));
      gui::set_soft_widgets(true);
      gui::set_slider_value_beside(true);
    }
    ~settings_look_t() {
      gui::set_soft_widgets(soft);
      gui::set_slider_value_beside(beside);
      gui::pop_style_var(vars);
      gui::pop_style_color(colors);
    }
    settings_look_t(const settings_look_t&) = delete;
    settings_look_t& operator=(const settings_look_t&) = delete;
    int colors = 0, vars = 0;
    bool soft = gui::get_soft_widgets();
    bool beside = gui::get_slider_value_beside();
  };
  // the menu came up this frame: all of it fades in. Else a page was changed and only what is on it does
  inline bool settings_opening = false;
  // the space at both sides that keeps a column at most `widest` wide in the middle
  inline f32_t settings_margin(f32_t width, f32_t widest) {
    return std::max(24.f, std::round((width - widest * std::max(gui::get_font_scale(), 0.5f)) * 0.5f));
  }
  // a window for a page of settings, its rows in a column in the middle. End it with gui::end
  inline void begin_settings_page(const char* name, const fan::vec2& pos, const fan::vec2& size, f32_t bg_alpha, f32_t widest = 860.f) {
    gui::set_next_window_pos(pos);
    gui::set_next_window_size(size);
    gui::set_next_window_bg_alpha(bg_alpha);
    gui::push_style_var(style_var_window_padding, fan::vec2(settings_margin(size.x, widest), 14.f));
    gui::begin(name, nullptr, window_flags_no_move | window_flags_no_collapse | window_flags_no_resize | window_flags_no_title_bar);
    gui::pop_style_var();
    gui::fade_in_window(settings_opening);
  }
  // a small gray name over a group of rows, and a faint line to the group before it
  inline void settings_heading(const char* name, bool first = false) {
    f32_t space = gui::get_font_size() * 0.5f;
    if (!first) {
      gui::dummy(fan::vec2(0.f, space));
      fan::vec2 at = gui::get_cursor_screen_pos();
      gui::get_window_draw_list()->AddLine(at, at + fan::vec2(gui::get_content_region_avail().x, 0.f), tone::line, 1.f);
      gui::dummy(fan::vec2(0.f, space));
    }
    text_scale_t small(0.8f);
    gui::text_disabled(fan::tr(name));
  }
  // a setting: its name at the left, what sets it in the right part of the row
  template <typename F>
  void settings_line(const char* label, F&& control, f32_t indent = 0.f) {
    label = fan::tr(label);
    f32_t start = gui::get_cursor_pos_x();
    f32_t width = gui::get_content_region_avail().x;
    f32_t control_width = std::max(std::round(width * 0.55f), 60.f);
    gui::set_cursor_pos_x(start + indent);
    gui::align_text_to_frame_padding();
    std::string shown = gui::fit_title(label, std::max(width - control_width - indent - 10.f, 20.f));
    gui::text(palette_color(indent > 0.f ? widget_palette.label : widget_palette.text), shown);
    if (shown != label && gui::is_item_hovered()) {
      gui::set_tooltip(label);
    }
    gui::same_line();
    gui::set_cursor_pos_x(start + width - control_width);
    gui::push_id(label);
    gui::push_item_width(control_width);
    control();
    gui::pop_item_width();
    gui::pop_id();
  }

  // choices in one rounded track, the chosen one filled in the accent. The index clicked, -1 when none was.
  // unusable: the one that is dim and says why on hover, -1 for none
  inline int segmented(const char* id, const char* const* labels, int count, int chosen, const char* const* tips = nullptr,
    int unusable = -1, const char* unusable_reason = "") {
    f32_t width = std::max(gui::get_content_region_avail().x, 40.f * count); // never 0, a button of that width is an assert
    f32_t height = gui::get_frame_height();
    f32_t part = width / count;
    fan::vec2 at = gui::get_cursor_screen_pos();
    auto* list = gui::get_window_draw_list();
    f32_t round = height * 0.5f;
    int clicked = -1;
    list->AddRectFilled(at, at + fan::vec2(width, height), gui::with_style_alpha(tone::field), round);
    list->AddRect(at, at + fan::vec2(width, height), gui::with_style_alpha(tone::border), round, 0, 1.f);
    gui::push_id(id);
    if (chosen >= 0 && chosen < count) {
      // the chosen part's fill, sliding over from the one before
      fan::vec2 a = at + fan::vec2(part * slide_to(ImGui::GetID("##slide"), (f32_t)chosen), 0.f);
      list->AddRectFilled(a + 3.f, a + fan::vec2(part, height) - 3.f, gui::with_style_alpha(pack_color(accent_fill())), round - 3.f);
    }
    for (int i = 0; i < count; ++i) {
      bool usable = i != unusable;
      fan::vec2 a = at + fan::vec2(part * i, 0.f);
      fan::vec2 b = a + fan::vec2(part, height);
      gui::set_cursor_screen_pos(a);
      gui::push_id(i);
      if (gui::invisible_button("##part", fan::vec2(part, height)) && usable && i != chosen) {
        clicked = i;
      }
      gui::pop_id();
      bool hovered = gui::is_item_hovered();
      if (hovered) {
        if (!usable) {
          gui::set_tooltip(unusable_reason);
        }
        else if (tips) {
          gui::set_tooltip(tips[i]);
        }
      }
      fan::vec2 inset(3.f, 3.f);
      if (i != chosen && hovered && usable) {
        list->AddRectFilled(a + inset, b - inset, gui::with_style_alpha(tone::hover), round - 3.f);
      }
      std::string text = gui::fit_title(labels[i], part - 8.f);
      fan::vec2 size = gui::calc_text_size(text);
      list->AddText(a + (b - a) * 0.5f - size * 0.5f,
        gui::with_style_alpha(i == chosen ? 0xffffffffu : usable ? 0xffb0b0b0u : 0x60b0b0b0u), text.c_str());
    }
    gui::pop_id();
    gui::set_cursor_screen_pos(at);
    gui::dummy(fan::vec2(width, height));
    return clicked;
  }

} // namespace fan::graphics::gui

export namespace fan::graphics::gui::plot {

  bool begin_plot(str_view_t title, const fan::vec2& size = fan::vec2(-1, 0), flags_t flags = flags_none);

  void end_plot();

  void setup_axes(
    str_view_t x_label,
    str_view_t y_label,
    axis_flags_t x_flags = axis_flags_none,
    axis_flags_t y_flags = axis_flags_none
  );

  void setup_axis(axis_t axis, str_view_t label, axis_flags_t flags = axis_flags_none);

  void setup_axis_limits(axis_t axis, double v_min, double v_max, cond_t cond = cond_once);
  void setup_axes_limits(double x_min, double x_max, double y_min, double y_max, cond_t cond = cond_once);

  void setup_axis_format(axis_t idx, std::string_view format);

  void setup_axis_links(axis_t idx, double* min_lnk, double* max_lnk);

  void setup_axis_format(axis_t idx, formatter_t formatter, void* data);

  void setup_legend(location_t location, int flags = 0);
  void setup_finish();

  void plot_line(
    str_view_t label,
    const std::vector<f32_t>& values,
    double x_scale = 1.0,
    double x_start = 0.0,
    line_flags_t flags = line_flags_none
  );

  void plot_line(
    str_view_t label,
    const std::vector<f32_t>& xs,
    const std::vector<f32_t>& ys,
    line_flags_t flags = line_flags_none
  );

  void plot_line(
    str_view_t label,
    const f32_t* xs,
    const f32_t* ys,
    int count,
    line_flags_t flags = line_flags_none
  );

  void plot_scatter(
    str_view_t label,
    const std::vector<f32_t>& values,
    double x_scale = 1.0,
    double x_start = 0.0,
    scatter_flags_t flags = scatter_flags_none
  );

  void plot_scatter(
    str_view_t label,
    const std::vector<f32_t>& xs,
    const std::vector<f32_t>& ys,
    scatter_flags_t flags = scatter_flags_none
  );

  void plot_scatter(
    str_view_t label,
    const f32_t* xs,
    const f32_t* ys,
    int count,
    scatter_flags_t flags = scatter_flags_none
  );

  void plot_bars(
    str_view_t label,
    const std::vector<f32_t>& values,
    double bar_size = 0.67,
    double shift = 0,
    bars_flags_t flags = bars_flags_none
  );

  void plot_bars(
    str_view_t label,
    const std::vector<f32_t>& xs,
    const std::vector<f32_t>& ys,
    double bar_size,
    bars_flags_t flags = bars_flags_none
  );

  void plot_shaded(
    str_view_t label,
    const std::vector<f32_t>& xs,
    const std::vector<f32_t>& ys,
    double y_ref = 0.0,
    int flags = 0
  );

  void push_style_color(col_t idx, const fan::color& color);
  void pop_style_color(int count = 1);

  void push_style_var(int idx, f32_t val);
  void push_style_var(int idx, const fan::vec2& val);
  void pop_style_var(int count = 1);

  void set_next_line_style(const fan::color& col = fan::color(0, 0, 0, -1), f32_t weight = -1.0f);
  void set_next_fill_style(const fan::color& col = fan::color(0, 0, 0, -1), f32_t alpha_mod = -1.0f);

  void set_next_marker_style(
    marker_t marker = -1,
    f32_t size = -1.0f,
    const fan::color& fill = fan::color(0, 0, 0, -1),
    f32_t weight = -1.0f,
    const fan::color& outline = fan::color(0, 0, 0, -1)
  );

  fan::vec2 get_plot_pos();
  fan::vec2 get_plot_size();

  bool is_plot_hovered();
  bool is_axis_hovered(axis_t axis);

  fan::vec2 pixels_to_plot(const fan::vec2& pix, axis_t x_axis = plot_auto, axis_t y_axis = plot_auto);
  fan::vec2 plot_to_pixels(double x, double y, axis_t x_axis = plot_auto, axis_t y_axis = plot_auto);

  fan::vec2 get_plot_mouse_pos(axis_t x_axis = plot_auto, axis_t y_axis = plot_auto);

  void annotation(
    double x,
    double y,
    const fan::color& col,
    const fan::vec2& pix_offset,
    bool clamp,
    std::string_view text
  );

  void tag_x(double x, const fan::color& col, std::string_view text = {});

  void tag_y(double y, const fan::color& col, std::string_view text = {});

  void plot_text(std::string_view text, double x, double y, const fan::vec2& pix_offset = fan::vec2(0, 0), int flags = 0);

  void plot_dummy(str_view_t label_id, int flags = 0);

  fan::color next_colormap_color();
  fan::color get_last_item_color();

  void setup_axis_ticks(axis_t axis, const double* values, int n_ticks, const char* const labels[] = nullptr, bool keep_default = false);
  void setup_axis_ticks(axis_t axis, double v_min, double v_max, int n_ticks, const char* const labels[] = nullptr, bool keep_default = false);

  void push_plot_clip_rect(f32_t expand = 0);
  void pop_plot_clip_rect();

  // where the calls of any number type end up
  void detail_line(std::string_view label, const f64_t* xs, const f64_t* ys, int count, int flags);
  void detail_bars(std::string_view label, const f64_t* xs, const f64_t* ys, int count, f64_t wide, int flags);
  template <typename T>
  std::vector<f64_t> detail_doubles(const T* values, int count, int offset, int stride) {
    std::vector<f64_t> to(count);
    for (int i = 0; i < count; ++i) {
      to[i] = (f64_t)*(const T*)((const std::uint8_t*)values + (std::size_t)((offset + i) % count) * stride);
    }
    return to;
  }
  inline std::vector<f64_t> detail_counted(int count, f64_t scale, f64_t start) {
    std::vector<f64_t> to(count);
    for (int i = 0; i < count; ++i) {
      to[i] = start + scale * i;
    }
    return to;
  }

  template <typename T>
  void plot_bars(str_view_t label_id, const T* values, int count, double bar_size = 0.67, double shift = 0, bars_flags_t flags = 0, int offset = 0, int stride = sizeof(T)) {
    auto places = detail_counted(count, 1, shift), sizes = detail_doubles(values, count, offset, stride);
    bool sideways = flags & bars_flags_horizontal;
    detail_bars(fan::ct_string(label_id).c_str(), sideways ? sizes.data() : places.data(), sideways ? places.data() : sizes.data(), count, bar_size, flags);
  }

  template <typename T>
  void plot_bars(str_view_t label_id, const T* xs, const T* ys, int count, double bar_size, bars_flags_t flags = 0, int offset = 0, int stride = sizeof(T)) {
    detail_bars(fan::ct_string(label_id).c_str(), detail_doubles(xs, count, offset, stride).data(), detail_doubles(ys, count, offset, stride).data(), count, bar_size, flags);
  }

  template <typename T>
  void plot_line(str_view_t label_id, const T* values, int count, double xscale = 1, double xstart = 0, int flags = 0, int offset = 0, int stride = sizeof(T)) {
    detail_line(fan::ct_string(label_id).c_str(), detail_counted(count, xscale, xstart).data(), detail_doubles(values, count, offset, stride).data(), count, flags);
  }

  template <typename T>
  void plot_line(str_view_t label_id, const T* xs, const T* ys, int count, int flags = 0, int offset = 0, int stride = sizeof(T)) {
    detail_line(fan::ct_string(label_id).c_str(), detail_doubles(xs, count, offset, stride).data(), detail_doubles(ys, count, offset, stride).data(), count, flags);
  }

} // namespace fan::graphics::gui::plot

#if defined (FAN_AUDIO)
export namespace fan::graphics::gui {

  /// <summary>
  /// Draws the specified button, with its position influenced by other GUI elements.
  /// Plays default hover and click audio piece if none specified.
  /// </summary>
  /// <param name="label">Name of the button. Draws the given label next to the button. The label is hideable using "##hidden_label".</param>
  /// <param name="piece_hover">Audio piece that is played when hovering the button.</param>
  /// <param name="piece_click">Audio piece that is played when clicking and releasing the button.</param>
  /// <param name="size">Size of the button (defaults to automatic).</param>
  /// <returns></returns>
  bool audio_button(
    str_view_t label,
    fan::audio::piece_t piece_hover = fan::audio::piece_invalid,
    fan::audio::piece_t piece_click = fan::audio::piece_invalid,
    const fan::vec2& size = fan::vec2(0, 0)
  );
} // namespace fan::graphics::gui
#endif

export namespace fan::graphics::gui::gizmo {

  struct operation {
    enum {
      translate = ImGuizmo::TRANSLATE,
      rotate = ImGuizmo::ROTATE,
      scale = ImGuizmo::SCALE,
      bounds = ImGuizmo::BOUNDS
    };
  };

  struct mode {
    enum {
      local = ImGuizmo::LOCAL,
      world = ImGuizmo::WORLD
    };
  };

  struct transform_mode {
    enum {
      translate,
      rotate,
      scale,
      count
    };
  };

  inline constexpr const char* transform_mode_names[] = {
    "translate",
    "rotate",
    "scale"
  };

  constexpr int operation_from_transform_mode(int mode_index) {
    switch (mode_index) {
      case transform_mode::rotate: return operation::rotate;
      case transform_mode::scale: return operation::scale;
      default: return operation::translate;
    }
  }

  void begin_frame();
  void set_orthographic(bool ortho);
  void set_drawlist();
  void set_drawlist(gui::draw_list_t* draw_list);

  void set_rect(const fan::vec2& pos, const fan::vec2& size);

  bool manipulate(
    const fan::mat4& view,
    const fan::mat4& projection,
    int op,
    int m,
    fan::mat4& transform,
    fan::mat4* delta = nullptr,
    const fan::mat4* snap = nullptr,
    const fan::mat4* bounds = nullptr,
    const fan::mat4* bounds_snap = nullptr
  );

  bool is_using();
  bool is_over();
  bool is_using_any();

  void draw_grid(
    const fan::mat4& view,
    const fan::mat4& projection,
    const fan::mat4& matrix,
    float size
  );

} // namespace fan::graphics::gui::gizmo

export namespace fan::graphics::gui::slot {

  void background(
    gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t rounding
  );

  void border(
    gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t rounding,
    f32_t thickness
  );

  void selected_border(
    gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t thickness,
    f32_t expand = 3.0f
  );

  void icon(
    const fan::graphics::image_t& img,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::vec2& padding
  );

  void stack_count(
    std::uint32_t count,
    const fan::vec2& p_min,
    const fan::vec2& p_max
  );

  void tooltip(std::string_view text, bool show);

} // namespace fan::graphics::gui::slot

#endif

#endif

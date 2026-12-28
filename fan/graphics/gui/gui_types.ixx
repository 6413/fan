module;

export module fan.graphics.gui.types;

#if defined(FAN_GUI)
import fan.graphics.gui.core;
#endif

import std;
import fan.types.vector;
import fan.types.compile_time_string;

#if defined(FAN_GUI)
export namespace fan::graphics::gui {
  // the core's own names
  using enum core::dock_node_flags_private_e;
  using enum core::dock_node_flags_e;
  using enum core::window_flags_e;
  using enum core::child_flags_e;
  using enum core::tab_item_flags_e;
  using enum core::focused_flags_e;
  using enum core::hovered_flags_e;
  using enum core::hovered_flags_private_e;
  using enum core::selectable_flags_e;
  using enum core::table_flags_e;
  using enum core::table_row_flags_e;
  using enum core::table_column_flags_e;
  using enum core::slider_flags_e;
  using enum core::input_text_flags_e;
  using enum core::input_flags_e;
  using enum core::input_flags_private_e;
  using enum core::color_edit_flags_e;
  using enum core::cond_e;
  using enum core::col_e;
  using enum core::mouse_button_e;
  using enum core::mouse_cursor_e;
  using enum core::style_var_e;
  using enum core::tree_node_flags_e;
  using enum core::config_flags_e;
  using enum core::item_flags_e;
  using enum core::dir_t;
  using core::context_t, core::data_type_t, core::dir_t, core::draw_data_t, core::draw_list_t, core::font_t, core::id_t,
    core::io_t, core::item_flags_t, core::key_t, core::list_clipper_t, core::payload_t, core::storage_t,
    core::style_t, core::texture_id_t, fan::vec4, core::viewport_t;

  struct topmost_window_data_t {
    std::vector<std::string> windows;

    void register_window(std::string_view name);
    void unregister_window(std::string_view name);
  };

  constexpr auto window_flags_overlay = 
    gui::window_flags_topmost |
    gui::window_flags_no_title_bar |
    gui::window_flags_no_resize |
    gui::window_flags_no_move |
    gui::window_flags_no_saved_settings 
  ;
  inline constexpr auto tree_node_flags_allow_item_overlap = tree_node_flags_allow_overlap;
  inline constexpr auto tree_node_flags_span_text_width = tree_node_flags_span_label_width;

  using rect_t = fan::rect_t;
  using vec4_t = fan::vec4;
  using window_data_t = core::window_t;
  using input_text_callback_t = core::input_text_callback;
  using table_column_flags_t = int;
  using slider_flags_t = int;
  using input_text_flags_t = int;
  using input_flags_t = int;
  using color_edit_flags_t = std::uint64_t;
  using cond_t = int;
  using col_t = int;
  using cursor_t = int;
  using tree_node_flags_t = int;
  using dock_flag_t = int;
  using window_flags_t = std::uint64_t;
  using child_window_flags_t = int;
  using tab_item_flags_t = int;
  using hovered_flag_t = int;
  using selectable_flag_t = int;
  using table_data_t = core::table_t;
  using table_flags_t = int;
  using table_row_flags_t = int;
  using style_var_t = int;
  using class_t = core::window_class_t;
  using wcharacter_t = core::code_t;

  using u32_t = std::uint32_t;

  struct InputTextCallback_UserData {
    std::string* Str;
    core::input_text_callback  ChainCallback;
    void* ChainCallbackUserData;
  };

  template <typename T>
  struct ret_t {
    T& val;
    bool changed;
    operator T&() {
      return val;
    }
    explicit operator bool() {
      return changed;
    }
  };  
  struct viewport_rect_t {
    fan::vec2 position;
    fan::vec2 size;
  };
} // fan::graphics::gui

export namespace fan::graphics::gui::plot {
  using flags_t = int;
  using line_flags_t = int;
  using axis_flags_t = int;
  using scatter_flags_t = int;
  using bars_flags_t = int;
  using item_flags_t = int;
  using cond_t = int;
  using col_t = int;
  using marker_t = int;
  using location_t = int;
  using axis_t = int;
  using formatter_t = int(*)(double value, char* text, int size, void* data);   // writes the number shown at an axis
  struct point_t { double x = 0, y = 0; };
  inline constexpr int plot_auto = -1;

  enum flags_e{
    flags_none = 0,
    flags_no_title = 1,
    flags_no_legend = 2,
    flags_no_mouse_text = 4,
    flags_no_inputs = 8,
    flags_no_menus = 16,
    flags_no_box_select = 32,
    flags_no_frame = 64,
    flags_equal = 128,
    flags_crosshairs = 256,
    flags_canvas_only = 55
  };
  enum axis_flags_e {
    axis_flags_none = 0,
    axis_flags_no_label = 1,
    axis_flags_no_grid_lines = 2,
    axis_flags_no_tick_marks = 4,
    axis_flags_no_tick_labels = 8,
    axis_flags_no_initial_fit = 16,
    axis_flags_no_menus = 32,
    axis_flags_no_side_switch = 64,
    axis_flags_no_highlight = 128,
    axis_flags_opposite = 256,
    axis_flags_foreground = 512,
    axis_flags_invert = 1024,
    axis_flags_auto_fit = 2048,
    axis_flags_range_fit = 4096,
    axis_flags_pan_stretch = 8192,
    axis_flags_lock_min = 16384,
    axis_flags_lock_max = 32768,
    axis_flags_lock = 49152,
    axis_flags_no_decorations = 15,
    axis_flags_aux_default = 258
  };
  enum line_flags_e {
    line_flags_none = 0,
    line_flags_segments = 1024,
    line_flags_loop = 2048,
    line_flags_skip_nan = 4096,
    line_flags_no_clip = 8192,
    line_flags_shaded = 16384
  };
  enum scatter_flags_e {
    scatter_flags_none = 0,
    scatter_flags_no_clip = 1024
  };
  enum bar_flags_e {
    bars_flags_none = 0,
    bars_flags_horizontal = 1024
  };
  enum item_flags_e {
    item_flags_none = 0,
    item_flags_no_legend = 1,
    item_flags_no_fit = 2
  };
  enum cond_e {
    cond_none = 0,
    cond_always = 1,
    cond_once = 2
  };
  enum col_e {
    col_line = 0,
    col_fill = 1,
    col_marker_outline = 2,
    col_marker_fill = 3,
    col_error_bar = 4,
    col_frame_bg = 5,
    col_plot_bg = 6,
    col_plot_border = 7,
    col_legend_bg = 8,
    col_legend_border = 9,
    col_legend_text = 10,
    col_title_text = 11,
    col_inlay_text = 12,
    col_axis_text = 13,
    col_axis_grid = 14,
    col_axis_tick = 15,
    col_axis_bg = 16,
    col_axis_bg_hovered = 17,
    col_axis_bg_active = 18,
    col_selection = 19,
    col_crosshairs = 20
  };
  enum marker_e {
    marker_none = -1,
    marker_circle = 0,
    marker_square = 1,
    marker_diamond = 2,
    marker_up = 3,
    marker_down = 4,
    marker_left = 5,
    marker_right = 6,
    marker_cross = 7,
    marker_plus = 8,
    marker_asterisk = 9
  };
  enum location_e {
    location_center = 0,
    location_north = 1,
    location_south = 2,
    location_west = 4,
    location_east = 8,
    location_north_west = 5,
    location_north_east = 9,
    location_south_west = 6,
    location_south_east = 10
  };
  enum axis_e {
    axis_x1 = 0,
    axis_x2 = 1,
    axis_x3 = 2,
    axis_y1 = 3,
    axis_y2 = 4,
    axis_y3 = 5
  };
  enum style_var_e {
    // item styling variables
    style_var_line_weight = 0,         // float,  plot item line weight in pixels
    style_var_marker = 1,                  // int,    marker specification
    style_var_marker_size = 2,         // float,  marker size in pixels (roughly the marker's "radius")
    style_var_marker_weight = 3,     // float,  plot outline weight of markers in pixels
    style_var_fill_alpha = 4,           // float,  alpha modifier applied to all plot item fills
    style_var_error_bar_size = 5,    // float,  error bar whisker width in pixels
    style_var_error_bar_weight = 6,// float,  error bar whisker weight in pixels
    style_var_digital_bit_height = 7, // float,  digital channels bit height (at 1) in pixels
    style_var_digital_bit_gap = 8,  // float,  digital channels bit padding gap in pixels
    // plot styling variables
    style_var_plot_border_size = 9,     // float,  thickness of border around plot area
    style_var_minor_alpha = 10,         // float,  alpha multiplier applied to minor axis grid lines
    style_var_major_tick_len = 11,       // vec2, major tick lengths for X and Y axes
    style_var_minor_tick_len = 12,       // vec2, minor tick lengths for X and Y axes
    style_var_major_tick_size = 13,      // vec2, line thickness of major ticks
    style_var_minor_tick_size = 14,      // vec2, line thickness of minor ticks
    style_var_major_grid_size = 15,      // vec2, line thickness of major grid lines
    style_var_minor_grid_size = 16,      // vec2, line thickness of minor grid lines
    style_var_plot_padding = 17,        // vec2, padding between widget frame and plot area, labels, or outside legends (i.e. main padding)
    style_var_label_padding = 18,       // vec2, padding between axes labels, tick labels, and plot edge
    style_var_legend_padding = 19,      // vec2, legend padding from plot edges
    style_var_legend_inner_padding = 20, // vec2, legend inner padding from legend edges
    style_var_legend_spacing = 21,      // vec2, spacing between legend entries
    style_var_mouse_pos_padding = 22,    // vec2, padding between plot edge and interior info text
    style_var_annotation_padding = 23,  // vec2, text padding around annotation labels
    style_var_fit_padding = 24,         // vec2, additional fit padding as a percentage of the fit extents (e.g. vec2(0.1f,0.1f) adds 10% to the fit extents of X and Y)
    style_var_plot_default_size = 25,    // vec2, default size used when vec2(0,0) is passed to BeginPlot
    style_var_plot_min_size = 26,        // vec2, minimum size plot frame can be when shrunk
    style_var_count = 27
  };
} // namespace plot

#endif
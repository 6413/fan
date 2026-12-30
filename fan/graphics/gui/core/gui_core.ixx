// fan's gui core: windows, widgets, tables and docking as calls that are made each frame. The program uses it through
// gui:: (gui_base.ixx); the names here are the ones ImGui made common, so code written for it reads the same.
//   gui_core.cpp     frame, input, items, layout, settings file
//   gui_windows.cpp  windows, popups, scrolling, keyboard
//   gui_widgets.cpp  buttons, sliders, lists, menus, text     gui_color.cpp  colours
//   gui_edit.cpp     text fields                              gui_table.cpp  tables and columns
//   gui_tabs.cpp     tabs                                     gui_dock.cpp   docking
//   gui_draw.cpp     shapes and letters, drawn by gui_vulkan.cpp, in the browser by gui_wgpu.cpp
//   gui_glfw.cpp     input from the window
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
#ifndef GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>
#if defined(FAN_GUI_WGPU)
#include <webgpu/webgpu.h>
#endif

// printf's checks of the arguments
#if defined(__clang__) || defined(__GNUC__)
#define FAN_GUI_FMTARGS(f) __attribute__((format(printf, f, f + 1)))
#define FAN_GUI_FMTLIST(f) __attribute__((format(printf, f, 0)))
#else
#define FAN_GUI_FMTARGS(f)
#define FAN_GUI_FMTLIST(f)
#endif

export module fan.graphics.gui.core;

import std;
import fan.types;
export import fan.types.vector;
export import fan.types.color;
import fan.types.compile_time_string;

export namespace fan::graphics::gui::core {

  typedef unsigned int id_t;
  typedef unsigned int code32_t;
  typedef code32_t code_t;
  typedef std::uint64_t texture_id_t;
  inline constexpr texture_id_t texture_id_invalid = 0;
  inline constexpr code_t unicode_codepoint_invalid = 0xFFFD, unicode_codepoint_max = 0x10FFFF;

  inline constexpr int col32_r_shift = 0, col32_g_shift = 8, col32_b_shift = 16, col32_a_shift = 24;
  inline constexpr std::uint32_t col32_a_mask = 0xFF000000;
  constexpr std::uint32_t col32(int r, int g, int b, int a) {
    return ((std::uint32_t)a << 24) | ((std::uint32_t)b << 16) | ((std::uint32_t)g << 8) | (std::uint32_t)r;
  }
  inline constexpr std::uint32_t col32_white = 0xFFFFFFFF, col32_black = 0xFF000000, col32_black_trans = 0;
  inline constexpr float pi = 3.14159265358979323846f;
  template <typename T, int N>
  constexpr int arraysize(const T (&)[N]) {
    return N;
  }

  //======================================================= names
  // The names of the options, keys and colours.

  typedef int col_t;
  typedef int cond_t;
  typedef int data_type_t;
  typedef int mouse_button_t;
  typedef int mouse_cursor_t;
  typedef int style_var_t;
  typedef int backend_flags_t;
  typedef int button_flags_t;
  typedef int child_flags_t;
  typedef int color_edit_flags_t;
  typedef int config_flags_t;
  typedef int combo_flags_t;
  typedef int dock_node_flags_t;
  typedef int drag_drop_flags_t;
  typedef int focused_flags_t;
  typedef int hovered_flags_t;
  typedef int input_flags_t;
  typedef int input_text_flags_t;
  typedef int item_flags_t;
  typedef int key_chord_t;
  typedef int popup_flags_t;
  typedef int selectable_flags_t;
  typedef int slider_flags_t;
  typedef int tab_bar_flags_t;
  typedef int tab_item_flags_t;
  typedef int table_flags_t;
  typedef int table_column_flags_t;
  typedef int table_row_flags_t;
  typedef int tree_node_flags_t;
  typedef int viewport_flags_t;
  typedef int window_flags_t;
  enum dir_t : int;
  enum key_t : int;
  enum mouse_source_t : int;
  typedef int focus_request_flags_t;
  typedef int item_status_flags_t;
  typedef int nav_render_cursor_flags_t;
  typedef int separator_flags_t;
  enum window_flags_e : std::uint64_t {
    window_flags_none = 0,
    window_flags_no_title_bar = 1 << 0,
    window_flags_no_resize = 1 << 1,
    window_flags_no_move = 1 << 2,
    window_flags_no_scrollbar = 1 << 3,
    window_flags_no_scroll_with_mouse = 1 << 4,
    window_flags_no_collapse = 1 << 5,
    window_flags_always_auto_resize = 1 << 6,
    window_flags_no_background = 1 << 7,
    window_flags_no_saved_settings = 1 << 8,
    window_flags_no_mouse_inputs = 1 << 9,
    window_flags_menu_bar = 1 << 10,
    window_flags_horizontal_scrollbar = 1 << 11,
    window_flags_no_focus_on_appearing = 1 << 12,
    window_flags_no_bring_to_front_on_focus = 1 << 13,
    window_flags_always_vertical_scrollbar = 1 << 14,
    window_flags_always_horizontal_scrollbar = 1 << 15,
    window_flags_no_nav_inputs = 1 << 16,
    window_flags_no_nav_focus = 1 << 17,
    window_flags_unsaved_document = 1 << 18,
    window_flags_no_docking = 1 << 19,
    window_flags_no_nav = window_flags_no_nav_inputs | window_flags_no_nav_focus,
    window_flags_no_decoration =
      window_flags_no_title_bar | window_flags_no_resize | window_flags_no_scrollbar | window_flags_no_collapse,
    window_flags_no_inputs = window_flags_no_mouse_inputs | window_flags_no_nav_inputs | window_flags_no_nav_focus,
    window_flags_child_window = 1 << 24,
    window_flags_tooltip = 1 << 25,
    window_flags_popup = 1 << 26,
    window_flags_modal = 1 << 27,
    window_flags_child_menu = 1 << 28,
    window_flags_dock_node_host = 1 << 29,
    // fan's own, see gui::begin and color_edit4
    window_flags_override_input = 1ULL << 31,
    window_flags_topmost = 1ULL << 32,
  };
  enum child_flags_e {
    child_flags_none = 0,
    child_flags_borders = 1 << 0,
    child_flags_always_use_window_padding = 1 << 1,
    child_flags_resize_x = 1 << 2,
    child_flags_resize_y = 1 << 3,
    child_flags_auto_resize_x = 1 << 4,
    child_flags_auto_resize_y = 1 << 5,
    child_flags_always_auto_resize = 1 << 6,
    child_flags_frame_style = 1 << 7,
  };
  enum item_flags_e {
    item_flags_none = 0,
    item_flags_no_tab_stop = 1 << 0,
    item_flags_no_nav = 1 << 1,
    item_flags_no_nav_default_focus = 1 << 2,
    item_flags_button_repeat = 1 << 3,
    item_flags_auto_close_popups = 1 << 4,
    item_flags_allow_duplicate_id = 1 << 5,
  };
  enum input_text_flags_e {
    input_text_flags_none = 0,
    input_text_flags_chars_decimal = 1 << 0,
    input_text_flags_chars_hexadecimal = 1 << 1,
    input_text_flags_chars_scientific = 1 << 2,
    input_text_flags_chars_uppercase = 1 << 3,
    input_text_flags_chars_no_blank = 1 << 4,
    input_text_flags_allow_tab_input = 1 << 5,
    input_text_flags_enter_returns_true = 1 << 6,
    input_text_flags_escape_clears_all = 1 << 7,
    input_text_flags_ctrl_enter_for_new_line = 1 << 8,
    input_text_flags_read_only = 1 << 9,
    input_text_flags_password = 1 << 10,
    input_text_flags_always_overwrite = 1 << 11,
    input_text_flags_auto_select_all = 1 << 12,
    input_text_flags_parse_empty_ref_val = 1 << 13,
    input_text_flags_display_empty_ref_val = 1 << 14,
    input_text_flags_no_horizontal_scroll = 1 << 15,
    input_text_flags_no_undo_redo = 1 << 16,
    input_text_flags_elide_left = 1 << 17,
    input_text_flags_callback_completion = 1 << 18,
    input_text_flags_callback_history = 1 << 19,
    input_text_flags_callback_always = 1 << 20,
    input_text_flags_callback_char_filter = 1 << 21,
    input_text_flags_callback_resize = 1 << 22,
    input_text_flags_callback_edit = 1 << 23,
    input_text_flags_caret_at_end = 1 << 24, // set_keyboard_focus_here goes on after the text that is there
  };
  enum tree_node_flags_e {
    tree_node_flags_none = 0,
    tree_node_flags_selected = 1 << 0,
    tree_node_flags_framed = 1 << 1,
    tree_node_flags_allow_overlap = 1 << 2,
    tree_node_flags_no_tree_push_on_open = 1 << 3,
    tree_node_flags_no_auto_open_on_log = 1 << 4,
    tree_node_flags_default_open = 1 << 5,
    tree_node_flags_open_on_double_click = 1 << 6,
    tree_node_flags_open_on_arrow = 1 << 7,
    tree_node_flags_leaf = 1 << 8,
    tree_node_flags_bullet = 1 << 9,
    tree_node_flags_frame_padding = 1 << 10,
    tree_node_flags_span_avail_width = 1 << 11,
    tree_node_flags_span_full_width = 1 << 12,
    tree_node_flags_span_label_width = 1 << 13,
    tree_node_flags_span_all_columns = 1 << 14,
    tree_node_flags_label_span_all_columns = 1 << 15,
    tree_node_flags_collapsing_header =
      tree_node_flags_framed | tree_node_flags_no_tree_push_on_open | tree_node_flags_no_auto_open_on_log,
  };
  enum popup_flags_e {
    popup_flags_none = 0,
    popup_flags_mouse_button_right = 1,
    popup_flags_no_reopen = 1 << 5,
    popup_flags_no_open_over_existing_popup = 1 << 7,
    popup_flags_any_popup_id = 1 << 10,
    popup_flags_any_popup_level = 1 << 11,
  };
  enum selectable_flags_e {
    selectable_flags_none = 0,
    selectable_flags_no_auto_close_popups = 1 << 0,
    selectable_flags_span_all_columns = 1 << 1,
    selectable_flags_allow_double_click = 1 << 2,
    selectable_flags_disabled = 1 << 3,
    selectable_flags_allow_overlap = 1 << 4,
    selectable_flags_highlight = 1 << 5,
  };
  enum combo_flags_e {
    combo_flags_none = 0,
    combo_flags_popup_align_left = 1 << 0,
    combo_flags_height_small = 1 << 1,
    combo_flags_height_regular = 1 << 2,
    combo_flags_height_large = 1 << 3,
    combo_flags_height_largest = 1 << 4,
    combo_flags_no_arrow_button = 1 << 5,
    combo_flags_no_preview = 1 << 6,
    combo_flags_width_fit_preview = 1 << 7,
    combo_flags_height_mask =
      combo_flags_height_small | combo_flags_height_regular | combo_flags_height_large | combo_flags_height_largest,
  };
  enum tab_bar_flags_e {
    tab_bar_flags_none = 0,
    tab_bar_flags_reorderable = 1 << 0,
    tab_bar_flags_auto_select_new_tabs = 1 << 1,
    tab_bar_flags_tab_list_popup_button = 1 << 2,
    tab_bar_flags_no_close_with_middle_mouse_button = 1 << 3,
    tab_bar_flags_no_tab_list_scrolling_buttons = 1 << 4,
    tab_bar_flags_no_tooltip = 1 << 5,
    tab_bar_flags_draw_selected_overline = 1 << 6,
    tab_bar_flags_fitting_policy_resize_down = 1 << 7,
    tab_bar_flags_fitting_policy_scroll = 1 << 8,
    tab_bar_flags_fitting_policy_mask = tab_bar_flags_fitting_policy_resize_down | tab_bar_flags_fitting_policy_scroll,
    tab_bar_flags_fitting_policy_default_e = tab_bar_flags_fitting_policy_resize_down,
  };
  enum tab_item_flags_e {
    tab_item_flags_none = 0,
    tab_item_flags_unsaved_document = 1 << 0,
    tab_item_flags_set_selected = 1 << 1,
    tab_item_flags_no_close_with_middle_button = 1 << 2,
    tab_item_flags_no_push_id = 1 << 3,
    tab_item_flags_no_tooltip = 1 << 4,
    tab_item_flags_no_reorder = 1 << 5,
    tab_item_flags_leading = 1 << 6,
    tab_item_flags_trailing = 1 << 7,
    tab_item_flags_no_assumed_closure = 1 << 8,
  };
  enum focused_flags_e {
    focused_flags_none = 0,
    focused_flags_child_windows = 1 << 0,
    focused_flags_root_window = 1 << 1,
    focused_flags_any_window = 1 << 2,
    focused_flags_no_popup_hierarchy = 1 << 3,
    focused_flags_dock_hierarchy = 1 << 4,
    focused_flags_root_and_child_windows = focused_flags_root_window | focused_flags_child_windows,
  };
  enum hovered_flags_e {
    hovered_flags_none = 0,
    hovered_flags_child_windows = 1 << 0,
    hovered_flags_root_window = 1 << 1,
    hovered_flags_any_window = 1 << 2,
    hovered_flags_no_popup_hierarchy = 1 << 3,
    hovered_flags_dock_hierarchy = 1 << 4,
    hovered_flags_allow_when_blocked_by_popup = 1 << 5,
    hovered_flags_allow_when_blocked_by_active_item = 1 << 7,
    hovered_flags_allow_when_overlapped_by_item = 1 << 8,
    hovered_flags_allow_when_overlapped_by_window = 1 << 9,
    hovered_flags_allow_when_disabled = 1 << 10,
    hovered_flags_no_nav_override = 1 << 11,
    hovered_flags_allow_when_overlapped =
      hovered_flags_allow_when_overlapped_by_item | hovered_flags_allow_when_overlapped_by_window,
    hovered_flags_rect_only = hovered_flags_allow_when_blocked_by_popup | hovered_flags_allow_when_blocked_by_active_item |
                              hovered_flags_allow_when_overlapped,
    hovered_flags_for_tooltip = 1 << 12,
    hovered_flags_stationary = 1 << 13,
    hovered_flags_delay_none = 1 << 14,
    hovered_flags_delay_short = 1 << 15,
    hovered_flags_delay_normal = 1 << 16,
    hovered_flags_no_shared_delay = 1 << 17,
  };
  enum dock_node_flags_e {
    dock_node_flags_none = 0,
    dock_node_flags_keep_alive_only = 1 << 0,
    dock_node_flags_no_docking_over_cenrtal_node = 1 << 2,
    dock_node_flags_passthru_central_node = 1 << 3,
    dock_node_flags_no_docking_split = 1 << 4,
    dock_node_flags_no_resize = 1 << 5,
    dock_node_flags_auto_hide_tab_bar = 1 << 6,
    dock_node_flags_no_undocking = 1 << 7,
  };
  enum drag_drop_flags_e {
    drag_drop_flags_none = 0,
    drag_drop_flags_source_no_preview_tooltip = 1 << 0,
    drag_drop_flags_source_no_disable_hover = 1 << 1,
    drag_drop_flags_source_no_hold_to_open_others = 1 << 2,
    drag_drop_flags_source_allow_null_id = 1 << 3,
    drag_drop_flags_source_extern = 1 << 4,
    drag_drop_flags_payload_auto_expire = 1 << 5,
    drag_drop_flags_accept_before_delivery = 1 << 10,
    drag_drop_flags_accept_no_draw_default_rect = 1 << 11,
    drag_drop_flags_accept_no_preview_tooltip = 1 << 12,
  };
  enum data_type_e {
    data_type_s8,
    data_type_u8,
    data_type_s16,
    data_type_u16,
    data_type_s32,
    data_type_u32,
    data_type_s64,
    data_type_u64,
    data_type_float,
    data_type_double,
    data_type_bool,
    data_type_string,
    data_type_count
  };
  enum dir_t : int { dir_none = -1, dir_left = 0, dir_right = 1, dir_up = 2, dir_down = 3, dir_count };
  enum sort_direction_t : std::uint8_t { sort_direction_none = 0, sort_direction_ascending = 1, sort_direction_descending = 2 };
  enum key_t : int {
    key_none = 0,
    key_named_key_begin = 512,
    key_tab = 512,
    key_left_arrow,
    key_right_arrow,
    key_up_arrow,
    key_down_arrow,
    key_page_up,
    key_page_down,
    key_home,
    key_end,
    key_insert,
    key_delete,
    key_backspace,
    key_space,
    key_enter,
    key_escape,
    key_left_ctrl,
    key_left_shift,
    key_left_alt,
    key_left_super,
    key_right_ctrl,
    key_right_shift,
    key_right_alt,
    key_right_super,
    key_menu,
    key_0,
    key_1,
    key_2,
    key_3,
    key_4,
    key_5,
    key_6,
    key_7,
    key_8,
    key_9,
    key_a,
    key_b,
    key_c,
    key_d,
    key_e,
    key_f,
    key_g,
    key_h,
    key_i,
    key_j,
    key_k,
    key_l,
    key_m,
    key_n,
    key_o,
    key_p,
    key_q,
    key_r,
    key_s,
    key_t_letter,
    key_u,
    key_v,
    key_w,
    key_x,
    key_y,
    key_z,
    key_f1,
    key_f2,
    key_f3,
    key_f4,
    key_f5,
    key_f6,
    key_f7,
    key_f8,
    key_f9,
    key_f10,
    key_f11,
    key_f12,
    key_f13,
    key_f14,
    key_f15,
    key_f16,
    key_f17,
    key_f18,
    key_f19,
    key_f20,
    key_f21,
    key_f22,
    key_f23,
    key_f24,
    key_apostrophe,
    key_comma,
    key_minus,
    key_period,
    key_slash,
    key_semicolon,
    key_equal,
    key_left_bracket,
    key_backslash,
    key_right_bracket,
    key_grave_accent,
    key_caps_lock,
    key_scroll_lock,
    key_num_lock,
    key_print_screen,
    key_pause,
    key_keypad0,
    key_keypad1,
    key_keypad2,
    key_keypad3,
    key_keypad4,
    key_keypad5,
    key_keypad6,
    key_keypad7,
    key_keypad8,
    key_keypad9,
    key_keypad_decimal,
    key_keypad_divide,
    key_keypad_multiply,
    key_keypad_subtract,
    key_keypad_add,
    key_keypad_enter,
    key_keypad_equal,
    key_app_back,
    key_app_forward,
    key_gamepad_start,
    key_gamepad_back,
    key_gamepad_face_left,
    key_gamepad_face_right,
    key_gamepad_face_up,
    key_gamepad_face_down,
    key_gamepad_dpad_left,
    key_gamepad_dpad_right,
    key_gamepad_dpad_up,
    key_gamepad_dpad_down,
    key_gamepad_l1,
    key_gamepad_r1,
    key_gamepad_l2,
    key_gamepad_r2,
    key_gamepad_l3,
    key_gamepad_r3,
    key_gamepad_l_stick_left,
    key_gamepad_l_stick_right,
    key_gamepad_l_stick_up,
    key_gamepad_l_stick_down,
    key_gamepad_r_stick_left,
    key_gamepad_r_stick_right,
    key_gamepad_r_stick_up,
    key_gamepad_r_stick_down,
    key_mouse_left,
    key_mouse_right,
    key_mouse_middle,
    key_mouse_x1,
    key_mouse_x2,
    key_mouse_wheel_x,
    key_mouse_wheel_y,
    key_reserved_for_mod_ctrl,
    key_reserved_for_mod_shift,
    key_reserved_for_mod_alt,
    key_reserved_for_mod_super,
    key_named_key_end,
    mod_none = 0,
    mod_ctrl = 1 << 12,
    mod_shift = 1 << 13,
    mod_alt = 1 << 14,
    mod_super = 1 << 15,
    mod_mask = 0xF000,
    key_named_key_count = key_named_key_end - key_named_key_begin,
  };
  enum input_flags_e {
    input_flags_none = 0,
    input_flags_repeat = 1 << 0,
    input_flags_route_active = 1 << 10,
    input_flags_route_focused = 1 << 11,
    input_flags_route_global = 1 << 12,
    input_flags_route_always = 1 << 13,
    input_flags_route_over_focused = 1 << 14,
    input_flags_route_over_active = 1 << 15,
    input_flags_route_unless_bg_focused = 1 << 16,
    input_flags_route_from_root_window = 1 << 17,
    input_flags_tooltip = 1 << 18,
  };
  enum config_flags_e {
    config_flags_none = 0,
    config_flags_nav_enable_keyboard = 1 << 0,
    config_flags_nav_enable_gamepad = 1 << 1,
    config_flags_no_mouse = 1 << 4,
    config_flags_no_mouse_cursor_change = 1 << 5,
    config_flags_no_keyboard = 1 << 6,
    config_flags_docking_enable = 1 << 7,
    config_flags_viewports_enable = 1 << 10,
  };
  enum backend_flags_e {
    backend_flags_none = 0,
    backend_flags_has_mouse_cursors = 1 << 1,
    backend_flags_has_set_mouse_pos = 1 << 2,
    backend_flags_renderer_has_vtx_offset = 1 << 3,
  };
  enum col_e {
    col_text,
    col_text_disabled,
    col_window_bg,
    col_child_bg,
    col_popup_bg,
    col_border,
    col_border_shadow,
    col_frame_bg,
    col_frame_bg_hovered,
    col_frame_bg_active,
    col_title_bg,
    col_title_bg_active,
    col_title_bg_collapsed,
    col_menu_bar_bg,
    col_scrollbar_bg,
    col_scrollbar_grab,
    col_scrollbar_grab_hovered,
    col_scrollbar_grab_active,
    col_check_mark,
    col_slider_grab,
    col_slider_grab_active,
    col_button,
    col_button_hovered,
    col_button_active,
    col_header,
    col_header_hovered,
    col_header_active,
    col_separator,
    col_separator_hovered,
    col_separator_active,
    col_resize_grip,
    col_resize_grip_hovered,
    col_resize_grip_active,
    col_tab_hovered,
    col_tab,
    col_tab_selected,
    col_tab_selected_overline,
    col_tab_dimmed,
    col_tab_dimmed_selected,
    col_tab_dimmed_selected_overline,
    col_docking_preview,
    col_docking_empty_bg,
    col_plot_lines,
    col_plot_lines_hovered,
    col_plot_histogram,
    col_plot_histogram_hovered,
    col_table_header_bg,
    col_table_border_strong,
    col_table_border_light,
    col_table_row_bg,
    col_table_row_bg_alt,
    col_text_link,
    col_text_selected_bg,
    col_drag_drop_target,
    col_nav_cursor,
    col_nav_windowing_highlight,
    col_nav_windowing_dim_bg,
    col_modal_window_dim_bg,
    col_count,
  };
  enum style_var_e {
    style_var_alpha,
    style_var_disabled_alpha,
    style_var_window_padding,
    style_var_window_rounding,
    style_var_window_border_size,
    style_var_window_min_size,
    style_var_window_title_align,
    style_var_child_rounding,
    style_var_child_border_size,
    style_var_popup_rounding,
    style_var_popup_border_size,
    style_var_frame_padding,
    style_var_frame_rounding,
    style_var_frame_border_size,
    style_var_item_spacing,
    style_var_item_inner_spacing,
    style_var_indent_spacing,
    style_var_cell_padding,
    style_var_scrollbar_size,
    style_var_scrollbar_rounding,
    style_var_grab_min_size,
    style_var_grab_rounding,
    style_var_tab_rounding,
    style_var_tab_border_size,
    style_var_tab_bar_border_size,
    style_var_tab_bar_overline_size,
    style_var_table_angled_headers_angle,
    style_var_table_angled_headers_text_align,
    style_var_button_text_align,
    style_var_selectable_text_align,
    style_var_separator_text_border_size,
    style_var_separator_text_align,
    style_var_separator_text_padding,
    style_var_docking_separator_size,
    style_var_count
  };
  enum button_flags_e {
    button_flags_none = 0,
    button_flags_mouse_button_left = 1 << 0,
    button_flags_mouse_button_right = 1 << 1,
    button_flags_mouse_button_middle = 1 << 2,
    button_flags_mouse_button_mask =
      button_flags_mouse_button_left | button_flags_mouse_button_right | button_flags_mouse_button_middle,
    button_flags_enable_nav = 1 << 3,
  };
  enum color_edit_flags_e : std::uint64_t {
    color_edit_flags_none = 0,
    color_edit_flags_no_alpha = 1 << 1,
    color_edit_flags_no_picker = 1 << 2,
    color_edit_flags_no_options = 1 << 3,
    color_edit_flags_no_small_preview = 1 << 4,
    color_edit_flags_no_inputs = 1 << 5,
    color_edit_flags_no_tooltip = 1 << 6,
    color_edit_flags_no_label = 1 << 7,
    color_edit_flags_no_side_preview = 1 << 8,
    color_edit_flags_no_drag_drop = 1 << 9,
    color_edit_flags_no_border = 1 << 10,
    color_edit_flags_alpha_bar = 1 << 16,
    color_edit_flags_alpha_preview = 1 << 17,
    color_edit_flags_alpha_preview_half = 1 << 18,
    color_edit_flags_hdr = 1 << 19,
    color_edit_flags_display_rgb = 1 << 20,
    color_edit_flags_display_hsv = 1 << 21,
    color_edit_flags_display_hex = 1 << 22,
    color_edit_flags_uint8 = 1 << 23,
    color_edit_flags_float = 1 << 24,
    color_edit_flags_picker_hue_bar = 1 << 25,
    color_edit_flags_picker_hue_wheel = 1 << 26,
    color_edit_flags_input_rgb = 1 << 27,
    color_edit_flags_input_hsv = 1 << 28,
    color_edit_flags_default_options =
      color_edit_flags_uint8 | color_edit_flags_display_rgb | color_edit_flags_input_rgb | color_edit_flags_picker_hue_bar,
    color_edit_flags_display_mask = color_edit_flags_display_rgb | color_edit_flags_display_hsv | color_edit_flags_display_hex,
    color_edit_flags_data_type_mask = color_edit_flags_uint8 | color_edit_flags_float,
    color_edit_flags_picker_mask = color_edit_flags_picker_hue_wheel | color_edit_flags_picker_hue_bar,
    color_edit_flags_input_mask = color_edit_flags_input_rgb | color_edit_flags_input_hsv,
    // fan's own, see gui::begin and color_edit4
    color_edit_flags_init_once = 1ULL << 32,
  };
  enum slider_flags_e {
    slider_flags_none = 0,
    slider_flags_logarithmic = 1 << 5,
    slider_flags_no_round_to_format = 1 << 6,
    slider_flags_no_input = 1 << 7,
    slider_flags_wrap_around = 1 << 8,
    slider_flags_clamp_on_input = 1 << 9,
    slider_flags_clamp_zero_range = 1 << 10,
    slider_flags_no_speed_tweaks = 1 << 11,
    slider_flags_always_clamp = slider_flags_clamp_on_input | slider_flags_clamp_zero_range,
  };
  enum mouse_button_e { mouse_button_left = 0, mouse_button_right = 1, mouse_button_middle = 2, mouse_button_count = 5 };
  enum mouse_cursor_e {
    mouse_cursor_none = -1,
    mouse_cursor_arrow = 0,
    mouse_cursor_text_input,
    mouse_cursor_resize_all,
    mouse_cursor_resize_ns,
    mouse_cursor_resize_ew,
    mouse_cursor_resize_nesw,
    mouse_cursor_resize_nwse,
    mouse_cursor_hand,
    mouse_cursor_not_allowed,
    mouse_cursor_count
  };
  enum mouse_source_t : int { mouse_source_mouse = 0, mouse_source_touch_screen, mouse_source_pen, mouse_source_count };
  enum cond_e {
    cond_none = 0,
    cond_always = 1 << 0,
    cond_once = 1 << 1,
    cond_first_use_ever = 1 << 2,
    cond_appearing = 1 << 3,
  };
  enum table_flags_e {
    table_flags_none = 0,
    table_flags_resizable = 1 << 0,
    table_flags_reorderable = 1 << 1,
    table_flags_hideable = 1 << 2,
    table_flags_sortable = 1 << 3,
    table_flags_no_saved_settings = 1 << 4,
    table_flags_context_menu_in_body = 1 << 5,
    table_flags_row_bg = 1 << 6,
    table_flags_borders_inner_h = 1 << 7,
    table_flags_borders_outer_h = 1 << 8,
    table_flags_borders_inner_v = 1 << 9,
    table_flags_borders_outer_v = 1 << 10,
    table_flags_borders_v = table_flags_borders_inner_v | table_flags_borders_outer_v,
    table_flags_borders_inner = table_flags_borders_inner_v | table_flags_borders_inner_h,
    table_flags_borders_outer = table_flags_borders_outer_v | table_flags_borders_outer_h,
    table_flags_borders = table_flags_borders_inner | table_flags_borders_outer,
    table_flags_no_borders_in_body = 1 << 11,
    table_flags_no_borders_in_body_until_resize = 1 << 12,
    table_flags_sizing_fixed_fit = 1 << 13,
    table_flags_sizing_fixed_same = 2 << 13,
    table_flags_sizing_stretch_prop = 3 << 13,
    table_flags_sizing_stretch_same = 4 << 13,
    table_flags_no_host_extend_x = 1 << 16,
    table_flags_no_host_extend_y = 1 << 17,
    table_flags_no_keep_columns_visible = 1 << 18,
    table_flags_precise_widths = 1 << 19,
    table_flags_no_clip = 1 << 20,
    table_flags_pad_outer_x = 1 << 21,
    table_flags_no_pad_outer_x = 1 << 22,
    table_flags_no_pad_inner_x = 1 << 23,
    table_flags_scroll_x = 1 << 24,
    table_flags_scroll_y = 1 << 25,
    table_flags_sort_multi = 1 << 26,
    table_flags_sort_tristate = 1 << 27,
    table_flags_highlight_hovered_column = 1 << 28,
    table_flags_sizing_mask = table_flags_sizing_fixed_fit | table_flags_sizing_fixed_same | table_flags_sizing_stretch_prop |
                              table_flags_sizing_stretch_same,
  };
  enum table_column_flags_e {
    table_column_flags_none = 0,
    table_column_flags_disabled = 1 << 0,
    table_column_flags_default_hide = 1 << 1,
    table_column_flags_default_sort = 1 << 2,
    table_column_flags_width_stretch = 1 << 3,
    table_column_flags_width_fixed = 1 << 4,
    table_column_flags_no_resize = 1 << 5,
    table_column_flags_no_reorder = 1 << 6,
    table_column_flags_no_hide = 1 << 7,
    table_column_flags_no_clip = 1 << 8,
    table_column_flags_no_sort = 1 << 9,
    table_column_flags_no_sort_ascending = 1 << 10,
    table_column_flags_no_sort_descending = 1 << 11,
    table_column_flags_no_header_label = 1 << 12,
    table_column_flags_no_header_width = 1 << 13,
    table_column_flags_prefer_sort_ascending = 1 << 14,
    table_column_flags_prefer_sort_descending = 1 << 15,
    table_column_flags_indent_enable = 1 << 16,
    table_column_flags_indent_disable = 1 << 17,
    table_column_flags_angled_header = 1 << 18,
    table_column_flags_width_mask = table_column_flags_width_stretch | table_column_flags_width_fixed,
    table_column_flags_indent_mask = table_column_flags_indent_enable | table_column_flags_indent_disable,
    table_column_flags_no_direct_resize_e = 1 << 30,
  };
  enum table_row_flags_e {
    table_row_flags_none = 0,
    table_row_flags_headers = 1 << 0,
  };
  enum viewport_flags_e {
    viewport_flags_none = 0,
    viewport_flags_is_platform_window = 1 << 0,
  };
  enum item_flags_private_e {
    item_flags_disabled = 1 << 10,
    item_flags_read_only = 1 << 11,
    item_flags_no_window_hoverable_check = 1 << 13,
    item_flags_allow_overlap = 1 << 14,
    item_flags_no_nav_disable_mouse_hover = 1 << 15,
    item_flags_no_mark_edited = 1 << 16,
    item_flags_inputable = 1 << 20,
    item_flags_default_e = item_flags_auto_close_popups,
  };
  enum item_status_flags_e {
    item_status_flags_none = 0,
    item_status_flags_hovered_rect = 1 << 0,
    item_status_flags_has_display_rect = 1 << 1,
    item_status_flags_edited = 1 << 2,
    item_status_flags_toggled_selection = 1 << 3,
    item_status_flags_toggled_open = 1 << 4,
    item_status_flags_has_deactivated = 1 << 5,
    item_status_flags_deactivated = 1 << 6,
    item_status_flags_hovered_window = 1 << 7,
    item_status_flags_visible = 1 << 8,
  };
  enum hovered_flags_private_e {

    hovered_flags_delay_mask =
      hovered_flags_delay_none | hovered_flags_delay_short | hovered_flags_delay_normal | hovered_flags_no_shared_delay,
    hovered_flags_allowed_mask_for_is_window_hovered =
      hovered_flags_child_windows | hovered_flags_root_window | hovered_flags_any_window | hovered_flags_no_popup_hierarchy |
      hovered_flags_dock_hierarchy | hovered_flags_allow_when_blocked_by_popup | hovered_flags_allow_when_blocked_by_active_item |
      hovered_flags_for_tooltip | hovered_flags_stationary,
    hovered_flags_allowed_mask_for_is_item_hovered =
      hovered_flags_allow_when_blocked_by_popup | hovered_flags_allow_when_blocked_by_active_item |
      hovered_flags_allow_when_overlapped | hovered_flags_allow_when_disabled | hovered_flags_no_nav_override |
      hovered_flags_for_tooltip | hovered_flags_stationary | hovered_flags_delay_mask,
  };
  enum input_text_flags_private_e {
    input_text_flags_multiline = 1 << 26,
    input_text_flags_merged_item = 1 << 27,
    input_text_flags_localize_decimal_point = 1 << 28,
  };
  enum button_flags_private_e {
    button_flags_pressed_on_click = 1 << 4,
    button_flags_pressed_on_click_release = 1 << 5,
    button_flags_pressed_on_click_release_anywhere = 1 << 6,
    button_flags_pressed_on_release = 1 << 7,
    button_flags_pressed_on_double_click = 1 << 8,
    button_flags_pressed_on_drag_drop_hold = 1 << 9,
    button_flags_flatten_children = 1 << 11,
    button_flags_allow_overlap = 1 << 12,
    button_flags_align_text_base_line = 1 << 15,
    button_flags_no_key_mods_allowed = 1 << 16,
    button_flags_no_holding_active_id = 1 << 17,
    button_flags_no_nav_focus = 1 << 18,
    button_flags_no_hovered_on_focus = 1 << 19,
    button_flags_no_set_key_owner = 1 << 20,
    button_flags_no_test_key_owner = 1 << 21,
    button_flags_pressed_on_mask = button_flags_pressed_on_click | button_flags_pressed_on_click_release |
                                   button_flags_pressed_on_click_release_anywhere | button_flags_pressed_on_release |
                                   button_flags_pressed_on_double_click | button_flags_pressed_on_drag_drop_hold,
    button_flags_pressed_on_default_e = button_flags_pressed_on_click_release,
  };
  enum combo_flags_private_e {
    combo_flags_custom_preview = 1 << 20,
  };
  enum slider_flags_private_e {
    slider_flags_vertical = 1 << 20,
    slider_flags_read_only = 1 << 21,
  };
  enum selectable_flags_private_e {
    selectable_flags_no_holding_active_id = 1 << 20,
    selectable_flags_select_on_nav = 1 << 21,
    selectable_flags_select_on_click = 1 << 22,
    selectable_flags_select_on_release = 1 << 23,
    selectable_flags_span_avail_width = 1 << 24,
    selectable_flags_set_nav_id_on_hover = 1 << 25,
    selectable_flags_no_pad_with_half_spacing = 1 << 26,
    selectable_flags_no_set_key_owner = 1 << 27,
  };
  enum tree_node_flags_private_e {
    tree_node_flags_clip_label_for_trailing_button = 1 << 28,
    tree_node_flags_upside_down_arrow = 1 << 29,
    tree_node_flags_open_on_mask = tree_node_flags_open_on_double_click | tree_node_flags_open_on_arrow,
  };
  enum separator_flags_e {
    separator_flags_none = 0,
    separator_flags_horizontal = 1 << 0,
    separator_flags_vertical = 1 << 1,
    separator_flags_span_all_columns = 1 << 2,
  };
  enum focus_request_flags_e {
    focus_request_flags_none = 0,
    focus_request_flags_restore_focused_child = 1 << 0,
    focus_request_flags_unless_below_modal = 1 << 1,
  };
  enum axis_t { axis_none = -1, axis_x = 0, axis_y = 1 };
  enum popup_position_policy_t {
    popup_position_policy_default,
    popup_position_policy_combo_box,
    popup_position_policy_tooltip,
  };
  enum input_source_t {
    input_source_none = 0,
    input_source_mouse,
    input_source_keyboard,
    input_source_gamepad,
    input_source_count
  };
  enum input_flags_private_e {
    input_flags_repeat_rate_default = 1 << 1,
    input_flags_repeat_rate_nav_move = 1 << 2,
    input_flags_repeat_rate_nav_tweak = 1 << 3,
    input_flags_repeat_until_release = 1 << 4,
    input_flags_repeat_until_key_mods_change = 1 << 5,
    input_flags_repeat_until_key_mods_change_from_none = 1 << 6,
    input_flags_repeat_until_other_key_press = 1 << 7,
    input_flags_repeat_rate_mask =
      input_flags_repeat_rate_default | input_flags_repeat_rate_nav_move | input_flags_repeat_rate_nav_tweak,
    input_flags_repeat_until_mask = input_flags_repeat_until_release | input_flags_repeat_until_key_mods_change |
                                    input_flags_repeat_until_key_mods_change_from_none | input_flags_repeat_until_other_key_press,
    input_flags_repeat_mask = input_flags_repeat | input_flags_repeat_rate_mask | input_flags_repeat_until_mask,
    input_flags_route_type_mask =
      input_flags_route_active | input_flags_route_focused | input_flags_route_global | input_flags_route_always,
    input_flags_route_options_mask = input_flags_route_over_focused | input_flags_route_over_active |
                                     input_flags_route_unless_bg_focused | input_flags_route_from_root_window,
    input_flags_supported_by_shortcut = input_flags_repeat_mask | input_flags_route_type_mask | input_flags_route_options_mask,
    input_flags_supported_by_set_next_item_shortcut =
      input_flags_repeat_mask | input_flags_route_type_mask | input_flags_route_options_mask | input_flags_tooltip,
  };
  enum nav_render_cursor_flags_e {
    nav_render_cursor_flags_none = 0,
    nav_render_cursor_flags_compact = 1 << 1,
    nav_render_cursor_flags_no_rounding = 1 << 3,
  };
  enum dock_node_flags_private_e {
    dock_space = 1 << 10,
    dock_central_node = 1 << 11,
    dock_no_tab_bar = 1 << 12,
    dock_hidden_tab_bar = 1 << 13,
    dock_no_window_menu_button = 1 << 14,
    dock_no_close_button = 1 << 15,
    dock_no_resize_x = 1 << 16,
    dock_no_resize_y = 1 << 17,
    dock_no_docking_split_other = 1 << 19,
    dock_no_docking_over_me = 1 << 20,
    dock_no_docking_over_other = 1 << 21,
    dock_no_docking_over_empty = 1 << 22,
    dock_no_docking = dock_no_docking_over_me | dock_no_docking_over_other | dock_no_docking_over_empty |
                      dock_node_flags_no_docking_split | dock_no_docking_split_other,
    dock_inherit_mask = ~0,
    dock_no_resize_mask = (int)dock_node_flags_no_resize | dock_no_resize_x | dock_no_resize_y,
    dock_transfer_mask = (int)dock_node_flags_no_docking_split | dock_no_resize_mask | (int)dock_node_flags_auto_hide_tab_bar |
                         dock_central_node | dock_no_tab_bar | dock_hidden_tab_bar | dock_no_window_menu_button |
                         dock_no_close_button,
    dock_saved_mask = dock_no_resize_mask | dock_space | dock_central_node | dock_no_tab_bar | dock_hidden_tab_bar |
                      dock_no_window_menu_button | dock_no_close_button,
  };
  enum tab_bar_flags_private_e {
    tab_bar_flags_dock_node = 1 << 20,
    tab_bar_flags_is_focused = 1 << 21,
    tab_bar_flags_save_settings = 1 << 22,
  };
  enum tab_item_flags_private_e {
    tab_item_flags_section_mask = tab_item_flags_leading | tab_item_flags_trailing,
    tab_item_flags_no_close_button = 1 << 20,
    tab_item_flags_button = 1 << 21,
    tab_item_flags_unsorted = 1 << 22,
  };

  struct context_t;
  struct window_t;
  struct table_t;
  struct tab_bar_t;
  struct dock_node_t;
  struct input_text_state_t;
  struct input_text_callback_data_t;
  struct viewport_t;
  struct font_t;
  struct font_atlas_t;
  struct draw_list_t;
  struct draw_data_t;
  struct draw_list_shared_data_t;
  typedef int draw_flags_t;
  typedef int draw_list_flags_t;
  struct draw_cmd_t;
  typedef int (*input_text_callback)(input_text_callback_data_t* data);
  typedef void* (*mem_alloc_func)(size_t size, void* user_data);
  typedef void (*mem_free_func)(void* memory, void* user_data);

  //------------------------------------------------------- numbers

  template <typename T>
  inline T min_of(T a, T b) {
    return a < b ? a : b;
  }
  template <typename T>
  inline T max_of(T a, T b) {
    return a >= b ? a : b;
  }
  template <typename T>
  inline T clamp_of(T v, T low, T high) {
    return v < low ? low : v > high ? high : v;
  }
  template <typename T>
  inline T lerp_of(T a, T b, float t) {
    return (T)(a + (b - a) * t);
  }
  inline float saturate(float f) { return f < 0.0f ? 0.0f : f > 1.0f ? 1.0f : f; }
  inline float trunc(float f) { return (float)(int)f; }
  inline float floor(float f) { return (float)((f >= 0 || (float)(int)f == f) ? (int)f : (int)f - 1); }
  inline float ceil(float x) { return ceilf(x); }
  inline float rsqrt(float x) { return 1.0f / sqrtf(x); }
  constexpr float trunc_(float v) { return (float)(int)v; }
  constexpr float round(float v) { return (float)(int)(v + 0.5f); }
  inline int f32_to_int8_sat(float v) { return (int)(saturate(v) * 255.0f + 0.5f); }

  // of each side by itself. The templates above would compare whole vectors
  inline fan::vec2 min_of(const fan::vec2& a, const fan::vec2& b) { return a.min(b); }
  inline fan::vec2 max_of(const fan::vec2& a, const fan::vec2& b) { return a.max(b); }
  inline fan::vec2 clamp_of(const fan::vec2& v, const fan::vec2& low, const fan::vec2& high) { return v.clamp(low, high); }
  inline fan::vec2 lerp_of(const fan::vec2& a, const fan::vec2& b, const fan::vec2& t) { return a + (b - a) * t; }
  inline fan::vec2 trunc(const fan::vec2& v) { return fan::vec2(trunc(v.x), trunc(v.y)); }
  inline fan::vec2 floor(const fan::vec2& v) { return v.floor(); }

  // text that ends with a 0: a literal or any string
  struct cstr_t {
    constexpr cstr_t(const char* s) : p(s) {}
    cstr_t(const std::string& s) : p(s.c_str()) {}
    constexpr cstr_t(std::string_view s) : p(s.data() ? s.data() : "") {}
    constexpr operator const char*() const { return p; }

    const char* p;
  };

  id_t hash_data(const void* data, size_t size, id_t seed = 0);
  id_t hash_str(const char* text, size_t size = 0, id_t seed = 0); // begins again at ###
  int text_char_from_utf8(unsigned int* out, const char* text, const char* end);
  const char* text_char_to_utf8(char out[5], unsigned int c);
  int text_count_utf8_bytes_from_char(unsigned int c);
  const char* text_find_previous_utf8_codepoint(const char* begin, const char* at);
  int format_string(char* buf, size_t size, const char* fmt, ...) FAN_GUI_FMTARGS(3);
  int format_string_v(char* buf, size_t size, const char* fmt, va_list args) FAN_GUI_FMTLIST(3);
  void copy_text(char* to, const char* from, size_t size);
  inline bool char_is_blank_a(char c) { return c == ' ' || c == '\t'; }
  inline bool char_is_blank_w(unsigned int c) { return c == ' ' || c == '\t' || c == 0x3000; }

  //------------------------------------------------------- memory

  void* mem_alloc(size_t size);
  void mem_free(void* p);

  inline void* allocate(size_t size) { return mem_alloc(size); }
  inline void release(void* p) { mem_free(p); }
  template <typename T, typename... A>
  T* new_(A&&... a) {
    return new (mem_alloc(sizeof(T))) T((A&&)a...);
  }
  template <typename T>
  void delete_(T* p) {
    if (p) {
      p->~T();
      mem_free(p);
    }
  }

  // a growing array that moves its elements as bytes
  template <typename T>
  struct vector_t {
    int size = 0, capacity = 0;
    T* data = NULL;
    typedef T value_type;
    typedef T* iterator;
    typedef const T* const_iterator;

    vector_t() {}
    vector_t(const vector_t& other) { operator=(other); }
    vector_t& operator=(const vector_t& other) {
      clear();
      resize(other.size);
      if (other.data) { memcpy((void*)data, other.data, (size_t)size * sizeof(T)); }
      return *this;
    }
    ~vector_t() {
      if (data) { release(data); }
    }
    void clear() {
      if (data) {
        size = capacity = 0;
        release(data);
        data = NULL;
      }
    }
    void clear_delete() {
      for (int i = 0; i < size; i++) { delete_(data[i]); }
      clear();
    }
    bool empty() const { return size == 0; }
    int size_in_bytes() const { return size * (int)sizeof(T); }
    T& operator[](int i) { return data[i]; }
    const T& operator[](int i) const { return data[i]; }
    T* begin() { return data; }
    const T* begin() const { return data; }
    T* end() { return data + size; }
    const T* end() const { return data + size; }
    T& front() { return data[0]; }
    T& back() { return data[size - 1]; }
    const T& back() const { return data[size - 1]; }
    void swap(vector_t& o) {
      std::swap(size, o.size);
      std::swap(capacity, o.capacity);
      std::swap(data, o.data);
    }
    int _grow_capacity(int n) const {
      const int c = capacity ? capacity + capacity / 2 : 8;
      return c > n ? c : n;
    }
    void resize(int n) {
      if (n > capacity) { reserve(_grow_capacity(n)); }
      size = n;
    }
    void resize(int n, const T& v) {
      if (n > capacity) { reserve(_grow_capacity(n)); }
      for (int i = size; i < n; i++) { memcpy((void*)&data[i], &v, sizeof(v)); }
      size = n;
    }
    void shrink(int n) { size = n; }
    void reserve(int n) {
      if (n <= capacity) { return; }
      T* d = (T*)allocate((size_t)n * sizeof(T));
      if (data) {
        memcpy((void*)d, data, (size_t)size * sizeof(T));
        release(data);
      }
      data = d;
      capacity = n;
    }
    void push_back(const T& v) {
      if (size == capacity) {
        T c = v;
        reserve(_grow_capacity(size + 1));
        memcpy((void*)&data[size], &c, sizeof(c));
      }
      else { memcpy((void*)&data[size], &v, sizeof(v)); }
      size++;
    }
    void pop_back() { size--; }
    void push_front(const T& v) { insert(data, v); }
    T* erase(const T* it) {
      const ptrdiff_t at = it - data;
      memmove((void*)(data + at), data + at + 1, ((size_t)size - (size_t)at - 1) * sizeof(T));
      size--;
      return data + at;
    }
    T* insert(const T* it, const T& v) {
      const ptrdiff_t at = it - data;
      T c = v;
      if (size == capacity) { reserve(_grow_capacity(size + 1)); }
      if (at < size) { memmove((void*)(data + at + 1), data + at, ((size_t)size - (size_t)at) * sizeof(T)); }
      memcpy((void*)&data[at], &c, sizeof(c));
      size++;
      return data + at;
    }
    bool contains(const T& v) const { return find_index(v) >= 0; }
    int find_index(const T& v) const {
      for (int i = 0; i < size; i++) {
        if (data[i] == v) { return i; }
      }
      return -1;
    }
    bool find_erase(const T& v) {
      const int i = find_index(v);
      if (i >= 0) { erase(data + i); }
      return i >= 0;
    }
    int index_from_ptr(const T* it) const { return (int)(it - data); }
  };

  // small values kept per id
  struct storage_t {
    struct pair_t {
      id_t key;
      union {
        int I;
        float F;
        void* P;
      };
    };
    vector_t<pair_t> data; // sorted by key

    pair_t* find(id_t key) const; // null when it was never set
    pair_t* make(id_t key, bool* added);
    void clear() { data.clear(); }
    int get_int(id_t key, int v = 0) const {
      pair_t* p = find(key);
      return p ? p->I : v;
    }
    bool get_bool(id_t key, bool v = false) const { return get_int(key, v) != 0; }
    float get_float(id_t key, float v = 0.0f) const {
      pair_t* p = find(key);
      return p ? p->F : v;
    }
    void* get_void_ptr(id_t key) const {
      pair_t* p = find(key);
      return p ? p->P : NULL;
    }
    void set_int(id_t key, int v) {
      bool added;
      make(key, &added)->I = v;
    }
    void set_bool(id_t key, bool v) { set_int(key, v ? 1 : 0); }
    void set_float(id_t key, float v) {
      bool added;
      make(key, &added)->F = v;
    }
    void set_void_ptr(id_t key, void* v) {
      bool added;
      make(key, &added)->P = v;
    }
    int* get_int_ref(id_t key, int v = 0) {
      bool added;
      pair_t* p = make(key, &added);
      if (added) { p->I = v; }
      return &p->I;
    }
    float* get_float_ref(id_t key, float v = 0.0f) {
      bool added;
      pair_t* p = make(key, &added);
      if (added) { p->F = v; }
      return &p->F;
    }
    void** get_void_ptr_ref(id_t key, void* v = NULL) {
      bool added;
      pair_t* p = make(key, &added);
      if (added) { p->P = v; }
      return &p->P;
    }
  };

  //======================================================= draw list
  // What a gui window draws: a list of shapes, each one 64 bytes. The gpu makes four corners of every one and the shader
  // (gui.vert, gui.frag) works out round corners and soft edges, so a rounded box costs as much as a letter.

  enum draw_shape_kind_e {
    draw_shape_box = 0, // p[0] to p[1], hard edges
    draw_shape_round_box = 1, // p[0] to p[1], p[2] = (radius, thickness; 0: filled). Bits 8-11: which corners are round
    draw_shape_line =
      2, // p[0], p[1]: both sides of its start, p[2], p[3]: of its end. uv = (their distance from the middle, half the thickness). col to col2
    draw_shape_triangle = 3, // p[0..2], col, col2, col3. With a picture: p[3], uv.xy, uv.zw are where in it
    draw_shape_image = 4, // p[0..3]: top left, top right, bottom left, bottom right. uv: from, to
    draw_shape_round_image = 5, // as RoundBox, uv: from, to
    draw_shape_soft_spot = 6, // p[0] to p[1], full in the middle and nothing at the edge
    draw_shape_kind_mask = 15,
    draw_shape_textured = 16,
    draw_shape_letter = 32, // from the font atlas, uv in its pixels
    draw_shape_grey = 64, // a letter without its colour fringes, for outlines
    draw_shape_colored = 128, // a letter with its own colours
    draw_shape_corners = 8 // shift
  };

  struct draw_shape_t {
    fan::vec2 p[4]{};
    fan::vec4 uv{};
    std::uint32_t col, col2, col3, kind;
  };

  typedef void (*draw_callback)(const draw_list_t* parent_list, const draw_cmd_t* cmd);
  inline const draw_callback draw_callback_reset_render_state = (draw_callback)(intptr_t)-8;

  // shapes with the same clipping and picture: one draw call
  struct draw_cmd_t {
    fan::vec4 clip_rect{};
    texture_id_t texture_id;
    unsigned int first_shape;
    unsigned int elem_count; // shapes
    draw_callback user_callback;

    draw_cmd_t() { memset(this, 0, sizeof(*this)); }
    inline texture_id_t get_tex_id() const { return texture_id; }
  };

  struct draw_cmd_header_t {
    fan::vec4 clip_rect{};
    texture_id_t texture_id;
  };

  struct draw_channel_t {
    vector_t<draw_cmd_t> _CmdBuffer;
    vector_t<draw_shape_t> _Shapes;
  };

  // layers drawn out of order: tables and columns
  struct draw_list_splitter_t {
    int _Current;
    int _Count;
    vector_t<draw_channel_t> _Channels; // never shrinks

    inline draw_list_splitter_t() { memset(this, 0, sizeof(*this)); }
    inline ~draw_list_splitter_t() { clear_free_memory(); }
    inline void clear() {
      _Current = 0;
      _Count = 1;
    }
    void clear_free_memory();
    void split(draw_list_t* draw_list, int count);
    void merge(draw_list_t* draw_list);
    void set_current_channel(draw_list_t* draw_list, int channel_idx);
  };

  enum draw_flags_e {
    draw_flags_none = 0,
    draw_flags_closed = 1 << 0,
    draw_flags_round_corners_top_left = 1 << 4,
    draw_flags_round_corners_top_right = 1 << 5,
    draw_flags_round_corners_bottom_left = 1 << 6,
    draw_flags_round_corners_bottom_right = 1 << 7,
    draw_flags_round_corners_none = 1 << 8,
    draw_flags_round_corners_top = draw_flags_round_corners_top_left | draw_flags_round_corners_top_right,
    draw_flags_round_corners_bottom = draw_flags_round_corners_bottom_left | draw_flags_round_corners_bottom_right,
    draw_flags_round_corners_left = draw_flags_round_corners_bottom_left | draw_flags_round_corners_top_left,
    draw_flags_round_corners_right = draw_flags_round_corners_bottom_right | draw_flags_round_corners_top_right,
    draw_flags_round_corners_all = draw_flags_round_corners_top | draw_flags_round_corners_bottom,
    draw_flags_round_corners_default_e = draw_flags_round_corners_all,
    draw_flags_round_corners_mask = draw_flags_round_corners_all | draw_flags_round_corners_none,
  };

  enum draw_list_flags_e {
    draw_list_flags_none = 0,
    draw_list_flags_anti_aliased_lines = 1 << 0,
    draw_list_flags_anti_aliased_lines_use_tex = 1 << 1,
    draw_list_flags_anti_aliased_fill = 1 << 2,
    draw_list_flags_allow_vtx_offset = 1 << 3,
  };

  struct draw_list_shared_data_t {
    font_t* font;
    float font_size, font_scale, CurveTessellationTol, circle_segment_max_error;
    fan::vec4 clip_rect_fullscreen{};
    draw_list_flags_t initial_flags;
    vector_t<fan::vec2> temp_buffer;
    draw_list_shared_data_t();
    void set_circle_tessellation_max_error(float max_error);
  };

  struct draw_list_t {
    vector_t<draw_cmd_t> cmd_buffer;
    vector_t<draw_shape_t> shapes;
    draw_list_flags_t flags;

    draw_list_shared_data_t* _Data;
    vector_t<fan::vec2> _Path;
    draw_cmd_header_t _CmdHeader;
    draw_list_splitter_t _Splitter;
    vector_t<fan::vec4> _ClipRectStack;
    vector_t<texture_id_t> _TextureIdStack;
    std::uint32_t _LetterFlags;
    const char* _OwnerName;

    draw_list_t(draw_list_shared_data_t* shared_data) {
      memset((void*)this, 0, sizeof(*this));
      _Data = shared_data;
    }
    ~draw_list_t() { _ClearFreeMemory(); }

    void push_clip_rect(
      const fan::vec2& clip_rect_min, const fan::vec2& clip_rect_max, bool intersect_with_current_clip_rect = false);
    void push_clip_rect_full_screen();
    void pop_clip_rect();
    void push_texture_id(texture_id_t texture_id);
    void pop_texture_id();
    inline fan::vec2 get_clip_rect_min() const {
      const fan::vec4& cr = _ClipRectStack.back();
      return fan::vec2(cr.x, cr.y);
    }

    // num_segments: 0 for smooth, under 12 gives a polygon
    void add_line(const fan::vec2& p1, const fan::vec2& p2, std::uint32_t col, float thickness = 1.0f);
    void add_rect(const fan::vec2& p_min, const fan::vec2& p_max, std::uint32_t col, float rounding = 0.0f,
      draw_flags_t flags = 0, float thickness = 1.0f);
    void add_rect_filled(
      const fan::vec2& p_min, const fan::vec2& p_max, std::uint32_t col, float rounding = 0.0f, draw_flags_t flags = 0);
    void add_rect_filled_multi_color(const fan::vec2& p_min, const fan::vec2& p_max, std::uint32_t col_upr_left,
      std::uint32_t col_upr_right, std::uint32_t col_bot_right, std::uint32_t col_bot_left);
    void add_triangle(const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, std::uint32_t col, float thickness = 1.0f);
    void add_triangle_filled(const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, std::uint32_t col);
    void add_triangle_filled_multi_color(const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, std::uint32_t col1,
      std::uint32_t col2, std::uint32_t col3); // hard edges
    void add_circle(const fan::vec2& center, float radius, std::uint32_t col, int num_segments = 0, float thickness = 1.0f);
    void add_circle_filled(const fan::vec2& center, float radius, std::uint32_t col, int num_segments = 0);
    void add_soft_spot(const fan::vec2& center, const fan::vec2& radius, std::uint32_t col);
    void add_ngon(const fan::vec2& center, float radius, std::uint32_t col, int num_segments, float thickness = 1.0f);
    void add_ngon_filled(const fan::vec2& center, float radius, std::uint32_t col, int num_segments);
    void add_text(const fan::vec2& pos, std::uint32_t col, const char* text_begin, const char* text_end = NULL);
    void add_text(font_t* font, float font_size, const fan::vec2& pos, std::uint32_t col, const char* text_begin,
      const char* text_end = NULL, float wrap_width = 0.0f, const fan::vec4* cpu_fine_clip_rect = NULL);
    void add_bezier_quadratic(
      const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, std::uint32_t col, float thickness, int num_segments = 0);

    // filled ones are clockwise
    void add_polyline(const fan::vec2* points, int num_points, std::uint32_t col, draw_flags_t flags, float thickness);
    void add_convex_poly_filled(const fan::vec2* points, int num_points, std::uint32_t col);
    void add_concave_poly_filled(const fan::vec2* points, int num_points, std::uint32_t col);

    void add_image(texture_id_t user_texture_id, const fan::vec2& p_min, const fan::vec2& p_max,
      const fan::vec2& uv_min = fan::vec2(0, 0), const fan::vec2& uv_max = fan::vec2(1, 1), std::uint32_t col = col32_white);
    void add_image_quad(texture_id_t user_texture_id, const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3,
      const fan::vec2& p4, const fan::vec2& uv1 = fan::vec2(0, 0), const fan::vec2& uv2 = fan::vec2(1, 0),
      const fan::vec2& uv3 = fan::vec2(1, 1), const fan::vec2& uv4 = fan::vec2(0, 1), std::uint32_t col = col32_white);
    void add_image_rounded(texture_id_t user_texture_id, const fan::vec2& p_min, const fan::vec2& p_max, const fan::vec2& uv_min,
      const fan::vec2& uv_max, std::uint32_t col, float rounding, draw_flags_t flags = 0);

    inline void path_line_to(const fan::vec2& pos) { _Path.push_back(pos); }
    inline void path_fill_convex(std::uint32_t col) {
      add_convex_poly_filled(_Path.data, _Path.size, col);
      _Path.size = 0;
    }
    inline void path_stroke(std::uint32_t col, draw_flags_t flags = 0, float thickness = 1.0f) {
      add_polyline(_Path.data, _Path.size, col, flags, thickness);
      _Path.size = 0;
    }
    void path_arc_to(const fan::vec2& center, float radius, float a_min, float a_max, int num_segments = 0);
    void path_arc_to_fast(const fan::vec2& center, float radius, int a_min_of_12, int a_max_of_12);
    void path_elliptical_arc_to(
      const fan::vec2& center, const fan::vec2& radius, float rot, float a_min, float a_max, int num_segments = 0);
    void path_bezier_quadratic_curve_to(const fan::vec2& p2, const fan::vec2& p3, int num_segments = 0);
    void path_rect(const fan::vec2& rect_min, const fan::vec2& rect_max, float rounding = 0.0f, draw_flags_t flags = 0);

    void add_draw_cmd();
    inline void channels_split(int count) { _Splitter.split(this, count); }
    inline void channels_merge() { _Splitter.merge(this); }
    inline void channels_set_current(int n) { _Splitter.set_current_channel(this, n); }

    // the shape to fill in
    inline draw_shape_t* add_shape(std::uint32_t kind, std::uint32_t col) {
      if (shapes.size == shapes.capacity) { shapes.reserve(shapes._grow_capacity(shapes.size + 1)); }
      draw_shape_t* s = &shapes.data[shapes.size++];
      s->col = col;
      s->kind = kind;
      cmd_buffer.data[cmd_buffer.size - 1].elem_count++;
      return s;
    }
    inline void add_image_shape(
      const fan::vec2& a, const fan::vec2& b, const fan::vec4& uv, std::uint32_t col, std::uint32_t flags = 0) {
      draw_shape_t* s = add_shape(draw_shape_image | draw_shape_textured | flags, col);
      s->p[0] = a;
      s->p[1] = fan::vec2(b.x, a.y);
      s->p[2] = fan::vec2(a.x, b.y);
      s->p[3] = b;
      s->uv = uv;
    }
    // of the shapes from 'first' on
    void fade_shapes(int first, float alpha);
    void rotate_shapes(
      int first, const fan::vec2& pivot_in, float cos_a, float sin_a, const fan::vec2& pivot_out); // lines, triangles, letters

    void _ResetForNewFrame();
    void _ClearFreeMemory();
    void _PopUnusedDrawCmd();
    void _TryMergeDrawCmds();
    void _SetTextureID(texture_id_t texture_id);
    void _OnChangedHeader();
    void _FillPoly(const fan::vec2* points, int num_points, std::uint32_t col, bool concave);
    int _CalcCircleAutoSegmentCount(float radius) const;
  };

  struct draw_data_t {
    bool valid;
    int cmd_lists_count;
    int total_shapes;
    vector_t<draw_list_t*> cmd_lists;
    fan::vec2 display_pos{};
    fan::vec2 DisplaySize{};
    fan::vec2 framebuffer_scale{};
    viewport_t* owner_viewport;

    draw_data_t() { clear(); }
    void clear();
  };

  //======================================================= font
  // Letters. A font is a font file at one size; each letter is drawn into the shared picture (the atlas) when it is first
  // needed, by the function the program gives (font_files.h).

  struct font_glyph_t {
    std::uint32_t codepoint;
    bool colored, visible;
    float advance_x;
    float x0, y0, x1, y1; // from the top left of the line
    float u0, v0, u1, v1; // in the atlas, in its pixels: it can grow and these stay
  };

  struct font_t {
    float font_size; // height of a line
    float scale;
    float ascent, descent; // from the line's top to the base line, from there down (below 0)
    float density; // real pixels per unit
    int family; // which files, the program's own number
    code_t only; // not 0: every character is drawn as this one (passwords)
    font_t* only_from;
    font_atlas_t* container_atlas;
    code_t ellipsis_char;
    short ellipsis_char_count;
    float ellipsis_width, ellipsis_char_step;
    vector_t<font_glyph_t> glyphs;
    std::uint16_t* pages[0x200]; // for each 256 characters, where they are in Glyphs, see Find

    font_t() {
      memset((void*)this, 0, sizeof(*this));
      scale = density = 1.0f;
      ellipsis_char = 0x2026;
      ellipsis_char_count = 1;
    }
    ~font_t() { forget(); }

    // the glyph is good until the next call
    inline const font_glyph_t* find_glyph(code_t c) {
      if (only) { return only_from->find_glyph(only); }
      const std::uint16_t* page = c < 0x20000 ? pages[c >> 8] : NULL;
      const int i = page ? page[c & 255] : 0;
      return i ? &glyphs.data[(i & 0x7FFF) - 1] : load(c);
    }
    const font_glyph_t* find_glyph_no_fallback(code_t c); // null when no font has it
    float get_char_advance(code_t c) { return find_glyph(c)->advance_x; }
    bool is_loaded() const { return container_atlas != NULL; }

    fan::vec2 calc_text_size_a(float size, float max_width, float wrap_width, const char* text_begin, const char* text_end = NULL,
      const char** remaining = NULL);
    const char* calc_word_wrap_position_a(float scale, const char* text, const char* text_end, float wrap_width);
    void render_char(draw_list_t* draw_list, float size, const fan::vec2& pos, std::uint32_t col, code_t c);
    void render_text(draw_list_t* draw_list, float size, const fan::vec2& pos, std::uint32_t col, const fan::vec4& clip_rect,
      const char* text_begin, const char* text_end, float wrap_width = 0.0f, bool cpu_fine_clip = false);

    const font_glyph_t* load(code_t c);
    void forget();
  };

  // The picture all letters are in. As wide as ever, it gets taller; when it is as tall as a picture can be, all letters
  // are forgotten and those still in use come back
  struct font_atlas_t {
    enum { width = 2048, max_height = 8192 };

    texture_id_t tex_id;
    bool locked;
    vector_t<font_t*> Fonts;
    std::uint32_t* pixels;
    int height;
    int dirty_min_x, dirty_min_y, dirty_max_x, dirty_max_y; // what the gpu does not have yet
    int generation; // of the letters: another one when all were forgotten
    bool full;
    // fills in the glyph and its pixels, false when there is no such letter
    bool (*load_glyph)(font_t* font, code_t c, font_glyph_t* out);

    struct row_t {
      int Y, height, X;
    };
    vector_t<row_t> rows;

    font_atlas_t() { memset((void*)this, 0, sizeof(*this)); }
    ~font_atlas_t() {
      for (font_t* font : Fonts) { delete_(font); }
      Fonts.clear();
      release(pixels);
    }

    // room for a picture, null when full. A row is Width pixels
    std::uint32_t* place(int width, int height, int* x, int* y);
    void forget_letters(); // between frames
    void set_tex_id(texture_id_t id) { tex_id = id; }
  };

  //------------------------------------------------------- what the program sets and reads

  struct style_t {
    float Alpha = 1.0f, DisabledAlpha = 0.6f;
    fan::vec2 WindowPadding = fan::vec2(8, 8);
    float WindowRounding = 0.0f, WindowBorderSize = 1.0f;
    fan::vec2 WindowMinSize = fan::vec2(32, 32), WindowTitleAlign = fan::vec2(0.0f, 0.5f);
    dir_t WindowMenuButtonPosition = dir_left;
    float ChildRounding = 0.0f, ChildBorderSize = 1.0f, PopupRounding = 0.0f, PopupBorderSize = 1.0f;
    fan::vec2 FramePadding = fan::vec2(4, 3);
    float FrameRounding = 0.0f, FrameBorderSize = 0.0f;
    fan::vec2 ItemSpacing = fan::vec2(8, 4), ItemInnerSpacing = fan::vec2(4, 4), CellPadding = fan::vec2(4, 2),
              TouchExtraPadding{};
    float IndentSpacing = 21.0f, ColumnsMinSpacing = 6.0f, ScrollbarSize = 14.0f, ScrollbarRounding = 9.0f;
    float GrabMinSize = 12.0f, GrabRounding = 0.0f, LogSliderDeadzone = 4.0f;
    float TabRounding = 4.0f, TabBorderSize = 0.0f, TabMinWidthForCloseButton = 0.0f, TabBarBorderSize = 1.0f,
          TabBarOverlineSize = 2.0f;
    float TableAngledHeadersAngle = 35.0f * (pi / 180.0f);
    fan::vec2 TableAngledHeadersTextAlign = fan::vec2(0.5f, 0.0f);
    dir_t ColorButtonPosition = dir_right;
    fan::vec2 ButtonTextAlign = fan::vec2(0.5f, 0.5f), SelectableTextAlign{};
    float SeparatorTextBorderSize = 3.0f;
    fan::vec2 SeparatorTextAlign = fan::vec2(0.0f, 0.5f), SeparatorTextPadding = fan::vec2(20, 3);
    fan::vec2 DisplayWindowPadding = fan::vec2(19, 19), DisplaySafeAreaPadding = fan::vec2(3, 3);
    float DockingSeparatorSize = 2.0f, MouseCursorScale = 1.0f;
    bool AntiAliasedLines = true, AntiAliasedLinesUseTex = true, AntiAliasedFill = true;
    float CurveTessellationTol = 1.25f, CircleTessellationMaxError = 0.3f;
    fan::color Colors[col_count]{};
    float HoverStationaryDelay = 0.15f, HoverDelayShort = 0.15f, HoverDelayNormal = 0.40f;
    hovered_flags_t HoverFlagsForTooltipMouse =
      hovered_flags_stationary | hovered_flags_delay_short | hovered_flags_allow_when_disabled;
    hovered_flags_t HoverFlagsForTooltipNav =
      hovered_flags_no_shared_delay | hovered_flags_delay_normal | hovered_flags_allow_when_disabled;

    style_t();
  };

  struct io_t {
    config_flags_t ConfigFlags = 0;
    backend_flags_t BackendFlags = 0;
    fan::vec2 DisplaySize = fan::vec2(-1.0f, -1.0f), DisplayFramebufferScale = fan::vec2(1.0f, 1.0f);
    float DeltaTime = 1.0f / 60.0f, IniSavingRate = 5.0f;
    const char* IniFilename = "imgui.ini"; // window places, null: not kept
    void* UserData = NULL;
    font_atlas_t* Fonts = NULL;
    float FontGlobalScale = 1.0f;
    font_t* FontDefault = NULL;
    bool ConfigNavMoveSetMousePos = false, ConfigDockingWithShift = false;
    bool MouseDrawCursor = false;
    bool ConfigMacOSXBehaviors = false, ConfigInputTrickleEventQueue = true, ConfigInputTextCursorBlink = true;
    bool ConfigInputTextEnterKeepActive = false, ConfigDragClickToInputText = false;
    bool ConfigWindowsResizeFromEdges = true, ConfigWindowsMoveFromTitleBarOnly = false;
    float MouseDoubleClickTime = 0.30f, MouseDoubleClickMaxDist = 6.0f, MouseDragThreshold = 6.0f;
    float KeyRepeatDelay = 0.275f, KeyRepeatRate = 0.050f;

    // input, in the order it happened
    void add_key_event(key_t key, bool down);
    void add_mouse_pos_event(float x, float y);
    void add_mouse_button_event(int button, bool down);
    void add_mouse_wheel_event(float x, float y);
    void add_mouse_source_event(mouse_source_t source);
    void add_focus_event(bool focused);
    void add_input_character(unsigned int c);
    void clear_input_keys();
    void clear_input_mouse();

    // what the program should leave to the gui
    bool WantCaptureMouse = false, WantCaptureKeyboard = false, WantTextInput = false;
    bool WantSetMousePos = false, WantSaveIniSettings = false, NavActive = false, NavVisible = false;
    float Framerate = 0.0f;

    context_t* Ctx = NULL;
    fan::vec2 MousePos = fan::vec2(-FLT_MAX, -FLT_MAX), MousePosPrev = fan::vec2(-FLT_MAX, -FLT_MAX), MouseDelta{};
    bool MouseDown[5] = {};
    float MouseWheel = 0.0f, MouseWheelH = 0.0f;
    mouse_source_t MouseSource = mouse_source_mouse;
    bool KeyCtrl = false, KeyShift = false, KeyAlt = false, KeySuper = false;
    fan::vec2 MouseClickedPos[5]{};
    double MouseClickedTime[5];
    bool MouseClicked[5] = {}, MouseDoubleClicked[5] = {}, MouseReleased[5] = {};
    std::uint16_t MouseClickedCount[5] = {}, MouseClickedLastCount[5] = {};
    bool MouseDownOwned[5] = {}, MouseDownOwnedUnlessPopupClose[5] = {};
    float MouseDownDuration[5], MouseDownDurationPrev[5], MouseDragMaxDistanceSqr[5] = {};
    bool AppFocusLost = false;
    vector_t<code_t> InputQueueCharacters;
    struct key_data_t {
      bool Down = false;
      float DownDuration = -1.0f, DownDurationPrev = -1.0f;
    } KeysData[key_named_key_count];

    io_t();
  };

  struct platform_ime_data_t {
    bool want_visible = false;
    fan::vec2 input_pos{};
    float input_line_height = 0.0f;
  };
  struct platform_io_t {
    const char* (*platform_get_clipboard_text_fn)(context_t* ctx) = NULL;
    void (*platform_set_clipboard_text_fn)(context_t* ctx, const char* text) = NULL;
    bool (*platform_open_in_shell_fn)(context_t* ctx, const char* path) = NULL;
    void (*platform_set_ime_data_fn)(context_t* ctx, viewport_t* viewport, platform_ime_data_t* data) = NULL;
    vector_t<viewport_t*> viewports;
  };

  // the window of the system the gui is in
  struct viewport_t {
    id_t id = 0x11111111;
    viewport_flags_t flags = 0;
    fan::vec2 pos{}, size{}, work_pos{}, work_size{}; // work: without the main menu bar
    float dpi_scale = 1.0f;
    draw_data_t* draw_data = NULL;
    void* platform_handle = NULL;
    void* platform_handle_raw = NULL;
    fan::vec2 get_center() const { return pos + size * 0.5f; }
    fan::rect_t get_main_rect() const { return fan::rect_t(pos, pos + size); }
    fan::rect_t get_work_rect() const { return fan::rect_t(work_pos, work_pos + work_size); }
  };

  struct window_class_t {
    id_t class_id = 0;
    id_t parent_viewport_id = (id_t)-1;
    tab_item_flags_t tab_item_flags_override_set = 0;
    dock_node_flags_t dock_node_flags_override_set = 0;
    bool docking_always_tab_bar = false, docking_allow_unclassed = true;
  };

  struct payload_t {
    void* data = NULL;
    int data_size = 0;
    id_t source_id = 0, source_parent_id = 0;
    int data_frame_count = -1;
    char data_type[32 + 1] = {};
    bool preview = false, delivery = false;
    bool is_data_type(const char* type) const { return data_frame_count != -1 && strcmp(type, data_type) == 0; }
    bool is_preview() const { return preview; }
    bool is_delivery() const { return delivery; }
    void clear() { *this = payload_t(); }
  };

  struct input_text_callback_data_t {
    context_t* Ctx = NULL;
    input_text_flags_t event_flag = 0, flags = 0;
    void* UserData = NULL;
    code_t event_char = 0;
    key_t event_key = key_none;
    char* buf = NULL;
    int buf_text_len = 0, buf_size = 0;
    bool buf_dirty = false;
    int cursor_pos = 0, selection_start = 0, selection_end = 0;
    void select_all() {
      selection_start = 0;
      selection_end = buf_text_len;
    }
    void clear_selection() { selection_start = selection_end = buf_text_len; }
    bool has_selection() const { return selection_start != selection_end; }
  };

  // goes over only the rows of a long list that can be seen
  struct list_clipper_t {
    context_t* Ctx = NULL;
    int display_start = 0, display_end = 0, items_count = -1;
    float items_height = 0.0f, start_pos_y = 0.0f;
    ~list_clipper_t() { end(); }
    void begin(int items_count, float items_height = -1.0f);
    void end();
    bool step();
    void include_item_by_index(int i) { include_items_by_index(i, i + 1); }
    void include_items_by_index(int begin, int end);
    void seek_cursor_for_item(int i);

  private:
    fan::vec2 include = fan::vec2(-1, -1);
    int step_no = 0;
    fan::vec2 ranges[4]{};
    int range_count = 0, range_no = 0;
  };

  //------------------------------------------------------- inside

  inline constexpr id_t key_owner_any = 0, key_owner_no_owner = (id_t)-1;

  struct last_item_data_t {
    id_t id = 0;
    item_flags_t item_flags = 0;
    item_status_flags_t status_flags = 0;
    fan::rect_t rect, nav_rect, display_rect;
  };
  struct popup_data_t {
    id_t popup_id = 0;
    window_t* window = NULL;
    window_t* restore_nav_window = NULL;
    int open_frame_count = -1;
    id_t open_parent_id = 0;
    fan::vec2 open_popup_pos{};
  };
  struct menu_columns_t {
    std::uint16_t offset[4], widths[4], next[4];
    std::uint32_t total, next_total, spacing;
    void update(float spacing, bool reappearing);
    void calc(bool update_offsets);
    float declare(float icon, float label, float shortcut, float mark);
  };
  struct old_columns_t;

  // what is being laid out in a window this frame
  struct window_temp_data_t {
    fan::vec2 cursor_pos{}, cursor_pos_prev_line{}, cursor_start_pos{}, cursor_max_pos{}, ideal_max_pos{};
    fan::vec2 curr_line_size{}, prev_line_size{};
    float curr_line_text_base_offset, prev_line_text_base_offset;
    bool is_same_line, is_set_pos;
    float indent, columns_offset, group_offset;
    bool menu_layer, menu_bar_appending, horizontal;
    fan::vec2 menu_bar_offset{};
    menu_columns_t menu_columns;
    int tree_depth;
    storage_t* state_storage;
    vector_t<window_t*> child_windows;
    old_columns_t* current_columns;
    bool has_nav_items;
    float item_width, text_wrap_pos;
    vector_t<float> item_width_stack, text_wrap_pos_stack;
  };

  struct window_t {
    context_t* Ctx;
    char* name;
    id_t id, child_id = 0, move_id, tab_id, popup_id = 0;
    window_flags_t flags = 0;
    child_flags_t child_flags = 0;
    window_class_t window_class;
    viewport_t* viewport;
    fan::vec2 pos{}, size{}, size_full{}, content_size{}, content_size_ideal{}, WindowPadding{};
    float WindowRounding = 0.0f, WindowBorderSize = 0.0f, title_bar_height = 0.0f, menu_bar_height = 0.0f;
    float deco_top = 0.0f, deco_right = 0.0f, deco_bottom = 0.0f; // title and menu bar, scrollbars
    float frozen_x = 0.0f, frozen_y = 0.0f; // a table's frozen columns and rows cover this much
    fan::vec2 scroll{}, scroll_max{}, scroll_target = fan::vec2(FLT_MAX, FLT_MAX),
                                      scroll_target_center_ratio = fan::vec2(0.5f, 0.5f), scroll_target_snap{}, scrollbar_sizes{};
    bool scrollbar_x = false, scrollbar_y = false;
    bool active = false, was_active = false, write_accessed = false, collapsed = false, want_collapse_toggle = false;
    bool skip_items = false, appearing = false, hidden = false, has_close_button = false;
    signed char resize_border_hovered = -1, resize_border_held = -1;
    int begin_count = 0, focus_order = -1;
    int auto_fit_frames_x = -1, auto_fit_frames_y = -1;
    bool auto_fit_only_grows = false;
    dir_t auto_pos_last_direction = dir_none;
    int hidden_frames_can_skip_items = 0, hidden_frames_cannot_skip_items = 0;
    int pos_conds, size_conds, collapsed_conds; // the cond_ that may still set it
    fan::vec2 pivot_pos = fan::vec2(FLT_MAX, FLT_MAX), pivot{};
    vector_t<id_t> id_stack;
    window_temp_data_t dc;
    fan::rect_t outer_rect_clipped, inner_rect, inner_clip_rect, work_rect, parent_work_rect, clip_rect, content_region_rect;
    int last_frame_active = -1, last_frame_just_focused = -1;
    float item_width_default = 0.0f, font_window_scale = 1.0f;
    storage_t state_storage;
    vector_t<old_columns_t*> columns_storage;
    draw_list_t* draw_list;
    draw_list_t* own_draw_list;
    window_t* parent_window = NULL;
    window_t* parent_window_in_begin_stack = NULL;
    window_t* root_window; // of a child window. A docked window is its own
    window_t* root_window_popup_tree;
    window_t* root_window_dock_tree; // and through the dock's host
    window_t* root_window_for_title_bar_highlight;
    id_t nav_last_id = 0;
    window_t* nav_last_child = NULL; // where the keyboard was, in it or its children
    fan::vec2 content_size_explicit{}; // 0: what was drawn
    std::uint32_t modal_dim_color = 0;
    int begin_order = 0; // in this frame
    dock_node_t* dock_node = NULL; // it is in this one
    dock_node_t* dock_node_as_host = NULL; // it shows this one and all below
    id_t dock_id = 0;
    short dock_order = -1;
    bool dock_is_active = false, dock_node_is_visible = false, dock_tab_is_visible = false, dock_tab_want_close = false;
    std::uint32_t dock_tab_colors[8] = {};
    fan::rect_t dock_tab_item_rect;

    window_t(context_t* ctx, const char* name);
    ~window_t();
    id_t get_id(const char* text, const char* text_end = NULL);
    id_t get_id(const void* p);
    id_t get_id(int n);
    id_t get_id_from_pos(const fan::vec2& p);
    fan::rect_t rect() const { return fan::rect_t(pos, pos + size); }
    float calc_font_size() const;
    fan::rect_t title_bar_rect() const { return fan::rect_t(pos, fan::vec2(pos.x + size_full.x, pos.y + title_bar_height)); }
    fan::rect_t menu_bar_rect() const {
      const float y = pos.y + title_bar_height;
      return fan::rect_t(pos.x, y, pos.x + size_full.x, y + menu_bar_height);
    }
  };

  struct tab_item_t {
    id_t id = 0;
    tab_item_flags_t flags = 0;
    window_t* window = NULL; // a docked one
    int last_frame_visible = -1, last_frame_selected = -1;
    float offset = 0.0f, width = 0.0f, content_width = 0.0f, requested_width = -1.0f;
    int name_offset = -1;
    short begin_order = -1;
    bool want_close = false;
  };
  struct tab_bar_t {
    window_t* window = NULL;
    vector_t<tab_item_t> tabs;
    tab_bar_flags_t flags = 0;
    id_t id = 0, selected_tab_id = 0, next_selected_tab_id = 0, visible_tab_id = 0, reorder_request_tab_id = 0;
    int reorder_offset = 0;
    int curr_frame_visible = -1, prev_frame_visible = -1;
    fan::rect_t bar_rect;
    float curr_contents_height = 0.0f, prev_contents_height = 0.0f, width_all_tabs = 0.0f, width_all_tabs_ideal = 0.0f;
    float scroll_anim = 0.0f, scroll_target = 0.0f, room = 0.0f, separator_min_x = 0.0f, separator_max_x = 0.0f;
    int begin_count = 0, last_tab_item_idx = -1;
    bool want_layout = false, visible_tab_was_submitted = false, tabs_added_new = false;
    fan::vec2 FramePadding{}, backup_cursor_pos{};
    vector_t<char> tabs_names;
  };

  // a part of a dock space: split in two, or windows as tabs
  struct dock_node_t {
    id_t id;
    dock_node_flags_t shared_flags = 0, local_flags = 0, merged_flags = 0;
    dock_node_t* parent_node = NULL;
    dock_node_t* child_nodes[2] = {};
    vector_t<window_t*> windows;
    tab_bar_t* tab_bar = NULL;
    fan::vec2 pos{}, size{}, size_ref{};
    axis_t split_axis = axis_none;
    window_class_t window_class;
    window_t* host_window = NULL;
    window_t* visible_window = NULL;
    dock_node_t* central_node = NULL; // root only
    id_t selected_tab_id = 0, want_close_tab_id = 0;
    int last_frame_alive = -1, last_frame_active = -1;
    bool is_visible = true, is_focused = false, want_hidden_tab_bar_toggle = false, want_close_all = false;

    explicit dock_node_t(id_t id) : id(id) {}
    bool is_root_node() const { return parent_node == NULL; }
    bool is_dock_space() const { return (merged_flags & dock_space) != 0; }
    bool is_floating_node() const { return parent_node == NULL && !is_dock_space(); }
    bool is_central_node() const { return (merged_flags & dock_central_node) != 0; }
    bool is_split_node() const { return child_nodes[0] != NULL; }
    bool is_leaf_node() const { return child_nodes[0] == NULL; }
    bool is_empty() const { return child_nodes[0] == NULL && windows.size == 0; }
    bool is_hidden_tab_bar() const { return (merged_flags & dock_hidden_tab_bar) != 0; }
    bool is_no_tab_bar() const { return (merged_flags & dock_no_tab_bar) != 0; }
    fan::rect_t rect() const { return fan::rect_t(pos, pos + size); }
    dock_node_t* root() {
      dock_node_t* n = this;
      while (n->parent_node) { n = n->parent_node; }
      return n;
    }
  };

  struct input_event_t {
    enum type_t { mouse_pos, mouse_wheel, mouse_button, mouse_source, key, char_, focus } kind;
    float X = 0.0f, Y = 0.0f;
    int code = 0;
    bool Down = false;
    mouse_source_t source = mouse_source_mouse;
  };

  struct context_t {
    bool initialized = false;
    io_t io;
    platform_io_t platform_io;
    style_t style;
    font_t* font = NULL;
    float font_size = 0.0f, font_base_size = 0.0f, font_scale = 1.0f;
    draw_list_shared_data_t draw_list_shared_data;
    double time = 0.0;
    int frame_count = 0, frame_count_ended = -1, frame_count_rendered = -1;
    bool within_frame_scope = false;
    bool test_engine_hook_items = false;
    vector_t<input_event_t> input_events;
    mouse_source_t event_mouse_source = mouse_source_mouse;

    // windows
    vector_t<window_t*> windows; // as drawn, back to front
    vector_t<window_t*> windows_focus_order; // root windows, last the focused one
    storage_t windows_by_id;
    struct stack_item_t {
      window_t* window;
      last_item_data_t parent_item;
      bool reenabled;
      float DisabledAlpha;
    };
    vector_t<stack_item_t> current_window_stack;
    window_t* current_window = NULL;
    window_t* hovered_window = NULL;
    window_t* hovered_window_under_moving_window = NULL;
    window_t* moving_window = NULL;
    window_t* wheeling_window = NULL;
    fan::vec2 wheeling_window_ref_mouse_pos{};
    float wheeling_window_release_timer = 0.0f;

    // items
    id_t hovered_id = 0, hovered_id_previous_frame = 0;
    int hovered_id_previous_frame_item_count = 0;
    float hovered_id_timer = 0.0f;
    bool hovered_id_allow_overlap = false, hovered_id_is_disabled = false;
    id_t active_id = 0, active_id_is_alive = 0, active_id_previous_frame = 0;
    float active_id_timer = 0.0f;
    bool active_id_is_just_activated = false, active_id_allow_overlap = false, active_id_has_been_pressed_before = false;
    bool active_id_has_been_edited_before = false, active_id_has_been_edited_this_frame = false, active_id_uses_arrows = false;
    fan::vec2 active_id_click_offset = fan::vec2(-1, -1);
    window_t* active_id_window = NULL;
    input_source_t active_id_source = input_source_none;
    int active_id_mouse_button = -1;
    id_t deactivated_id = 0;
    int deactivated_frame = -1;
    bool deactivated_was_edited = false, deactivated_is_alive = false;
    id_t last_active_id = 0;
    float last_active_id_timer = 0.0f;
    item_flags_t current_item_flags = item_flags_default_e;
    vector_t<item_flags_t> item_flags_stack;
    last_item_data_t last_item_data;
    id_t FanConflictId = 0; // two items with the same id, and where
    char FanConflictWindow[128] = {};
    id_t key_owner[key_named_key_count], key_owner_next[key_named_key_count];
    int key_mods = 0; // mod_
    bool active_id_no_clear_on_focus_loss = false;

    // set for the next item or window
    struct {
      bool has_width = false, has_open = false, open_val = false;
      float width = 0.0f;
      cond_t open_cond = 0;
    } next_item_data;
    struct next_window_t {
      bool has_pos = false, has_size = false, has_scroll = false, has_focus = false, has_bg_alpha = false, has_class = false,
           has_dock = false;
      bool has_constraint = false, has_content_size = false, has_collapsed = false;
      cond_t pos_cond = 0, size_cond = 0, dock_cond = 0, collapsed_cond = 0;
      fan::vec2 pos{}, pivot{}, size{}, scroll{}, min_size{}, max_size{}, content_size{}, menu_bar_offset{};
      bool collapsed = false;
      child_flags_t child_flags = 0;
      float bg_alpha = 1.0f;
      id_t dock_id = 0;
      window_class_t class_;
    } next_window_data;

    // stacks
    struct color_mod_t {
      col_t col;
      fan::color old{};
    };
    struct style_mod_t {
      int var;
      fan::vec2 old{};
    };
    struct group_data_t {
      id_t window_id;
      fan::vec2 cursor_pos{}, cursor_pos_prev_line{}, cursor_max_pos{}, curr_line_size{};
      float indent, group_offset, curr_line_text_base_offset;
      bool is_same_line, hovered_alive, deactivated_alive;
      id_t active_alive;
    };
    vector_t<color_mod_t> color_stack;
    vector_t<style_mod_t> style_var_stack;
    vector_t<font_t*> font_stack;
    vector_t<group_data_t> group_stack;
    vector_t<popup_data_t> open_popup_stack, begin_popup_stack;
    int disabled_stack_size = 0, begin_menu_depth = 0, tooltip_count = 0;
    float disabled_alpha_backup = 0.0f;

    // keyboard: every item of the focused window's tree this frame, gone through at the beginning of the next
    struct nav_item_t {
      id_t id;
      fan::rect_t rect;
      window_t* window;
      item_flags_t flags;
      bool menu;
    };
    vector_t<nav_item_t> nav_items;
    window_t* nav_window = NULL;
    id_t nav_id = 0, nav_activate_id = 0, nav_activate_down_id = 0, nav_activate_pressed_id = 0, nav_next_activate_id = 0;
    bool nav_activate_is_typing = false, nav_next_activate_is_typing = false; // to type in it: Tab, Enter
    bool nav_cursor_visible = false, nav_disable_mouse_hover = false, nav_init_request = false;
    input_source_t nav_input_source = input_source_keyboard;
    bool nav_gamepad = false, nav_gamepad_asked = false; // a gamepad moves the focus: this frame, asked for the next one
    int focus_next_item = -1; // counts down to the item to put the keyboard on
    window_t* focus_next_window = NULL;
    id_t nav_just_moved_to_id = 0, nav_init_result_id = 0;
    bool nav_init_from_move = false, nav_in_menu = false;
    window_t* tooltip_previous_window = NULL;
    int windows_begun = 0;
    fan::vec2 mouse_last_valid_pos{};
    fan::rect_t nav_rect; // of NavId, in its window

    // drag and drop
    bool drag_drop_active = false, drag_drop_within_source = false, drag_drop_within_target = false;
    drag_drop_flags_t drag_drop_source_flags = 0, drag_drop_accept_flags = 0;
    int drag_drop_source_frame_count = -1, drag_drop_accept_frame_count = -1, drag_drop_mouse_button = -1;
    payload_t drag_drop_payload;
    fan::rect_t drag_drop_target_rect, drag_drop_target_clip_rect;
    id_t drag_drop_target_id = 0, drag_drop_accept_id_curr = 0, drag_drop_accept_id_prev = 0, drag_drop_hold_just_pressed_id = 0;
    float drag_drop_accept_id_curr_rect_surface = 0.0f;
    vector_t<unsigned char> drag_drop_payload_buf;

    // widgets
    table_t* current_table = NULL;
    vector_t<table_t*> tables, table_stack;
    tab_bar_t* current_tab_bar = NULL;
    vector_t<tab_bar_t*> tab_bars, tab_bar_stack;
    id_t temp_input_id = 0;
    input_text_state_t* input_text_state = NULL;
    font_t input_text_password_font;
    float slider_grab_click_offset = 0.0f, slider_current_accum = 0.0f, drag_current_accum = 0.0f;
    bool slider_current_accum_dirty = false, drag_current_accum_dirty = false;
    float scrollbar_click_delta_to_grab_center = 0.0f;
    id_t color_edit_current_id = 0, color_edit_saved_id = 0;
    float color_edit_saved_hue = 0.0f, color_edit_saved_sat = 0.0f;
    std::uint32_t color_edit_saved_color = 0;
    fan::color color_picker_ref{};
    color_edit_flags_t color_edit_options = color_edit_flags_default_options;
    vector_t<int> menus_id_submitted_this_frame;

    // hovering for a while
    id_t hover_item_delay_id = 0, hover_item_delay_id_previous_frame = 0, hover_item_unlocked_stationary_id = 0,
         hover_window_unlocked_stationary_id = 0;
    float hover_item_delay_timer = 0.0f, hover_item_delay_clear_timer = 0.0f, mouse_stationary_timer = 0.0f;

    // docking
    vector_t<dock_node_t*> dock_nodes;

    // drawing
    float dim_bg_ratio = 0.0f;
    mouse_cursor_t mouse_cursor = mouse_cursor_arrow;
    viewport_t main_viewport;
    fan::vec2 work_inset_min{}, work_inset_max{}, work_inset_min_next{}, work_inset_max_next{}; // taken by the main menu bar
    draw_list_t* background_draw_list = NULL;
    draw_list_t* foreground_draw_list = NULL;
    draw_data_t draw_data;
    platform_ime_data_t platform_ime_data, platform_ime_data_prev;

    // the settings file
    bool settings_loaded = false;
    float settings_dirty_timer = 0.0f;

    int want_text_input_next_frame = -1; // a text field sets 1
    int want_capture_mouse_next_frame = -1, want_capture_keyboard_next_frame = -1;
    float framerate_times[60] = {};
    int framerate_index = 0;
    vector_t<char> temp_buffer;

    context_t(font_atlas_t* atlas) {
      io.Fonts = atlas;
      io.Ctx = this;
      memset((void*)key_owner, 0xFF, sizeof(key_owner));
      memset((void*)key_owner_next, 0xFF, sizeof(key_owner_next));
    }
  };
  extern context_t* gui_context;
  // the tests hear of every item here
  extern void (*g_test_item_add)(id_t id, const fan::rect_t& bb);
  extern void (*g_test_item_info)(id_t id, const char* label);

  struct data_type_info_t {
    size_t size;
    const char* name;
    const char* print_fmt;
    const char* scan_fmt;
  };

  //======================================================= calls
  // The calls.

  context_t* create_context(font_atlas_t* shared_font_atlas = NULL);
  void destroy_context(context_t* ctx = NULL);
  context_t* get_current_context();
  io_t& get_io();
  platform_io_t& get_platform_io();
  style_t& get_style();
  void new_frame();
  void end_frame();
  void render();
  draw_data_t* get_draw_data();
  bool begin(const char* name, bool* p_open = NULL, window_flags_t flags = 0);
  void end();
  bool begin_child(
    const char* str_id, const fan::vec2& size = fan::vec2(0, 0), child_flags_t child_flags = 0, window_flags_t window_flags = 0);
  bool begin_child(
    id_t id, const fan::vec2& size = fan::vec2(0, 0), child_flags_t child_flags = 0, window_flags_t window_flags = 0);
  void end_child();
  bool is_window_appearing();
  bool is_window_focused(focused_flags_t flags = 0);
  bool is_window_hovered(hovered_flags_t flags = 0);
  draw_list_t* get_window_draw_list();
  fan::vec2 get_window_pos();
  fan::vec2 get_window_size();
  float get_window_width();
  float get_window_height();
  void set_next_window_pos(const fan::vec2& pos, cond_t cond = 0, const fan::vec2& pivot = fan::vec2(0, 0));
  void set_next_window_size(const fan::vec2& size, cond_t cond = 0);
  void set_next_window_content_size(const fan::vec2& size);
  void set_next_window_focus();
  void set_next_window_scroll(const fan::vec2& scroll);
  void set_next_window_bg_alpha(float alpha);
  void set_window_focus();
  void set_window_font_scale(float scale);
  void set_window_focus(const char* name);
  float get_scroll_x();
  float get_scroll_y();
  void set_scroll_x(float scroll_x);
  void set_scroll_y(float scroll_y);
  float get_scroll_max_y();
  void set_scroll_here_y(float center_y_ratio = 0.5f);
  void push_font(font_t* font);
  void pop_font();
  void push_style_color(col_t idx, std::uint32_t col);
  void push_style_color(col_t idx, const fan::color& col);
  void pop_style_color(int count = 1);
  void push_style_var(style_var_t idx, float val);
  void push_style_var(style_var_t idx, const fan::vec2& val);
  void pop_style_var(int count = 1);
  void push_item_width(float item_width);
  void pop_item_width();
  void set_next_item_width(float item_width);
  float calc_item_width();
  void push_text_wrap_pos(float wrap_local_pos_x = 0.0f);
  void pop_text_wrap_pos();
  font_t* get_font();
  float get_font_size();
  std::uint32_t get_color_u32(col_t idx, float alpha_mul = 1.0f);
  std::uint32_t get_color_u32(const fan::color& col);
  std::uint32_t get_color_u32(std::uint32_t col, float alpha_mul = 1.0f);
  const fan::color& get_style_color(col_t idx);
  fan::vec2 get_cursor_screen_pos();
  void set_cursor_screen_pos(const fan::vec2& pos);
  fan::vec2 get_content_region_avail();
  fan::vec2 get_cursor_pos();
  float get_cursor_pos_x();
  float get_cursor_pos_y();
  void set_cursor_pos(const fan::vec2& local_pos);
  void set_cursor_pos_x(float local_x);
  void set_cursor_pos_y(float local_y);
  fan::vec2 get_cursor_start_pos();
  void separator();
  void same_line(float offset_from_start_x = 0.0f, float spacing = -1.0f);
  void new_line();
  void spacing();
  void dummy(const fan::vec2& size);
  void indent(float indent_w = 0.0f);
  void unindent(float indent_w = 0.0f);
  void begin_group();
  void end_group();
  void align_text_to_frame_padding();
  float get_text_line_height();
  float get_text_line_height_with_spacing();
  float get_frame_height();
  float get_frame_height_with_spacing();
  void push_id(const char* str_id);
  void push_id(const char* str_id_begin, const char* str_id_end);
  void push_id(const void* ptr_id);
  void push_id(int int_id);
  void pop_id();
  id_t get_id(const char* str_id);
  id_t get_id(const char* str_id_begin, const char* str_id_end);
  id_t get_id(const void* ptr_id);
  id_t get_id(int int_id);
  void text_unformatted(const char* text, const char* text_end = NULL);
  void text(const char* fmt, ...) FAN_GUI_FMTARGS(1);
  void text_disabled(const char* fmt, ...) FAN_GUI_FMTARGS(1);
  bool button(cstr_t label, const fan::vec2& size = fan::vec2(0, 0));
  bool invisible_button(const char* str_id, const fan::vec2& size, button_flags_t flags = 0);
  bool arrow_button(cstr_t str_id, dir_t dir);
  bool checkbox(const char* label, bool* v);
  bool radio_button(const char* label, bool active);
  bool radio_button(const char* label, int* v, int v_button);
  void image(texture_id_t user_texture_id, const fan::vec2& image_size, const fan::vec2& uv0 = fan::vec2(0, 0),
    const fan::vec2& uv1 = fan::vec2(1, 1), const fan::color& tint_col = fan::color(1, 1, 1, 1),
    const fan::color& border_col = fan::color(0, 0, 0, 0));
  bool image_button(const char* str_id, texture_id_t user_texture_id, const fan::vec2& image_size,
    const fan::vec2& uv0 = fan::vec2(0, 0), const fan::vec2& uv1 = fan::vec2(1, 1),
    const fan::color& bg_col = fan::color(0, 0, 0, 0), const fan::color& tint_col = fan::color(1, 1, 1, 1));
  bool begin_combo(const char* label, const char* preview_value, combo_flags_t flags = 0);
  void end_combo();
  bool combo(cstr_t label, int* current_item, const char* const items[], int items_count, int popup_max_height_in_items = -1);
  bool combo(cstr_t label, int* current_item, const char* items_separated_by_zeros, int popup_max_height_in_items = -1);
  bool combo(cstr_t label, int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data, int items_count,
    int popup_max_height_in_items = -1);
  bool drag_float(const char* label, float* v, float v_speed = 1.0f, float v_min = 0.0f, float v_max = 0.0f,
    const char* format = "%.3f", slider_flags_t flags = 0);
  bool drag_float3(const char* label, float v[3], float v_speed = 1.0f, float v_min = 0.0f, float v_max = 0.0f,
    const char* format = "%.3f", slider_flags_t flags = 0);
  bool drag_scalar(const char* label, data_type_t data_type, void* p_data, float v_speed = 1.0f, const void* p_min = NULL,
    const void* p_max = NULL, const char* format = NULL, slider_flags_t flags = 0);
  bool drag_scalar_n(cstr_t label, data_type_t data_type, void* p_data, int components, float v_speed = 1.0f,
    const void* p_min = NULL, const void* p_max = NULL, const char* format = NULL, slider_flags_t flags = 0);
  bool slider_float(const char* label, float* v, float v_min, float v_max, const char* format = "%.3f", slider_flags_t flags = 0);
  bool slider_scalar(const char* label, data_type_t data_type, void* p_data, const void* p_min, const void* p_max,
    const char* format = NULL, slider_flags_t flags = 0);
  bool slider_scalar_n(cstr_t label, data_type_t data_type, void* p_data, int components, const void* p_min, const void* p_max,
    const char* format = NULL, slider_flags_t flags = 0);
  bool input_text(const char* label, char* buf, size_t buf_size, input_text_flags_t flags = 0,
    input_text_callback callback = NULL, void* user_data = NULL);
  bool input_text_multiline(const char* label, char* buf, size_t buf_size, const fan::vec2& size = fan::vec2(0, 0),
    input_text_flags_t flags = 0, input_text_callback callback = NULL, void* user_data = NULL);
  bool input_float(
    cstr_t label, float* v, float step = 0.0f, float step_fast = 0.0f, const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float2(const char* label, float v[2], const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float3(const char* label, float v[3], const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_float4(const char* label, float v[4], const char* format = "%.3f", input_text_flags_t flags = 0);
  bool input_int(cstr_t label, int* v, int step = 1, int step_fast = 100, input_text_flags_t flags = 0);
  bool input_int2(const char* label, int v[2], input_text_flags_t flags = 0);
  bool input_int3(const char* label, int v[3], input_text_flags_t flags = 0);
  bool input_int4(const char* label, int v[4], input_text_flags_t flags = 0);
  bool color_edit3(const char* label, float col[3], color_edit_flags_t flags = 0);
  bool color_edit4(const char* label, float col[4], color_edit_flags_t flags = 0);
  bool tree_node(const char* label);
  bool tree_node(const char* str_id, const char* fmt, ...) FAN_GUI_FMTARGS(2);
  bool tree_node(const void* ptr_id, const char* fmt, ...) FAN_GUI_FMTARGS(2);
  bool tree_node_ex(const char* label, tree_node_flags_t flags = 0);
  bool tree_node_ex(const char* str_id, tree_node_flags_t flags, const char* fmt, ...) FAN_GUI_FMTARGS(3);
  bool tree_node_ex(const void* ptr_id, tree_node_flags_t flags, const char* fmt, ...) FAN_GUI_FMTARGS(3);
  void tree_pop();
  bool collapsing_header(const char* label, tree_node_flags_t flags = 0);
  bool collapsing_header(const char* label, bool* p_visible, tree_node_flags_t flags = 0);
  bool selectable(cstr_t label, bool selected = false, selectable_flags_t flags = 0, const fan::vec2& size = fan::vec2(0, 0));
  bool selectable(cstr_t label, bool* p_selected, selectable_flags_t flags = 0, const fan::vec2& size = fan::vec2(0, 0));
  bool list_box(cstr_t label, int* current_item, const char* const items[], int items_count, int height_in_items = -1);
  bool list_box(cstr_t label, int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data,
    int items_count, int height_in_items = -1);
  bool begin_menu_bar();
  void end_menu_bar();
  bool begin_main_menu_bar();
  void end_main_menu_bar();
  bool begin_menu(cstr_t label, bool enabled = true);
  void end_menu();
  bool menu_item(const char* label, const char* shortcut = NULL, bool selected = false, bool enabled = true);
  bool menu_item(const char* label, const char* shortcut, bool* p_selected, bool enabled = true);
  bool begin_tooltip();
  void end_tooltip();
  bool begin_popup(const char* str_id, window_flags_t flags = 0);
  bool begin_popup_modal(const char* name, bool* p_open = NULL, window_flags_t flags = 0);
  void end_popup();
  void open_popup(const char* str_id, popup_flags_t popup_flags = 0);
  void open_popup(id_t id, popup_flags_t popup_flags = 0);
  void close_current_popup();
  bool is_popup_open(const char* str_id, popup_flags_t flags = 0);
  bool begin_table(const char* str_id, int columns, table_flags_t flags = 0, const fan::vec2& outer_size = fan::vec2(0.0f, 0.0f),
    float inner_width = 0.0f);
  void end_table();
  void table_next_row(table_row_flags_t row_flags = 0, float min_row_height = 0.0f);
  bool table_next_column();
  bool table_set_column_index(int column_n);
  void table_setup_column(cstr_t label, table_column_flags_t flags = 0, float init_width_or_weight = 0.0f, id_t user_id = 0);
  void table_headers_row();
  void columns(int count = 1, const char* id = NULL, bool borders = true);
  void next_column();
  float get_column_width(int column_index = -1);
  void set_column_width(int column_index, float width);
  bool begin_tab_bar(const char* str_id, tab_bar_flags_t flags = 0);
  void end_tab_bar();
  bool begin_tab_item(cstr_t label, bool* p_open = NULL, tab_item_flags_t flags = 0);
  void end_tab_item();
  id_t dock_space_over_viewport(id_t dockspace_id = 0, const viewport_t* viewport = NULL, dock_node_flags_t flags = 0,
    const window_class_t* window_class = NULL);
  void set_next_window_class(const window_class_t* window_class);
  bool begin_drag_drop_source(drag_drop_flags_t flags = 0);
  bool set_drag_drop_payload(const char* type, const void* data, size_t sz, cond_t cond = 0);
  void end_drag_drop_source();
  bool begin_drag_drop_target();
  const payload_t* accept_drag_drop_payload(const char* type, drag_drop_flags_t flags = 0);
  void end_drag_drop_target();
  const payload_t* get_drag_drop_payload();
  void begin_disabled(bool disabled = true);
  void end_disabled();
  void push_clip_rect(const fan::vec2& clip_rect_min, const fan::vec2& clip_rect_max, bool intersect_with_current_clip_rect);
  void pop_clip_rect();
  void set_item_default_focus();
  void set_keyboard_focus_here(int offset = 0);
  bool is_item_hovered(hovered_flags_t flags = 0);
  bool is_item_active();
  bool is_item_clicked(mouse_button_t mouse_button = 0);
  bool is_item_visible();
  bool is_item_edited();
  bool is_item_deactivated_after_edit();
  bool is_item_toggled_open();
  bool is_any_item_hovered();
  bool is_any_item_active();
  id_t get_item_id();
  fan::vec2 get_item_rect_min();
  fan::vec2 get_item_rect_max();
  viewport_t* get_main_viewport();
  draw_list_t* get_background_draw_list(viewport_t* viewport = NULL);
  draw_list_t* get_foreground_draw_list(viewport_t* viewport = NULL);
  double get_time();
  int get_frame_count();
  storage_t* get_state_storage();
  fan::vec2 calc_text_size(
    const char* text, const char* text_end = NULL, bool hide_text_after_double_hash = false, float wrap_width = -1.0f);
  bool is_key_down(key_t key);
  bool is_key_pressed(key_t key, bool repeat = true);
  bool is_mouse_down(mouse_button_t button);
  bool is_mouse_clicked(mouse_button_t button, bool repeat = false);
  bool is_mouse_double_clicked(mouse_button_t button = 0);
  bool is_mouse_hovering_rect(const fan::vec2& r_min, const fan::vec2& r_max, bool clip = true);
  bool is_mouse_pos_valid(const fan::vec2* mouse_pos = NULL);
  fan::vec2 get_mouse_pos();
  bool is_mouse_dragging(mouse_button_t button = 0, float lock_threshold = -1.0f);
  fan::vec2 get_mouse_drag_delta(mouse_button_t button = 0, float lock_threshold = -1.0f);
  void reset_mouse_drag_delta(mouse_button_t button = 0);
  mouse_cursor_t get_mouse_cursor();
  void set_mouse_cursor(mouse_cursor_t cursor_type);
  void set_next_frame_want_capture_mouse(bool want_capture_mouse);
  const char* get_clipboard_text();
  void set_clipboard_text(const char* text);
  void set_text_outline(float thickness, std::uint32_t color);
  void set_text_subpixel(bool enabled);
  // a list's shapes for the graphics card, with the letters on whole pixels
  void copy_shapes(draw_shape_t* to, const draw_list_t* list, const draw_data_t* data);
  void set_text_outline_shadow(bool shadow);
  void set_soft_widgets(bool soft);
  bool get_soft_widgets();
  float soft_animate(id_t id, float target, float speed = 14.0f);
  void set_animation_speed(float times);
  float get_animation_speed();
  void fade_in_window(bool with_background = true);
  void set_next_slider_stops(const float* stops, int count);
  void push_text_outline_off();
  void pop_text_outline_off();
  fan::vec2 get_content_region_max();
  fan::vec2 get_window_content_region_min();
  fan::vec2 get_window_content_region_max();

  // for own widgets
  inline window_t* get_current_window() {
    context_t& g = *gui_context;
    g.current_window->write_accessed = true;
    return g.current_window;
  }
  window_t* find_window_by_name(const char* name);
  void bring_window_to_focus_front(window_t* window);
  void bring_window_to_display_front(window_t* window);
  void set_scroll_x(window_t* window, float scroll_x);
  void set_scroll_y(window_t* window, float scroll_y);
  void clear_active_id();
  void keep_alive_id(id_t id);
  void mark_item_edited(id_t id);
  void push_override_id(id_t id);
  void item_size(const fan::vec2& size, float text_baseline_y = -1.0f);
  inline void item_size(const fan::rect_t& bb, float text_baseline_y = -1.0f) { item_size(bb.get_size(), text_baseline_y); }
  bool item_add(const fan::rect_t& bb, id_t id, const fan::rect_t* nav_bb = NULL, item_flags_t extra_flags = 0);
  bool item_hoverable(const fan::rect_t& bb, id_t id, item_flags_t item_flags);
  void close_popup_to_level(int remaining, bool restore_focus_to_window_under_popup);
  bool is_popup_open(id_t id, popup_flags_t popup_flags);
  void set_key_owner(key_t key, id_t owner_id, input_flags_t flags = 0);
  bool is_key_down(key_t key, id_t owner_id);
  bool is_key_pressed(key_t key, input_flags_t flags, id_t owner_id = 0);
  bool is_mouse_down(mouse_button_t button, id_t owner_id);
  bool is_mouse_clicked(mouse_button_t button, input_flags_t flags, id_t owner_id = 0);
  bool is_mouse_double_clicked(mouse_button_t button, id_t owner_id);
  bool is_drag_drop_active();
  void render_frame(fan::vec2 p_min, fan::vec2 p_max, std::uint32_t fill_col, bool borders = true, float rounding = 0.0f);
  const char* find_rendered_text_end(const char* text, const char* text_end = NULL);
  bool button_behavior(const fan::rect_t& bb, id_t id, bool* out_hovered, bool* out_held, button_flags_t flags = 0);
  const data_type_info_t* data_type_get_info(data_type_t data_type);
  int data_type_format_string(char* buf, int buf_size, data_type_t data_type, const void* p_data, const char* format);
  inline bool temp_input_is_active(id_t id) {
    context_t& g = *gui_context;
    return (g.active_id == id && g.temp_input_id == id);
  }

  //======================================================= the window
  // The gui's input from a GLFW window: mouse, keys, letters, cursor, clipboard. Also in the browser (fan/web/engine/glfw_web.cpp)

  void glfw_init(GLFWwindow* window); // the callbacks already set are still called
  void glfw_shutdown();
  void glfw_new_frame(); // before new_frame
  // the gamepad moves the focus in the next frame, also without config_flags_nav_enable_gamepad: for a menu, while it is open
  void ask_gamepad_nav();

#if defined(FAN_GUI_WGPU)
  // Draws the gui with WebGPU (the browser)

  void wgpu_check(WGPUDevice device); // first
  bool wgpu_has_subpixel_text(); // the browser can blend each colour by itself
  void wgpu_init(WGPUDevice device, WGPUTextureFormat target);
  void wgpu_shutdown();
  void wgpu_render(draw_data_t* data, WGPURenderPassEncoder pass);
#endif

}

//======================================================= only for the core's own files
namespace fan::graphics::gui::core {

  inline void g_test_info(id_t id, const char* label) {
    if (gui_context->test_engine_hook_items && g_test_item_info) { g_test_item_info(id, label); }
  }

  inline constexpr float windows_hover_padding = 4.0f;

  //--- gui_core.cpp: windows
  void set_current_window(window_t* window);
  window_t* find_window_by_id(id_t id);
  void focus_window(window_t* window, focus_request_flags_t flags = 0); // null: none
  void focus_top_most_window_under_one(window_t* under, window_t* ignore);
  void start_mouse_moving_window(window_t* window);
  void set_window_pos(window_t* window, const fan::vec2& pos, cond_t cond = 0);
  void set_window_size(window_t* window, const fan::vec2& size, cond_t cond = 0);
  bool is_window_child_of(window_t* window, window_t* parent, bool popups, bool docks);
  bool is_window_within_begin_stack_of(window_t* window, window_t* parent);
  bool is_window_above(window_t* above, window_t* below);
  bool is_window_content_hoverable(window_t* window, hovered_flags_t flags = 0);
  bool begin_child_ex(const char* name, id_t id, const fan::vec2& size, child_flags_t child_flags, window_flags_t flags);
  void set_next_window_size_constraints(const fan::vec2& min, const fan::vec2& max);
  void set_next_window_collapsed(bool collapsed, cond_t cond = 0);
  std::uint32_t get_window_bg_color(window_t* window);
  window_t* get_top_most_popup_modal();
  void mark_ini_settings_dirty();
  void render_window_title_bar(window_t* window, const fan::rect_t& bar, const char* name, bool* p_open); // its text and buttons
  //--- popups
  void open_popup_ex(id_t id, popup_flags_t flags = 0);
  bool begin_popup_ex(id_t id, window_flags_t flags); // name "##Popup_%08x"
  bool begin_popup_menu_ex(id_t id, const char* label, window_flags_t flags); // name "%s###Menu_%02d", by depth
  void close_popups_over_window(window_t* window, bool restore_focus);
  fan::vec2 find_best_window_pos_for_popup_ex(const fan::vec2& ref, const fan::vec2& size, dir_t* last_dir,
    const fan::rect_t& outer, const fan::rect_t& avoid, popup_position_policy_t policy);
  fan::rect_t get_popup_allowed_extent_rect(window_t* window);
  fan::vec2 calc_window_next_auto_fit_size(window_t* window);
  //--- layout
  void item_size_keep(); // nothing drawn, the line stays
  fan::vec2 calc_item_size(fan::vec2 size, float default_w, float default_h);
  float calc_wrap_width_for_pos(const fan::vec2& pos, float wrap_pos_x);
  void push_multi_items_widths(int components, float full_width);
  void separator_ex(separator_flags_t flags, float thickness = 1.0f);
  void set_scroll_from_pos_x(window_t* window, float local_x, float center);
  void set_scroll_from_pos_y(window_t* window, float local_y, float center);
  fan::vec2 calc_next_scroll(window_t* window); // with the target taken in
  void set_window_clip_rect_before_set_channel(window_t* window, const fan::rect_t& rect);
  //--- items
  void set_active_id(id_t id, window_t* window);
  void set_hovered_id(id_t id);
  bool is_clipped_ex(const fan::rect_t& bb, id_t id);
  void set_last_item_data(id_t id, item_flags_t flags, item_status_flags_t status, const fan::rect_t& rect);
  void push_item_flag(item_flags_t flag, bool on);
  void pop_item_flag();
  bool is_item_focused();
  bool is_item_deactivated();
  void set_tooltip(const char* fmt, ...) FAN_GUI_FMTARGS(1);
  //--- keyboard
  void set_nav_id(id_t id, window_t* window); // focus is on it now, not shown
  void set_nav_cursor_visible_after_move();
  void render_nav_cursor(const fan::rect_t& bb, id_t id, nav_render_cursor_flags_t flags = 0);
  bool is_key_chord_pressed(key_chord_t chord, bool repeat = false); // exactly those modifiers
  int calc_typematic_repeat_amount(float t0, float t1, float delay, float rate);
  bool is_key_released(key_t key);
  bool is_mouse_released(mouse_button_t button);
  bool is_mouse_drag_past_threshold(mouse_button_t button, float threshold = -1.0f);
  float get_nav_tweak_pressed_amount(axis_t axis); // arrows on an active slider: -1, 0, 1 with repeat
  //--- drawing
  void render_text(fan::vec2 pos, const char* text, const char* text_end = NULL, bool hide_after_hash = true);
  void render_text_wrapped(fan::vec2 pos, const char* text, const char* text_end, float wrap_width);
  void render_text_clipped(const fan::vec2& min, const fan::vec2& max, const char* text, const char* text_end,
    const fan::vec2* size_if_known, const fan::vec2& align = fan::vec2(0, 0), const fan::rect_t* clip = NULL);
  void render_text_clipped_ex(draw_list_t* list, const fan::vec2& min, const fan::vec2& max, const char* text,
    const char* text_end, const fan::vec2* size_if_known, const fan::vec2& align = fan::vec2(0, 0),
    const fan::rect_t* clip = NULL);
  void render_text_ellipsis(draw_list_t* list, const fan::vec2& min, const fan::vec2& max, float clip_max_x, float ellipsis_max_x,
    const char* text, const char* text_end, const fan::vec2* size_if_known);
  void render_frame_border(fan::vec2 min, fan::vec2 max, float rounding = 0.0f);
  void render_color_rect_with_alpha_checkerboard(draw_list_t* list, fan::vec2 min, fan::vec2 max, std::uint32_t fill, float grid,
    fan::vec2 grid_offset, float rounding = 0.0f, draw_flags_t flags = 0);
  void render_arrow(draw_list_t* list, fan::vec2 pos, std::uint32_t col, dir_t dir, float scale = 1.0f);
  void render_bullet(draw_list_t* list, fan::vec2 pos, std::uint32_t col);
  void render_check_mark(draw_list_t* list, fan::vec2 pos, std::uint32_t col, float size);
  const char* format_temp(const char** end, const char* fmt, va_list args); // in g.TempBuffer
  void add_draw_list_to_draw_data_ex(draw_data_t* data, vector_t<draw_list_t*>* out, draw_list_t* list);
  //--- drag and drop
  void clear_drag_drop();
  bool begin_drag_drop_target_custom(const fan::rect_t& bb, id_t id);
  //--- the settings file, the parts others keep in it
  struct settings_part_t {
    const char* type;
    void (*clear)();
    void* (*open)(const char* name);
    void (*line)(void* entry, const char* line);
    void (*write)(vector_t<char>* out);
    void (*apply)();
  };
  void add_settings_part(const settings_part_t& part); // before the file is read: from *Startup below
  void append_f(vector_t<char>* out, const char* fmt, ...) FAN_GUI_FMTARGS(2); // no 0 at the end

  //--- gui_widgets.cpp
  void text_ex(const char* text, const char* text_end = NULL, bool long_text = true);
  void text_v(const char* fmt, va_list args) FAN_GUI_FMTLIST(1);
  bool button_ex(const char* label, const fan::vec2& size = fan::vec2(0, 0), button_flags_t flags = 0);
  bool arrow_button_ex(const char* str_id, dir_t dir, fan::vec2 size, button_flags_t flags = 0);
  bool close_button(id_t id, const fan::vec2& pos);
  bool collapse_button(id_t id, const fan::vec2& pos, dock_node_t* node); // node: opens its menu, drags it out
  void scrollbar(axis_t axis); // of the current window
  id_t get_window_scrollbar_id(window_t* window, axis_t axis);
  bool splitter_behavior(const fan::rect_t& bb, id_t id, axis_t axis, float* size1, float* size2, float min_size1,
    float min_size2, float hover_extend = 0.0f, float hover_delay = 0.0f, std::uint32_t bg_col = 0);
  bool drag_behavior(
    id_t id, data_type_t type, void* v, float speed, const void* min, const void* max, const char* format, slider_flags_t flags);
  bool tree_node_behavior(id_t id, tree_node_flags_t flags, const char* label, const char* label_end = NULL);
  void tree_push_override_id(id_t id);
  int data_type_compare(data_type_t type, const void* a, const void* b);
  bool data_type_clamp(data_type_t type, void* v, const void* min, const void* max);
  void data_type_apply_op(data_type_t type, int op, void* out, const void* a, const void* b);
  bool data_type_apply_from_text(const char* text, data_type_t type, void* v, const char* format, void* v_when_empty = NULL);
  void rgb_to_hsv(float r, float g, float b, float& h, float& s, float& v);
  void hsv_to_rgb(float h, float s, float v, float& r, float& g, float& b);
  //--- gui_tabs.cpp
  bool begin_tab_bar_ex(tab_bar_t* bar, const fan::rect_t& bb, tab_bar_flags_t flags);
  bool tab_item_ex(tab_bar_t* bar, const char* label, bool* p_open, tab_item_flags_t flags, window_t* docked_window);
  tab_item_t* tab_bar_find_tab_by_id(tab_bar_t* bar, id_t id);
  const char* tab_bar_get_tab_name(tab_bar_t* bar, tab_item_t* tab);
  void tab_bar_add_tab(tab_bar_t* bar, tab_item_flags_t flags, window_t* window);
  void tab_bar_remove_tab(tab_bar_t* bar, id_t id);
  void tab_bar_queue_reorder_from_mouse_pos(tab_bar_t* bar, tab_item_t* tab, fan::vec2 mouse);
  fan::vec2 tab_item_calc_size(const char* label, bool has_close_button_or_mark);
  void tab_item_background(draw_list_t* list, const fan::rect_t& bb, tab_item_flags_t flags, std::uint32_t col);
  //--- gui_edit.cpp
  bool input_scalar(const char* label, data_type_t type, void* v, const void* step = NULL, const void* step_fast = NULL,
    const char* format = NULL, input_text_flags_t flags = 0);
  bool input_scalar_n(const char* label, data_type_t type, void* v, int components, const void* step = NULL,
    const void* step_fast = NULL, const char* format = NULL, input_text_flags_t flags = 0);
  bool temp_input_scalar(const fan::rect_t& bb, id_t id, const char* label, data_type_t type, void* v, const char* format,
    const void* min = NULL, const void* max = NULL); // a slider that is typed in
  void edit_shutdown();
  //--- gui_table.cpp
  void table_startup();
  void table_shutdown();
  void table_new_frame();
  void table_push_background_channel(); // to draw over all columns
  void table_pop_background_channel();
  void push_columns_background();
  void pop_columns_background();
  table_t* table_of_window(window_t* window); // the one its cells are drawn for, NULL: none
  void columns_forget(window_t* window);
  void table_end_row(table_t* table); // of the current one when null and inside a row
  //--- gui_dock.cpp
  void dock_startup();
  void dock_shutdown();
  void dock_new_frame(); // after input, before windows
  void dock_end_frame();
  void dock_begin_window(window_t* window, bool* p_open); // sets DockIsActive, DockTabIsVisible, Pos, Size, Flags
  bool dock_wants_own_tab_bar(window_t* window);
  void dock_undock_requested(); // before the hovered window is looked for
  bool dock_window_hole(window_t* window, const fan::vec2& pos); // the empty middle that lets the mouse through
  void render_window_outer_borders(window_t* window);
  extern void (*dock_rename_saved)(id_t from, id_t to); // of windows not made yet. to 0: undocked
  extern int (*dock_count_saved)(id_t id);
  void dock_set_window(window_t* window, id_t dock_id, cond_t cond);
  void dock_drag_window(window_t* window); // it is being moved: from Begin
  void dock_drop_target(window_t* window); // another one is being moved: from Begin
  void start_mouse_moving_window_or_node(window_t* window, dock_node_t* node, bool undock);
  dock_node_t* dock_find_node(id_t id);

  // fan's soft look, see SetSoftWidgets
  extern bool g_soft_widgets;
}
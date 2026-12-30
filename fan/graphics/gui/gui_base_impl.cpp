module;

#if defined (FAN_WINDOW)

#if defined(FAN_GUI)
  #include <float.h>
  #include <stdarg.h>
  #include <stddef.h>
  #include <stdint.h>
  #include <stdio.h>
  #if defined(FAN_GUI_WGPU)
    #include <webgpu/webgpu.h>
  #else
    #include <vulkan/vulkan.h>
  #endif
  #ifndef GLFW_INCLUDE_NONE
    #define GLFW_INCLUDE_NONE
  #endif
  #include <GLFW/glfw3.h>
#endif

#endif

module fan.graphics.gui.base;

#if defined (FAN_WINDOW)

import std;

#if defined(FAN_GUI)

#if defined(FAN_AUDIO)
import fan.audio;
#endif

import fan.types.fstring;
import fan.types.vector;
import fan.types.color;
import fan.types.matrix;
import fan.math;
import fan.print.error;
import fan.print;
import fan.io.file;
import fan.i18n;
import fan.graphics.common_context;
import fan.graphics.gui.core;
#if !defined(FAN_GUI_WGPU)
import fan.graphics.gui.vulkan;
#endif
import fan.graphics.gui.gizmo;
import fan.graphics.gui.types;
import fan.window.input;
#if defined(FAN_TEST)
import fan.test.mode;
#endif

namespace fan::graphics::gui {
  namespace detail {

    struct input_text_callback_user_data_t {
      std::string* str;
      input_text_callback_t chain_callback;
      void* chain_callback_user_data;
    };

    inline int input_text_callback(core::input_text_callback_data_t* data) {
      auto* user_data = static_cast<input_text_callback_user_data_t*>(data->UserData);
      if (data->event_flag == core::input_text_flags_callback_resize) {
        std::string* str = user_data->str;
        str->resize(data->buf_text_len);
        data->buf = const_cast<char*>(str->c_str());
      }
      else if (user_data->chain_callback) {
        data->UserData = user_data->chain_callback_user_data;
        return user_data->chain_callback(data);
      }
      return 0;
    }

    inline auto& want_io_ignore_list() {
      static std::unordered_map<std::string_view, bool> list;
      return list;
    }

    inline std::vector<std::string> split_drag_drop_payload(std::string_view payload, char separator) {
      std::vector<std::string> values;
      std::string current;
      for (char c : payload) {
        if (c == separator) {
          if (!current.empty()) {
            values.push_back(std::move(current));
            current.clear();
          }
        }
        else {
          current += c;
        }
      }
      if (!current.empty()) {
        values.push_back(std::move(current));
      }
      return values;
    }

    inline void receive_drag_drop_target_impl(const char* id, std::function<void(std::string)> receive_func) {
      if (core::begin_drag_drop_target()) {
        if (const core::payload_t* payload = core::accept_drag_drop_payload(id)) {
          std::string utf8(static_cast<const char*>(payload->data), payload->data_size - 1);
          receive_func(std::move(utf8));
        }
        core::end_drag_drop_target();
      }
    }

    inline bool image_button_img_impl(const char* str_id,
      fan::graphics::image_t img,
      const fan::vec2& size,
      const fan::vec2& uv0,
      const fan::vec2& uv1,
      int frame_padding,
      const fan::color& bg_col,
      const fan::color& tint_col) {
      texture_id_t tex = static_cast<texture_id_t>(fan::graphics::ctx()->image_get_handle(fan::graphics::ctx(), img));
      fan::vec4 bg(bg_col.r, bg_col.g, bg_col.b, bg_col.a);
      fan::vec4 tint(tint_col.r, tint_col.g, tint_col.b, tint_col.a);
      return core::image_button(str_id, tex, fan::vec2(size.x, size.y),
        fan::vec2(uv0.x, uv0.y), fan::vec2(uv1.x, uv1.y),
        bg, tint);
    }

    bool toggle_button_impl(const char* str, bool* v) {
      core::text("%s", str);
      core::same_line();

      fan::vec2 p = core::get_cursor_screen_pos();
      core::draw_list_t* draw_list = core::get_window_draw_list();

      f32_t height = core::get_frame_height();
      f32_t width = height * 1.55f;
      f32_t radius = height * 0.50f;

      char id_buf[256];
      std::snprintf(id_buf, sizeof(id_buf), "##%s", str);
      bool changed = core::invisible_button(id_buf, fan::vec2(width, height), core::button_flags_enable_nav);
      if (changed)
        *v = !*v;
      std::uint32_t col_bg;
      if (core::is_item_hovered())
        col_bg = *v ? core::col32(145 + 20, 211, 68 + 20, 255) : core::col32(218 - 20, 218 - 20, 218 - 20, 255);
      else
        col_bg = *v ? core::col32(145, 211, 68, 255) : core::col32(218, 218, 218, 255);

      draw_list->add_rect_filled(p, fan::vec2(p.x + width, p.y + height), col_bg, height * 0.5f);
      draw_list->add_circle_filled(fan::vec2(*v ? (p.x + width - radius) : (p.x + radius), p.y + radius), radius - 1.5f, core::col32(255, 255, 255, 255));

      return changed;
    }

    #if defined(FAN_AUDIO)
    #endif

    void text_outlined_at_impl(const char* text, const char* text_end, const fan::vec2& screen_pos, const fan::color& color, const fan::color& outline_color) {
      constexpr f32_t outline_thickness = 1.5f;
      constexpr fan::vec2 outline_offsets[] = {
        {0, -outline_thickness},
        {-outline_thickness, 0},
        {outline_thickness, 0},
        {0, outline_thickness}
      };

      core::draw_list_t* dl = core::get_window_draw_list();
      std::uint32_t outline_u32 = outline_color.get_gui_color();
      std::uint32_t color_u32 = color.get_gui_color();

      for (const auto& off : outline_offsets) {
        dl->add_text(fan::vec2(screen_pos.x + off.x, screen_pos.y + off.y), outline_u32, text, text_end);
      }
      dl->add_text(fan::vec2(screen_pos.x, screen_pos.y), color_u32, text, text_end);
    }

    void tooltip_impl(const char* text, const char* text_end, bool show) {
      if (!show) return;
      gui::begin_tooltip();
      core::text_unformatted(text, text_end);
      gui::end_tooltip();
    }

    template <auto EditFunc, typename L, typename T>
    bool color_edit_impl(L label, T* color, gui::color_edit_flags_t flags) {
      bool ret = EditFunc(label, color->data(), (core::color_edit_flags_t)(flags & ~gui::color_edit_flags_init_once));
      if (flags & gui::color_edit_flags_init_once) {
        core::id_t id = core::get_id(label);
        if (!core::get_state_storage()->get_bool(id)) {
          core::get_state_storage()->set_bool(id, true);
          ret = true;
        }
      }
      return ret;
    }

    template <auto EditFunc, typename T>
    bool color_edit_impl(T* color, gui::color_edit_flags_t flags) {
      push_id(color);
      bool ret = color_edit_impl<EditFunc>("##", color, flags);
      pop_id();
      return ret;
    }

  } // namespace detail

  topmost_window_data_t& topmost_data() {
    static topmost_window_data_t d;
    return d;
  }
  void enforce_topmost() {
    core::context_t* g = core::get_current_context();
    if (!g) return;

    auto& data = topmost_data();

    for (const auto& name : data.windows) {
      core::window_t* w = core::find_window_by_name(name.c_str());
      if (!w || !w->was_active) continue;

      core::bring_window_to_display_front(w);
      core::bring_window_to_focus_front(w);
    }

    // an open popup (a prompt, a menu) stays above the topmost windows too, else it ends up behind them
    for (const core::popup_data_t& popup : g->open_popup_stack) {
      if (popup.window && popup.window->was_active) {
        core::bring_window_to_display_front(popup.window);
      }
    }
  }

  // the corner radius set_default_style gave windows, -1 while it wasn't used
  static f32_t default_window_rounding = -1.f;

  bool begin(str_view_t window_name, bool* p_open, window_flags_t flags) {
    // bars, overlays and full-window menus have no title bar and reach the edges of the screen: square, unless the
    // program picked a rounding itself
    f32_t& rounding = core::get_style().WindowRounding;
    struct restore_t {
      f32_t& value;
      f32_t before;
      ~restore_t() { value = before; }
    } restore{rounding, rounding};
    if ((flags & core::window_flags_no_title_bar) && rounding == default_window_rounding) {
      rounding = 0.f;
    }
    bool is_topmost = flags & window_flags_topmost;
    flags &= ~window_flags_topmost;

    if (is_topmost) {
      topmost_data().register_window(window_name);

      flags |= core::window_flags_no_bring_to_front_on_focus;
      flags |= core::window_flags_no_focus_on_appearing;
    }
    else {
      topmost_data().unregister_window(window_name);
    }

    if (flags & window_flags_no_title_bar) {
      core::window_class_t window_class;
      window_class.dock_node_flags_override_set = core::dock_no_tab_bar;
      core::set_next_window_class(&window_class);
    }
    if (flags & window_flags_override_input) {
      detail::want_io_ignore_list()[window_name] = true;
    }
    bool result = core::begin(fan::ct_string(window_name), p_open, flags);
    return result;
  }

  bool begin_child(str_view_t window_name, const fan::vec2& size, child_window_flags_t child_window_flags, window_flags_t window_flags) {
    return core::begin_child(fan::ct_string(window_name),
      fan::vec2(size.x, size.y),
      child_window_flags,
      window_flags);
  }

  bool begin_tab_bar(str_view_t tab_bar_name, window_flags_t window_flags) {
    return core::begin_tab_bar(fan::ct_string(tab_bar_name), window_flags);
  }

  bool collapsing_header(str_view_t label, bool* p_open, tree_node_flags_t flags) {
    return core::collapsing_header(label, p_open, flags);
  }

  bool menu_item(str_view_t label, std::string_view shortcut, bool selected, bool enabled) {
    const char* sc = shortcut.empty() ? nullptr : shortcut.data();
    return core::menu_item(label, sc, selected, enabled);
  }

  bool begin_combo(str_view_t label, std::string_view preview_value, int flags) {
    return core::begin_combo(label, fan::ct_string(preview_value), flags);
  }

  window_t::window_t(str_view_t window_name, bool* p_open, window_flags_t window_flags)
    : is_open(begin(window_name, p_open, window_flags)) {}

  window_t::~window_t() {
    end();
  }

  window_t::operator bool() const {
    return is_open;
  }

  child_window_t::child_window_t(str_view_t window_name, const fan::vec2& size, child_window_flags_t window_flags)
    : is_open(begin_child(window_name, size, window_flags)) {}

  child_window_t::~child_window_t() {
    end_child();
  }

  child_window_t::operator bool() const {
    return is_open;
  }

  table_t::table_t(str_view_t str_id, int columns, table_flags_t flags, const fan::vec2& outer_size, f32_t inner_width)
    : is_open(begin_table(str_id, columns, flags, outer_size, inner_width)) {}

  table_t::~table_t() {
    end_table();
  }

  table_t::operator bool() const {
    return is_open;
  }

  viewport_rect_t get_viewport_rect() {
    viewport_rect_t vr;
    core::viewport_t* vp = core::get_main_viewport();
    vr.position = fan::vec2(vp->pos.x, vp->pos.y);
    vr.size = fan::vec2(vp->size.x, vp->size.y);
    return vr;
  }

  void set_viewport(fan::graphics::viewport_t viewport) {
    viewport_rect_t main_viewport = get_viewport_rect();
    fan::vec2 wnd_pos = get_window_pos();
    fan::vec2 wnd_size = get_window_size();

    fan::vec2 windowPosRelativeToMainViewport;
    windowPosRelativeToMainViewport.x = wnd_pos.x - main_viewport.position.x;
    windowPosRelativeToMainViewport.y = wnd_pos.y - main_viewport.position.y;

    fan::vec2 viewport_size = fan::vec2(wnd_size.x, wnd_size.y);
    fan::vec2 viewport_pos = windowPosRelativeToMainViewport;

    fan::vec2 window_size = fan::graphics::get_window().get_size();
    fan::graphics::viewport_set(
      viewport,
      viewport_pos,
      viewport_size
    );
  }

  void set_viewport_impl(const fan::graphics::render_view_t& render_view, f32_t sx, f32_t sy) {
    set_viewport(render_view.viewport);
    auto& cam = fan::graphics::camera_get(render_view.camera);
    if (!cam.original_coordinates[0] && !cam.original_coordinates[1] && !cam.original_coordinates[2] && !cam.original_coordinates[3]) {
      cam.original_coordinates = cam.coordinates.v;
    }
    fan::graphics::camera_set_ortho(
      render_view.camera,
      fan::vec2(cam.original_coordinates.x * sx, cam.original_coordinates.y * sx),
      fan::vec2(cam.original_coordinates.z * sy, cam.original_coordinates.w * sy)
    );
  }

  void set_viewport(const fan::graphics::render_view_t& render_view) {
    fan::vec2 win = get_window_size();
    auto& cam = fan::graphics::camera_get(render_view.camera);
    if (!cam.original_coordinates[0] && !cam.original_coordinates[1] && !cam.original_coordinates[2] && !cam.original_coordinates[3]) {
      cam.original_coordinates = cam.coordinates.v;
    }
    f32_t orig_w = cam.original_coordinates.y - cam.original_coordinates.x;
    f32_t orig_h = cam.original_coordinates.w - cam.original_coordinates.z;
    set_viewport_impl(render_view, win.x / orig_w, win.y / orig_h);
  }

  fan::vec2 get_mouse_pos() {
    fan::vec2 p = core::get_mouse_pos();
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 get_content_region_avail() {
    fan::vec2 v = core::get_content_region_avail();
    return fan::vec2(v.x, v.y);
  }

  fan::vec2 get_content_region_max() {
    fan::vec2 v = core::get_content_region_max();
    return fan::vec2(v.x, v.y);
  }

  fan::vec2 get_item_rect_min() {
    fan::vec2 v = core::get_item_rect_min();
    return fan::vec2(v.x, v.y);
  }

  fan::vec2 get_item_rect_max() {
    fan::vec2 v = core::get_item_rect_max();
    return fan::vec2(v.x, v.y);
  }

  void push_id(str_view_t str_id) {
    core::push_id(fan::ct_string(str_id));
  }

  void push_id(int int_id) {
    core::push_id(int_id);
  }

  void push_id(const void* ptr_id) {
    core::push_id(ptr_id);
  }

  bool is_item_held(int mouse_button) {
    if (core::is_drag_drop_active()) {
      return false;
    }
    return core::is_mouse_down(mouse_button) && is_item_hovered(hovered_flags_rect_only);
  }

  void set_tooltip(std::string_view tooltip) {
    // one long line (the phone upload hint, an update notice) ran off the screen: wrap it before it gets there
    // sized for its own text: a window has the size of what it held a frame ago, so going from one tooltip to another
    // the box of the old one flashed around the new text
    if (!tooltip.empty()) {
      core::set_next_window_content_size(core::calc_text_size(tooltip.data(), tooltip.data() + tooltip.size(), false, 700.f));
    }
    core::begin_tooltip();
    core::push_text_wrap_pos(core::get_cursor_pos_x() + 700.f);
    core::text_unformatted(tooltip.data(), tooltip.data() + tooltip.size());
    core::pop_text_wrap_pos();
    core::end_tooltip();
  }

  bool begin_table(str_view_t str_id, int columns, table_flags_t flags, const fan::vec2& outer_size, f32_t inner_width) {
    return core::begin_table(fan::ct_string(str_id), columns, flags,
      outer_size, inner_width);
  }

  void set_font(f32_t size) {
    gui::push_font(get_font(size));
  }

  fan::vec2 calc_text_size(std::string_view text, const char* text_end, bool hide_text_after_double_hash, f32_t wrap_width) {
    fan::vec2 s = core::calc_text_size(text.data(),
      text_end ? text_end : text.data() + text.size(),
      hide_text_after_double_hash,
      wrap_width);
    return fan::vec2(s.x, s.y);
  }

  fan::vec2 get_text_size(std::string_view text, const char* text_end, bool hide_text_after_double_hash, f32_t wrap_width) {
    return calc_text_size(text, text_end, hide_text_after_double_hash, wrap_width);
  }

  fan::vec2 text_size(std::string_view text, const char* text_end, bool hide_text_after_double_hash, f32_t wrap_width) {
    return calc_text_size(text, text_end, hide_text_after_double_hash, wrap_width);
  }

  fan::vec2 get_cursor_pos() {
    fan::vec2 p = core::get_cursor_pos();
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 get_cursor_screen_pos() {
    fan::vec2 p = core::get_cursor_screen_pos();
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 get_cursor_start_pos() {
    fan::vec2 p = core::get_cursor_start_pos();
    return fan::vec2(p.x, p.y);
  }

  void set_window_focus(str_view_t name) {
    core::set_window_focus(fan::ct_string(name));
  }

  int render_window_flags() {
    return window_flags_no_title_bar | window_flags_no_background | window_flags_override_input;
  }

  fan::vec2 get_window_content_region_min() {
    fan::vec2 v = core::get_window_content_region_min();
    return fan::vec2(v.x, v.y);
  }

  fan::vec2 get_window_content_region_max() {
    fan::vec2 v = core::get_window_content_region_max();
    return fan::vec2(v.x, v.y);
  }

  static bool g_want_io = false;

  bool want_io() {
    if (force_want_io_for_frame()) return true;
    if (g_want_io) return true;

    core::context_t* g = core::get_current_context();
    if (!g) return false;

    bool is_hovered = core::is_window_hovered(core::hovered_flags_any_window) || core::is_any_item_hovered() || core::is_any_item_active();
    if (!is_hovered) return false;

    if (g->hovered_window) {
      std::string name = g->hovered_window->name;
      if (name.rfind("WindowOverViewport_", 0) == 0 || detail::want_io_ignore_list().count(name)) {
        return false;
      }
    }

    return true;
  }

  bool& force_want_io_for_frame() {
    static bool g_force_io = false;
    return g_force_io;
  }

  void set_want_io(bool flag, bool op_or) {
    if (force_want_io_for_frame()) {
      g_want_io = true;
      return;
    }

    core::context_t* g = core::get_current_context();

    if (g->nav_window) {
      std::string nav_window_name = g->nav_window->name;
      if (nav_window_name.rfind("WindowOverViewport_", 0) == 0) {
        g_want_io = false;
        return;
      }
    }

    if (g->nav_window && detail::want_io_ignore_list().find(g->nav_window->name) != detail::want_io_ignore_list().end()) {
      g_want_io = false;
      return;
    }
    if (g->hovered_window) {
      std::string nav_window_name = g->hovered_window->name;
      if (nav_window_name.rfind("WindowOverViewport_", 0) == 0) {
        g_want_io = false;
        return;
      }
    }

    if (g->hovered_window && detail::want_io_ignore_list().find(g->hovered_window->name) != detail::want_io_ignore_list().end()) {
      g_want_io = false;
      return;
    }
    g_want_io = op_or ? (g_want_io | flag) : flag;
  }

  fan::vec2 get_mouse_drag_delta(int button, f32_t lock_threshold) {
    fan::vec2 d = core::get_mouse_drag_delta(button, lock_threshold);
    return fan::vec2(d.x, d.y);
  }


  bool button(str_view_t label, const fan::vec2& size, f32_t font_size, font::type_t font_type) {
    font_scope_t _(font_size, font_type);
    return button(label, size);
  }

  bool button_centered(fan::str_view_t label, const fan::graphics::gui::button_centered_args_t& args) {
    fan::vec2 s = args.size.x == 0
      ? core::calc_text_size(label.data(), label.data() + label.size()) + get_frame_padding() * 2.0f
      : fan::vec2(args.size.x, args.size.y);

    fan::vec2 pos = core::get_cursor_pos();
    if (args.affects_axis.x) pos.x = (core::get_window_size().x - s.x) * 0.5f;
    if (args.affects_axis.y) pos.y = core::get_window_size().y * 0.5f - s.y * 0.5f;

    core::set_cursor_pos(pos + args.offset);
    return core::button(label.data(), fan::vec2(s.x, s.y));
  }

  bool button_fill(str_view_t label) {
    return button(label, {-1.f, 0.f});
  }

  f32_t calc_button_width(str_view_t label) {
    return calc_text_size(label).x + get_style().FramePadding.x * 2;
  }

  bool invisible_button(str_view_t label, const fan::vec2& size) {
    return core::invisible_button(label, fan::vec2(size.x, size.y));
  }

  void text_disabled(std::string_view text) {
    core::text_disabled("%.*s", (int)text.size(), text.data());
  }

  void text(std::string_view str, const text_style_t& style) {
    bool use_draw_list = style.pos.x != std::numeric_limits<f32_t>::max() || style.overlay;
    bool is_window_relative = style.window_offset.x != std::numeric_limits<f32_t>::max();

    std::optional<font_scope_t> fs;
    if (style.font_size > 0.f) fs.emplace(style.font_size);

    fan::vec2 text_size = calc_text_size(str);
    fan::vec2 draw_pos;

    if (use_draw_list) {
      draw_pos = style.pos;
      if (style.align == align_e::center) {
        draw_pos -= text_size * 0.5f;
      }
    } else if (is_window_relative) {
      fan::vec2 ws = get_window_size();
      draw_pos = (ws * 0.5f) + (ws * 0.5f * style.window_offset) - (text_size * style.text_offset);

      if (style.align == align_e::center) {
        draw_pos.x -= text_size.x * 0.5f; 
      } else if (style.align == align_e::bottom_right) {
        draw_pos -= text_size;
      }

      use_draw_list = true;
    } else {
      draw_pos = style.align == align_e::bottom_right ?
        get_window_size() - text_size - fan::vec2(get_style().WindowPadding) : get_cursor_pos();
      if (style.align == align_e::center) {
        draw_pos.x = (get_window_size().x - text_size.x) * 0.5f;
      }
    }

    draw_pos += style.offset;

    if (style.outlined) {
      detail::text_outlined_at_impl(str.data(), str.data() + str.size(), draw_pos, style.color, style.outline_color);
      if (!use_draw_list) {
        core::set_cursor_pos(fan::vec2(draw_pos.x, draw_pos.y));
        core::dummy(fan::vec2(text_size.x, text_size.y));
      }
    } else if (use_draw_list) {
      std::uint32_t col = style.color.get_gui_color();
      core::draw_list_t* dl = style.overlay
        ? core::get_foreground_draw_list()
        : core::get_window_draw_list();
      dl->add_text(fan::vec2(draw_pos.x, draw_pos.y), col, str.data(), str.data() + str.size());
    } else {
      set_cursor_pos(draw_pos);
      if (style.wrapped) { core::push_text_wrap_pos(0.0f); }
      core::push_style_color(core::col_text, style.color);
      core::text_unformatted(str.data(), str.data() + str.size());
      core::pop_style_color();
      if (style.wrapped) { core::pop_text_wrap_pos(); }
    }
  }

  void text_outlined(std::string_view str, text_style_t style) {
    style.outlined = true;
    text(str, style);
  }

  void set_text_outline(f32_t thickness, const fan::color& color) {
    core::set_text_outline(thickness, color.get_gui_color());
  }

  void text_wrapped(std::string_view str, text_style_t style) {
    style.wrapped = true;
    text(str, style);
  }

  void text_box(std::string_view text,
    const fan::vec2& size,
    const fan::color& text_color,
    const fan::color& bg_color) {
    text_box_at(text, get_cursor_screen_pos(), size, text_color, bg_color);
  }

  void text_box_at(std::string_view text,
    const fan::vec2& pos,
    const fan::vec2& size,
    const fan::color& text_color,
    const fan::color& bg_color) {
    fan::vec2 text_size_v = core::calc_text_size(text.data(), text.data() + text.size());
    fan::vec2 padding = core::get_style().FramePadding;
    fan::vec2 box_size(size.x, size.y);
    if (box_size.x <= 0) {
      box_size.x = text_size_v.x + padding.x * 2;
    }
    if (box_size.y <= 0) {
      box_size.y = text_size_v.y + padding.y * 2;
    }

    core::draw_list_t* dl = core::get_window_draw_list();
    fan::color actual_bg = bg_color;
    if (bg_color.r == 0 && bg_color.g == 0 && bg_color.b == 0 && bg_color.a == 0) {
      fan::vec4 def_bg = core::get_style_color(core::col_button);
      actual_bg = fan::color(def_bg.x, def_bg.y, def_bg.z, def_bg.w);
    }

    std::uint32_t bg_u32 = actual_bg.get_gui_color();
    std::uint32_t border_u32 = core::get_color_u32(core::col_border);
    f32_t rounding = core::get_style().FrameRounding;

    fan::vec2 p0(pos.x, pos.y);
    fan::vec2 p1(pos.x + box_size.x, pos.y + box_size.y);
    dl->add_rect_filled(p0, p1, bg_u32, rounding);
    dl->add_rect(p0, p1, border_u32, rounding);

    fan::vec2 text_pos(
      pos.x + (box_size.x - text_size_v.x) * 0.5f,
      pos.y + (box_size.y - text_size_v.y) * 0.5f
    );

    std::uint32_t text_u32 = text_color.get_gui_color();
    dl->add_text(text_pos, text_u32, text.data(), text.data() + text.size());
    core::dummy(box_size);
  }

  bool input_text(
    str_view_t label,
    std::string* buf,
    input_text_flags_t flags,
    input_text_callback_t callback,
    void* user_data) {
    flags |= core::input_text_flags_callback_resize;
    detail::input_text_callback_user_data_t cb_user_data;
    cb_user_data.str = buf;
    cb_user_data.chain_callback = callback;
    cb_user_data.chain_callback_user_data = user_data;
    return core::input_text(label,
        (char*)buf->c_str(),
        buf->capacity() + 1,
        flags,
        detail::input_text_callback,
        &cb_user_data);
}
  bool input_text(
    std::string* buf,
    input_text_flags_t flags,
    input_text_callback_t callback,
    void* user_data)
  {
    return input_text("##", buf, flags, callback, user_data);
  }

  bool input_text_multiline(str_view_t label, std::string* buf, const fan::vec2& size, input_text_flags_t flags, input_text_callback_t callback, void* user_data) {
    flags |= core::input_text_flags_callback_resize;
    detail::input_text_callback_user_data_t cb_user_data;
    cb_user_data.str = buf;
    cb_user_data.chain_callback = callback;
    cb_user_data.chain_callback_user_data = user_data;
    return core::input_text_multiline(label,
      buf->data(),
      buf->capacity() + 1,
      size,
      flags,
      detail::input_text_callback,
      &cb_user_data);
  }

  bool input_float(str_view_t label, fan::vec2* v, const char* format, input_text_flags_t flags) {
    return core::input_float2(label, v->data(), format, flags);
  }

  bool input_float(str_view_t label, fan::vec3* v, const char* format, input_text_flags_t flags) {
    return core::input_float3(label, v->data(), format, flags);
  }

  bool input_float(str_view_t label, fan::vec4* v, const char* format, input_text_flags_t flags) {
    return core::input_float4(label, v->data(), format, flags);
  }

  bool input_int(str_view_t label, fan::vec2i* v, input_text_flags_t flags) {
    return core::input_int2(label, v->data(), flags);
  }

  bool input_int(str_view_t label, fan::vec3i* v, input_text_flags_t flags) {
    return core::input_int3(label, v->data(), flags);
  }

  bool input_int(str_view_t label, fan::vec4i* v, input_text_flags_t flags) {
    return core::input_int4(label, v->data(), flags);
  }

  bool color_edit3(str_view_t label, fan::color* color, gui::color_edit_flags_t flags) { return detail::color_edit_impl<core::color_edit3>(label, color, flags); }
  bool color_edit3(str_view_t label, fan::vec3* color, gui::color_edit_flags_t flags)  { return detail::color_edit_impl<core::color_edit3>(label, color, flags); }
  bool color_edit3(fan::color* color, gui::color_edit_flags_t flags)                    { return detail::color_edit_impl<core::color_edit3>(color, flags); }
  bool color_edit3(fan::vec3* color, gui::color_edit_flags_t flags)                    { return detail::color_edit_impl<core::color_edit3>(color, flags); }

  bool color_edit4(str_view_t label, fan::color* color, gui::color_edit_flags_t flags) { return detail::color_edit_impl<core::color_edit4>(label, color, flags); }
  bool color_edit4(fan::color* color, gui::color_edit_flags_t flags)                   { return detail::color_edit_impl<core::color_edit4>(color, flags); }

  fan::vec2 get_window_pos() {
    fan::vec2 p = core::get_window_pos();
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 get_window_size() {
    fan::vec2 s = core::get_window_size();
    return fan::vec2(s.x, s.y);
  }

  fan::vec2 get_frame_padding() {
    return get_style().FramePadding;
  }

  fan::color get_color(col_t idx) {
    fan::vec4 c = core::get_style().Colors[idx];
    return fan::color(c.x, c.y, c.z, c.w);
  }

  bool tree_node_ex(str_view_t label, tree_node_flags_t flags) {
    return core::tree_node_ex(label, flags);
  }

  bool tree_node(str_view_t label) {
    return core::tree_node(label);
  }

  void fill_width() { set_next_item_width(-1); }
  void fill_width_except(str_view_t next_label) {
    auto& style = get_style();
    float bw = calc_text_size(next_label).x + style.FramePadding.x * 2;
    float avail = get_content_region_avail().x;
    set_next_item_width(avail - bw - style.ItemSpacing.x);
  }
  void spacing(f32_t px) { dummy({0, px}); }

  window_data_t* find_window(const fan::str_view_t name) {
    return core::find_window_by_name(name);
  }

  // checkboxes drawn as on/off switches (set_switch_checkboxes)
  static bool switch_checkboxes = false;
  void set_switch_checkboxes(bool switches) { switch_checkboxes = switches; }
  static fan::vec4 switch_color(0.f, 0.f, 0.f, 0.f);
  void set_switch_color(const fan::color& color) { switch_color = color; }
  core::id_t tab_line_id() {
    auto* bar = core::get_current_context()->current_tab_bar;
    return bar ? bar->id ^ 0x7ab11e5u : core::get_id("##tab_line");
  }

  static bool scaling_style = false;
  // the text size the spacing in the style is made for now
  static f32_t style_made_for = 1.f;
  void set_scaling_style(bool scaling) {
    scaling_style = scaling;
    style_made_for = get_font_scale();
  }

  // between frames, when nothing is pushed: a program's own changes to the style are kept and scaled too
  static void scale_style_with_font() {
    f32_t scale = get_font_scale();
    if (!scaling_style || scale == style_made_for) {
      return;
    }
    f32_t times = scale / style_made_for;
    style_made_for = scale;
    auto& s = core::get_style();
    bool same_rounding = s.WindowRounding == default_window_rounding;
    f32_t* values[] = {
      &s.WindowPadding.x, &s.WindowPadding.y, &s.FramePadding.x, &s.FramePadding.y, &s.ItemSpacing.x, &s.ItemSpacing.y,
      &s.ItemInnerSpacing.x, &s.ItemInnerSpacing.y, &s.CellPadding.x, &s.CellPadding.y,
      &s.IndentSpacing, &s.ScrollbarSize, &s.GrabMinSize, &s.WindowRounding, &s.ChildRounding, &s.PopupRounding,
      &s.FrameRounding, &s.GrabRounding, &s.TabRounding, &s.ScrollbarRounding
    };
    // whole pixels: with a fraction the title bar and the window under it left a gap between them. The exact value is
    // kept, else going up and down again and again would drift
    static f32_t exact[std::size(values)], shown[std::size(values)];
    for (std::size_t i = 0; i < std::size(values); ++i) {
      if (*values[i] != shown[i]) {
        exact[i] = *values[i];
      }
      exact[i] *= times;
      *values[i] = shown[i] = std::round(exact[i]);
    }
    if (same_rounding) {
      default_window_rounding = s.WindowRounding;
    }
    scale_plot_lines(times);
  }

  void set_gamepad_navigation(bool on) {
    core::config_flags_t& flags = core::get_io().ConfigFlags;
    flags = on ? flags | core::config_flags_nav_enable_gamepad : flags & ~core::config_flags_nav_enable_gamepad;
  }

  void ask_gamepad_navigation() { core::ask_gamepad_nav(); }

  void set_default_style() {
    // numbers as they look on screen, taken into the linear space the gui is drawn in
    auto linear = [](f32_t v) { return std::pow(v, 2.2f); };
    auto shade = [&](f32_t v, f32_t a = 1.f) { return fan::vec4(linear(v), linear(v), linear(v), a); };
    auto white = [](f32_t a) { return fan::vec4(1.f, 1.f, 1.f, a); };
    auto rgb = [&](f32_t r, f32_t g, f32_t b, f32_t a = 1.f) { return fan::vec4(linear(r), linear(g), linear(b), a); };
    const fan::vec4 accent = rgb(0.36f, 0.62f, 1.f);

    auto& s = core::get_style();
    s.Alpha = 1.f;
    s.DisabledAlpha = 0.5f;
    s.WindowPadding = fan::vec2(16.f, 14.f);
    s.WindowBorderSize = 1.f;
    s.WindowMinSize = fan::vec2(32.f, 32.f);
    s.WindowTitleAlign = fan::vec2(0.f, 0.5f);
    s.WindowMenuButtonPosition = core::dir_right;
    s.ChildBorderSize = 1.f;
    s.PopupBorderSize = 1.f;
    s.FrameBorderSize = 1.f;
    s.FramePadding = fan::vec2(14.f, 7.f);
    s.ItemSpacing = fan::vec2(8.f, 8.f);
    s.ItemInnerSpacing = fan::vec2(8.f, 8.f);
    s.CellPadding = fan::vec2(8.f, 6.f);
    s.IndentSpacing = 18.f;
    s.ScrollbarSize = 12.f;
    s.GrabMinSize = 18.f;
    s.TabBorderSize = 0.f;
    s.ColorButtonPosition = core::dir_right;
    s.ButtonTextAlign = fan::vec2(0.5f, 0.5f);
    s.SelectableTextAlign = fan::vec2(0.f, 0.f);
    s.AntiAliasedLinesUseTex = false;   // the textured way looks jagged
    s.WindowRounding = default_window_rounding = 12.f;
    s.ChildRounding = 10.f;
    s.PopupRounding = 12.f;
    s.FrameRounding = 9.f;
    s.GrabRounding = 9.f;
    s.TabRounding = 8.f;
    s.ScrollbarRounding = 9.f;
    if (core::get_io().ConfigFlags & core::config_flags_viewports_enable) {
      s.WindowRounding = default_window_rounding = 0.f;
    }

    auto& c = s.Colors;
    c[core::col_text] = shade(0.93f);
    c[core::col_text_disabled] = shade(0.64f);
    c[core::col_text_link] = accent;
    c[core::col_text_selected_bg] = fan::vec4(accent.x, accent.y, accent.z, 0.35f);
    c[core::col_window_bg] = shade(0.115f);
    c[core::col_child_bg] = fan::vec4(0.f, 0.f, 0.f, 0.f);
    c[core::col_popup_bg] = shade(0.14f, 0.99f);
    c[core::col_border] = white(0.05f);
    c[core::col_border_shadow] = fan::vec4(0.f, 0.f, 0.f, 0.f);
    c[core::col_frame_bg] = shade(0.19f);
    c[core::col_frame_bg_hovered] = shade(0.24f);
    c[core::col_frame_bg_active] = shade(0.27f);
    c[core::col_title_bg] = shade(0.115f);
    c[core::col_title_bg_active] = shade(0.15f);
    c[core::col_title_bg_collapsed] = shade(0.115f);
    c[core::col_menu_bar_bg] = shade(0.13f);
    c[core::col_scrollbar_bg] = fan::vec4(0.f, 0.f, 0.f, 0.f);
    c[core::col_scrollbar_grab] = shade(0.32f);
    c[core::col_scrollbar_grab_hovered] = shade(0.42f);
    c[core::col_scrollbar_grab_active] = shade(0.52f);
    c[core::col_check_mark] = accent;
    c[core::col_slider_grab] = shade(0.85f);
    c[core::col_slider_grab_active] = accent;
    c[core::col_button] = shade(0.23f);
    c[core::col_button_hovered] = shade(0.31f);
    c[core::col_button_active] = shade(0.39f);
    c[core::col_header] = shade(0.24f);
    c[core::col_header_hovered] = shade(0.29f);
    c[core::col_header_active] = shade(0.36f);
    c[core::col_separator] = white(0.05f);
    c[core::col_separator_hovered] = shade(0.5f);
    c[core::col_separator_active] = accent;
    c[core::col_resize_grip] = fan::vec4(0.f, 0.f, 0.f, 0.f);
    c[core::col_resize_grip_hovered] = shade(0.4f);
    c[core::col_resize_grip_active] = accent;
    c[core::col_tab] = shade(0.13f);
    c[core::col_tab_hovered] = shade(0.27f);
    c[core::col_tab_selected] = shade(0.23f);
    c[core::col_tab_selected_overline] = accent;
    c[core::col_tab_dimmed] = shade(0.12f);
    c[core::col_tab_dimmed_selected] = shade(0.18f);
    c[core::col_tab_dimmed_selected_overline] = shade(0.4f);
    c[core::col_docking_preview] = fan::vec4(accent.x, accent.y, accent.z, 0.5f);
    c[core::col_plot_lines] = accent;
    c[core::col_plot_lines_hovered] = shade(1.f);
    c[core::col_plot_histogram] = accent;
    c[core::col_plot_histogram_hovered] = shade(1.f);
    c[core::col_table_header_bg] = shade(0.17f);
    c[core::col_table_border_strong] = white(0.06f);
    c[core::col_table_border_light] = white(0.03f);
    c[core::col_table_row_bg] = fan::vec4(0.f, 0.f, 0.f, 0.f);
    c[core::col_table_row_bg_alt] = white(0.01f);
    c[core::col_drag_drop_target] = accent;
    c[core::col_nav_cursor] = accent;
    c[core::col_nav_windowing_highlight] = white(0.7f);
    c[core::col_nav_windowing_dim_bg] = fan::vec4(0.f, 0.f, 0.f, 0.4f);
    c[core::col_modal_window_dim_bg] = fan::vec4(0.f, 0.f, 0.f, 0.55f);

    // the numbers above are for a text size of 1, the first frame scales them
    scaling_style = true;
    style_made_for = 1.f;
    set_soft_widgets(true);
    set_switch_checkboxes(true);
    switch_color = accent;
    set_slider_value_beside(true);

    // graphs: no boxes in boxes, a quiet grid, lines thick enough to see
    auto plain = [](const fan::vec4& v) { return fan::color(v.x, v.y, v.z, v.w); };
    plot::set_default_plot_style({
      plain(accent), plain(rgb(1.f, 0.62f, 0.28f)), plain(rgb(0.35f, 0.82f, 0.53f)), plain(rgb(0.95f, 0.42f, 0.48f)),
      plain(rgb(0.72f, 0.54f, 1.f)), plain(rgb(0.95f, 0.82f, 0.36f)), plain(rgb(0.33f, 0.82f, 0.86f)), plain(rgb(0.95f, 0.55f, 0.8f))
    }, plain(shade(0.085f)), plain(shade(0.15f, 0.85f)), plain(shade(0.68f)), plain(white(0.06f)));
  }

  bool checkbox(str_view_t label, bool* v) {
    if (!switch_checkboxes) {
      return core::checkbox(label, v);
    }
    // a pill with a round knob, the label after it: the Lantern launcher's switches. Same id and the same answers
    // as ImGui's checkbox (clicked, edited)
    const char* label_c = label;
    const char* label_end = core::find_rendered_text_end(label_c);
    const core::style_t& style = core::get_style();
    f32_t h = core::get_frame_height();
    f32_t track_h = h * 0.72f, track_w = track_h * 1.8f;
    f32_t label_w = label_end != label_c ? style.ItemInnerSpacing.x + core::calc_text_size(label_c, label_end).x : 0.f;
    fan::vec2 at = core::get_cursor_screen_pos();
    bool pressed = core::invisible_button(label_c, fan::vec2(track_w + label_w, h), core::button_flags_enable_nav);
    // text beside it stands level with the label
    auto& line = core::get_current_window()->dc.prev_line_text_base_offset;
    line = std::max(line, style.FramePadding.y);
    if (pressed) {
      *v = !*v;
      core::mark_item_edited(core::get_item_id());
    }
    bool hot = core::is_item_hovered() || core::is_item_active();
    auto* list = core::get_window_draw_list();
    fan::vec2 t0(at.x, at.y + (h - track_h) * 0.5f), t1(at.x + track_w, t0.y + track_h);
    // the knob slides and the colour fades over a moment instead of jumping
    f32_t k = core::soft_animate(core::get_item_id(), *v ? 1.f : 0.f, 16.f);
    fan::vec4 off_c = core::get_style_color(hot ? core::col_frame_bg_hovered : core::col_frame_bg);
    // on: a light grey made from the text colour, quiet in a grey theme but clearly lit next to the dark track of an
    // off switch, whose knob is dimmer too
    fan::vec4 on_c = core::get_style_color(core::col_text);
    on_c.w *= 0.62f;
    if (switch_color.w > 0.f) {
      on_c = switch_color;
    }
    list->add_rect_filled(t0, t1, core::get_color_u32(core::lerp_of(off_c, on_c, k)), track_h * 0.5f);
    f32_t r = track_h * 0.5f - 2.f;
    fan::vec2 knob(t0.x + track_h * 0.5f + (track_w - track_h) * k, (t0.y + t1.y) * 0.5f);
    std::uint32_t knob_col = core::get_color_u32(core::lerp_of(fan::vec4(0.45f, 0.45f, 0.47f, 1.f), fan::vec4(1.f, 1.f, 1.f, 1.f), k));
    list->add_circle_filled(knob, r, knob_col, 20);
    if (label_end != label_c) {
      list->add_text(fan::vec2(t1.x + style.ItemInnerSpacing.x, at.y + (h - core::get_font_size()) * 0.5f), core::get_color_u32(core::col_text), label_c, label_end);
    }
    return pressed;
  }

  bool checkbox(bool* v) {
    push_id(v);
    bool ret = checkbox("##", v);
    pop_id();
    return ret;
  }

  bool toggle_button(str_view_t str, bool* v) {
    return detail::toggle_button_impl(fan::ct_string(str), v);
  }

  fan::vec2 get_position_bottom_corner(std::string_view text, std::uint32_t reverse_yoffset) {
    fan::vec2 text_size_v = calc_text_size(text);
    fan::vec2 window_pos = get_window_pos();
    fan::vec2 window_size = get_window_size();
    fan::vec2 pos;
    pos.x = window_pos.x + window_size.x - text_size_v.x - get_style().WindowPadding.x;
    pos.y = window_pos.y + window_size.y - text_size_v.y - get_style().WindowPadding.y - reverse_yoffset;
    return pos;
  }

  void send_drag_drop_item(str_view_t id, const std::wstring& path, str_view_t popup) {
    if (core::begin_drag_drop_source()) {
      std::string utf8 = fan::wstring_to_utf8(path);
      core::set_drag_drop_payload(fan::ct_string(id), utf8.c_str(), utf8.size() + 1);
      if (!popup.empty()) {
        core::text_unformatted(popup.data(), popup.data() + popup.size());
      }
      core::end_drag_drop_source();
    }
  }

  void receive_drag_drop_target(str_view_t id, std::function<void(std::string)> receive_func) {
    detail::receive_drag_drop_target_impl(fan::ct_string(id), std::move(receive_func));
  }

  void receive_drag_drop_target(str_view_t id, std::function<void(const std::vector<std::string>&)> receive_func, char separator) {
    detail::receive_drag_drop_target_impl(fan::ct_string(id), [receive_func = std::move(receive_func), separator](std::string payload) {
      auto values = detail::split_drag_drop_payload(payload, separator);
      receive_func(values);
    });
  }

  // the value beside the slider instead of on it (set_slider_value_beside)
  static bool slider_value_beside = false;
  void set_slider_value_beside(bool beside) { slider_value_beside = beside; }
  bool get_slider_value_beside() { return slider_value_beside; }

  // the default format shows two decimals; the value itself keeps its precision (not rounded to what is shown)
  static slider_flags_t default_format_flags(const char* format, slider_flags_t flags) {
    if (format && std::strcmp(format, "%.2f") == 0) {
      flags |= core::slider_flags_no_round_to_format;
    }
    return flags;
  }

  static std::span<const f32_t> next_slider_stops;
  void set_next_slider_stops(std::span<const f32_t> stops) {
    next_slider_stops = stops;
    core::set_next_slider_stops(stops.data(), (int)stops.size());
  }

  // a small mark for each value the mouse stops at, from x0 (lo) to x1 (hi)
  static void draw_slider_stops(std::span<const f32_t> stops, double lo, double hi, f32_t x0, f32_t x1, f32_t top, f32_t bottom) {
    f32_t half = std::max(1.f, std::round(core::get_font_size() / 16.f)) * 0.5f;
    for (f32_t stop : stops) {
      if (hi > lo && stop >= lo && stop <= hi) {
        f32_t x = x0 + (x1 - x0) * (f32_t)((stop - lo) / (hi - lo));
        core::get_window_draw_list()->add_rect_filled(fan::vec2(x - half, top), fan::vec2(x + half, bottom), core::get_color_u32(core::col_text, 0.45f));
      }
    }
  }

  bool slider_scalar(str_view_t label, data_type_t data_type, void* p_data, const void* p_min, const void* p_max, const char* format, slider_flags_t flags) {
    flags = default_format_flags(format, flags);
    auto stops = std::exchange(next_slider_stops, {});
    const char* label_c = label;
    if (!slider_value_beside || !p_min || !p_max) {
      f32_t width = core::calc_item_width();
      bool changed = core::slider_scalar(label, data_type, p_data, p_min, p_max, format, flags);
      bool whole = data_type == core::data_type_s32;
      if (!stops.empty() && (whole || data_type == core::data_type_float) && core::is_item_visible() && !core::temp_input_is_active(core::get_item_id())) {
        double lo = whole ? *(const std::int32_t*)p_min : *(const float*)p_min, hi = whole ? *(const std::int32_t*)p_max : *(const float*)p_max;
        // where the middle of ImGui's handle goes
        f32_t room = width - 4.f, handle = core::get_style().GrabMinSize;
        if (whole) {
          handle = std::max(handle, room / (f32_t)(hi - lo + 1));
        }
        f32_t edge = 2.f + std::min(handle, room) * 0.5f, left = core::get_item_rect_min().x, bottom = core::get_item_rect_min().y + core::get_frame_height();
        draw_slider_stops(stops, lo, hi, left + edge, left + width - edge, bottom - std::max(3.f, core::get_frame_height() * 0.16f), bottom - 1.f);
      }
      return changed;
    }
    // typing a value (Ctrl+click): the ordinary field, so what is typed shows
    if (core::temp_input_is_active(core::get_current_window()->get_id(label_c))) {
      return core::slider_scalar(label, data_type, p_data, p_min, p_max, format, flags);
    }
    if (!format) {
      format = core::data_type_get_info(data_type)->print_fmt;
    }
    const char* label_end = core::find_rendered_text_end(label_c);
    bool has_label = label_end != label_c;
    // the value's column as wide as the widest value it can show, so the slider does not jump while dragging
    char buf[64];
    auto width_of = [&](const void* value) {
      core::data_type_format_string(buf, core::arraysize(buf), data_type, value, format);
      return core::calc_text_size(buf).x;
    };
    f32_t value_width = std::max(width_of(p_min), width_of(p_max));
    const core::style_t& style = core::get_style();
    f32_t spacing = style.ItemInnerSpacing.x * 2.f;
    f32_t width = core::calc_item_width();
    f32_t frame_width = std::max(width - value_width - spacing, width * 0.4f);
    if (scaling_style) {
      // a narrow item with large text left no track to drag along
      frame_width = std::max(frame_width, core::get_font_size() * 6.f);
    }
    core::set_next_item_width(frame_width);
    // Lantern's look: no box, a thin rounded track filled up to a round handle, the value beside it and then the
    // label. ImGui's slider still does the work (dragging, keys, Ctrl+click), drawn see-through under ours
    std::uint32_t fill = core::get_color_u32(core::col_slider_grab_active);
    std::uint32_t track = core::get_color_u32(core::col_frame_bg);
    std::uint32_t ink = core::get_color_u32(core::col_text);
    const core::col_t hidden[] = { core::col_text, core::col_frame_bg, core::col_frame_bg_hovered, core::col_frame_bg_active, core::col_slider_grab, core::col_slider_grab_active, core::col_border };
    for (core::col_t c : hidden) {
      core::push_style_color(c, core::col32(0, 0, 0, 0));
    }
    bool changed = core::slider_scalar(label, data_type, p_data, p_min, p_max, format, flags);
    core::pop_style_color(core::arraysize(hidden));
    // drawn, not items: the caller's is_item_* still ask about the slider
    bool hot = core::is_item_active() || core::is_item_hovered();
    fan::vec2 min = core::get_item_rect_min();
    fan::vec2 max(min.x + frame_width, min.y + core::get_frame_height());
    auto* list = core::get_window_draw_list();
    {
      auto as_double = [&](const void* v) -> double {
        switch (data_type) {
          case core::data_type_s8: return *(const std::int8_t*)v;
          case core::data_type_u8: return *(const std::uint8_t*)v;
          case core::data_type_s16: return *(const std::int16_t*)v;
          case core::data_type_u16: return *(const std::uint16_t*)v;
          case core::data_type_s32: return *(const std::int32_t*)v;
          case core::data_type_u32: return *(const std::uint32_t*)v;
          case core::data_type_s64: return (double)*(const std::int64_t*)v;
          case core::data_type_u64: return (double)*(const std::uint64_t*)v;
          case core::data_type_float: return *(const float*)v;
          case core::data_type_double: return *(const double*)v;
          default: return 0.0;
        }
      };
      double lo = as_double(p_min), hi = as_double(p_max);
      f32_t t = hi != lo ? (f32_t)std::clamp((as_double(p_data) - lo) / (hi - lo), 0.0, 1.0) : 0.f;
      // a jump (a click on the track, a key, a value set elsewhere) glides there; while dragging it follows the mouse
      {
        core::id_t anim_id = core::get_item_id();
        if (core::is_item_active() && core::get_io().MouseDown[0] && core::is_mouse_dragging(0, 2.f)) {
          core::get_current_window()->state_storage.set_float(core::hash_str("##soft_anim", 0, anim_id), t);
        }
        t = core::soft_animate(anim_id, t, 18.f);
      }
      f32_t h = max.y - min.y;
      f32_t radius = std::max(4.f, h * 0.3f);
      f32_t thickness = std::max(3.f, h * 0.14f);
      f32_t cy = (min.y + max.y) * 0.5f;
      f32_t x0 = min.x + radius, x1 = max.x - radius;
      f32_t x = x0 + (x1 - x0) * t;
      // with the default look the track starts where the text above it does, not half a handle further in
      f32_t t0 = scaling_style ? min.x : x0, t1 = scaling_style ? max.x : x1;
      list->add_rect_filled(fan::vec2(t0, cy - thickness * 0.5f), fan::vec2(t1, cy + thickness * 0.5f), track, thickness * 0.5f);
      list->add_rect_filled(fan::vec2(t0, cy - thickness * 0.5f), fan::vec2(x, cy + thickness * 0.5f), fill, thickness * 0.5f);
      draw_slider_stops(stops, lo, hi, x0, x1, cy + thickness * 0.5f + 1.f, cy + thickness * 0.5f + 1.f + std::max(2.f, h * 0.12f));
      list->add_circle_filled(fan::vec2(x, cy), radius * (1.f + 0.12f * core::soft_animate(core::get_item_id() + 1, hot ? 1.f : 0.f)), ink, 24);
    }
    core::data_type_format_string(buf, core::arraysize(buf), data_type, p_data, format);
    fan::vec2 text_size = core::calc_text_size(buf);
    f32_t text_y = min.y + (max.y - min.y - text_size.y) * 0.5f;
    list->add_text(fan::vec2(max.x + spacing + value_width - text_size.x, text_y), ink, buf);
    if (has_label) {
      // ImGui laid the label out right of the bar (drawn see-through): here it goes after the value
      f32_t label_x = max.x + spacing + value_width + style.ItemInnerSpacing.x;
      list->add_text(fan::vec2(label_x, text_y), ink, label_c, label_end);
    }
    // the value's column counted as the line's content: a window that sizes itself to what is in it (a popup) left
    // it outside, cut off, and what comes after it on the same line would overlap it
    core::same_line(0.f, 0.f);
    core::item_size(fan::vec2(value_width + spacing, core::get_frame_height()));
    return changed;
  }

  bool drag_scalar(str_view_t label, data_type_t data_type, void* p_data, f32_t v_speed, const void* p_min, const void* p_max, const char* format, slider_flags_t flags) {
    return core::drag_scalar(label, data_type, p_data, v_speed, p_min, p_max, format, default_format_flags(format, flags));
  }

  font_scope_t::font_scope_t(f32_t size, font::type_t type) {
    active = size > 0.f;
    if (active) gui::push_font(gui::get_font(size, type));
  }

  font_scope_t& font_scope_t::operator=(font_scope_t&& o) noexcept {
    if (active) gui::pop_font();
    active = o.active;
    o.active = false;
    return *this;
  }

  font_scope_t::~font_scope_t() {
    if (active) gui::pop_font();
  }

  crisp_font_scope_t::crisp_font_scope_t(f32_t base_size, f32_t ideal_scale, font::type_t type) {
    f32_t target_pixel_size = base_size * ideal_scale;
    font_t* crisp_font = get_font(target_pixel_size, type);

    actual_scale = crisp_font->font_size / base_size;

    gui::push_font(crisp_font);
    set_window_font_scale(1.0f); 
  }

  crisp_font_scope_t::~crisp_font_scope_t() {
    pop_font();
  }

  zoom_scope_t::zoom_scope_t(f32_t& zoom_factor, f32_t base_font_size, f32_t auto_scale, f32_t speed, f32_t user_max) {
      if (gui::is_window_hovered(gui::hovered_flags_child_windows)) {
        f32_t wheel = gui::get_io().MouseWheel;
        if (wheel != 0.f && fan::window::is_key_down(fan::key_left_control)) {
          f32_t min_pixel = font_sizes[0] * 2.f;
          f32_t max_pixel = font_sizes[std::size(font_sizes) - 1] * 2.f;
          f32_t current_base = base_font_size * auto_scale;

          f32_t abs_min = min_pixel / current_base;
          f32_t abs_max = max_pixel / current_base;

          zoom_factor = fan::math::clamp(
            zoom_factor * (1.0f + (wheel * speed)),
            fan::math::max(0.1f, abs_min),
            fan::math::min(user_max, abs_max)
          );
        }
      }
    }

  void image(texture_id_t texture,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    const fan::color& tint_col,
    const fan::color& border_col) {
    core::image(texture,
      fan::vec2(size.x, size.y),
      fan::vec2(uv0.x, uv0.y),
      fan::vec2(uv1.x, uv1.y),
      tint_col,
      border_col);
  }

  void image(
    fan::graphics::image_t img,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    const fan::color& tint_col,
    const fan::color& border_col) 
  {
    texture_id_t tex = static_cast<texture_id_t>(fan::graphics::ctx()->image_get_handle(fan::graphics::ctx(), img));
    image(tex, size, uv0, uv1, tint_col, border_col);
  }

  bool image_button(
    str_view_t str_id,
    fan::graphics::image_t img,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    int frame_padding,
    const fan::color& bg_col,
    const fan::color& tint_col) 
  {
    return detail::image_button_img_impl(fan::ct_string(str_id), img, size, uv0, uv1, frame_padding, bg_col, tint_col);
  }
    bool image_button(
    fan::graphics::image_t img,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    int frame_padding,
    const fan::color& bg_col,
    const fan::color& tint_col) 
    {
    return detail::image_button_img_impl(fan::ct_string("##" + std::to_string(img.NRI)), img, size, uv0, uv1, frame_padding, bg_col, tint_col);
  }

  bool image_button(str_view_t str_id,
    texture_id_t texture,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    const fan::color& bg_col,
    const fan::color& tint_col) {
    fan::vec4 bg(bg_col.r, bg_col.g, bg_col.b, bg_col.a);
    fan::vec4 tint(tint_col.r, tint_col.g, tint_col.b, tint_col.a);
    return core::image_button(fan::ct_string(str_id),
      texture,
      fan::vec2(size.x, size.y),
      fan::vec2(uv0.x, uv0.y),
      fan::vec2(uv1.x, uv1.y),
      bg,
      tint);
  }

  int is_key_clicked(key_t key, bool repeat) {
    return core::is_key_pressed(key, repeat) ? 1 : 0;
  }

  int get_pressed_key() {
    for (int k = core::key_named_key_begin; k < core::key_named_key_end; ++k) {
      if (core::is_key_pressed(static_cast<core::key_t>(k))) {
        return k;
      }
    }
    return -1;
  }
  wcharacter_t get_char_pressed() {
    auto& io = core::get_io();
    if (io.InputQueueCharacters.size > 0)
      return io.InputQueueCharacters[0];
    return 0;
  }

  bool set_drag_drop_payload(str_view_t type, const void* data, std::size_t sz, cond_t cond) {
    return core::set_drag_drop_payload(fan::ct_string(type), data, sz, cond);
  }

  const payload_t* accept_drag_drop_payload(str_view_t type) {
    return core::accept_drag_drop_payload(fan::ct_string(type));
  }

  bool begin_popup(str_view_t id, window_flags_t flags) {
    return core::begin_popup(fan::ct_string(id), flags);
  }

  bool begin_popup_modal(str_view_t id, window_flags_t flags) {
    return core::begin_popup_modal(fan::ct_string(id), nullptr, flags);
  }

  void open_popup(str_view_t id) {
    core::open_popup(fan::ct_string(id));
  }

  bool is_popup_open(str_view_t id) {
    return core::is_popup_open(fan::ct_string(id));
  }
  bool is_any_popup_open() {
    return core::is_popup_open("", core::popup_flags_any_popup_id | core::popup_flags_any_popup_level);
  }

  // how far a dialog that is open has come up, by its id
  static std::unordered_map<core::id_t, f32_t> dialogs_shown;

  void open_dialog(str_view_t id) {
    open_popup(id);
  }

  void draw_icon_patch(gui::draw_list_t* list, icon_e icon, fan::vec2 middle, f32_t size, std::uint32_t ink) {
    middle = icon_center(middle, size * 0.5f);
    list->add_circle_filled(middle, size * 0.5f, with_style_alpha(faded(ink, 0.15f)), 0);
    draw_icon(list, icon, middle, size * 0.5f, with_style_alpha(ink));
  }

  void draw_soft_shade(gui::draw_list_t* list, fan::vec2 middle, fan::vec2 half, f32_t strength) {
    list->add_soft_spot(middle, half, with_style_alpha((std::uint32_t)(std::clamp(strength, 0.f, 1.f) * 255.f + 0.5f) << 24));
  }

  // the icon in a round patch, the title beside its middle
  static void card_header(icon_e icon, const std::string& title, std::uint32_t ink, f32_t times) {
    f32_t font = get_font_size();
    f32_t disc = std::round(font * 2.2f);
    fan::vec2 at = get_cursor_screen_pos();
    auto* list = get_window_draw_list();
    draw_icon_patch(list, icon, at + fan::vec2(disc * 0.5f), disc, ink);
    text_scale_t big(times, font::bold);
    auto lines = wrap_to_width(title, get_content_region_avail().x - disc - font * 0.8f);
    f32_t line_height = get_text_line_height() * 1.15f;
    f32_t height = std::max(disc, line_height * (f32_t)lines.size());
    f32_t y = at.y + (height - line_height * (f32_t)lines.size()) * 0.5f;
    for (const auto& line : lines) {
      list->add_text(fan::vec2(at.x + disc + font * 0.8f, std::round(y)), get_color_u32(col_text), line.c_str());
      y += line_height;
    }
    dummy(fan::vec2(disc, height));
  }

  bool begin_dialog(str_view_t id, icon_e icon, const std::string& title, const std::string& text, bool danger, f32_t width) {
    core::id_t key = get_id(id);
    if (!is_popup_open(id)) {
      dialogs_shown.erase(key);
      return false;
    }
    core::style_t& style = core::get_style();
    // read when the frame is drawn, a pushed colour is gone by then
    style.Colors[core::col_modal_window_dim_bg] = fan::vec4(0.f, 0.f, 0.f, 0.55f);
    f32_t font = get_font_size();
    fan::vec2 display = get_io().DisplaySize;
    width = std::min(width > 0.f ? width : std::max(380.f, font * 23.f), display.x - font * 2.f);
    f32_t shown = approach(dialogs_shown[key], 1.f, 16.f);
    set_next_window_pos(fan::vec2(display.x * 0.5f, display.y * 0.46f + (1.f - shown) * font * 0.9f), cond_always, fan::vec2(0.5f, 0.5f));
    set_next_window_size(fan::vec2(width, 0.f));
    fan::vec4 back = style.Colors[core::col_popup_bg];
    back.w = std::max(back.w, 0.98f);
    core::push_style_color(core::col_popup_bg, back);
    push_style_var(style_var_window_padding, fan::vec2(font * 1.25f, font * 1.15f));
    push_style_var(style_var_window_rounding, std::round(font * 0.75f)); // a modal popup has a window's corners
    bool open = begin_popup_modal(id, window_flags_no_title_bar | window_flags_no_resize | window_flags_no_move | window_flags_no_saved_settings);
    pop_style_var(2);
    core::pop_style_color();
    if (!open) {
      return false;
    }
    push_style_var(style_var_item_spacing, fan::vec2(font * 0.6f, font * 0.5f));
    push_style_var(style_var_frame_padding, fan::vec2(font * 0.7f, font * 0.42f));
    card_header(icon, title, danger ? pack_color(screen_color(0xff7a7a)) : widget_palette.accent_text, 1.2f);
    if (!text.empty()) {
      text_wrapped_disabled(text);
    }
    dummy(fan::vec2(0.f, font * 0.1f));
    return true;
  }

  void end_dialog() {
    pop_style_var(2);
    end_popup();
  }

  dialog_answer_e dialog_buttons(const char* yes, const char* no, bool can_yes, bool danger) {
    auto answer = dialog_answer_e::none;
    f32_t font = get_font_size();
    f32_t gap = get_style().ItemSpacing.x;
    f32_t room = get_content_region_avail().x;
    auto wide = [&](const char* label) {
      return label ? std::max(calc_text_size(label, nullptr, true).x + get_style().FramePadding.x * 2.f + font * 0.6f, font * 6.f) : 0.f;
    };
    f32_t yes_width = wide(yes), no_width = wide(no);
    dummy(fan::vec2(0.f, font * 0.15f));
    // long words in a narrow window: under each other
    bool stacked = no && yes_width + no_width + gap > room;
    auto no_button = [&] {
      if (no && button(no, fan::vec2(stacked ? room : no_width, 0.f))) {
        answer = dialog_answer_e::no;
      }
    };
    if (!stacked) {
      set_cursor_pos_x(get_cursor_pos_x() + std::max(0.f, room - yes_width - (no ? no_width + gap : 0.f)));
      no_button();
      if (no) {
        same_line();
      }
    }
    begin_disabled(!can_yes);
    if (danger ? danger_button(yes, fan::vec2(stacked ? room : yes_width, 0.f)) : primary_button(yes, fan::vec2(stacked ? room : yes_width, 0.f))) {
      answer = dialog_answer_e::yes;
    }
    end_disabled();
    if (stacked) {
      no_button();
    }
    // not the press that opened it, and not one that works the button the keyboard is on
    core::context_t& g = *core::gui_context;
    if (!core::is_window_appearing() && core::is_window_focused(core::focused_flags_root_and_child_windows | core::focused_flags_no_popup_hierarchy)) {
      bool enter = core::is_key_pressed(core::key_enter, false) || core::is_key_pressed(core::key_keypad_enter, false);
      if (enter && can_yes && !danger && (!g.nav_cursor_visible || g.io.WantTextInput)) {
        answer = dialog_answer_e::yes;
      }
      if (core::is_key_pressed(core::key_escape, false)) {
        answer = dialog_answer_e::no;
      }
    }
    return answer;
  }

  static std::optional<text_scale_t> corner_card_font; // from begin to end
  bool begin_corner_card(str_view_t id, icon_e icon, const std::string& title, const std::string& text, f32_t left,
    const std::vector<std::string>& buttons) {
    fan::vec2 display = get_io().DisplaySize;
    f32_t margin = get_font_size();
    corner_card_font.emplace(0.88f);
    f32_t font = get_font_size();
    f32_t& shown = dialogs_shown[core::hash_str(id)];
    f32_t k = approach(shown, 1.f, 12.f);
    fan::vec2 padding(std::round(font * 0.6f), std::round(font * 0.35f)), button_padding(font * 0.55f, font * 0.2f);
    f32_t gap = std::round(font * 0.35f), sign = std::round(font * 1.1f), height = font + button_padding.y * 2.f;
    f32_t title_width;
    {
      text_scale_t bold(1.f, font::bold);
      title_width = calc_text_size(title).x;
    }
    // in whole steps: a countdown's digits don't move the buttons every second
    f32_t text_width = text.empty() ? 0.f : std::ceil(calc_text_size(text).x / font * 2.f) * font * 0.5f + gap;
    f32_t buttons_width = gap;
    for (const auto& label : buttons) {
      buttons_width += calc_text_size(label, nullptr, true).x + button_padding.x * 2.f + gap;
    }
    f32_t width = padding.x * 2.f + sign + gap + title_width + buttons_width;
    // a very small window: the title and the buttons are enough
    bool with_text = text_width > 0.f && width + text_width <= display.x - margin * 2.f;
    if (with_text) {
      width += text_width;
    }
    fan::vec2 size(std::ceil(width), height + padding.y * 2.f);
    set_next_window_pos(fan::vec2(display.x - margin + (1.f - k) * font * 2.f, display.y - margin), cond_always, fan::vec2(1.f, 1.f));
    set_next_window_size(size);
    fan::vec4 back = core::get_style().Colors[core::col_popup_bg];
    back.w = std::max(back.w, 0.98f);
    core::push_style_color(core::col_window_bg, back);
    push_style_var(style_var_window_padding, padding);
    push_style_var(style_var_window_min_size, fan::vec2(1.f, 1.f));
    push_style_var(style_var_window_rounding, std::round(font * 0.6f));
    // above the panels and what they show, and it takes the keyboard from nothing
    bool open = begin(id, nullptr, window_flags_no_title_bar | window_flags_no_resize | window_flags_no_move |
      window_flags_no_saved_settings | window_flags_no_docking | window_flags_no_focus_on_appearing |
      window_flags_no_collapse | window_flags_topmost | window_flags_no_scrollbar);
    pop_style_var(3);
    core::pop_style_color();
    if (!open) {
      end();
      corner_card_font.reset();
      return false;
    }
    if (core::is_window_appearing()) {
      shown = 0.f;
    }
    auto* list = get_window_draw_list();
    if (left >= 0.f) {
      // inside the round corners
      f32_t round = std::round(font * 0.6f);
      fan::vec2 at = get_window_pos();
      f32_t from = at.x + round, room = size.x - round * 2.f, y = at.y + size.y - 3.f;
      list->add_rect_filled(fan::vec2(from, y), fan::vec2(from + room * std::clamp(left, 0.f, 1.f), y + 2.f),
        with_style_alpha(widget_palette.accent_hover), 1.f);
    }
    push_style_var(style_var_item_spacing, fan::vec2(gap, 0.f));
    push_style_var(style_var_frame_padding, button_padding);
    fan::vec2 at = get_cursor_screen_pos();
    f32_t x = at.x + sign + gap, y = std::round(at.y + button_padding.y);
    draw_icon(list, icon, icon_center(at + fan::vec2(sign * 0.5f, height * 0.5f), sign * 0.5f), sign * 0.5f, with_style_alpha(widget_palette.accent_text));
    {
      text_scale_t bold(1.f, font::bold);
      list->add_text(fan::vec2(x, y), get_color_u32(col_text), title.c_str());
    }
    x += title_width;
    if (with_text) {
      list->add_text(fan::vec2(x + gap, y), get_color_u32(col_text_disabled), text.c_str());
      x += text_width;
    }
    set_cursor_screen_pos(fan::vec2(std::round(x + gap * 2.f), at.y));
    return true;
  }

  void end_corner_card() {
    pop_style_var(2);
    end();
    corner_card_font.reset();
  }

  bool empty_state(icon_e icon, const std::string& title, const std::string& text, const char* label) {
    f32_t font = get_font_size();
    f32_t patch = std::round(font * 3.2f), gap = font * 0.6f;
    f32_t line = get_text_line_height_with_spacing();
    fan::vec2 room = get_content_region_avail();
    f32_t height = (f32_t)(wrap_to_window(title).size() + 1) * line + (text.empty() ? 0.f : (f32_t)wrap_to_window(text).size() * line) +
      (label ? get_frame_height() + gap : 0.f);
    // no room for the picture: the words matter more
    bool picture = height + patch + gap <= room.y;
    if (picture) {
      height += patch + gap;
    }
    set_cursor_pos_y(get_cursor_pos_y() + std::max(0.f, (room.y - height) * 0.45f));
    if (picture) {
      draw_icon_patch(get_window_draw_list(), icon, fan::vec2(get_window_pos().x + get_window_size().x * 0.5f, get_cursor_screen_pos().y + patch * 0.5f),
        patch, widget_palette.accent_text);
      dummy(fan::vec2(1.f, patch + gap - get_style().ItemSpacing.y));
    }
    {
      text_scale_t big(1.1f, font::bold);
      text_centered_wrapped(title);
    }
    if (!text.empty()) {
      text_centered_disabled(text);
    }
    if (!label) {
      return false;
    }
    dummy(fan::vec2(1.f, std::max(0.f, gap - get_style().ItemSpacing.y)));
    f32_t width = calc_text_size(label, nullptr, true).x + get_style().FramePadding.x * 2.f + font;
    set_cursor_pos_x(std::max(get_cursor_pos_x(), (get_window_size().x - width) * 0.5f));
    return primary_button(label, fan::vec2(width, 0.f));
  }

  static std::vector<std::string> split_keys(const std::string& keys) {
    std::vector<std::string> out;
    for (std::size_t at = 0; at <= keys.size();) {
      std::size_t end = std::min(keys.find(" + ", at), keys.size());
      out.push_back(keys.substr(at, end - at));
      at = end + 3;
    }
    return out;
  }
  static f32_t key_cap_width(const std::string& key) {
    f32_t font = get_font_size();
    return std::round(std::max(calc_text_size(key).x + font * 0.9f, font * 1.5f));
  }
  f32_t key_caps_width(const std::string& keys) {
    f32_t width = 0.f;
    for (const auto& key : split_keys(keys)) {
      width += (width > 0.f ? std::round(get_font_size() * 0.3f) : 0.f) + key_cap_width(key);
    }
    return width;
  }
  void key_caps(const std::string& keys) {
    f32_t font = get_font_size();
    fan::vec2 at = get_cursor_screen_pos(), size(key_caps_width(keys), std::round(font * 1.5f));
    auto* list = get_window_draw_list();
    f32_t x = at.x, round = font * 0.3f;
    for (const auto& key : split_keys(keys)) {
      f32_t width = key_cap_width(key);
      // the lower edge thicker, like a key seen from the front
      list->add_rect_filled(fan::vec2(x, at.y), fan::vec2(x + width, at.y + size.y), with_style_alpha(0x1affffffu), round);
      list->add_rect_filled(fan::vec2(x + 1.f, at.y + 1.f), fan::vec2(x + width - 1.f, at.y + size.y - 3.f), with_style_alpha(pack_color(screen_color(0x2c303a))), round);
      fan::vec2 text = calc_text_size(key);
      list->add_text(fan::vec2(std::round(x + (width - text.x) * 0.5f), std::round(at.y + (size.y - 2.f - text.y) * 0.5f)), get_color_u32(col_text), key.c_str());
      x += width + std::round(font * 0.3f);
    }
    dummy(size);
  }

  void draw_live_dot(gui::draw_list_t* list, fan::vec2 middle, f32_t radius, std::uint32_t color) {
    if (get_animation_speed() > 0.f) {
      f32_t k = std::min(1.f, (f32_t)std::fmod(core::get_time(), 2.0) / 1.3f);
      f32_t out = 1.f - (1.f - k) * (1.f - k);
      list->add_circle_filled(middle, radius * (1.f + out * 1.4f), with_style_alpha(faded(color, (1.f - k) * 0.5f)), 0);
    }
    list->add_circle_filled(middle, radius, with_style_alpha(color), 0);
  }

  bool jump_down_button(const char* id, const std::string& text, fan::vec2 bottom, bool accent) {
    f32_t font = get_font_size();
    fan::vec2 words = calc_text_size(text);
    f32_t arrow = font * 0.7f, pad = font * 0.9f, height = std::round(font * 2.f);
    fan::vec2 size(std::ceil(words.x + arrow + font * 0.5f + pad * 2.f), height);
    fan::vec2 at(std::round(bottom.x - size.x * 0.5f), std::round(bottom.y - size.y));
    set_cursor_screen_pos(at);
    bool clicked = core::invisible_button(id, size, core::button_flags_enable_nav);
    bool hovered = is_item_hovered();
    f32_t hot = slide_to(id, hovered ? 1.f : 0.f);
    if (hovered) {
      set_mouse_cursor(mouse_cursor_hand);
    }
    auto* list = get_window_draw_list();
    f32_t round = height * 0.5f;
    for (int i = 3; i > 0; --i) {
      list->add_rect_filled(at - (f32_t)i + fan::vec2(0.f, 2.f), at + size + (f32_t)i + fan::vec2(0.f, 2.f), with_style_alpha(0x30000000u), round + i);
    }
    std::uint32_t fill = accent ? pack_color(accent_fill()) : pack_color(screen_color(0x2a2d36));
    list->add_rect_filled(at, at + size, with_style_alpha(mix_color(fill, 0xffffffffu, hot * 0.05f)), round);
    list->add_rect(at, at + size, with_style_alpha(0x26ffffffu), round, 0, 1.f);
    std::uint32_t ink = get_color_u32(col_text);
    fan::vec2 c(at.x + pad + arrow * 0.5f, at.y + height * 0.5f + hot * font * 0.08f);
    f32_t h = arrow * 0.5f, thick = std::max(1.5f, font * 0.1f);
    fan::vec2 head[] = {c + fan::vec2(-h * 0.8f, h * 0.1f), c + fan::vec2(0.f, h * 0.9f), c + fan::vec2(h * 0.8f, h * 0.1f)};
    list->add_line(c + fan::vec2(0.f, -h * 0.9f), c + fan::vec2(0.f, h * 0.8f), ink, thick);
    ((core::draw_list_t*)list)->add_polyline(head, 3, ink, 0, thick);
    list->add_text(fan::vec2(at.x + pad + arrow + font * 0.5f, std::round(at.y + (height - words.y) * 0.5f)), ink, text.c_str());
    return clicked;
  }

  struct notice_t {
    std::string text;
    std::string detail;
    notice_e kind;
    f64_t left;        // seconds it still stays
    f32_t shown = 0.f; // 0 to 1, comes and goes
    f32_t y = -1.f;    // where it is, it moves up when one above it goes
  };
  static std::mutex notices_mutex;
  static std::vector<notice_t> notices;

  void notify(const std::string& text, notice_e kind, const std::string& detail) {
    if (text.empty()) {
      return;
    }
    // a problem and longer words take longer to read
    f64_t stay = (kind == notice_e::problem ? 5.0 : 2.4) + (f64_t)(text.size() + detail.size()) * 0.02;
    std::lock_guard<std::mutex> lock(notices_mutex);
    for (auto& n : notices) {
      if (n.text == text && n.kind == kind) {
        n.detail = detail;
        n.left = stay;
        return;
      }
    }
    // the oldest makes room
    if (notices.size() >= 4) {
      notices.erase(notices.begin());
    }
    notices.push_back({text, detail, kind, stay});
  }

  static void draw_notices() {
    std::lock_guard<std::mutex> lock(notices_mutex);
    if (notices.empty()) {
      return;
    }
    fan::vec2 display = get_io().DisplaySize;
    f32_t font = get_font_size();
    if (display.x < font * 8.f || display.y < font * 6.f) {
      return; // minimized, or a tiny window
    }
    f64_t passed = std::min((f64_t)get_io().DeltaTime, 0.1);
    auto* list = get_foreground_draw_list();
    f32_t y = std::round(font * 3.4f);
    f32_t pad = std::round(font * 0.7f), mark = std::round(font * 1.35f), gap = std::round(font * 0.65f);
    f32_t line_height = std::round(get_text_line_height() * 1.2f);
    for (auto& n : notices) {
      n.left -= passed;
      f32_t k = approach(n.shown, n.left > 0.0 ? 1.f : 0.f, 12.f, 0.01f);
      f32_t room = std::min(display.x - font * 2.f, font * 34.f) - pad * 2.f - mark - gap;
      auto lines = wrap_to_width(fan::tr(n.text), room);
      auto more = n.detail.empty() ? std::vector<std::string>{} : wrap_to_width(fan::tr(n.detail), room);
      f32_t widest = 0.f;
      for (const auto& all : {lines, more}) {
        for (const auto& line : all) {
          widest = std::max(widest, calc_text_size(line).x);
        }
      }
      fan::vec2 size(std::ceil(std::min(widest, room)) + pad * 2.f + mark + gap,
        std::max(mark, line_height * (f32_t)(lines.size() + more.size())) + pad * 1.3f);
      if (n.y < 0.f) {
        n.y = y - font * 1.2f;
      }
      fan::vec2 at(std::round((display.x - size.x) * 0.5f), std::round(approach(n.y, y, 14.f, 0.5f)));
      f32_t round = std::min(font * 0.8f, size.y * 0.5f);
      std::uint32_t ink = n.kind == notice_e::done ? pack_color(screen_color(0x5fdc8c)) :
        n.kind == notice_e::problem ? pack_color(screen_color(0xff7a7a)) : widget_palette.accent_text;
      // a soft shadow, the card, its edge
      for (int i = 3; i > 0; --i) {
        list->add_rect_filled(at - (f32_t)i + fan::vec2(0.f, 2.f), at + size + (f32_t)i + fan::vec2(0.f, 2.f), faded(0x30000000u, k), round + i);
      }
      list->add_rect_filled(at, at + size, faded(pack_color(screen_color(0x1d1f25, 0.97f)), k), round);
      list->add_rect(at, at + size, faded(0x26ffffffu, k), round, 0, 1.f);
      fan::vec2 c(std::round(at.x + pad + mark * 0.5f), std::round(at.y + size.y * 0.5f));
      f32_t r = mark * 0.5f, thick = std::max(1.6f, font * 0.11f);
      list->add_circle_filled(c, r, faded(ink, 0.18f * k), 0);
      if (n.kind == notice_e::done) {
        fan::vec2 tick[] = {c + fan::vec2(-r * 0.42f, r * 0.02f), c + fan::vec2(-r * 0.1f, r * 0.34f), c + fan::vec2(r * 0.44f, -r * 0.32f)};
        ((core::draw_list_t*)list)->add_polyline(tick, 3, faded(ink, k), 0, thick);
      }
      else {
        // ! for a problem, i for the rest
        f32_t up = n.kind == notice_e::problem ? -1.f : 1.f;
        list->add_line(c + fan::vec2(0.f, r * 0.5f * up), c + fan::vec2(0.f, -r * 0.08f * up), faded(ink, k), thick);
        list->add_circle_filled(c + fan::vec2(0.f, -r * 0.44f * up), thick * 0.65f, faded(ink, k), 8);
      }
      fan::vec2 text_at(at.x + pad + mark + gap, std::round(at.y + (size.y - line_height * (f32_t)(lines.size() + more.size())) * 0.5f + (line_height - get_text_line_height()) * 0.5f));
      for (const auto& line : lines) {
        list->add_text(text_at, faded(0xffffffffu, k), line.c_str());
        text_at.y += line_height;
      }
      for (const auto& line : more) {
        list->add_text(text_at, faded(pack_color(screen_color(0xa9adb8)), k), line.c_str());
        text_at.y += line_height;
      }
      y += (size.y + font * 0.45f) * (n.left > 0.0 ? 1.f : k);
    }
    std::erase_if(notices, [](const notice_t& n) { return n.left <= 0.0 && n.shown <= 0.f; });
  }

  id_t get_id(str_view_t str_id) {
    return core::get_id(fan::ct_string(str_id));
  }

  id_t get_id(int id) {
    return core::get_id(id);
  }

  f32_t get_line_height_with_spacing() {
    return core::get_text_line_height_with_spacing();
  }

  void dock_space_over_viewport(id_t dockspace_id, const gui::viewport_t* viewport, int flags, const void* window_class) {
    core::dock_space_over_viewport(dockspace_id, viewport, flags, static_cast<const core::window_class_t*>(window_class));
  }

  context_t* get_context() {
    return core::get_current_context();
  }

  static void init_context() {
    core::create_context();

    core::io_t& io = core::get_io();
    io.ConfigFlags |= core::config_flags_nav_enable_keyboard;
    io.ConfigFlags |= core::config_flags_docking_enable;
    ///    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;

    core::style_t& style = core::get_style();
    if (io.ConfigFlags & core::config_flags_viewports_enable) {
      style.WindowRounding = 0.;
    }
    style.FrameRounding = 5.f;
    style.FramePadding = fan::vec2(12.f, 5.f);
    style.Colors[core::col_window_bg].a = 1.0f;
  }

#if defined(FAN_GUI_WGPU)
  void init(GLFWwindow* window, WGPUDevice device, WGPUTextureFormat render_target_format) {
    core::wgpu_check(device);
    init_context();
    core::glfw_init(window);
    core::wgpu_init(device, render_target_format);
    set_dark_style();
    is_gui_initialized() = true;
  }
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
  ) {
    init_context();

    init_graphics_context(
      window,
      instance,
      physical_device,
      device,
      queue_family,
      graphics_queue,
      descriptor_pool,
      render_pass,
      image_count,
      min_image_count,
      msaa_samples,
      check_vk_result
    );

    set_dark_style();

    is_gui_initialized() = true;
  }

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
  ) {
    core::glfw_init(window);

    core::vulkan_info_t info = {};
    info.physical_device = physical_device;
    info.device = device;
    info.queue_family = queue_family;
    info.queue = graphics_queue;
    info.descriptor_pool = descriptor_pool;
    info.render_pass = render_pass;
    info.image_count = image_count;
    info.samples = msaa_samples;
    info.check = check_vk_result;
    core::vulkan_init(info);
  }
#endif

#if defined(FAN_WEB_ENGINE)
  extern "C" void fan_web_use_ctrl_wheel(int used);
  extern "C" void fan_web_use_typing(int used);
#endif

  floating_toolbar::floating_toolbar(str_view_t name, const fan::vec2& size, f32_t bottom_offset)
    : style_scope(gui::style_var_window_padding, fan::vec2(0, 0)) 
  {
    fan::vec2 vp_pos = gui::get_viewport_rect().position;
    fan::vec2 vp_size = gui::get_viewport_rect().size;

    gui::set_next_window_pos(fan::vec2(
      vp_pos.x + vp_size.x / 2.f - size.x / 2.f, 
      vp_pos.y + vp_size.y - size.y - bottom_offset
    ));
    gui::set_next_window_size(size);

    wnd.emplace(
      name, 
      gui::window_flags_no_title_bar | 
      gui::window_flags_no_background | 
      gui::window_flags_no_resize | 
      gui::window_flags_no_move | 
      gui::window_flags_no_scrollbar
    );
  }

  std::optional<fan::str_view_t> button_grid(
    std::initializer_list<fan::str_view_t> labels,
    int columns,
    fan::vec2 size,
    f32_t font_size,
    font::type_t font_type
  ) {
    font_scope_t fs(font_size, font_type);
    std::optional<fan::str_view_t> clicked;
    int i = 0;
    for (fan::str_view_t label : labels) {
      if (button(label, size)) { clicked = label; } // the rest are still drawn
      if (i != (int)labels.size() - 1 && (i + 1) % columns != 0)
        same_line();

      ++i;
    }
    return clicked;
  }

  fan::vec2 calc_grid_bounds(int total_items, int columns, f32_t base_cell_size, fan::vec2 item_spacing, f32_t zoom) {
    if (columns <= 0 || total_items <= 0) return 0.f;
    int rows = (total_items + columns - 1) / columns;
    f32_t cell = std::max(base_cell_size * zoom, 1.f);
    fan::vec2 space = item_spacing * zoom;
    return fan::vec2(columns * cell + (columns - 1) * space.x, rows * cell + (rows - 1) * space.y);
  }

  static bool ctrl_wheel_used = false;
  void use_ctrl_wheel() { ctrl_wheel_used = true; }

  std::vector<std::pair<std::string, std::uint32_t>> drawn_letters_by_window() {
    std::vector<std::pair<std::string, std::uint32_t>> windows;
    const core::draw_data_t* data = core::get_draw_data();
    if (!data || !data->valid) {
      return windows;
    }
    for (const core::draw_list_t* list : data->cmd_lists) {
      std::uint32_t letters = 0;
      for (const core::draw_cmd_t& cmd : list->cmd_buffer) {
        for (unsigned int i = 0; i < cmd.elem_count; ++i) {
          letters += (list->shapes[(int)(cmd.first_shape + i)].kind & core::draw_shape_letter) != 0;
        }
      }
      windows.push_back({list->_OwnerName ? list->_OwnerName : "", letters});
    }
    return windows;
  }
  std::uint32_t drawn_letters() {
    std::uint32_t letters = 0;
    for (const auto& window : drawn_letters_by_window()) {
      letters += window.second;
    }
    return letters;
  }

  bool has_glyph(std::uint32_t codepoint) {
    core::font_t* font = core::get_font();
    return font && font->find_glyph_no_fallback((core::code_t)codepoint) != nullptr;
  }

#if defined(FAN_GUI_WGPU)
  void shutdown_graphics_context() {
    core::wgpu_shutdown();
    core::glfw_shutdown();
  }
#else
  void shutdown_graphics_context(VkDevice device) {
    core::vulkan_shutdown();
    core::glfw_shutdown();
  }
#endif

  void shutdown_window_context() {
    core::destroy_context();
  }

  void destroy() {
    is_gui_initialized() = false;
  }

  static bool popup_was_open = false;
  bool escape_used_by_popup() { return popup_was_open; }

  void new_frame() {
    scale_style_with_font();
    update_fonts();
#if defined(FAN_WEB_ENGINE)
    fan_web_use_ctrl_wheel(ctrl_wheel_used);
    fan_web_use_typing(core::get_io().WantTextInput);
#endif
    ctrl_wheel_used = false;
    core::glfw_new_frame();
#if defined(FAN_TEST)
    if (fan::test::active()) {
      auto& io = core::get_io();
      io.DeltaTime = (float)fan::test::frame_seconds;
      io.IniFilename = nullptr;
      core::get_current_context()->test_engine_hook_items = true;
    }
#endif
#if !defined(FAN_GUI_WGPU)
    core::vulkan_new_frame();
#endif
    {
      auto& g = *core::get_current_context();
      popup_was_open = g.open_popup_stack.size > 0;
      // a menu belongs to where its button was: closed when the window changes size, a dialog stays
      static fan::vec2 last_size = g.io.DisplaySize;
      if (last_size.x != g.io.DisplaySize.x || last_size.y != g.io.DisplaySize.y) {
        last_size = g.io.DisplaySize;
        for (int i = 0; i < g.open_popup_stack.size; ++i) {
          core::window_t* w = g.open_popup_stack[i].window;
          if (w && !(w->flags & core::window_flags_modal)) {
            core::close_popup_to_level(i, true);
            break;
          }
        }
      }
    }
    core::new_frame();
    {
      // a dialog whose window or panel is not drawn anymore: nobody sees it, and it kept the mouse from everything else
      auto& g = *core::get_current_context();
      for (int i = 0; i < g.open_popup_stack.size; ++i) {
        core::window_t* w = g.open_popup_stack[i].window;
        if (w && (w->flags & core::window_flags_modal) && w->last_frame_active + 3 < g.frame_count && g.open_popup_stack[i].open_frame_count + 3 < g.frame_count) {
          core::close_popup_to_level(i, false);
          break;
        }
      }
    }
    force_want_io_for_frame() = false;
    detail::want_io_ignore_list().clear();
  }

  void end_frame() {
    draw_notices();
    core::end_frame();
    // two items with the same id (the red "conflicting ID" box): the window they are in goes to the log once per id,
    // so a report says where to fix it
    core::context_t& g = *core::gui_context;
    if (g.FanConflictId != 0) {
      static std::vector<core::id_t> reported;
      if (std::find(reported.begin(), reported.end(), g.FanConflictId) == reported.end()) {
        reported.push_back(g.FanConflictId);
        // to stdout: the app's log takes it from there
        std::string line = std::string("gui: items with the same id ") + std::to_string(g.FanConflictId) + " in window \"" +
          g.FanConflictWindow + "\"\n";
        std::fputs(line.c_str(), stdout);
        std::fflush(stdout);
      }
      g.FanConflictId = 0;
    }
  }

#if defined(FAN_GUI_WGPU)
  void render(WGPURenderPassEncoder pass) {
    if (core::gui_context->frame_count_ended != core::gui_context->frame_count) {
      end_frame(); // ImGui::Render ends it too, without the notices
    }
    core::render();
    core::wgpu_render(core::get_draw_data(), pass);
  }
#else
  void render(
    bool render_shapes_top,
    void* context,
    const fan::color& clear_color,
    VkResult& image_error,
    VkCommandBuffer& cmd_buffer,
    ImGuiFrameRenderFunc render_func
  ) {
    core::render();

    render_func(context, image_error, clear_color);
  }
#endif

  window::window(str_view_t title, window_flags_t flags)
    : wnd(title, nullptr, flags) {}

  window::window(str_view_t title, bool* p_open, window_flags_t flags)
    : wnd(title, p_open, flags) {}

  window::window(str_view_t title, f32_t alpha)
    : wnd(title, nullptr, [alpha]{gui::set_next_window_bg_alpha(alpha); return 0;}()) { }

  window::operator bool() const {
    return static_cast<bool>(wnd);
  }

  child_window::child_window(str_view_t id, const fan::vec2& size, bool border, window_flags_t flags)
    : visible(core::begin_child(id, size, border, flags)) {}
  child_window::operator bool() const { return visible; }
  child_window::~child_window() { core::end_child(); }

  hud::hud(str_view_t name, bool* p_open)
    : wnd(
      (
        gui::set_next_window_pos(gui::get_viewport_rect().position),
        gui::set_next_window_size(gui::get_viewport_rect().size),
        name
      ),
      p_open,
      gui::window_flags_no_background |
      gui::window_flags_no_nav |
      gui::window_flags_no_inputs |
      gui::window_flags_no_title_bar |
      gui::window_flags_no_resize |
      gui::window_flags_no_move |
      gui::window_flags_no_saved_settings |
      gui::window_flags_override_input
    ) {}

  hud::operator bool() const {
    return static_cast<bool>(wnd);
  }

  hud_interactive::hud_interactive(str_view_t name, f32_t transparency, bool* p_open)
    : wnd(
      (
        gui::set_next_window_pos(gui::get_viewport_rect().position),
        gui::set_next_window_size(gui::get_viewport_rect().size),
        gui::set_next_window_bg_alpha(transparency),
        name
      ),
      p_open,
      (transparency ? 0ULL : gui::window_flags_no_background) |
      gui::window_flags_no_title_bar |
      gui::window_flags_no_resize |
      gui::window_flags_no_move |
      gui::window_flags_no_scrollbar |
      gui::window_flags_no_saved_settings |
      gui::window_flags_override_input
    ) {
  }

  hud_interactive::operator bool() const {
    return static_cast<bool>(wnd);
  }

  hud_interactive_custom::hud_interactive_custom(str_view_t name, f32_t transparency, bool* p_open)
    : wnd(
      (
        gui::set_next_window_bg_alpha(transparency),
        name
      ),
      p_open,
      (transparency ? 0ULL : gui::window_flags_no_background) |
      gui::window_flags_no_title_bar |
      gui::window_flags_no_resize |
      gui::window_flags_no_move |
      gui::window_flags_no_scrollbar |
      gui::window_flags_no_saved_settings |
      gui::window_flags_override_input
    ) {
  }

  hud_interactive_custom::operator bool() const {
    return static_cast<bool>(wnd);
  }

  table::table(str_view_t str_id,
    int columns,
    table_flags_t flags,
    const fan::vec2& outer_size,
    f32_t inner_width)
    : tbl(str_id, columns, flags, outer_size, inner_width) {}

  table::operator bool() const {
    return static_cast<bool>(tbl);
  }

  gui::window fullscreen_window(str_view_t id, window_flags_t extra_flags) {
    auto* vp = gui::get_main_viewport();

    gui::set_next_window_pos(vp->pos);
    gui::set_next_window_size(vp->size);

    static constexpr int base_flags =
      gui::window_flags_no_move |
      gui::window_flags_no_collapse |
      gui::window_flags_no_resize |
      gui::window_flags_no_title_bar;

    return gui::window(id, base_flags | extra_flags);
  }

  gui::window centered_window(
    str_view_t id,
    fan::vec2 size,
    bool* open,
    window_flags_t extra_flags
  ) {
    auto* vp = gui::get_main_viewport();

    fan::vec2 pos = {
      vp->pos.x + (vp->size.x - size.x) * 0.5f,
      vp->pos.y + (vp->size.y - size.y) * 0.5f
    };

    gui::set_next_window_pos(pos, gui::cond_appearing);
    gui::set_next_window_size(size, gui::cond_appearing);

    return gui::window(id, open, extra_flags);
  }

  gui::window overlay_window(fan::str_view_t id, fan::vec2 size, f32_t alpha) {
    set_next_window_size(size);
    set_next_window_bg_alpha(alpha);
    return gui::window(id, nullptr, window_flags_overlay);
  }

  scale_window_t::scale_window_t(str_view_t title, window_flags_t flags)
    : wnd(title, nullptr, flags) {
    if (wnd) {
      scale_context_t sc;
      auto& s = get_style();

      style_scope.var(style_var_window_padding, sc.scale(s.WindowPadding));
      style_scope.var(style_var_frame_padding, sc.scale(s.FramePadding));
      style_scope.var(style_var_item_spacing, sc.scale(s.ItemSpacing));
      style_scope.var(style_var_cell_padding, sc.scale(s.CellPadding));

      gui::set_window_font_scale(sc.factor);
    }
  }

  scale_window_t::~scale_window_t() {
    if (wnd) {
      gui::set_window_font_scale(1.f);
    }
  }

  scale_window_t::operator bool() const {
    return (bool)wnd;
  }

  scale_context_t::scale_context_t(const fan::vec2& current_size, const fan::vec2& design_size) {
    factor = std::min(current_size.x / design_size.x, current_size.y / design_size.y);
    factor = std::max(factor, 0.01f);
  }

  f32_t scale_context_t::scale(f32_t val) const {
    return val * factor;
  }

  fan::vec2 scale_context_t::scale(const fan::vec2& val) const {
    return val * factor;
  }

  style_scope_t::style_scope_t(gui::col_t idx, const fan::color& col)      { color(idx, col); }
  style_scope_t::style_scope_t(gui::style_var_t idx, f32_t val)             { var(idx, val); }
  style_scope_t::style_scope_t(gui::style_var_t idx, const fan::vec2& val)  { var(idx, val); }

  style_scope_t::style_scope_t(style_scope_t&& o) noexcept
    : color_count(o.color_count), var_count(o.var_count) {
    o.color_count = 0;
    o.var_count = 0;
  }
  style_scope_t& style_scope_t::operator=(style_scope_t&& o) noexcept {
    if (color_count) pop_style_color(color_count);
    if (var_count) pop_style_var(var_count);
    color_count = o.color_count;
    var_count = o.var_count;
    o.color_count = 0;
    o.var_count = 0;
    return *this;
  }

  style_scope_t& style_scope_t::color(gui::col_t idx, const fan::color& col) {
    push_style_color(idx, col);
    ++color_count; return *this;
  }
  style_scope_t& style_scope_t::var(gui::style_var_t idx, f32_t val) {
    push_style_var(idx, val); ++var_count; return *this;
  }
  style_scope_t& style_scope_t::var(gui::style_var_t idx, const fan::vec2& val) {
    push_style_var(idx, val); ++var_count; return *this;
  }

  style_scope_t::~style_scope_t() {
    if (color_count) pop_style_color(color_count);
    if (var_count)   pop_style_var(var_count);
  }

  style_scope_t make_invisible_input_style() {
    style_scope_t s;
    s.color(col_frame_bg,        fan::color(0.f, 0.f, 0.f, 0.f))
     .color(col_frame_bg_hovered,fan::color(0.f, 0.f, 0.f, 0.f))
     .color(col_frame_bg_active, fan::color(0.f, 0.f, 0.f, 0.f))
     .color(col_text_selected_bg,fan::color(0.f, 0.f, 0.f, 0.f));
    return s;
  }

  fit_window_t::fit_window_t(str_view_t title, const fan::vec2& design_size, window_flags_t flags)
    : wnd(title, nullptr, flags) {
    if (wnd) {
      fan::vec2 current_size = gui::get_window_size();
      scale_context_t sc(current_size, design_size);

      auto& s = get_style();

      style_scope.var(style_var_window_padding, sc.scale(s.WindowPadding));
      style_scope.var(style_var_frame_padding, sc.scale(s.FramePadding));
      style_scope.var(style_var_item_spacing, sc.scale(s.ItemSpacing));
      style_scope.var(style_var_cell_padding, sc.scale(s.CellPadding));

      gui::set_window_font_scale(sc.factor);
    }
  }

  fit_window_t::~fit_window_t() {
    if (wnd) {
      gui::set_window_font_scale(1.f);
    }
  }

  fit_window_t::operator bool() const {
    return (bool)wnd;
  }

  void healthbar(int value, int max, fan::vec2 size, const fan::color& fill, const fan::color& bg) {
    fan::vec2 pos = get_cursor_screen_pos();
    draw_list_t* dl = get_window_draw_list();
    f32_t frac = max > 0 ? fan::math::clamp((f32_t)value / (f32_t)max, 0.f, 1.f) : 0.f;
    std::uint32_t bg_u32 = bg.get_gui_color();
    std::uint32_t fill_u32 = fill.get_gui_color();
    dl->add_rect_filled(fan::vec2(pos.x, pos.y), fan::vec2(pos.x + size.x, pos.y + size.y), bg_u32, 3.f);
    dl->add_rect_filled(fan::vec2(pos.x, pos.y), fan::vec2(pos.x + size.x * frac, pos.y + size.y), fill_u32, 3.f);
    dummy(size);
  }
  void healthbar_labeled(
    fan::str_view_t label,
    int value, int max,
    fan::vec2 size,
    const fan::color& label_color,
    const fan::color& fill,
    const fan::color& bg
  ) {
    f32_t text_h = get_text_line_height();
    f32_t pad = (text_h - size.y) / 2.f;
    if (pad > 0) { dummy({0, pad}); same_line(); }
    text(label_color, label);
    same_line();
    if (pad > 0) {
      fan::vec2 pos = get_cursor_screen_pos();
      pos.y += pad;
      set_cursor_screen_pos(pos);
    }
    healthbar(value, max, size, fill, bg);
  }

  void disabled_button_row(const std::string* labels, const bool* enabled, int count, fan::vec2 size, std::function<void(int)> on_click) {
    for (int i = 0; i < count; ++i) {
      if (!enabled[i]) begin_disabled();
      if (button(labels[i], size)) { if (on_click) on_click(i); }
      if (!enabled[i]) end_disabled();
      if (i < count - 1) same_line();
    }
  }
  void disabled_button_row(std::span<const fan::str_view_t> labels, std::span<const bool> enabled, fan::vec2 size, std::function<void(int)> on_click) {
    int count = (int)labels.size();
    for (int i = 0; i < count; ++i) {
      if (!enabled[i]) begin_disabled();
      if (button(labels[i], size)) { if (on_click) on_click(i); }
      if (!enabled[i]) end_disabled();
      if (i < count - 1) same_line();
    }
  }
  void window_anchor_top_left(const fan::vec2& offset) {
    set_next_window_pos(offset);
  }
  void window_anchor_bottom_center(const fan::vec2& offset) {
    fan::vec2 vs = get_window_size();
    set_next_window_pos({vs.x * 0.5f + offset.x, vs.y + offset.y});
  }

  void anchor_bottom_left(const fan::vec2& offset) {
    set_cursor_pos({offset.x, get_window_size().y + offset.y});
  }
  void anchor_bottom_center(const fan::vec2& offset) {
    fan::vec2 vs = get_window_size();
    set_cursor_pos({vs.x * 0.5f + offset.x, vs.y + offset.y});
  }
  void anchor_center(const fan::vec2& window_size, const fan::vec2& item_size, int item_count) {
    f32_t width = item_count * item_size.x;
    fan::vec2 pos = {
      window_size.x * 0.5f - width * 0.5f,
      window_size.y * 0.5f - item_size.y * 0.5f
    };
    set_cursor_pos(pos);
  }
  fan::vec2 get_display_size() {
    return get_io().DisplaySize;
  }

  void window_move_title_bar_only() {
    core::context_t& g = *core::gui_context;
    if (!g.moving_window || g.moving_window != core::get_current_window()) return;
    if (g.active_id_click_offset.y > g.moving_window->title_bar_height) {
      g.moving_window->pos -= g.io.MouseDelta;
      g.moving_window = nullptr;
      g.active_id = 0;
    }
  }

  void add_image(draw_list_t* draw_list, texture_id_t tex, const fan::vec2& min, const fan::vec2& max) {
    draw_list->add_image(tex, fan::vec2(min.x, min.y), fan::vec2(max.x, max.y));
  }

  void add_rect(draw_list_t* draw_list, const fan::vec2& min, const fan::vec2& max, u32_t col, f32_t rounding, int flags, f32_t thickness) {
    draw_list->add_rect(fan::vec2(min.x, min.y), fan::vec2(max.x, max.y), col, rounding, flags, thickness);
  }

  f32_t get_mouse_wheel() {
    return core::get_io().MouseWheel;
  }
} // namespace fan::graphics::gui

#if defined(FAN_AUDIO)
namespace fan::graphics::gui {
}
#endif

namespace fan::graphics::gui::gizmo {

  void begin_frame() {
    ImGuizmo::BeginFrame();
  }

  void set_orthographic(bool ortho) {
    ImGuizmo::SetOrthographic(ortho);
  }

  void set_drawlist() {
    ImGuizmo::SetDrawlist();
  }

  void set_drawlist(gui::draw_list_t* draw_list) {
    ImGuizmo::SetDrawlist(draw_list);
  }

  void set_rect(const fan::vec2& pos, const fan::vec2& size) {
    ImGuizmo::SetRect(pos.x, pos.y, size.x, size.y);
  }

  bool manipulate(const fan::mat4& view,
    const fan::mat4& projection,
    int op,
    int m,
    fan::mat4& transform,
    fan::mat4* delta,
    const fan::mat4* snap,
    const fan::mat4* bounds,
    const fan::mat4* bounds_snap) {
    return ImGuizmo::Manipulate(
      view.data(),
      projection.data(),
      static_cast<ImGuizmo::OPERATION>(op),
      static_cast<ImGuizmo::MODE>(m),
      transform.data(),
      delta ? delta->data() : nullptr,
      snap ? snap->data() : nullptr,
      bounds ? bounds->data() : nullptr,
      bounds_snap ? bounds_snap->data() : nullptr
    );
  }

  bool is_over() {
    return ImGuizmo::IsOver();
  }

  bool is_using_any() {
    return ImGuizmo::IsUsingAny();
  }

} // namespace fan::graphics::gui::gizmo

namespace fan::graphics::gui::slot {

  void background(gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t rounding) {
    std::uint32_t col = color.get_gui_color();
    dl->add_rect_filled(fan::vec2(p_min.x, p_min.y), fan::vec2(p_max.x, p_max.y), col, rounding);
  }

  void border(gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t rounding,
    f32_t thickness) {
    std::uint32_t col = color.get_gui_color();
    dl->add_rect(fan::vec2(p_min.x, p_min.y), fan::vec2(p_max.x, p_max.y), col, rounding, 0, thickness);
  }

  void selected_border(gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t thickness,
    f32_t expand) {
    fan::vec2 min = p_min - fan::vec2(expand, expand);
    fan::vec2 max = p_max + fan::vec2(expand, expand);
    std::uint32_t col = color.get_gui_color();
    dl->add_rect(fan::vec2(min.x, min.y), fan::vec2(max.x, max.y), col, 0.f, 0, thickness);
  }

  void icon(const fan::graphics::image_t& img,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::vec2& padding) {
    texture_id_t tex = static_cast<texture_id_t>(fan::graphics::ctx()->image_get_handle(fan::graphics::ctx(), img));
    fan::vec2 size = p_max - p_min - padding * 2.f;
    fan::vec2 pos = p_min + padding;
    core::get_window_draw_list()->add_image(tex,
      fan::vec2(pos.x, pos.y),
      fan::vec2(pos.x + size.x, pos.y + size.y));
  }

  void stack_count(std::uint32_t count,
    const fan::vec2& p_min,
    const fan::vec2& p_max) {
    if (count <= 1) return;
    std::string s = std::to_string(count);
    fan::vec2 ts = gui::calc_text_size(s);
    gui::set_cursor_screen_pos(fan::vec2(p_max.x - ts.x - 4, p_max.y - ts.y - 4));
    gui::text(s.c_str());
  }

  void tooltip(std::string_view text, bool show) {
    detail::tooltip_impl(text.data(), text.data() + text.size(), show);
  }

} // namespace fan::graphics::gui::slot

#endif

#endif


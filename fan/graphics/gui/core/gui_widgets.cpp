// The core's widgets, without colours (gui_color.cpp), text fields, tables and tabs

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
#include <cmath>

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  //------------------------------------------------------- fan's soft look

  bool g_soft_widgets = false;
  bool g_popup_fade = false;
  static float g_animation_speed = 1.0f;

  void set_soft_widgets(bool soft) { g_soft_widgets = soft; }
  bool get_soft_widgets() { return g_soft_widgets; }
  void set_animation_speed(float times) {
    g_animation_speed = max_of(times, 0.0f);
    g_popup_fade = g_animation_speed > 0.0f;
  }
  float get_animation_speed() { return g_animation_speed; }

  void fade_in_window(bool with_background) {
    window_t* window = gui_context->current_window;
    storage_t& kept = window->state_storage;
    const id_t background = hash_str("##fade_background");
    if (window->appearing) { kept.set_bool(background, with_background); }
    // where what it draws itself begins, counted from 1: 0 is a window that does not fade
    kept.set_int(hash_str("##fade_from"), kept.get_bool(background, true) ? 1 : window->draw_list->shapes.size + 1);
  }

  // kept in the window's own storage, not the one of the layout: a scrollbar is drawn before that is set up
  float soft_animate(id_t id, float target, float speed) {
    float* v = gui_context->current_window->state_storage.get_float_ref(hash_str("##soft_anim", 0, id), target);
    *v += (target - *v) * (g_animation_speed > 0.0f ? saturate(gui_context->io.DeltaTime * speed * g_animation_speed) : 1.0f);
    if (std::fabs(target - *v) < 0.002f) { *v = target; }
    return *v;
  }

  //------------------------------------------------------- shared

  // of a colour that is followed by its hovered and its held one
  static std::uint32_t state_color(bool held, bool hovered, col_t normal, float alpha = 1.0f) {
    return get_color_u32(!hovered ? normal : held ? normal + 2 : normal + 1, alpha);
  }

  struct press_t {
    bool pressed, hovered, held;
  };
  static press_t press(const fan::rect_t& bb, id_t id, button_flags_t flags = 0) {
    press_t p;
    p.pressed = button_behavior(bb, id, &p.hovered, &p.held, flags);
    return p;
  }

  // a value or label on a solid field needs no outline
  static void text_on_field(const fan::vec2& min, const fan::vec2& max, const char* text, const char* end = NULL,
    const fan::vec2* size = NULL, const fan::vec2& align = fan::vec2(0, 0), const fan::rect_t* clip = NULL) {
    push_text_outline_off();
    render_text_clipped(min, max, text, end, size, align, clip);
    pop_text_outline_off();
  }

  static float label_width(const fan::vec2& label_size) {
    return label_size.x > 0.0f ? gui_context->style.ItemInnerSpacing.x + label_size.x : 0.0f;
  }

  static void label_beside(const fan::rect_t& frame, const char* label, const fan::vec2& label_size) {
    const style_t& style = gui_context->style;
    if (label_size.x > 0.0f) {
      render_text(fan::vec2(frame.max.x + style.ItemInnerSpacing.x, frame.min.y + style.FramePadding.y), label);
    }
  }

  // an item w wide with its label beside it
  struct labelled_t {
    id_t id;
    fan::vec2 label_size;
    fan::rect_t frame, bb; // without and with the label
    bool visible;
  };
  static labelled_t labelled_item(const char* label, float w, bool nav_on_frame, item_flags_t flags = 0) {
    window_t* window = gui_context->current_window;
    const float pad = gui_context->style.FramePadding.y;
    const id_t id = window->get_id(label);
    const fan::vec2 label_size = calc_text_size(label, NULL, true), at = window->dc.cursor_pos;
    const fan::rect_t frame(at, at + fan::vec2(w, label_size.y + pad * 2.0f)),
      bb(frame.min, frame.max + fan::vec2(label_width(label_size), 0.0f));
    item_size(bb, pad);
    return {id, label_size, frame, bb, item_add(bb, id, nav_on_frame ? &frame : NULL, flags)};
  }

  // A thin arrow head. dir: down, up or right
  static void chevron(draw_list_t* list, const fan::vec2& c, dir_t dir, std::uint32_t col) {
    const float size = gui_context->font_size, s = size * 0.22f, h = dir == dir_up ? -s * 0.5f : s * 0.5f;
    fan::vec2 p[] = {fan::vec2(c.x - s, c.y - h), fan::vec2(c.x, c.y + h), fan::vec2(c.x + s, c.y - h)};
    if (dir == dir_right) {
      p[0] = fan::vec2(c.x - h, c.y - s);
      p[1] = fan::vec2(c.x + h, c.y);
      p[2] = fan::vec2(c.x - h, c.y + s);
    }
    list->add_polyline(p, 3, col, 0, max_of(1.5f, size * 0.09f));
  }

  static id_t key_owner_of(key_t key) { return gui_context->key_owner[key - key_named_key_begin]; }

  // An arrow that means something to the focused item or menu itself. It owns the key, so that it does not move the focus
  static bool arrow_pressed(dir_t dir, id_t owner) {
    context_t& g = *gui_context;
    if (g.active_id != 0) { return false; }
    static const key_t keys[2][4] = {{key_left_arrow, key_right_arrow, key_up_arrow, key_down_arrow},
      {key_gamepad_dpad_left, key_gamepad_dpad_right, key_gamepad_dpad_up, key_gamepad_dpad_down}};
    const bool on[2] = {(g.io.ConfigFlags & config_flags_nav_enable_keyboard) != 0, g.nav_gamepad};
    bool pressed = false;
    for (int i = 0; i < 2; i++) {
      const key_t key = keys[i][dir];
      if (!on[i] || (owner != g.nav_id && g.nav_id != 0 && key_owner_of(key) == g.nav_id)) { continue; }
      if (is_key_pressed(key, input_flags_repeat, owner)) {
        pressed = true;
        g.nav_input_source = i ? input_source_gamepad : input_source_keyboard;
      }
      set_key_owner(key, owner);
    }
    return pressed;
  }

  //------------------------------------------------------- text

  void text_ex(const char* text, const char* text_end, bool long_text) {
    window_t* window = get_current_window();
    if (window->skip_items) { return; }
    if (text == text_end) { text = text_end = ""; }
    if (!text_end) { text_end = text + strlen(text); }

    const fan::vec2 at(window->dc.cursor_pos.x, window->dc.cursor_pos.y + window->dc.curr_line_text_base_offset);
    const bool wraps = window->dc.text_wrap_pos >= 0.0f;
    if (text_end - text <= 2000 || wraps) {
      const float wrap = wraps ? calc_wrap_width_for_pos(window->dc.cursor_pos, window->dc.text_wrap_pos) : 0.0f;
      const fan::vec2 size = calc_text_size(text, text_end, false, wrap);
      const fan::rect_t bb(at, at + size);
      item_size(size, 0.0f);
      if (item_add(bb, 0)) { render_text_wrapped(bb.min, text, text_end, wrap); }
      return;
    }

    // much of it: only the lines in view are drawn, and with long_text only those are measured
    const float line_h = get_text_line_height();
    fan::vec2 pos = at;
    float width = 0.0f;
    int above = (int)((window->clip_rect.min.y - at.y) / line_h);
    bool below = false;
    for (const char* line = text; line < text_end; pos.y += line_h) {
      const char* end = (const char*)memchr(line, '\n', text_end - line);
      if (!end) { end = text_end; }
      const bool skipped = above-- > 0;
      if (!skipped && !below) { below = is_clipped_ex(fan::rect_t(pos, pos + fan::vec2(FLT_MAX, line_h)), 0); }
      const bool shown = !skipped && !below;
      if (shown || !long_text) { width = max_of(width, calc_text_size(line, end).x); }
      if (shown) { render_text(pos, line, end, false); }
      line = end + 1;
    }
    const fan::vec2 size(width, pos.y - at.y);
    item_size(size, 0.0f);
    item_add(fan::rect_t(at, at + size), 0);
  }

  void text_v(const char* fmt, va_list args) {
    if (get_current_window()->skip_items) { return; }
    const char* end;
    const char* text = format_temp(&end, fmt, args);
    text_ex(text, end);
  }

  void text_unformatted(const char* text, const char* text_end) { text_ex(text, text_end); }

  void text(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    text_v(fmt, args);
    va_end(args);
  }

  void text_disabled(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    push_style_color(col_text, gui_context->style.Colors[col_text_disabled]);
    text_v(fmt, args);
    pop_style_color();
    va_end(args);
  }

  //------------------------------------------------------- buttons

  bool button_ex(const char* label, const fan::vec2& size_arg, button_flags_t flags) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const id_t id = window->get_id(label);
    const fan::vec2 label_size = calc_text_size(label, NULL, true);
    const fan::vec2 size =
      calc_item_size(size_arg, label_size.x + style.FramePadding.x * 2.0f, label_size.y + style.FramePadding.y * 2.0f);
    const fan::rect_t bb(window->dc.cursor_pos, window->dc.cursor_pos + size);
    item_size(size, style.FramePadding.y);
    if (!item_add(bb, id)) { return false; }

    const auto [pressed, hovered, held] = press(bb, id, flags);
    render_nav_cursor(bb, id);
    if (g_soft_widgets) {
      // a pill whose hover colour fades in and out
      const float hover = soft_animate(id, hovered ? 1.0f : 0.0f);
      const fan::color col = held && hovered ? get_style_color(col_button_active)
                                             : lerp_of(get_style_color(col_button), get_style_color(col_button_hovered), hover);
      render_frame(bb.min, bb.max, get_color_u32(col), true, max_of(style.FrameRounding, bb.get_height() * 0.5f));
    }
    else { render_frame(bb.min, bb.max, state_color(held, hovered, col_button), true, style.FrameRounding); }
    // a button too small for its padding (a fixed size and large text) gives the padding up, not the text
    const fan::vec2 room = (size - label_size) * 0.5f;
    const fan::vec2 padding(min_of(style.FramePadding.x, max_of(room.x, 0.0f)), min_of(style.FramePadding.y, room.y));
    text_on_field(bb.min + padding, bb.max - padding, label, NULL, &label_size, style.ButtonTextAlign, &bb);
    g_test_info(id, label);
    return pressed;
  }

  bool button(cstr_t label, const fan::vec2& size) { return button_ex(label, size); }

  bool invisible_button(const char* str_id, const fan::vec2& size_arg, button_flags_t flags) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    const id_t id = window->get_id(str_id);
    const fan::vec2 size = calc_item_size(size_arg, 0.0f, 0.0f);
    const fan::rect_t bb(window->dc.cursor_pos, window->dc.cursor_pos + size);
    item_size(size);
    if (!item_add(bb, id, NULL, (flags & button_flags_enable_nav) ? 0 : item_flags_no_nav)) { return false; }
    const auto [pressed, hovered, held] = press(bb, id, flags);
    render_nav_cursor(bb, id);
    g_test_info(id, str_id);
    return pressed;
  }

  bool arrow_button_ex(const char* str_id, dir_t dir, fan::vec2 size, button_flags_t flags) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const id_t id = window->get_id(str_id);
    const fan::rect_t bb(window->dc.cursor_pos, window->dc.cursor_pos + size);
    item_size(size, size.y >= get_frame_height() ? g.style.FramePadding.y : -1.0f);
    if (!item_add(bb, id)) { return false; }
    const auto [pressed, hovered, held] = press(bb, id, flags);
    render_nav_cursor(bb, id);
    render_frame(bb.min, bb.max, state_color(held, hovered, col_button), true, g.style.FrameRounding);
    render_arrow(window->draw_list, bb.min + max_of(fan::vec2(0.0f), (size - g.font_size) * 0.5f), get_color_u32(col_text), dir);
    g_test_info(id, str_id);
    return pressed;
  }

  bool arrow_button(cstr_t str_id, dir_t dir) { return arrow_button_ex(str_id, dir, get_frame_height()); }

  bool close_button(id_t id, const fan::vec2& pos) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    const fan::rect_t bb(pos, pos + g.font_size);
    fan::rect_t hit = bb;
    if (window->outer_rect_clipped.get_area() / bb.get_area() < 1.5f) { // a tiny window: some of it can still be grabbed
      hit.expand(trunc(hit.get_size() * -0.25f));
    }
    const bool visible = item_add(hit, id);
    const auto [pressed, hovered, held] = press(hit, id);
    if (!visible) { return pressed; }
    if (hovered) {
      window->draw_list->add_rect_filled(bb.min, bb.max, get_color_u32(held ? col_button_active : col_button_hovered));
    }
    render_nav_cursor(bb, id, nav_render_cursor_flags_compact);
    const std::uint32_t col = get_color_u32(col_text);
    const fan::vec2 c = bb.get_center() - 0.5f;
    const float e = g.font_size * 0.5f * 0.7071f - 1.0f;
    window->draw_list->add_line(c + e, c - e, col);
    window->draw_list->add_line(c + fan::vec2(e, -e), c + fan::vec2(-e, e), col);
    return pressed;
  }

  bool collapse_button(id_t id, const fan::vec2& pos, dock_node_t* node) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    draw_list_t* list = window->draw_list;
    const float size = g.font_size;
    const fan::rect_t bb(pos, pos + size);
    const bool visible = item_add(bb, id);
    const auto [pressed, hovered, held] = press(bb, id);
    if (!visible) { return pressed; }
    if (hovered || held) {
      list->add_rect_filled(bb.min, bb.max, state_color(held, hovered, col_button), g_soft_widgets ? size * 0.3f : 0.0f);
    }
    render_nav_cursor(bb, id, nav_render_cursor_flags_compact);
    if (node) {
      // a line over an arrow: this one opens a menu
      const std::uint32_t col = get_color_u32(col_text);
      const fan::vec2 tip = bb.min + fan::vec2(size * 0.50f, size * 0.85f);
      list->add_rect_filled(bb.min + fan::vec2(size * 0.20f, size * 0.15f), bb.min + fan::vec2(size * 0.80f, size * 0.30f), col);
      list->add_triangle_filled(
        tip - fan::vec2(size * 0.30f, size * 0.40f), tip + fan::vec2(size * 0.30f, -size * 0.40f), tip, col);
    }
    else if (g_soft_widgets) {
      // only seen while the mouse is on the title bar or the window is closed up
      const bool wanted =
        window->collapsed || held || (g.hovered_window == window && window->title_bar_rect().contains(g.io.MousePos));
      chevron(list, bb.get_center(), window->collapsed ? dir_right : dir_down,
        get_color_u32(col_text, soft_animate(id, wanted ? 1.0f : 0.0f)));
    }
    else { render_arrow(list, bb.min, get_color_u32(col_text), window->collapsed ? dir_right : dir_down); }
    if (is_item_active() && is_mouse_dragging(0)) { start_mouse_moving_window_or_node(window, node, true); }
    return pressed;
  }

  //------------------------------------------------------- scrollbar

  id_t get_window_scrollbar_id(window_t* window, axis_t axis) { return window->get_id(axis == axis_x ? "#SCROLLX" : "#SCROLLY"); }

  void scrollbar(axis_t axis) {
    static int page_dir = 0; // pressed beside the grab: goes by pages that way. 0: the grab is held
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    if (window->skip_items) { return; }
    const bool x_axis = axis == axis_x;
    const id_t id = get_window_scrollbar_id(window, axis);
    const fan::rect_t outer = window->rect(), inner = window->inner_rect;
    const float border = window->WindowBorderSize, thick = window->scrollbar_sizes[axis ^ 1];
    const fan::rect_t frame =
      x_axis
        ? fan::rect_t(inner.min.x, max_of(outer.min.y, outer.max.y - border - thick), inner.max.x - border, outer.max.y - border)
        : fan::rect_t(max_of(outer.min.x, outer.max.x - border - thick), inner.min.y, outer.max.x - border, inner.max.y - border);
    const float frame_h = frame.get_height();
    if (frame.get_width() <= 0.0f || frame_h <= 0.0f) { return; }
    // fades away in a very low window
    float alpha = 1.0f;
    if (!x_axis && frame_h < g.font_size + g.style.FramePadding.y * 2.0f) {
      alpha = saturate((frame_h - g.font_size) / (g.style.FramePadding.y * 2.0f));
    }
    if (alpha <= 0.0f) { return; }

    fan::rect_t bb = frame;
    bb.expand(-trunc((frame.get_size() - 2.0f) * 0.5f).clamp(0.0f, 3.0f));
    const float length = bb.max[axis] - bb.min[axis];
    const std::int64_t visible = (std::int64_t)(inner.max[axis] - inner.min[axis]);
    const std::int64_t contents = (std::int64_t)(window->content_size[axis] + window->WindowPadding[axis] * 2.0f);
    const std::int64_t whole = max_of(max_of(contents, visible), (std::int64_t)1),
                       scroll_max = max_of((std::int64_t)1, contents - visible);
    const float grab = clamp_of(length * ((float)visible / (float)whole), g.style.GrabMinSize, length), grab_part = grab / length;
    std::int64_t scroll = (std::int64_t)window->scroll[axis];

    item_add(frame, id, NULL, item_flags_no_nav);
    const auto [pressed, hovered, held] = press(bb, id, button_flags_no_nav_focus);

    auto grab_at = [&] { return saturate((float)scroll / (float)scroll_max) * (length - grab) / length; };
    float at = grab_at();
    if (held && alpha >= 1.0f && grab_part < 1.0f) {
      const float mouse = saturate((g.io.MousePos[axis] - bb.min[axis]) / length);
      const int side = mouse < at ? -1 : mouse > at + grab_part ? 1 : 0;
      if (g.active_id_is_just_activated) {
        page_dir = g.io.KeyShift ? 0 : side; // shift: straight to the mouse
        g.scrollbar_click_delta_to_grab_center = side == 0 && !g.io.KeyShift ? mouse - at - grab_part * 0.5f : 0.0f;
      }
      if (page_dir == 0) {
        scroll =
          (std::int64_t)(saturate((mouse - g.scrollbar_click_delta_to_grab_center - grab_part * 0.5f) / (1.0f - grab_part)) *
                         scroll_max);
      }
      else if (side == page_dir && is_mouse_clicked(mouse_button_left, true)) {
        scroll = clamp_of(scroll + page_dir * visible, (std::int64_t)0, scroll_max);
      }
      at = grab_at();
    }

    fan::rect_t r = bb;
    r.min[axis] = lerp_of(bb.min[axis], bb.max[axis], at);
    r.max[axis] = r.min[axis] + grab;
    float rounding = g.style.ScrollbarRounding;
    if (g_soft_widgets) {
      // no track, and the grab is thin until the mouse is on it
      const int across = axis ^ 1;
      const float full = r.max[across] - r.min[across],
                  shown = full * lerp_of(0.4f, 0.8f, soft_animate(id, held || hovered ? 1.0f : 0.0f, 16.0f));
      r.min[across] += (full - shown) * 0.5f;
      r.max[across] -= (full - shown) * 0.5f;
      rounding = shown * 0.5f;
    }
    else {
      draw_flags_t corners = draw_flags_round_corners_none;
      if (x_axis) {
        corners |= draw_flags_round_corners_bottom_left | (window->scrollbar_y ? 0 : draw_flags_round_corners_bottom_right);
      }
      else {
        if ((window->flags & window_flags_no_title_bar) && !(window->flags & window_flags_menu_bar)) {
          corners |= draw_flags_round_corners_top_right;
        }
        if (!window->scrollbar_x) { corners |= draw_flags_round_corners_bottom_right; }
      }
      window->draw_list->add_rect_filled(frame.min, frame.max, get_color_u32(col_scrollbar_bg), window->WindowRounding, corners);
    }
    window->draw_list->add_rect_filled(r.min, r.max, state_color(held, held || hovered, col_scrollbar_grab, alpha), rounding);
    window->scroll[axis] = (float)scroll;
  }

  //------------------------------------------------------- check box, radio button, image

  bool checkbox(const char* label, bool* v) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const float box = get_frame_height();
    const auto [id, label_size, frame, bb, visible] = labelled_item(label, box, false);
    if (!visible) {
      g_test_info(id, label);
      return false;
    }
    const auto [pressed, hovered, held] = press(bb, id);
    if (pressed) {
      *v = !*v;
      mark_item_edited(id);
    }

    const fan::rect_t check(bb.min, bb.min + box);
    render_nav_cursor(bb, id);
    render_frame(check.min, check.max, state_color(held, hovered, col_frame_bg), true, style.FrameRounding);
    if (*v) {
      const float pad = max_of(1.0f, trunc_(box / 6.0f));
      render_check_mark(window->draw_list, check.min + pad, get_color_u32(col_check_mark), box - pad * 2.0f);
    }
    label_beside(check, label, label_size);
    g_test_info(id, label);
    return pressed;
  }

  bool radio_button(const char* label, bool active) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    const style_t& style = gui_context->style;
    const float box = get_frame_height();
    const auto [id, label_size, frame, bb, visible] = labelled_item(label, box, false);
    if (!visible) { return false; }
    const auto [pressed, hovered, held] = press(bb, id);
    if (pressed) { mark_item_edited(id); }

    draw_list_t* list = window->draw_list;
    const fan::rect_t check(bb.min, bb.min + box);
    const fan::vec2 middle = check.get_center(), c(round(middle.x), round(middle.y));
    const float radius = (box - 1.0f) * 0.5f;
    const int segments = list->_CalcCircleAutoSegmentCount(radius);
    render_nav_cursor(bb, id);
    list->add_circle_filled(c, radius, state_color(held, hovered, col_frame_bg), segments);
    if (active) { list->add_circle_filled(c, radius - max_of(1.0f, trunc_(box / 6.0f)), get_color_u32(col_check_mark)); }
    if (style.FrameBorderSize > 0.0f) {
      list->add_circle(c + 1.0f, radius, get_color_u32(col_border_shadow), segments, style.FrameBorderSize);
      list->add_circle(c, radius, get_color_u32(col_border), segments, style.FrameBorderSize);
    }
    label_beside(check, label, label_size);
    g_test_info(id, label);
    return pressed;
  }

  bool radio_button(const char* label, int* v, int v_button) {
    const bool pressed = radio_button(label, *v == v_button);
    if (pressed) { *v = v_button; }
    return pressed;
  }

  void image(texture_id_t texture, const fan::vec2& size, const fan::vec2& uv0, const fan::vec2& uv1, const fan::color& tint,
    const fan::color& border) {
    window_t* window = get_current_window();
    if (window->skip_items) { return; }
    const float b = border.a > 0.0f ? 1.0f : 0.0f;
    const fan::rect_t bb(window->dc.cursor_pos, window->dc.cursor_pos + size + b * 2.0f);
    item_size(bb);
    if (!item_add(bb, 0)) { return; }
    if (b > 0.0f) { window->draw_list->add_rect(bb.min, bb.max, get_color_u32(border), 0.0f, 0, b); }
    window->draw_list->add_image(texture, bb.min + b, bb.max - b, uv0, uv1, get_color_u32(tint));
  }

  bool image_button(const char* str_id, texture_id_t texture, const fan::vec2& size, const fan::vec2& uv0, const fan::vec2& uv1,
    const fan::color& bg, const fan::color& tint) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const id_t id = window->get_id(str_id);
    const fan::vec2 pad = g.style.FramePadding;
    const fan::rect_t bb(window->dc.cursor_pos, window->dc.cursor_pos + size + pad * 2.0f);
    item_size(bb);
    if (!item_add(bb, id)) { return false; }
    const auto [pressed, hovered, held] = press(bb, id);
    render_nav_cursor(bb, id);
    render_frame(
      bb.min, bb.max, state_color(held, hovered, col_button), true, clamp_of(min_of(pad.x, pad.y), 0.0f, g.style.FrameRounding));
    if (bg.a > 0.0f) { window->draw_list->add_rect_filled(bb.min + pad, bb.max - pad, get_color_u32(bg)); }
    window->draw_list->add_image(texture, bb.min + pad, bb.max - pad, uv0, uv1, get_color_u32(tint));
    g_test_info(id, str_id);
    return pressed;
  }

  //------------------------------------------------------- splitter

  bool splitter_behavior(const fan::rect_t& bb, id_t id, axis_t axis, float* size1, float* size2, float min_size1,
    float min_size2, float hover_extend, float hover_delay, std::uint32_t bg_col) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    if (!item_add(bb, id, NULL, item_flags_no_nav)) { return false; }
    fan::rect_t hit = bb, shown = bb;
    hit.min[axis] -= hover_extend;
    hit.max[axis] += hover_extend;
    const auto [pressed, hovered, held] = press(hit, id, button_flags_flatten_children | button_flags_allow_overlap);
    const bool lit = hovered && g.hovered_id_timer >= hover_delay;
    if (hovered) { g.last_item_data.status_flags |= item_status_flags_hovered_rect; }
    if (held || (lit && g.hovered_id_previous_frame == id)) {
      set_mouse_cursor(axis == axis_y ? mouse_cursor_resize_ns : mouse_cursor_resize_ew);
    }
    if (held) {
      const float moved = (g.io.MousePos - g.active_id_click_offset - hit.min)[axis];
      const float d = min_of(max_of(moved, -max_of(0.0f, *size1 - min_size1)), max_of(0.0f, *size2 - min_size2));
      if (d != 0.0f) {
        *size1 = max_of(*size1 + d, min_size1);
        *size2 = max_of(*size2 - d, min_size2);
        shown.min[axis] += d;
        shown.max[axis] += d;
        mark_item_edited(id);
      }
    }
    if (bg_col & col32_a_mask) { window->draw_list->add_rect_filled(shown.min, shown.max, bg_col); }
    window->draw_list->add_rect_filled(shown.min, shown.max, state_color(held, held || lit, col_separator));
    return held;
  }

  //------------------------------------------------------- numbers of any type

  static const data_type_info_t data_types[data_type_count] = {{1, "S8", "%d", "%d"}, {1, "U8", "%u", "%u"},
    {2, "S16", "%d", "%d"}, {2, "U16", "%u", "%u"}, {4, "S32", "%d", "%d"}, {4, "U32", "%u", "%u"}, {8, "S64", "%lld", "%lld"},
    {8, "U64", "%llu", "%llu"}, {4, "float", "%.3f", "%f"}, {8, "double", "%f", "%lf"}, {1, "bool", "%d", "%d"},
    {0, "char*", "%s", "%s"}};

  const data_type_info_t* data_type_get_info(data_type_t type) { return &data_types[type]; }

  // calls f<the type>
  template <typename F>
  static auto with_type(data_type_t type, F&& f) {
    switch (type) {
      case data_type_s8: return f.template operator()<std::int8_t>();
      case data_type_u8: return f.template operator()<std::uint8_t>();
      case data_type_s16: return f.template operator()<std::int16_t>();
      case data_type_u16: return f.template operator()<std::uint16_t>();
      case data_type_u32: return f.template operator()<std::uint32_t>();
      case data_type_s64: return f.template operator()<std::int64_t>();
      case data_type_u64: return f.template operator()<std::uint64_t>();
      case data_type_float: return f.template operator()<float>();
      case data_type_double: return f.template operator()<double>();
      default: return f.template operator()<int>();
    }
  }

  int data_type_format_string(char* buf, int size, data_type_t type, const void* v, const char* format) {
    return with_type(type, [&]<typename T>() { return format_string(buf, size, format, *(const T*)v); });
  }

  int data_type_compare(data_type_t type, const void* a, const void* b) {
    return with_type(type, [&]<typename T>() {
      const T x = *(const T*)a, y = *(const T*)b;
      return x < y ? -1 : x > y ? 1 : 0;
    });
  }

  bool data_type_clamp(data_type_t type, void* v, const void* min, const void* max) {
    return with_type(type, [&]<typename T>() {
      T& x = *(T*)v;
      if (min && x < *(const T*)min) {
        x = *(const T*)min;
        return true;
      }
      if (max && x > *(const T*)max) {
        x = *(const T*)max;
        return true;
      }
      return false;
    });
  }

  // whole numbers stop at their ends
  void data_type_apply_op(data_type_t type, int op, void* out, const void* a, const void* b) {
    with_type(type, [&]<typename T>() {
      const T x = *(const T*)a, y = *(const T*)b;
      if constexpr (std::is_floating_point_v<T>) { *(T*)out = op == '+' ? x + y : x - y; }
      else {
        const T low = std::numeric_limits<T>::lowest(), high = std::numeric_limits<T>::max(), zero = 0;
        if (op == '+') { *(T*)out = y < zero && x < (T)(low - y) ? low : y > zero && x > (T)(high - y) ? high : (T)(x + y); }
        else { *(T*)out = y > zero && x < (T)(low + y) ? low : y < zero && x > (T)(high + y) ? high : (T)(x - y); }
      }
    });
  }

  //--- formats: "%5.2f units"

  static bool is_digit(char c) { return c >= '0' && c <= '9'; }
  static bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

  static const char* format_start(const char* f) {
    for (; *f; f++) {
      if (*f == '%') {
        if (f[1] != '%') { break; }
        f++;
      }
    }
    return f;
  }

  // past its last letter. f is at the %
  static const char* format_end(const char* f) {
    if (*f != '%') { return f; }
    for (; *f; f++) {
      if (is_letter(*f) && !strchr("ILhjltwz", *f)) { return f + 1; }
    }
    return f;
  }

  // the digits behind the point, -1 when they vary
  static int format_precision(const char* f, int normal) {
    f = format_start(f);
    if (*f != '%') { return normal; }
    for (f++; is_digit(*f); f++) {}
    int precision = INT_MAX;
    if (*f == '.') {
      f++;
      const bool minus = *f == '-';
      if (minus || *f == '+') { f++; }
      for (precision = 0; is_digit(*f); f++) { precision = min_of(precision * 10 + (*f - '0'), 1000); }
      if (minus || precision > 99) { precision = normal; }
    }
    if (*f == 'e' || *f == 'E' || ((*f == 'g' || *f == 'G') && precision == INT_MAX)) { return -1; }
    return precision == INT_MAX ? normal : precision;
  }

  // only the %.. part. scan: also without width and precision, which sscanf reads differently
  static void format_only(const char* f, char* out, int size, bool scan) {
    const char* end = format_end(f);
    bool letter = false;
    for (int n = 0; f < end && n < size - 1; f++) {
      if (scan && !letter && (is_digit(*f) || *f == '.' || *f == '+' || *f == '#')) { continue; }
      letter |= is_letter(*f);
      if (*f != '\'' && *f != '$' && *f != '_') {
        *out++ = *f;
        n++;
      }
    }
    *out = 0;
  }

  bool data_type_apply_from_text(const char* text, data_type_t type, void* v, const char* format, void* v_when_empty) {
    const data_type_info_t* info = data_type_get_info(type);
    char before[8], only[32];
    memcpy(before, v, info->size);
    while (char_is_blank_a(*text)) { text++; }
    if (!*text) {
      if (!v_when_empty) { return false; }
      memcpy(v, v_when_empty, info->size);
      return memcmp(before, v, info->size) != 0;
    }
    if (type == data_type_float || type == data_type_double) { format = info->scan_fmt; }
    else {
      format_only(format_start(format), only, arraysize(only), true);
      format = only;
    }
    int small = 0;
    if (sscanf(text, format, info->size >= 4 ? v : &small) < 1) { return false; }
    if (info->size < 4) {
      with_type(type, [&]<typename T>() {
        if constexpr (sizeof(T) < 4) {
          *(T*)v = (T)clamp_of(small, (int)std::numeric_limits<T>::lowest(), (int)std::numeric_limits<T>::max());
        }
      });
    }
    return memcmp(before, v, info->size) != 0;
  }

  //------------------------------------------------------- a value and its place between two ends

  template <typename T>
  struct range_t {
    typedef typename std::conditional_t<std::is_floating_point_v<T>, std::type_identity<T>, std::make_signed<T>>::type S;
    typedef std::conditional_t<(sizeof(T) > 4), double, float> F;
    static constexpr bool whole = !std::is_floating_point_v<T>;
    T min, max;
    bool log;
    float eps = 0.0f, dead = 0.0f; // with log: what counts as 0, and half of its stop, 0..1

    // the ends without 0, which has no logarithm
    void ends(T low, T high, F& a, F& b) const {
      a = std::abs((F)low) < eps ? (low < 0 ? -eps : eps) : (F)low;
      b = std::abs((F)high) < eps ? (high < 0 ? -eps : eps) : (F)high;
    }

    float to_ratio(T v) const {
      if (min == max) { return 0.0f; }
      const T c = min < max ? clamp_of(v, min, max) : clamp_of(v, max, min);
      if (!log) { return (float)((F)(S)(c - min) / (F)(S)(max - min)); }
      const bool flipped = max < min;
      const T low = flipped ? max : min, high = flipped ? min : max;
      F a, b;
      ends(low, high, a, b);
      if (low == 0 && high < 0) { a = -eps; }
      else if (high == 0 && low < 0) { b = -eps; }
      float r;
      if (c <= a) { r = 0.0f; }
      else if (c >= b) { r = 1.0f; }
      else if (low * high < 0) {
        // through 0: each side has its own curve
        const float zero = -(float)low / ((float)high - (float)low), left = zero - dead, right = zero + dead;
        if (v == 0) { r = zero; }
        else if (v < 0) { r = (1.0f - (float)(std::log(-(F)c / eps) / std::log(-a / eps))) * left; }
        else { r = right + (float)(std::log((F)c / eps) / std::log(b / eps)) * (1.0f - right); }
      }
      else if (low < 0 || high < 0) { r = 1.0f - (float)(std::log(-(F)c / -b) / std::log(-a / -b)); }
      else { r = (float)(std::log((F)c / a) / std::log(b / a)); }
      return flipped ? 1.0f - r : r;
    }

    T to_value(float t) const {
      if (t <= 0.0f || min == max) { return min; }
      if (t >= 1.0f) { return max; }
      if (!log) {
        if constexpr (whole) { return (T)((S)min + (S)((F)(S)(max - min) * t + (F)(min > max ? -0.5 : 0.5))); }
        else { return lerp_of(min, max, t); }
      }
      F a, b;
      ends(min, max, a, b);
      const bool flipped = max < min;
      if (flipped) { std::swap(a, b); }
      if (max == 0 && min < 0) { b = -eps; }
      if (flipped) { t = 1.0f - t; }
      if (min * max < 0) {
        const float zero = -(float)min_of(min, max) / std::abs((float)max - (float)min), left = zero - dead, right = zero + dead;
        if (t >= left && t <= right) { return 0; }
        if (t < zero) { return (T) - (eps * std::pow((F)(-a / eps), (F)(1.0f - t / left))); }
        return (T)(eps * std::pow((F)(b / eps), (F)((t - right) / (1.0f - right))));
      }
      if (min < 0 || max < 0) { return (T) - (-b * std::pow((F)(-a / -b), (F)(1.0f - t))); }
      return (T)(a * std::pow((F)(b / a), (F)t));
    }
  };

  // as it is shown
  template <typename T>
  static T round_to_format(const char* format, slider_flags_t flags, T v) {
    if constexpr (std::is_floating_point_v<T>) {
      format = format_start(format);
      if (!(flags & slider_flags_no_round_to_format) && *format == '%') {
        char only[32], text[64];
        format_only(format, only, arraysize(only), false);
        format_string(text, arraysize(text), only, v);
        v = (T)atof(text);
      }
    }
    return v;
  }

  static bool held_by_keys() {
    const input_source_t source = gui_context->active_id_source;
    return source == input_source_keyboard || source == input_source_gamepad;
  }
  static bool tweak_key(bool slow) {
    if (gui_context->nav_input_source == input_source_gamepad) { return is_key_down(slow ? key_gamepad_l1 : key_gamepad_r1); }
    return is_key_down(slow ? key_left_ctrl : key_left_shift) || is_key_down(slow ? key_right_ctrl : key_right_shift);
  }

  // calls f<the type> with the value. Small whole numbers are worked on as 32 bits
  template <typename F>
  static bool wide(data_type_t type, void* v, F&& f) {
    return with_type(type, [&]<typename T>() {
      typedef std::conditional_t<(sizeof(T) >= 4), T, std::conditional_t<std::is_signed_v<T>, std::int32_t, std::uint32_t>> W;
      W w = (W) * (T*)v;
      const bool changed = f.template operator()<T>(&w);
      if (changed) { *(T*)v = (T)w; }
      return changed;
    });
  }

  //------------------------------------------------------- drag

  static const float drag_threshold = 0.50f; // of the normal one

  template <typename T>
  static bool drag_value(T* v, float speed, T min, T max, const char* format, slider_flags_t flags) {
    context_t& g = *gui_context;
    typedef typename range_t<T>::S S;
    const bool whole = range_t<T>::whole;
    const bool bounded = min < max || (min == max && (min != 0 || (flags & slider_flags_clamp_zero_range)));
    const bool wraps = bounded && (flags & slider_flags_wrap_around), tweaks = !(flags & slider_flags_no_speed_tweaks);
    range_t<T> range = {min, max, (flags & slider_flags_logarithmic) != 0};
    if (speed == 0.0f && bounded && max - min < FLT_MAX) { speed = (float)((max - min) * 0.01f); }

    float d = 0.0f;
    if (g.active_id_source == input_source_mouse && is_mouse_pos_valid() &&
        is_mouse_drag_past_threshold(0, g.io.MouseDragThreshold * drag_threshold)) {
      d = g.io.MouseDelta.x;
      if (tweaks && g.io.KeyAlt) { d *= 1.0f / 100.0f; }
      if (tweaks && g.io.KeyShift) { d *= 10.0f; }
    }
    else if (held_by_keys()) {
      const int precision = whole ? 0 : format_precision(format, 3);
      d = get_nav_tweak_pressed_amount(axis_x);
      if (tweaks && tweak_key(true)) { d *= 1.0f / 10.0f; }
      else if (tweaks && tweak_key(false)) { d *= 10.0f; }
      speed = max_of(speed, precision < 0 ? FLT_MIN : std::pow(10.0f, (float)-precision)); // a step that shows
    }
    d *= speed;
    if (range.log && max - min < FLT_MAX && max - min > 0.000001f) { d /= (float)(max - min); }

    // what is too little to change the value yet is kept
    if (g.active_id_is_just_activated || (bounded && !wraps && ((*v >= max && d > 0.0f) || (*v <= min && d < 0.0f)))) {
      g.drag_current_accum = 0.0f;
      g.drag_current_accum_dirty = false;
    }
    else if (d != 0.0f) {
      g.drag_current_accum += d;
      g.drag_current_accum_dirty = true;
    }
    if (!g.drag_current_accum_dirty) { return false; }
    g.drag_current_accum_dirty = false;

    T now = *v;
    if (range.log) {
      range.eps = std::pow(0.1f, (float)(whole ? 1 : format_precision(format, 3)));
      const float before = range.to_ratio(now);
      now = round_to_format(format, flags, range.to_value(before + g.drag_current_accum));
      g.drag_current_accum -= range.to_ratio(now) - before;
    }
    else {
      now = round_to_format(format, flags, (T)(now + (S)g.drag_current_accum));
      g.drag_current_accum -= (float)((S)now - (S)*v);
    }
    if (now == 0) { now = 0; } // no -0

    if (*v != now && bounded) {
      if (wraps) {
        const T round = max - min + (whole ? 1 : 0);
        if (now < min) { now += round; }
        if (now > max) { now -= round; }
      }
      else {
        // whole numbers can go around their own end
        if (now < min || (now > *v && d < 0.0f && whole)) { now = min; }
        if (now > max || (now < *v && d > 0.0f && whole)) { now = max; }
      }
    }
    if (*v == now) { return false; }
    *v = now;
    return true;
  }

  bool drag_behavior(
    id_t id, data_type_t type, void* v, float speed, const void* min, const void* max, const char* format, slider_flags_t flags) {
    context_t& g = *gui_context;
    if (g.active_id != id) { return false; }
    if ((g.active_id_source == input_source_mouse && !g.io.MouseDown[0]) ||
        (held_by_keys() && g.nav_activate_pressed_id == id && !g.active_id_is_just_activated)) {
      clear_active_id();
      return false;
    }
    return wide(type, v, [&]<typename T, typename W>(W* w) {
      typedef std::numeric_limits<T> limits;
      return drag_value<W>(
        w, speed, (W)(min ? *(const T*)min : limits::lowest()), (W)(max ? *(const T*)max : limits::max()), format, flags);
    });
  }

  //------------------------------------------------------- slider

  // values the mouse stops at, set for the next slider and taken over by it
  static const float* slider_stops = NULL;
  static const float* slider_next_stops = NULL;
  static int slider_stops_count = 0, slider_next_stops_count = 0;

  void set_next_slider_stops(const float* stops, int count) {
    slider_next_stops = stops;
    slider_next_stops_count = count;
  }

  template <typename T>
  static bool slide_value(
    const fan::rect_t& bb, id_t id, T* v, T min, T max, const char* format, slider_flags_t flags, fan::rect_t* out_grab) {
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const bool whole = range_t<T>::whole;
    const float span = (float)(min < max ? max - min : min - max), pad = 2.0f;
    const float length = bb.max.x - bb.min.x - pad * 2.0f;
    // few whole numbers: the grab is as wide as one
    const float grab = min_of(whole && span >= 0.0f ? max_of(length / (span + 1), style.GrabMinSize) : style.GrabMinSize, length);
    const float usable = length - grab, from = bb.min.x + pad + grab * 0.5f, to = bb.max.x - pad - grab * 0.5f;
    range_t<T> range = {min, max, (flags & slider_flags_logarithmic) != 0};
    if (range.log) {
      range.eps = std::pow(0.1f, (float)(whole ? 1 : format_precision(format, 3)));
      range.dead = style.LogSliderDeadzone * 0.5f / max_of(usable, 1.0f);
    }
    auto grab_pos = [&] { return lerp_of(from, to, range.to_ratio(*v)); };

    bool changed = false;
    if (g.active_id == id) {
      bool set = false;
      float t = 0.0f;
      if (g.active_id_source == input_source_mouse) {
        if (!g.io.MouseDown[0]) { clear_active_id(); }
        else {
          const float mouse = g.io.MousePos.x;
          if (g.active_id_is_just_activated) {
            // taken by its grab it does not jump to the mouse
            const float off = mouse - grab_pos();
            g.slider_grab_click_offset = !whole && off >= -grab * 0.5f - 1.0f && off <= grab * 0.5f + 1.0f ? off : 0.0f;
          }
          if (usable > 0.0f) { t = saturate((mouse - g.slider_grab_click_offset - from) / usable); }
          set = true;
        }
      }
      else if (held_by_keys()) {
        if (g.active_id_is_just_activated) {
          g.slider_current_accum = 0.0f;
          g.slider_current_accum_dirty = false;
        }
        float d = get_nav_tweak_pressed_amount(axis_x);
        if (d != 0.0f) {
          const bool slow = tweak_key(true);
          if (!whole && format_precision(format, 3) > 0) { d /= slow ? 1000.0f : 100.0f; }
          else if ((span <= 100.0f && span != 0.0f) || slow) {
            d = (d < 0.0f ? -1.0f : 1.0f) / span; // by one
          }
          else { d /= 100.0f; }
          if (tweak_key(false)) { d *= 10.0f; }
          g.slider_current_accum += d;
          g.slider_current_accum_dirty = true;
        }
        d = g.slider_current_accum;
        if (g.nav_activate_pressed_id == id && !g.active_id_is_just_activated) { clear_active_id(); }
        else if (g.slider_current_accum_dirty) {
          t = range.to_ratio(*v);
          if ((t >= 1.0f && d > 0.0f) || (t <= 0.0f && d < 0.0f)) { g.slider_current_accum = 0.0f; }
          else {
            // what rounding took away is kept for the next press
            const float before = t;
            set = true;
            t = saturate(t + d);
            const float moved = range.to_ratio(round_to_format(format, flags, range.to_value(t))) - before;
            g.slider_current_accum -= d > 0 ? min_of(moved, d) : max_of(moved, d);
          }
          g.slider_current_accum_dirty = false;
        }
      }
      if (set) {
        T now = round_to_format(format, flags, range.to_value(t));
        // shift passes the stops
        if (g.active_id_source == input_source_mouse && !g.io.KeyShift) {
          float nearest = g.font_size * 0.35f;
          for (int i = 0; i < slider_stops_count; i++) {
            const T stop = (T)slider_stops[i];
            const float away = std::fabs(range.to_ratio(stop) - t) * usable;
            if (stop >= min && stop <= max && away < nearest) {
              nearest = away;
              now = stop;
            }
          }
        }
        changed = *v != now;
        *v = now;
      }
    }

    if (length >= 1.0f) {
      const float at = grab_pos();
      *out_grab = fan::rect_t(at - grab * 0.5f, bb.min.y + pad, at + grab * 0.5f, bb.max.y - pad);
    }
    return changed;
  }

  //------------------------------------------------------- drag and slider fields

  static bool number_field(const char* label, data_type_t type, void* v, bool slider, float speed, const void* min,
    const void* max, const char* format, slider_flags_t flags) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const bool can_type = !(flags & slider_flags_no_input);
    const auto [id, label_size, frame, bb, visible] =
      labelled_item(label, calc_item_width(), true, can_type ? item_flags_inputable : 0);
    if (!visible) { return false; }
    if (!format) { format = data_type_get_info(type)->print_fmt; }

    const bool hovered = item_hoverable(frame, id, g.last_item_data.item_flags);
    bool typing = can_type && temp_input_is_active(id);
    if (!typing) {
      // Ctrl and a click, Tab or Enter: typed in. A drag also with a double click
      const bool clicked = hovered && is_mouse_clicked(0, input_flags_none, id);
      const bool twice = !slider && hovered && is_mouse_double_clicked(0, id);
      const bool activate = clicked || twice || g.nav_activate_id == id;
      if (clicked || twice) { set_key_owner(key_mouse_left, id); }
      if (activate && can_type) {
        typing = (clicked && g.io.KeyCtrl) || twice || (g.nav_activate_id == id && g.nav_activate_is_typing);
      }
      if (!slider && g.io.ConfigDragClickToInputText && can_type && !typing && g.active_id == id && hovered &&
          g.io.MouseReleased[0] && !is_mouse_drag_past_threshold(0, g.io.MouseDragThreshold * drag_threshold)) {
        g.nav_activate_id = id;
        g.nav_activate_is_typing = true;
        typing = true;
      }
      if (activate && !typing) {
        set_active_id(id, window);
        focus_window(window);
        if (clicked || twice) { set_nav_id(id, window); }
        g.active_id_uses_arrows = true;
      }
    }
    if (typing) {
      bool clamps = (flags & slider_flags_clamp_on_input) != 0;
      if (!slider && clamps) {
        // a drag without a range has none here either
        const int order = min && max ? data_type_compare(type, min, max) : -1;
        const std::uint64_t zero = 0;
        clamps =
          (min || max) &&
          (order < 0 || (order == 0 && (data_type_compare(type, min, &zero) != 0 || (flags & slider_flags_clamp_zero_range))));
      }
      return temp_input_scalar(frame, id, label, type, v, format, clamps ? min : NULL, clamps ? max : NULL);
    }

    const bool active = g.active_id == id;
    render_nav_cursor(frame, id);
    render_frame(frame.min, frame.max, state_color(active, active || hovered, col_frame_bg), true, style.FrameRounding);
    bool changed;
    if (slider) {
      fan::rect_t grab;
      changed = wide(type, v, [&]<typename T, typename W>(W* w) {
        return slide_value<W>(frame, id, w, (W) * (const T*)min, (W) * (const T*)max, format, flags, &grab);
      });
      slider_stops_count = 0;
      if (grab.max.x > grab.min.x) {
        window->draw_list->add_rect_filled(
          grab.min, grab.max, get_color_u32(g.active_id == id ? col_slider_grab_active : col_slider_grab), style.GrabRounding);
      }
    }
    else { changed = drag_behavior(id, type, v, speed, min, max, format, flags); }
    if (changed) { mark_item_edited(id); }

    char text[64];
    const char* end = text + data_type_format_string(text, arraysize(text), type, v, format);
    const fan::vec2 text_size = calc_text_size(text, end, true, 0.0f), middle = 0.5f;
    // a dark edge keeps the value readable when the grab moves under it. As see-through as the text
    const float text_alpha = get_style_color(col_text).a;
    if (slider && text_alpha > 0.0f) {
      push_style_color(col_text, col32(0, 0, 0, (int)(text_alpha * 255.0f)));
      for (int i = 0; i < 9; i++) {
        const fan::vec2 off(i / 3 - 1, i % 3 - 1);
        if (i != 4) { text_on_field(frame.min + off, frame.max + off, text, end, &text_size, middle); }
      }
      pop_style_color();
    }
    text_on_field(frame.min, frame.max, text, end, &text_size, middle);
    label_beside(frame, label, label_size);
    g_test_info(id, label);
    return changed;
  }

  bool drag_scalar(const char* label, data_type_t type, void* v, float speed, const void* min, const void* max,
    const char* format, slider_flags_t flags) {
    return number_field(label, type, v, false, speed, min, max, format, flags);
  }

  bool slider_scalar(
    const char* label, data_type_t type, void* v, const void* min, const void* max, const char* format, slider_flags_t flags) {
    slider_stops = slider_next_stops;
    slider_stops_count = slider_next_stops_count;
    set_next_slider_stops(NULL, 0);
    return number_field(label, type, v, true, 0.0f, min, max, format, flags);
  }

  // several beside each other
  template <typename F>
  static bool number_fields(const char* label, data_type_t type, void* v, int components, F&& field) {
    if (get_current_window()->skip_items) { return false; }
    const float gap = gui_context->style.ItemInnerSpacing.x;
    bool changed = false;
    begin_group();
    push_id(label);
    push_multi_items_widths(components, calc_item_width());
    for (int i = 0; i < components; i++) {
      push_id(i);
      if (i > 0) { same_line(0, gap); }
      changed |= field((char*)v + i * data_type_get_info(type)->size);
      pop_id();
      pop_item_width();
    }
    pop_id();
    const char* label_end = find_rendered_text_end(label);
    if (label != label_end) {
      same_line(0, gap);
      text_ex(label, label_end);
    }
    end_group();
    return changed;
  }

  bool drag_scalar_n(cstr_t label, data_type_t type, void* v, int components, float speed, const void* min, const void* max,
    const char* format, slider_flags_t flags) {
    return number_fields(
      label, type, v, components, [&](void* p) { return drag_scalar("", type, p, speed, min, max, format, flags); });
  }

  bool slider_scalar_n(cstr_t label, data_type_t type, void* v, int components, const void* min, const void* max,
    const char* format, slider_flags_t flags) {
    return number_fields(
      label, type, v, components, [&](void* p) { return slider_scalar("", type, p, min, max, format, flags); });
  }

  bool drag_float(const char* label, float* v, float speed, float min, float max, const char* format, slider_flags_t flags) {
    return drag_scalar(label, data_type_float, v, speed, &min, &max, format, flags);
  }

  bool drag_float3(const char* label, float v[3], float speed, float min, float max, const char* format, slider_flags_t flags) {
    return drag_scalar_n(label, data_type_float, v, 3, speed, &min, &max, format, flags);
  }

  bool slider_float(const char* label, float* v, float min, float max, const char* format, slider_flags_t flags) {
    return slider_scalar(label, data_type_float, v, &min, &max, format, flags);
  }

  //------------------------------------------------------- tree

  bool tree_node_behavior(id_t id, tree_node_flags_t flags, const char* label, const char* label_end) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const style_t& style = g.style;
    storage_t* kept = window->dc.state_storage;
    const bool framed = (flags & tree_node_flags_framed) != 0, leaf = (flags & tree_node_flags_leaf) != 0;
    const bool all_columns = (flags & tree_node_flags_span_all_columns) && g.current_table,
               label_all_columns = (flags & tree_node_flags_label_span_all_columns) && g.current_table;
    const float size = g.font_size, base = window->dc.curr_line_text_base_offset;
    const fan::vec2 pad = framed || (flags & tree_node_flags_frame_padding)
                            ? style.FramePadding
                            : fan::vec2(style.FramePadding.x, min_of(base, style.FramePadding.y));
    const fan::vec2 cursor = window->dc.cursor_pos;
    if (!label_end) { label_end = find_rendered_text_end(label); }
    const fan::vec2 label_size = calc_text_size(label, label_end, false);
    const float text_x = size + pad.x * (framed ? 3 : 2), text_w = size + label_size.x + pad.x * 2;
    const float height = max_of(min_of(window->dc.curr_line_size.y, size + style.FramePadding.y * 2), label_size.y + pad.y * 2);

    fan::rect_t frame(cursor.x, cursor.y, window->work_rect.max.x, cursor.y + height);
    if (all_columns) {
      frame.min.x = window->parent_work_rect.min.x;
      frame.max.x = window->parent_work_rect.max.x;
    }
    else {
      if (flags & tree_node_flags_span_full_width) { frame.min.x = window->work_rect.min.x; }
      if (flags & tree_node_flags_span_label_width) { frame.max.x = cursor.x + text_w + pad.x; }
    }
    if (framed) { frame.expand(fan::vec2(trunc_(window->WindowPadding.x * 0.5f), 0.0f)); }
    fan::vec2 text_pos(cursor.x + text_x, cursor.y + max_of(pad.y, base));
    item_size(fan::vec2(text_w, height), pad.y);

    // a plain node is only pressed on its text
    fan::rect_t hit = frame;
    if (!(flags & (tree_node_flags_framed | tree_node_flags_span_avail_width | tree_node_flags_span_full_width |
                    tree_node_flags_span_label_width | tree_node_flags_span_all_columns))) {
      hit.max.x = frame.min.x + text_w + (label_size.x > 0.0f ? style.ItemSpacing.x * 2.0f : 0.0f);
    }

    bool open = true;
    if (!leaf) {
      const int stored = kept->get_int(id, -1);
      open = stored != -1 ? stored != 0 : (flags & tree_node_flags_default_open) != 0;
      if (g.next_item_data.has_open && ((g.next_item_data.open_cond & cond_always) || stored == -1)) {
        open = g.next_item_data.open_val;
        kept->set_int(id, open);
      }
    }
    g.next_item_data.has_open = false;

    const fan::rect_t clip = window->clip_rect;
    if (all_columns || label_all_columns) {
      window->clip_rect.min.x = window->parent_work_rect.min.x;
      window->clip_rect.max.x = window->parent_work_rect.max.x;
    }
    const bool visible = item_add(hit, id);
    window->clip_rect = clip;
    g.last_item_data.status_flags |= item_status_flags_has_display_rect;
    g.last_item_data.display_rect = frame;
    if (!visible) {
      if (open && !(flags & tree_node_flags_no_tree_push_on_open)) { tree_push_override_id(id); }
      g_test_info(id, label);
      return open;
    }
    if (all_columns || label_all_columns) { table_push_background_channel(); }

    const float arrow_x = cursor.x - style.TouchExtraPadding.x;
    const bool on_arrow =
      g.io.MousePos.x >= arrow_x && g.io.MousePos.x < cursor.x + size + pad.x * 2.0f + style.TouchExtraPadding.x;
    button_flags_t button = on_arrow ? button_flags_pressed_on_click : button_flags_pressed_on_click_release;
    if (!on_arrow && (flags & tree_node_flags_open_on_double_click)) { button |= button_flags_pressed_on_double_click; }
    if ((flags & tree_node_flags_allow_overlap) || (g.last_item_data.item_flags & item_flags_allow_overlap)) {
      button |= button_flags_allow_overlap;
    }
    if (!leaf) { button |= button_flags_pressed_on_drag_drop_hold; }
    if (window != g.hovered_window || !on_arrow) { button |= button_flags_no_key_mods_allowed; }
    const auto [pressed, hovered, held] = press(hit, id, button);
    if (!leaf) {
      bool toggled = false;
      if (pressed && g.drag_drop_hold_just_pressed_id == id) {
        toggled = !open; // something dragged waits over it
      }
      else if (pressed) {
        toggled = !(flags & tree_node_flags_open_on_mask) || g.nav_activate_id == id ||
                  ((flags & tree_node_flags_open_on_arrow) && on_arrow && !g.nav_disable_mouse_hover) ||
                  ((flags & tree_node_flags_open_on_double_click) && g.io.MouseClickedCount[0] == 2);
      }
      if (g.nav_id == id && arrow_pressed(open ? dir_left : dir_right, id)) { toggled = true; }
      if (toggled) {
        open = !open;
        kept->set_int(id, open);
        g.last_item_data.status_flags |= item_status_flags_toggled_open;
      }
    }

    draw_list_t* list = window->draw_list;
    const std::uint32_t text_col = get_color_u32(col_text), bg = state_color(held, hovered, col_header);
    if (framed) { render_frame(frame.min, frame.max, bg, true, style.FrameRounding); }
    else if (hovered || (flags & tree_node_flags_selected)) { render_frame(frame.min, frame.max, bg, false); }
    render_nav_cursor(frame, id, nav_render_cursor_flags_compact);
    if (flags & tree_node_flags_bullet) {
      render_bullet(list, fan::vec2(text_pos.x - text_x * (framed ? 0.60f : 0.5f), text_pos.y + size * 0.5f), text_col);
    }
    else if (!leaf) {
      render_arrow(list, fan::vec2(cursor.x + pad.x, text_pos.y + (framed ? 0.0f : size * 0.15f)), text_col,
        open ? dir_down : dir_right, framed ? 1.0f : 0.70f);
    }
    else if (framed) { text_pos.x -= text_x - pad.x; }
    if (framed && (flags & tree_node_flags_clip_label_for_trailing_button)) { frame.max.x -= size + style.FramePadding.x; }

    if (all_columns && !label_all_columns) { table_pop_background_channel(); }
    if (framed) { text_on_field(text_pos, frame.max, label, label_end, &label_size); }
    else { render_text(text_pos, label, label_end, false); }
    if (label_all_columns) { table_pop_background_channel(); }

    if (open && !(flags & tree_node_flags_no_tree_push_on_open)) { tree_push_override_id(id); }
    g_test_info(id, label);
    return open;
  }

  void tree_push_override_id(id_t id) {
    indent();
    gui_context->current_window->dc.tree_depth++;
    push_override_id(id);
  }

  void tree_pop() {
    unindent();
    gui_context->current_window->dc.tree_depth--;
    pop_id();
  }

  template <typename T>
  static bool tree_node_v(T id, tree_node_flags_t flags, const char* fmt, va_list args) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    const char* end;
    const char* label = format_temp(&end, fmt, args);
    return tree_node_behavior(window->get_id(id), flags, label, end);
  }
#define TREE_NODE_V(flags)                             \
  va_list args;                                        \
  va_start(args, fmt);                                 \
  const bool open = tree_node_v(id, flags, fmt, args); \
  va_end(args);                                        \
  return open

  bool tree_node_ex(const char* label, tree_node_flags_t flags) {
    window_t* window = get_current_window();
    return !window->skip_items && tree_node_behavior(window->get_id(label), flags, label);
  }
  bool tree_node(const char* label) { return tree_node_ex(label, 0); }
  bool tree_node(const char* id, const char* fmt, ...) { TREE_NODE_V(0); }
  bool tree_node(const void* id, const char* fmt, ...) { TREE_NODE_V(0); }
  bool tree_node_ex(const char* id, tree_node_flags_t flags, const char* fmt, ...) { TREE_NODE_V(flags); }
  bool tree_node_ex(const void* id, tree_node_flags_t flags, const char* fmt, ...) { TREE_NODE_V(flags); }

  bool collapsing_header(const char* label, tree_node_flags_t flags) {
    return tree_node_ex(label, flags | tree_node_flags_collapsing_header);
  }

  bool collapsing_header(const char* label, bool* p_visible, tree_node_flags_t flags) {
    window_t* window = get_current_window();
    if (window->skip_items || (p_visible && !*p_visible)) { return false; }
    if (!p_visible) { return collapsing_header(label, flags); }
    context_t& g = *gui_context;
    const id_t id = window->get_id(label);
    const bool open = tree_node_behavior(id,
      flags | tree_node_flags_collapsing_header | tree_node_flags_allow_overlap | tree_node_flags_clip_label_for_trailing_button,
      label);
    const last_item_data_t header = g.last_item_data;
    const fan::vec2 pad = g.style.FramePadding;
    if (close_button(hash_str("#CLOSE", 0, id),
          fan::vec2(max_of(header.rect.min.x, header.rect.max.x - pad.x - g.font_size), header.rect.min.y + pad.y))) {
      *p_visible = false;
    }
    g.last_item_data = header;
    return open;
  }

  //------------------------------------------------------- selectable, list box

  bool selectable(cstr_t label, bool selected, selectable_flags_t flags, const fan::vec2& size_arg) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const id_t id = window->get_id(label);
    const fan::vec2 label_size = calc_text_size(label, NULL, true);
    fan::vec2 size(size_arg.x != 0.0f ? size_arg.x : label_size.x, size_arg.y != 0.0f ? size_arg.y : label_size.y);
    const fan::vec2 pos(window->dc.cursor_pos.x, window->dc.cursor_pos.y + window->dc.curr_line_text_base_offset);
    item_size(size, 0.0f);

    const bool all_columns = (flags & selectable_flags_span_all_columns) != 0;
    const float min_x = all_columns ? window->parent_work_rect.min.x : pos.x,
                max_x = all_columns ? window->parent_work_rect.max.x : window->work_rect.max.x;
    if (size_arg.x == 0.0f || (flags & selectable_flags_span_avail_width)) { size.x = max_of(label_size.x, max_x - min_x); }
    const fan::vec2 text_max(min_x + size.x, pos.y + size.y);
    fan::rect_t bb(min_x, pos.y, text_max.x, text_max.y);
    // no gap between two of them
    const fan::vec2 gap(all_columns ? 0.0f : style.ItemSpacing.x, style.ItemSpacing.y), first = trunc(gap * 0.5f);
    bb.min -= first;
    bb.max += gap - first;

    const fan::rect_t clip = window->clip_rect;
    if (all_columns) {
      window->clip_rect.min.x = window->parent_work_rect.min.x;
      window->clip_rect.max.x = window->parent_work_rect.max.x;
    }
    const bool visible = item_add(bb, id, NULL, (flags & selectable_flags_disabled) ? item_flags_disabled : 0);
    window->clip_rect = clip;
    if (!visible) { return false; }
    const bool disables = (flags & selectable_flags_disabled) && !(g.current_item_flags & item_flags_disabled);
    if (disables) { begin_disabled(); }
    if (all_columns) {
      if (g.current_table) { table_push_background_channel(); }
      else if (window->dc.current_columns) { push_columns_background(); }
    }

    button_flags_t button = 0;
    if (flags & selectable_flags_no_holding_active_id) { button |= button_flags_no_holding_active_id; }
    if (flags & selectable_flags_no_set_key_owner) { button |= button_flags_no_set_key_owner; }
    if (flags & selectable_flags_select_on_click) { button |= button_flags_pressed_on_click; }
    if (flags & selectable_flags_select_on_release) { button |= button_flags_pressed_on_release; }
    if (flags & selectable_flags_allow_double_click) {
      button |= button_flags_pressed_on_click_release | button_flags_pressed_on_double_click;
    }
    if ((flags & selectable_flags_allow_overlap) || (g.last_item_data.item_flags & item_flags_allow_overlap)) {
      button |= button_flags_allow_overlap;
    }
    const auto [pressed, hovered, held] = press(bb, id, button);
    // the keyboard goes on from where the mouse is
    if ((pressed || (hovered && (flags & selectable_flags_set_nav_id_on_hover))) && !g.nav_disable_mouse_hover &&
        g.nav_window == window && !window->dc.menu_layer) {
      set_nav_id(id, window);
      g.nav_cursor_visible = false;
    }
    if (pressed) { mark_item_edited(id); }

    const bool lit = hovered || (flags & selectable_flags_highlight);
    if (lit || selected) {
      const std::uint32_t col = state_color(held, lit, col_header);
      if (g_soft_widgets) {
        // rounded and a bit inside the row. In a popup as wide as that
        fan::vec2 a = bb.min + 1.0f, b = bb.max - 1.0f;
        if (window->flags & window_flags_popup) {
          const float edge = max_of(4.0f, trunc_(window->WindowPadding.x * 0.5f));
          a.x = window->inner_rect.min.x + edge;
          b.x = window->inner_rect.max.x - edge;
        }
        window->draw_list->add_rect_filled(a, b, col, min_of(max_of(style.FrameRounding, 6.0f), (b.y - a.y) * 0.5f));
      }
      else { render_frame(bb.min, bb.max, col, false); }
    }
    if (g.nav_id == id) { render_nav_cursor(bb, id, nav_render_cursor_flags_compact | nav_render_cursor_flags_no_rounding); }

    if (all_columns) {
      if (g.current_table) { table_pop_background_channel(); }
      else if (window->dc.current_columns) { pop_columns_background(); }
    }
    render_text_clipped(pos, text_max, label, NULL, &label_size, style.SelectableTextAlign, &bb);
    if (pressed && (window->flags & window_flags_popup) && !(flags & selectable_flags_no_auto_close_popups) &&
        (g.last_item_data.item_flags & item_flags_auto_close_popups)) {
      close_current_popup();
    }
    if (disables) { end_disabled(); }
    g_test_info(id, label);
    return pressed;
  }

  bool selectable(cstr_t label, bool* p_selected, selectable_flags_t flags, const fan::vec2& size) {
    const bool pressed = selectable(label, *p_selected, flags, size);
    if (pressed) { *p_selected = !*p_selected; }
    return pressed;
  }

  typedef const char* (*item_name)(void* data, int i);
  static const char* name_in_array(void* data, int i) { return ((const char* const*)data)[i]; }

  // the rows of a combo or list box. always: also true for the one that was chosen already
  static bool choose_item(int* current, item_name name, void* data, int count, float row_h, bool always) {
    bool changed = false;
    list_clipper_t clipper;
    clipper.begin(count, row_h);
    clipper.include_item_by_index(*current);
    while (clipper.step()) {
      for (int i = clipper.display_start; i < clipper.display_end; i++) {
        const char* text = name(data, i);
        const bool selected = i == *current;
        push_id(i);
        if (selectable(text ? text : "*Unknown item*", selected) && (always || *current != i)) {
          *current = i;
          changed = true;
        }
        if (selected) { set_item_default_focus(); }
        pop_id();
      }
    }
    return changed;
  }

  bool list_box(cstr_t label, int* current_item, item_name getter, void* data, int count, int height_in_items) {
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const float row_h = get_text_line_height_with_spacing();
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    if (height_in_items < 0) { height_in_items = min_of(count, 7); }
    const id_t id = get_id(label);
    const fan::vec2 label_size = calc_text_size(label, NULL, true), at = window->dc.cursor_pos;
    const fan::vec2 size = trunc(calc_item_size(
      fan::vec2(0.0f, trunc(row_h * (height_in_items + 0.25f) + style.FramePadding.y * 2.0f)), calc_item_width(), 0.0f));
    const fan::rect_t frame(at, at + fan::vec2(size.x, max_of(size.y, label_size.y))),
      bb(frame.min, frame.max + fan::vec2(label_width(label_size), 0.0f));
    g.next_item_data = {};
    if (!window->clip_rect.overlaps(bb)) {
      item_size(bb.get_size(), style.FramePadding.y);
      item_add(bb, 0, &frame);
      g.next_window_data = {};
      return false;
    }

    begin_group();
    if (label_size.x > 0.0f) {
      label_beside(frame, label, label_size);
      window->dc.cursor_max_pos = max_of(window->dc.cursor_max_pos,
        fan::vec2(frame.max.x + style.ItemInnerSpacing.x, frame.min.y + style.FramePadding.y) + label_size);
      align_text_to_frame_padding();
    }
    begin_child(id, frame.get_size(), child_flags_frame_style);
    const bool changed = choose_item(current_item, getter, data, count, row_h, true);
    end_child();
    end_group();
    if (changed) { mark_item_edited(g.last_item_data.id); }
    return changed;
  }

  bool list_box(cstr_t label, int* current_item, const char* const items[], int count, int height_in_items) {
    return list_box(label, current_item, name_in_array, (void*)items, count, height_in_items);
  }

  //------------------------------------------------------- combo

  static int combo_depth = 0;

  static float popup_height_of(int items) {
    const context_t& g = *gui_context;
    return items <= 0 ? FLT_MAX
                      : (g.font_size + g.style.ItemSpacing.y) * items - g.style.ItemSpacing.y + g.style.WindowPadding.y * 2;
  }

  bool begin_combo(const char* label, const char* preview, combo_flags_t flags) {
    context_t& g = *gui_context;
    window_t* window = get_current_window();
    const context_t::next_window_t next = g.next_window_data; // for the popup, not for what is here
    g.next_window_data = {};
    if (window->skip_items) { return false; }
    const style_t& style = g.style;
    const bool has_arrow = !(flags & combo_flags_no_arrow_button), has_preview = !(flags & combo_flags_no_preview),
               fits = (flags & combo_flags_width_fit_preview) != 0;
    const float arrow = has_arrow ? get_frame_height() : 0.0f;
    const float w = !has_preview ? arrow
                    : fits       ? arrow + (preview ? calc_text_size(preview, NULL, true).x : 0.0f) + style.FramePadding.x * 2.0f
                                 : calc_item_width();
    const auto [id, label_size, frame, bb, visible] = labelled_item(label, w, true);
    if (!visible) { return false; }

    const auto [pressed, hovered, held] = press(frame, id);
    const id_t popup_id = hash_str("##ComboPopup", 0, id);
    bool open = is_popup_open(popup_id, popup_flags_none);
    if (pressed && !open) {
      open_popup_ex(popup_id);
      open = true;
    }

    draw_list_t* list = window->draw_list;
    const float value_x2 = max_of(frame.min.x, frame.max.x - arrow);
    const bool arrow_fits = has_arrow && value_x2 + arrow - style.FramePadding.x <= frame.max.x;
    const std::uint32_t text_col = get_color_u32(col_text);
    render_nav_cursor(frame, id);
    if (g_soft_widgets) {
      // one field with a thin arrow, the hover colour fades
      const float hover = soft_animate(id, hovered || open ? 1.0f : 0.0f),
                  rounding = max_of(style.FrameRounding, frame.get_height() * 0.35f);
      list->add_rect_filled(frame.min, frame.max,
        get_color_u32(lerp_of(get_style_color(col_frame_bg), get_style_color(col_frame_bg_hovered), hover)), rounding);
      if (arrow_fits) {
        chevron(list, fan::vec2(value_x2 + arrow * 0.5f, frame.get_center().y), open ? dir_up : dir_down, text_col);
      }
      if (style.FrameBorderSize > 0.0f) {
        list->add_rect(frame.min, frame.max, get_color_u32(col_border), rounding, 0, style.FrameBorderSize);
      }
    }
    else {
      if (has_preview) {
        list->add_rect_filled(frame.min, fan::vec2(value_x2, frame.max.y),
          get_color_u32(hovered ? col_frame_bg_hovered : col_frame_bg), style.FrameRounding,
          has_arrow ? draw_flags_round_corners_left : draw_flags_round_corners_all);
      }
      if (has_arrow) {
        list->add_rect_filled(fan::vec2(value_x2, frame.min.y), frame.max,
          get_color_u32(open || hovered ? col_button_hovered : col_button), style.FrameRounding,
          w <= arrow ? draw_flags_round_corners_all : draw_flags_round_corners_right);
      }
      if (arrow_fits) { render_arrow(list, fan::vec2(value_x2, frame.min.y) + style.FramePadding.y, text_col, dir_down); }
      render_frame_border(frame.min, frame.max, style.FrameRounding);
    }
    if (preview && has_preview) { text_on_field(frame.min + style.FramePadding, fan::vec2(value_x2, frame.max.y), preview); }
    label_beside(frame, label, label_size);
    g_test_info(id, label);
    if (!open) { return false; }

    // the popup: at least as wide, below, or above when there is no room
    g.next_window_data = next;
    if (next.has_constraint) { g.next_window_data.min_size.x = max_of(next.min_size.x, w); }
    else {
      const int rows = (flags & combo_flags_height_small)     ? 4
                       : (flags & combo_flags_height_large)   ? 20
                       : (flags & combo_flags_height_largest) ? -1
                                                              : 8;
      set_next_window_size_constraints(fan::vec2(next.has_size && next.size.x > 0.0f ? 0.0f : w, 0.0f),
        fan::vec2(FLT_MAX, next.has_size && next.size.y > 0.0f ? FLT_MAX : popup_height_of(rows)));
    }
    char name[16];
    format_string(name, arraysize(name), "##Combo_%02d", combo_depth);
    window_t* popup = find_window_by_name(name);
    if (popup && popup->was_active) {
      const fan::vec2 size = calc_window_next_auto_fit_size(popup);
      popup->auto_pos_last_direction = (flags & combo_flags_popup_align_left) ? dir_left : dir_down;
      set_next_window_pos(find_best_window_pos_for_popup_ex(frame.get_bl(), size, &popup->auto_pos_last_direction,
        get_popup_allowed_extent_rect(popup), frame, popup_position_policy_combo_box));
    }
    push_style_var(style_var_window_padding, fan::vec2(style.FramePadding.x, style.WindowPadding.y));
    const bool shown = begin(name, NULL,
      window_flags_always_auto_resize | window_flags_popup | window_flags_no_title_bar | window_flags_no_resize |
        window_flags_no_saved_settings | window_flags_no_move);
    pop_style_var();
    if (!shown) {
      end_popup();
      return false;
    }
    combo_depth++;
    return true;
  }

  void end_combo() {
    end_popup();
    combo_depth--;
  }

  bool combo(cstr_t label, int* current_item, item_name getter, void* data, int count, int max_rows) {
    context_t& g = *gui_context;
    const char* preview = *current_item >= 0 && *current_item < count ? getter(data, *current_item) : NULL;
    if (max_rows != -1 && !g.next_window_data.has_constraint) {
      set_next_window_size_constraints(fan::vec2(0, 0), fan::vec2(FLT_MAX, popup_height_of(max_rows)));
    }
    if (!begin_combo(label, preview)) { return false; }
    const bool changed = choose_item(current_item, getter, data, count, -1.0f, false);
    end_combo();
    if (changed) { mark_item_edited(g.last_item_data.id); }
    return changed;
  }

  bool combo(cstr_t label, int* current_item, const char* const items[], int count, int max_rows) {
    return combo(label, current_item, name_in_array, (void*)items, count, max_rows);
  }

  // "one\0two\0"
  bool combo(cstr_t label, int* current_item, const char* items, int max_rows) {
    int count = 0;
    for (const char* p = items; *p; p += strlen(p) + 1) { count++; }
    const item_name name = [](void* data, int i) -> const char* {
      const char* p = (const char*)data;
      for (; *p && i > 0; i--) { p += strlen(p) + 1; }
      return *p ? p : NULL;
    };
    return combo(label, current_item, name, (void*)items, count, max_rows);
  }

  //------------------------------------------------------- menus

  // icon, label, shortcut and mark: as wide as the widest of the last frame
  void menu_columns_t::update(float spacing, bool reappearing) {
    if (reappearing) { memset(widths, 0, sizeof(widths)); }
    this->spacing = (std::uint32_t)spacing;
    calc(true);
    memset(widths, 0, sizeof(widths));
    total = next_total;
    next_total = 0;
  }

  void menu_columns_t::calc(bool update_offsets) {
    std::uint32_t x = 0;
    bool gap = false;
    for (int i = 0; i < 4; i++) {
      if (gap && widths[i] > 0) { x += spacing; }
      gap |= widths[i] > 0;
      if (update_offsets) { offset[i] = (std::uint16_t)(i ? x : 0); }
      x += widths[i];
    }
    next_total = x;
  }

  float menu_columns_t::declare(float icon, float label, float shortcut, float mark) {
    const float w[4] = {icon, label, shortcut, mark};
    for (int i = 0; i < 4; i++) { widths[i] = max_of(widths[i], (std::uint16_t)w[i]); }
    calc(false);
    return (float)max_of(total, next_total);
  }

  // left and right go from one open menu of a bar to the next
  static vector_t<id_t> bar_menus; // of the bar being filled
  static id_t bar_menu_to_open = 0;

  bool begin_menu_bar() {
    window_t* window = get_current_window();
    if (window->skip_items || !(window->flags & window_flags_menu_bar)) { return false; }
    begin_group(); // only to come back to where it was
    push_id("##menubar");
    const fan::rect_t bar = window->menu_bar_rect();
    const float border = window->WindowBorderSize;
    fan::rect_t clip(floor(bar.min.x + border), floor(bar.min.y + border),
      floor(max_of(bar.min.x, bar.max.x - max_of(window->WindowRounding, border))), floor(bar.max.y));
    clip.clip_with(window->outer_rect_clipped);
    push_clip_rect(clip.min, clip.max, false);
    window->dc.cursor_pos = window->dc.cursor_max_pos = bar.min + window->dc.menu_bar_offset;
    window->dc.horizontal = window->dc.menu_layer = window->dc.menu_bar_appending = true;
    window->dc.is_same_line = false;
    align_text_to_frame_padding();
    bar_menus.resize(0);
    return true;
  }

  void end_menu_bar() {
    window_t* window = get_current_window();
    if (window->skip_items) { return; }
    context_t& g = *gui_context;
    if (g.nav_window && (g.nav_window->flags & window_flags_child_menu) && g.open_popup_stack.size > g.begin_popup_stack.size) {
      window_t* top = g.nav_window;
      while (top->parent_window && (top->parent_window->flags & window_flags_child_menu)) { top = top->parent_window; }
      const int at = bar_menus.find_index(g.open_popup_stack[g.begin_popup_stack.size].popup_id);
      if (top->parent_window == window && at >= 0) {
        int step = arrow_pressed(dir_right, g.nav_window->id) ? 1 : 0;
        if (top == g.nav_window && arrow_pressed(dir_left, g.nav_window->id)) { // deeper it closes that menu
          step = -1;
        }
        if (step && bar_menus.size > 1) {
          bar_menu_to_open = bar_menus[(at + step + bar_menus.size) % bar_menus.size];
          close_popup_to_level(g.begin_popup_stack.size, true);
        }
      }
    }

    pop_clip_rect();
    pop_id();
    window->dc.menu_bar_offset.x = window->dc.cursor_pos.x - window->pos.x; // more can be added later
    window->dc.ideal_max_pos.x = max_of(window->dc.ideal_max_pos.x, window->dc.cursor_max_pos.x - window->scroll.x);
    const context_t::group_data_t& was = g.group_stack.back();
    window->dc.cursor_pos = was.cursor_pos;
    window->dc.cursor_pos_prev_line = was.cursor_pos_prev_line;
    window->dc.cursor_max_pos = was.cursor_max_pos;
    window->dc.curr_line_size = was.curr_line_size;
    window->dc.curr_line_text_base_offset = was.curr_line_text_base_offset;
    window->dc.indent = was.indent;
    window->dc.group_offset = was.group_offset;
    g.group_stack.pop_back();
    window->dc.horizontal = window->dc.menu_layer = window->dc.menu_bar_appending = window->dc.is_same_line = false;
  }

  bool begin_main_menu_bar() {
    context_t& g = *gui_context;
    const char* name = "##MainMenuBar";
    const window_t* bar = find_window_by_name(name);
    if (!bar || bar->begin_count == 0) {
      const float h = get_frame_height();
      set_next_window_pos(g.main_viewport.pos + g.work_inset_min_next);
      set_next_window_size(fan::vec2(g.main_viewport.size.x - g.work_inset_min_next.x - g.work_inset_max_next.x, h));
      g.work_inset_min_next.y += h; // the rest of the screen is for the others
    }
    const fan::vec2 safe = g.style.DisplaySafeAreaPadding;
    g.next_window_data.menu_bar_offset = fan::vec2(safe.x, max_of(safe.y - g.style.FramePadding.y, 0.0f));
    push_style_var(style_var_window_rounding, 0.0f);
    push_style_var(style_var_window_min_size, fan::vec2(0, 0));
    const bool open = begin(name, NULL,
      window_flags_no_scrollbar | window_flags_no_saved_settings | window_flags_menu_bar | window_flags_no_title_bar |
        window_flags_no_resize | window_flags_no_move | window_flags_no_docking);
    pop_style_var(2);
    g.next_window_data.menu_bar_offset = fan::vec2();
    if (open) { begin_menu_bar(); }
    else { end(); }
    return open;
  }

  void end_main_menu_bar() {
    context_t& g = *gui_context;
    end_menu_bar();
    // a click on it does not take the focus away for longer than a menu is open
    if (g.current_window == g.nav_window && g.open_popup_stack.size == 0 && g.active_id == 0 && !g.nav_cursor_visible &&
        bar_menu_to_open == 0) {
      focus_top_most_window_under_one(g.nav_window, NULL);
    }
    end();
  }

  // a menu beside this one is open: hovering is enough to open this one
  static bool is_root_of_open_menu_set() {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    if (g.open_popup_stack.size <= g.begin_popup_stack.size || (window->flags & window_flags_child_menu)) { return false; }
    const popup_data_t& upper = g.open_popup_stack[g.begin_popup_stack.size];
    // one of the bar and one of the window below it are not beside each other
    const bool from_bar = upper.open_parent_id == hash_str("##menubar", 0, window->id);
    if (upper.open_parent_id != window->id_stack.back() && from_bar != window->dc.menu_layer) { return false; }
    return upper.window && (upper.window->flags & window_flags_child_menu) &&
           is_window_child_of(upper.window, window, true, false);
  }

  // On the way from an item to its open submenu, over other items
  static bool moves_toward_menu(window_t* window) {
    context_t& g = *gui_context;
    if (g.hovered_window != window || g.open_popup_stack.size <= g.begin_popup_stack.size) { return false; }
    window_t* child = g.open_popup_stack[g.begin_popup_stack.size].window;
    if (!child || child->parent_window != window) { return false; }
    const float unit = g.font_size, dir = window->pos.x < child->pos.x ? 1.0f : -1.0f;
    const fan::rect_t r = child->rect();
    fan::vec2 a = g.io.MousePos - g.io.MouseDelta, b = dir > 0.0f ? r.get_tl() : r.get_tr(),
              c = dir > 0.0f ? r.get_bl() : r.get_br();
    const float pad = clamp_of(std::fabs(a.x - b.x) * 0.30f, unit * 0.5f, unit * 2.5f);
    a.x -= dir * 0.5f;
    b.x += dir * unit;
    c.x += dir * unit;
    b.y = a.y + max_of(b.y - pad - a.y, -unit * 8.0f);
    c.y = a.y + min_of(c.y + pad - a.y, unit * 8.0f);
    // is the mouse inside of the triangle
    auto side = [&](const fan::vec2& from, const fan::vec2& to) { return (g.io.MousePos - to).cross(from - to) < 0.0f; };
    return side(a, b) == side(b, c) && side(b, c) == side(c, a);
  }

  // An entry in a bar: only the text, wider spaced. Returns pressed
  static bool bar_entry(const char* label, const fan::vec2& label_size, bool selected, selectable_flags_t flags, float h) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    const fan::vec2 gap = g.style.ItemSpacing;
    window->dc.cursor_pos.x += trunc_(gap.x * 0.5f);
    const fan::vec2 text = window->dc.cursor_pos + fan::vec2(0.0f, window->dc.curr_line_text_base_offset);
    push_style_var(style_var_item_spacing, fan::vec2(gap.x * 2.0f, gap.y));
    const bool pressed = selectable("", selected, flags, fan::vec2(label_size.x, h));
    pop_style_var();
    if (g.last_item_data.status_flags & item_status_flags_visible) { render_text(text, label); }
    window->dc.cursor_pos.x += trunc_(gap.x * -0.5f);
    return pressed;
  }

  bool begin_menu(cstr_t label, bool enabled) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const id_t id = window->get_id(label);
    const bool in_bar = window->dc.horizontal;
    bool open = is_popup_open(id, popup_flags_none);
    window_flags_t window_flags = window_flags_child_menu | window_flags_always_auto_resize | window_flags_no_move |
                                  window_flags_no_title_bar | window_flags_no_saved_settings | window_flags_no_nav_focus;
    if (window->flags & window_flags_child_menu) { window_flags |= window_flags_child_window; }

    // a second time in this frame: more goes into the same menu
    if (g.menus_id_submitted_this_frame.contains((int)id)) {
      if (open) { return begin_popup_menu_ex(id, label, window_flags); }
      g.next_window_data = {};
      return false;
    }
    g.menus_id_submitted_this_frame.push_back((int)id);
    if (in_bar && enabled) { bar_menus.push_back(id); }

    const fan::vec2 label_size = calc_text_size(label, NULL, true), pos = window->dc.cursor_pos;
    const bool set_open = is_root_of_open_menu_set();
    if (set_open) { push_item_flag(item_flags_no_window_hoverable_check, true); }
    push_id(label);
    if (!enabled) { begin_disabled(); }
    const selectable_flags_t flags = selectable_flags_no_holding_active_id | selectable_flags_no_set_key_owner |
                                     selectable_flags_select_on_click | selectable_flags_no_auto_close_popups;
    fan::vec2 popup_pos{};
    bool pressed;
    if (in_bar) {
      popup_pos =
        fan::vec2(pos.x - 1.0f - trunc_(style.ItemSpacing.x * 0.5f), pos.y - style.FramePadding.y + window->menu_bar_height);
      pressed = bar_entry(label, label_size, open, flags, label_size.y);
    }
    else {
      popup_pos = fan::vec2(pos.x, pos.y - style.WindowPadding.y);
      menu_columns_t& columns = window->dc.menu_columns;
      const float min_w = columns.declare(0.0f, label_size.x, 0.0f, trunc_(g.font_size * 1.20f));
      const float extra_w = max_of(0.0f, get_content_region_avail().x - min_w);
      const fan::vec2 text(pos.x, pos.y + window->dc.curr_line_text_base_offset);
      pressed = selectable("", open, flags | selectable_flags_span_avail_width, fan::vec2(min_w, label_size.y));
      render_text(text, label);
      render_arrow(window->draw_list, pos + fan::vec2(columns.offset[3] + extra_w + g.font_size * 0.30f, 0.0f),
        get_color_u32(col_text), dir_right);
    }
    if (!enabled) { end_disabled(); }
    const bool hovered = g.hovered_id == id && enabled && !g.nav_disable_mouse_hover;
    if (set_open) { pop_item_flag(); }

    bool want_open = false, want_close = false, by_key = false;
    if (!in_bar) {
      // it stays open while the mouse goes to it across the items between
      const bool toward = moves_toward_menu(window);
      want_close = open && !hovered && g.hovered_window == window && !toward && !g.nav_disable_mouse_hover && g.active_id == 0;
      want_open =
        !open && (pressed || (hovered && (!toward || (g.hovered_id_timer >= 0.30f && g.mouse_stationary_timer >= 0.30f))));
      by_key = enabled && g.nav_id == id && arrow_pressed(dir_right, id);
    }
    else if (open && pressed && set_open) {
      want_close = true; // pressed again: only closes
      open = false;
    }
    else {
      want_open = pressed || (hovered && set_open && !open);
      by_key = enabled && ((g.nav_id == id && arrow_pressed(dir_down, id)) || bar_menu_to_open == id);
    }
    if (bar_menu_to_open == id) { bar_menu_to_open = 0; }
    want_open |= by_key;
    if (by_key) { set_nav_cursor_visible_after_move(); }
    want_close |= !enabled; // was open when it became disabled
    if (want_close && is_popup_open(id, popup_flags_none)) { close_popup_to_level(g.begin_popup_stack.size, true); }
    pop_id();
    g_test_info(id, label);

    if (want_open && !open && g.open_popup_stack.size > g.begin_popup_stack.size) {
      open_popup(label); // another is still open there: shown from the next frame
    }
    else if (want_open) {
      open = true;
      open_popup(label, popup_flags_no_reopen);
    }
    if (!open) {
      g.next_window_data = {};
      return false;
    }
    const last_item_data_t item = g.last_item_data;
    set_next_window_pos(popup_pos, cond_always);
    push_style_var(style_var_child_rounding, style.PopupRounding); // the first is a popup, the next ones are child windows
    open = begin_popup_menu_ex(id, label, window_flags);
    pop_style_var();
    if (open) {
      if (by_key) {
        focus_window(g.current_window, focus_request_flags_unless_below_modal);
        g.nav_init_request = true; // onto its first item
      }
      g.last_item_data = item; // what is asked about the last item is about the entry
      if (g.hovered_window == window) { g.last_item_data.status_flags |= item_status_flags_hovered_window; }
    }
    return open;
  }

  void end_menu() {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    if (g.nav_window == window && window->parent_window && !window->parent_window->dc.horizontal &&
        arrow_pressed(dir_left, window->id)) {
      close_popup_to_level(g.begin_popup_stack.size - 1, true);
    }
    end_popup();
  }

  bool menu_item(const char* label, const char* shortcut, bool selected, bool enabled) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const fan::vec2 pos = window->dc.cursor_pos, label_size = calc_text_size(label, NULL, true);
    const bool set_open = is_root_of_open_menu_set();
    if (set_open) { push_item_flag(item_flags_no_window_hoverable_check, true); }
    push_id(label);
    if (!enabled) { begin_disabled(); }
    const selectable_flags_t flags =
      selectable_flags_select_on_release | selectable_flags_no_set_key_owner | selectable_flags_set_nav_id_on_hover;
    bool pressed;
    if (window->dc.horizontal) { pressed = bar_entry(label, label_size, selected, flags, 0.0f); }
    else {
      menu_columns_t& columns = window->dc.menu_columns;
      const float shortcut_w = shortcut && shortcut[0] ? calc_text_size(shortcut).x : 0.0f;
      const float min_w = columns.declare(0.0f, label_size.x, shortcut_w, trunc_(g.font_size * 1.20f));
      const float stretch = max_of(0.0f, get_content_region_avail().x - min_w);
      pressed = selectable("", false, flags | selectable_flags_span_avail_width, fan::vec2(min_w, label_size.y));
      if (g.last_item_data.status_flags & item_status_flags_visible) {
        render_text(pos, label);
        if (shortcut_w > 0.0f) {
          push_style_color(col_text, g.style.Colors[col_text_disabled]);
          render_text(pos + fan::vec2(columns.offset[2] + stretch, 0.0f), shortcut, NULL, false);
          pop_style_color();
        }
        if (selected) {
          render_check_mark(window->draw_list,
            pos + fan::vec2(columns.offset[3] + stretch + g.font_size * 0.40f, g.font_size * 0.134f * 0.5f),
            get_color_u32(col_text), g.font_size * 0.866f);
        }
      }
    }
    g_test_info(g.last_item_data.id, label);
    if (!enabled) { end_disabled(); }
    pop_id();
    if (set_open) { pop_item_flag(); }
    return pressed;
  }

  bool menu_item(const char* label, const char* shortcut, bool* p_selected, bool enabled) {
    const bool pressed = menu_item(label, shortcut, p_selected && *p_selected, enabled);
    if (pressed && p_selected) { *p_selected = !*p_selected; }
    return pressed;
  }
}
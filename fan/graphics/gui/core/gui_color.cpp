// The core's colour field, picker and conversions

module;

#include <stdio.h>
#include <string.h>

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  typedef color_edit_flags_t flags_t;
  static const flags_t alpha_flags = color_edit_flags_alpha_preview | color_edit_flags_alpha_preview_half;

  //------------------------------------------------------- conversions

  void rgb_to_hsv(float r, float g, float b, float& h, float& s, float& v) {
    float turn = 0.0f;
    if (g < b) {
      std::swap(g, b);
      turn = -1.0f;
    }
    if (r < g) {
      std::swap(r, g);
      turn = -2.0f / 6.0f - turn;
    }
    const float chroma = r - min_of(g, b);
    h = std::fabs(turn + (g - b) / (6.0f * chroma + 1e-20f));
    s = chroma / (r + 1e-20f);
    v = r;
  }

  void hsv_to_rgb(float h, float s, float v, float& r, float& g, float& b) {
    if (s == 0.0f) {
      r = g = b = v;
      return;
    }
    h = std::fmod(h, 1.0f) / (60.0f / 360.0f);
    const int part = (int)h;
    const float f = h - (float)part, p = v * (1.0f - s), q = v * (1.0f - s * f), t = v * (1.0f - s * (1.0f - f));
    const float parts[6][3] = {{v, t, p}, {q, v, p}, {p, v, t}, {p, q, v}, {t, p, v}, {v, p, q}};
    const float* rgb = parts[part >= 0 && part < 5 ? part : 5];
    r = rgb[0];
    g = rgb[1];
    b = rgb[2];
  }
  static void to_hsv(float* c) { rgb_to_hsv(c[0], c[1], c[2], c[0], c[1], c[2]); }
  static void to_rgb(float* c) { hsv_to_rgb(c[0], c[1], c[2], c[0], c[1], c[2]); }

  static fan::color color_of(const float* c, bool no_alpha) { return fan::color(c[0], c[1], c[2], no_alpha ? 1.0f : c[3]); }
  static std::array<int, 4> bytes_of(const fan::color& c) {
    return {f32_to_int8_sat(c.r), f32_to_int8_sat(c.g), f32_to_int8_sat(c.b), f32_to_int8_sat(c.a)};
  }

  // Grey has no hue and black no saturation: those of the last edit are shown while the colour is still that one
  static bool is_saved_color(const float* col) {
    context_t& g = *gui_context;
    return g.color_edit_saved_id == g.color_edit_current_id &&
           g.color_edit_saved_color == fan::color(col[0], col[1], col[2], 0).get_gui_color();
  }
  static void restore_hs(const float* col, float* h, float* s, float v) {
    context_t& g = *gui_context;
    if (!is_saved_color(col)) { return; }
    if (*s == 0.0f || (*h == 0.0f && g.color_edit_saved_hue == 1)) { *h = g.color_edit_saved_hue; }
    if (v == 0.0f) { *s = g.color_edit_saved_sat; }
  }
  static void save_hs(float h, float s, const float* rgb) {
    context_t& g = *gui_context;
    g.color_edit_saved_hue = h;
    g.color_edit_saved_sat = s;
    g.color_edit_saved_id = g.color_edit_current_id;
    g.color_edit_saved_color = fan::color(rgb[0], rgb[1], rgb[2], 0).get_gui_color();
  }

  //------------------------------------------------------- the small field of a colour

  static bool color_button(const char* id, const fan::color& col, flags_t flags = 0, const fan::vec2& size = fan::vec2(0, 0));
  static bool color_picker(const char* label, float col[4], flags_t flags, const float* original = NULL);

  static void color_tooltip(const char* text, const float* col, flags_t flags) {
    if (!begin_tooltip()) { return; }
    context_t& g = *gui_context;
    const char* text_end = find_rendered_text_end(text);
    if (text_end > text) {
      text_ex(text, text_end);
      separator();
    }
    const bool no_alpha = (flags & color_edit_flags_no_alpha) != 0;
    const float side = g.font_size * 3 + g.style.FramePadding.y * 2;
    const fan::color shown = color_of(col, no_alpha);
    const auto [r8, g8, b8, a8] = bytes_of(shown);
    color_button("##preview", shown,
      (flags & (color_edit_flags_input_mask | color_edit_flags_no_alpha | alpha_flags)) | color_edit_flags_no_tooltip, side);
    same_line();
    if ((flags & color_edit_flags_input_rgb) || !(flags & color_edit_flags_input_mask)) {
      if (no_alpha) {
        core::text("#%02X%02X%02X\nR: %d, G: %d, B: %d\n(%.3f, %.3f, %.3f)", r8, g8, b8, r8, g8, b8, col[0], col[1], col[2]);
      }
      else {
        core::text("#%02X%02X%02X%02X\nR:%d, G:%d, B:%d, A:%d\n(%.3f, %.3f, %.3f, %.3f)", r8, g8, b8, a8, r8, g8, b8, a8, col[0],
          col[1], col[2], col[3]);
      }
    }
    else if (no_alpha) { core::text("H: %.3f, S: %.3f, V: %.3f", col[0], col[1], col[2]); }
    else { core::text("H: %.3f, S: %.3f, V: %.3f, A: %.3f", col[0], col[1], col[2], col[3]); }
    end_tooltip();
  }

  static bool color_button(const char* str_id, const fan::color& col, flags_t flags, const fan::vec2& size_arg) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    draw_list_t* list = window->draw_list;
    const id_t id = window->get_id(str_id);
    const float normal = get_frame_height();
    const fan::vec2 size(size_arg.x == 0.0f ? normal : size_arg.x, size_arg.y == 0.0f ? normal : size_arg.y);
    const fan::rect_t bb(window->dc.cursor_pos, window->dc.cursor_pos + size);
    item_size(bb, size.y >= normal ? g.style.FramePadding.y : 0.0f);
    if (!item_add(bb, id)) { return false; }
    bool hovered, held;
    const bool pressed = button_behavior(bb, id, &hovered, &held), border = !(flags & color_edit_flags_no_border);

    if (flags & color_edit_flags_no_alpha) { flags &= ~alpha_flags; }
    fan::color rgb = col;
    if (flags & color_edit_flags_input_hsv) { to_rgb(&rgb.r); }
    const std::uint32_t solid = get_color_u32(rgb.set_alpha(1.0f));
    const float grid = min_of(size.x, size.y) / 2.99f, rounding = min_of(g.style.FrameRounding, grid * 0.5f);
    const float off = border ? -0.75f : 0.0f; // under the border, so that no colour looks out beside it
    fan::rect_t in = bb;
    in.expand(off);
    if ((flags & color_edit_flags_alpha_preview_half) && rgb.a < 1.0f) {
      const float middle = round((in.min.x + in.max.x) * 0.5f);
      render_color_rect_with_alpha_checkerboard(list, fan::vec2(in.min.x + grid, in.min.y), in.max, get_color_u32(rgb), grid,
        fan::vec2(off - grid, off), rounding, draw_flags_round_corners_right);
      list->add_rect_filled(in.min, fan::vec2(middle, in.max.y), solid, rounding, draw_flags_round_corners_left);
    }
    else if ((flags & color_edit_flags_alpha_preview) && rgb.a < 1.0f) {
      render_color_rect_with_alpha_checkerboard(list, in.min, in.max, get_color_u32(rgb), grid, off, rounding);
    }
    else { list->add_rect_filled(in.min, in.max, solid, rounding); }
    render_nav_cursor(bb, id);
    if (border) {
      if (g.style.FrameBorderSize > 0.0f) { render_frame_border(bb.min, bb.max, rounding); }
      else { list->add_rect(bb.min, bb.max, get_color_u32(col_frame_bg), rounding); }
    }

    // dragged onto another colour. Those of the tooltip and of the drag itself come back here with other flags
    if (g.active_id == id && !(flags & color_edit_flags_no_drag_drop) && begin_drag_drop_source()) {
      const bool no_alpha = (flags & color_edit_flags_no_alpha) != 0;
      set_drag_drop_payload(no_alpha ? "_COL3F" : "_COL4F", &rgb, sizeof(float) * (no_alpha ? 3 : 4), cond_once);
      color_button(str_id, col, flags);
      same_line();
      text_ex("Color");
      end_drag_drop_source();
    }
    if (!(flags & color_edit_flags_no_tooltip) && hovered && is_item_hovered(hovered_flags_for_tooltip)) {
      color_tooltip(str_id, &col.r, flags & (color_edit_flags_input_mask | color_edit_flags_no_alpha | alpha_flags));
    }
    return pressed;
  }

  //------------------------------------------------------- what a right click offers

  static void options_on_right_click(flags_t flags) {
    context_t& g = *gui_context;
    if (!(flags & color_edit_flags_no_options) && is_mouse_released(mouse_button_right) &&
        is_item_hovered(hovered_flags_allow_when_blocked_by_popup)) {
      open_popup_ex(g.current_window->get_id("context"), popup_flags_mouse_button_right);
    }
  }

  static void option_button(const char* label, flags_t mask, flags_t value) {
    flags_t& now = gui_context->color_edit_options;
    if (radio_button(label, (now & value) != 0)) { now = (now & ~mask) | value; }
  }

  static void edit_options(const float* col, flags_t flags) {
    const bool display = !(flags & color_edit_flags_display_mask), type = !(flags & color_edit_flags_data_type_mask);
    if ((!display && !type) || !begin_popup("context")) { return; }
    push_item_flag(item_flags_no_mark_edited, true);
    if (display) {
      option_button("RGB", color_edit_flags_display_mask, color_edit_flags_display_rgb);
      option_button("HSV", color_edit_flags_display_mask, color_edit_flags_display_hsv);
      option_button("Hex", color_edit_flags_display_mask, color_edit_flags_display_hex);
    }
    if (type) {
      if (display) { separator(); }
      option_button("0..255", color_edit_flags_data_type_mask, color_edit_flags_uint8);
      option_button("0.00..1.00", color_edit_flags_data_type_mask, color_edit_flags_float);
    }
    separator();
    if (button("Copy as..", fan::vec2(-1, 0))) { open_popup("Copy"); }
    if (begin_popup("Copy")) {
      const bool no_alpha = (flags & color_edit_flags_no_alpha) != 0;
      const fan::color c = color_of(col, no_alpha);
      const auto [r8, g8, b8, a8] = bytes_of(c);
      char text[4][64];
      format_string(text[0], 64, "(%.3ff, %.3ff, %.3ff, %.3ff)", c.r, c.g, c.b, c.a);
      format_string(text[1], 64, "(%d,%d,%d,%d)", r8, g8, b8, a8);
      format_string(text[2], 64, "#%02X%02X%02X", r8, g8, b8);
      format_string(text[3], 64, "#%02X%02X%02X%02X", r8, g8, b8, a8);
      for (int i = 0; i < (no_alpha ? 3 : 4); i++) {
        if (selectable(text[i])) { set_clipboard_text(text[i]); }
      }
      end_popup();
    }
    pop_item_flag();
    end_popup();
  }

  static void picker_options(const float* col, flags_t flags) {
    context_t& g = *gui_context;
    const bool picker = !(flags & color_edit_flags_picker_mask),
               bar = !(flags & (color_edit_flags_no_alpha | color_edit_flags_alpha_bar));
    if ((!picker && !bar) || !begin_popup("context")) { return; }
    push_item_flag(item_flags_no_mark_edited, true);
    if (picker) {
      // both kinds, small
      const fan::vec2 size(g.font_size * 8, max_of(g.font_size * 8 - (get_frame_height() + g.style.ItemInnerSpacing.x), 1.0f));
      push_item_width(size.x);
      for (int i = 0; i < 2; i++) {
        const flags_t kind = i ? color_edit_flags_picker_hue_wheel : color_edit_flags_picker_hue_bar;
        if (i) { separator(); }
        push_id(i);
        const fan::vec2 at = get_cursor_screen_pos();
        if (selectable("##selectable", false, 0, size)) {
          g.color_edit_options = (g.color_edit_options & ~color_edit_flags_picker_mask) | kind;
        }
        set_cursor_screen_pos(at);
        fan::color shown = color_of(col, flags & color_edit_flags_no_alpha);
        color_picker("##previewing_picker", &shown.r,
          kind | color_edit_flags_no_inputs | color_edit_flags_no_options | color_edit_flags_no_label |
            color_edit_flags_no_side_preview | (flags & color_edit_flags_no_alpha));
        pop_id();
      }
      pop_item_width();
    }
    if (bar) {
      if (picker) { separator(); }
      bool on = (g.color_edit_options & color_edit_flags_alpha_bar) != 0;
      if (checkbox("Alpha Bar", &on)) { g.color_edit_options ^= color_edit_flags_alpha_bar; }
    }
    pop_item_flag();
    end_popup();
  }

  //------------------------------------------------------- the field

  bool color_edit3(const char* label, float col[3], flags_t flags) {
    return color_edit4(label, col, flags | color_edit_flags_no_alpha);
  }

  bool color_edit4(const char* label, float col[4], flags_t flags) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const float side = get_frame_height(), gap = style.ItemInnerSpacing.x, w_wanted = calc_item_width();
    const char* label_end = find_rendered_text_end(label);
    g.next_item_data = {};
    begin_group();
    push_id(label);
    const bool outermost = g.color_edit_current_id == 0; // not the fields of a picker
    if (outermost) { g.color_edit_current_id = window->id_stack.back(); }

    const flags_t given = flags;
    if (flags & color_edit_flags_no_inputs) {
      flags = (flags & ~color_edit_flags_display_mask) | color_edit_flags_display_rgb | color_edit_flags_no_options;
    }
    if (!(flags & color_edit_flags_no_options)) { edit_options(col, flags); }
    // what was not said comes from the options
    const flags_t masks[] = {
      color_edit_flags_display_mask, color_edit_flags_data_type_mask, color_edit_flags_picker_mask, color_edit_flags_input_mask};
    flags_t take = ~(masks[0] | masks[1] | masks[2] | masks[3]);
    for (flags_t mask : masks) {
      if (!(flags & mask)) { take |= mask; }
    }
    flags |= g.color_edit_options & take;
    const bool alpha = !(flags & color_edit_flags_no_alpha), hdr = (flags & color_edit_flags_hdr) != 0,
               inputs = !(flags & color_edit_flags_no_inputs);
    const bool show_hsv = (flags & color_edit_flags_display_hsv) != 0, in_hsv = (flags & color_edit_flags_input_hsv) != 0,
               as_float = (flags & color_edit_flags_float) != 0;
    const int components = alpha ? 4 : 3;
    const float w_button = (flags & color_edit_flags_no_small_preview) ? 0.0f : side + gap,
                w_inputs = max_of(w_wanted - w_button, 1.0f), w_full = w_inputs + w_button;

    // as it is shown
    float f[4] = {col[0], col[1], col[2], alpha ? col[3] : 1.0f};
    if (in_hsv && (flags & color_edit_flags_display_rgb)) { to_rgb(f); }
    else if ((flags & color_edit_flags_input_rgb) && show_hsv) {
      to_hsv(f);
      restore_hs(col, &f[0], &f[1], f[2]);
    }
    int i8[4];
    for (int n = 0; n < 4; n++) { i8[n] = (int)(f[n] * 255.0f + (f[n] >= 0 ? 0.5f : -0.5f)); } // over 255 too

    bool changed = false, changed_float = false;
    const fan::vec2 pos = window->dc.cursor_pos;
    window->dc.cursor_pos.x = pos.x + (style.ColorButtonPosition == dir_left ? w_button : 0.0f);
    if (inputs && (flags & (color_edit_flags_display_rgb | color_edit_flags_display_hsv))) {
      static const char* ids[4] = {"##X", "##Y", "##Z", "##W"};
      const float w_items = w_inputs - gap * (components - 1);
      const bool prefix = trunc_(w_items / components) > calc_text_size(as_float ? "M:0.000" : "M:000").x;
      float x = 0.0f;
      for (int n = 0; n < components; n++) {
        if (n > 0) { same_line(0, gap); }
        const float next = trunc_(w_items * (n + 1) / components);
        set_next_item_width(max_of(next - x, 1.0f));
        x = next;
        char format[12];
        format_string(format, arraysize(format), "%.*s%s", prefix ? 2 : 0, (show_hsv ? "H:S:V:A:" : "R:G:B:A:") + n * 2,
          as_float ? "%0.3f" : "%3d");
        if (as_float) {
          changed |= drag_float(ids[n], &f[n], 1.0f / 255.0f, 0.0f, hdr ? 0.0f : 1.0f, format);
          changed_float |= changed;
        }
        else {
          const int low = 0, high = hdr ? 0 : 255;
          changed |= drag_scalar(ids[n], data_type_s32, &i8[n], 1.0f, &low, &high, format);
        }
        options_on_right_click(flags);
      }
    }
    else if (inputs && (flags & color_edit_flags_display_hex)) {
      char text[64];
      unsigned int c[4];
      for (int n = 0; n < 4; n++) { c[n] = (unsigned int)clamp_of(i8[n], 0, 255); }
      format_string(text, arraysize(text), alpha ? "#%02X%02X%02X%02X" : "#%02X%02X%02X", c[0], c[1], c[2], c[3]);
      set_next_item_width(w_inputs);
      if (input_text("##Text", text, arraysize(text), input_text_flags_chars_uppercase)) {
        changed = true;
        const char* p = text;
        while (*p == '#' || char_is_blank_a(*p)) { p++; }
        c[0] = c[1] = c[2] = 0;
        c[3] = 0xFF; // when only six are typed
        (void)!sscanf(p, alpha ? "%02X%02X%02X%02X" : "%02X%02X%02X", &c[0], &c[1], &c[2], &c[3]);
        for (int n = 0; n < 4; n++) { i8[n] = (int)c[n]; }
      }
      options_on_right_click(flags);
    }

    window_t* picker = NULL;
    if (!(flags & color_edit_flags_no_small_preview)) {
      window->dc.cursor_pos =
        fan::vec2(pos.x + (!inputs || style.ColorButtonPosition == dir_left ? 0.0f : w_inputs + gap), pos.y);
      const fan::color now = color_of(col, !alpha);
      if (color_button("##ColorButton", now, flags) && !(flags & color_edit_flags_no_picker)) {
        g.color_picker_ref = now; // to go back to
        open_popup("picker");
        set_next_window_pos(g.last_item_data.rect.get_bl() + fan::vec2(0.0f, style.ItemSpacing.y));
      }
      options_on_right_click(flags);
      if (begin_popup("picker")) {
        if (g.current_window->begin_count == 1) {
          picker = g.current_window;
          if (label != label_end) {
            text_ex(label, label_end);
            spacing();
          }
          const flags_t pass = color_edit_flags_data_type_mask | color_edit_flags_picker_mask | color_edit_flags_input_mask |
                               color_edit_flags_hdr | color_edit_flags_no_alpha | color_edit_flags_alpha_bar;
          set_next_item_width(side * 12.0f);
          changed |= color_picker("##picker", col,
            (given & pass) | color_edit_flags_display_mask | color_edit_flags_no_label | color_edit_flags_alpha_preview_half,
            &g.color_picker_ref.r);
        }
        end_popup();
      }
    }
    if (label != label_end && !(flags & color_edit_flags_no_label)) {
      same_line(0.0f, gap);
      window->dc.cursor_pos.x = pos.x + (inputs ? w_full + gap : w_button);
      text_ex(label, label_end);
    }

    // back from what is shown. The picker wrote it itself
    if (changed && !picker) {
      if (!changed_float) {
        for (int n = 0; n < 4; n++) { f[n] = i8[n] / 255.0f; }
      }
      if (show_hsv && (flags & color_edit_flags_input_rgb)) {
        const float h = f[0], s = f[1];
        to_rgb(f);
        save_hs(h, s, f);
      }
      if ((flags & color_edit_flags_display_rgb) && in_hsv) { to_hsv(f); }
      memcpy(col, f, sizeof(float) * components);
    }
    if (outermost) { g.color_edit_current_id = 0; }
    pop_id();
    end_group();

    if ((g.last_item_data.status_flags & item_status_flags_hovered_rect) && !(flags & color_edit_flags_no_drag_drop) &&
        begin_drag_drop_target()) {
      bool dropped = false;
      for (int n = 3; n <= 4; n++) {
        if (const payload_t* payload = accept_drag_drop_payload(n == 3 ? "_COL3F" : "_COL4F")) {
          memcpy(col, payload->data, sizeof(float) * min_of(n, components));
          dropped = true;
        }
      }
      if (dropped && in_hsv) { to_hsv(col); }
      changed |= dropped;
      end_drag_drop_target();
    }
    // while the picker is used the field counts as active
    if (picker && g.active_id != 0 && g.active_id_window == picker) { g.last_item_data.id = g.active_id; }
    if (changed && g.last_item_data.id != 0) { mark_item_edited(g.last_item_data.id); }
    return changed;
  }

  //------------------------------------------------------- the picker

  static fan::vec2 turn(const fan::vec2& p, float c, float s) { return fan::vec2(p.x * c - p.y * s, p.x * s + p.y * c); }

  // how much of the corners b and c is in p, the rest is a's
  static fan::vec2 in_corners(const fan::vec2& a, const fan::vec2& b, const fan::vec2& c, const fan::vec2& p) {
    const fan::vec2 ab = b - a, ac = c - a, ap = p - a;
    return fan::vec2(ap.cross(ac), ab.cross(ap)) / ab.cross(ac);
  }

  static fan::vec2 nearest_on_line(const fan::vec2& a, const fan::vec2& b, const fan::vec2& p) {
    const fan::vec2 ab = b - a;
    return a + ab * saturate((p - a).dot(ab) / ab.length_squared());
  }

  // white ones with a dark edge at both sides of a bar
  static void bar_arrows(draw_list_t* list, float x, float y, float half, float bar_w, float alpha) {
    const std::uint32_t a = (std::uint32_t)f32_to_int8_sat(alpha);
    const fan::vec2 size(half + 1, half);
    auto arrow = [&](float tip_x, float dir, const fan::vec2& h, std::uint32_t col) {
      const float back = tip_x - h.x * dir;
      list->add_triangle_filled(fan::vec2(back, y + h.y * dir), fan::vec2(back, y - h.y * dir), fan::vec2(tip_x, y), col);
    };
    const fan::vec2 edge = size + fan::vec2(2, 1);
    x -= 1;
    bar_w += 2.0f;
    arrow(x + size.x + 1, 1.0f, edge, col32(0, 0, 0, a));
    arrow(x + size.x, 1.0f, size, col32(255, 255, 255, a));
    arrow(x + bar_w - size.x - 1, -1.0f, edge, col32(0, 0, 0, a));
    arrow(x + bar_w - size.x, -1.0f, size, col32(255, 255, 255, a));
  }

  static bool color_picker(const char* label, float col[4], flags_t flags, const float* original) {
    context_t& g = *gui_context;
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    draw_list_t* list = window->draw_list;
    const style_t& style = g.style;
    const fan::vec2 mouse = g.io.MousePos;
    const float width = calc_item_width(), gap = style.ItemInnerSpacing.x, side = get_frame_height();
    g.next_item_data = {};
    push_id(label);
    const bool outermost = g.color_edit_current_id == 0;
    if (outermost) { g.color_edit_current_id = window->id_stack.back(); }
    begin_group();

    if (!(flags & color_edit_flags_no_side_preview)) { flags |= color_edit_flags_no_small_preview; }
    if (!(flags & color_edit_flags_no_options)) { picker_options(col, flags); }
    const flags_t masks[] = {color_edit_flags_picker_mask, color_edit_flags_input_mask};
    for (flags_t mask : masks) {
      if (!(flags & mask)) {
        flags |= ((g.color_edit_options & mask) ? g.color_edit_options : (flags_t)color_edit_flags_default_options) & mask;
      }
    }
    if (!(flags & color_edit_flags_no_options)) { flags |= g.color_edit_options & color_edit_flags_alpha_bar; }
    const bool no_alpha = (flags & color_edit_flags_no_alpha) != 0, alpha_bar = (flags & color_edit_flags_alpha_bar) && !no_alpha;
    const bool in_rgb = (flags & color_edit_flags_input_rgb) != 0, wheel = (flags & color_edit_flags_picker_hue_wheel) != 0;
    const int components = no_alpha ? 3 : 4;
    float before[4];
    memcpy(before, col, components * sizeof(float));

    const fan::vec2 at = window->dc.cursor_pos;
    const float size = max_of(side, width - (alpha_bar ? 2 : 1) * (side + gap));
    const float hue_x = at.x + size + gap, alpha_x = hue_x + side + gap, arrow = trunc_(side * 0.20f);
    // the wheel, and in it a triangle: the hue, black and white
    const float thick = size * 0.08f, r_outer = size * 0.50f, r_inner = r_outer - thick, r_mid = (r_inner + r_outer) * 0.5f,
                r_tri = r_inner - (int)(size * 0.027f);
    const fan::vec2 center(at.x + (size + side) * 0.5f, at.y + size * 0.5f);
    const fan::vec2 ta(r_tri, 0.0f), tb(r_tri * -0.5f, r_tri * -0.866025f), tc(r_tri * -0.5f, r_tri * 0.866025f);

    float h, s, v, rgb[3];
    auto read = [&] {
      if (in_rgb) {
        memcpy(rgb, col, sizeof(rgb));
        rgb_to_hsv(rgb[0], rgb[1], rgb[2], h, s, v);
        restore_hs(col, &h, &s, v);
      }
      else {
        h = col[0];
        s = col[1];
        v = col[2];
        hsv_to_rgb(h, s, v, rgb[0], rgb[1], rgb[2]);
      }
    };
    read();

    bool changed = false, changed_h = false, changed_sv = false;
    push_item_flag(item_flags_no_nav, true);
    if (wheel) {
      invisible_button("hsv", fan::vec2(size + gap + side, size));
      if (is_item_active()) {
        // where it was pressed says what is moved
        const fan::vec2 from = g.io.MouseClickedPos[0] - center, now = mouse - center;
        const float d2 = from.length_squared();
        if (d2 >= (r_inner - 1) * (r_inner - 1) && d2 <= (r_outer + 1) * (r_outer + 1)) {
          h = std::atan2(now.y, now.x) / pi * 0.5f;
          if (h < 0.0f) { h += 1.0f; }
          changed = changed_h = true;
        }
        const float c = std::cos(-h * 2.0f * pi), sn = std::sin(-h * 2.0f * pi);
        auto inside = [&](const fan::vec2& p) {
          const fan::vec2 part = in_corners(ta, tb, tc, p);
          return part.x >= 0.0f && part.y >= 0.0f && part.x + part.y <= 1.0f;
        };
        if (inside(turn(from, c, sn))) {
          fan::vec2 p = turn(now, c, sn);
          if (!inside(p)) {
            const fan::vec2 near_by[3] = {nearest_on_line(ta, tb, p), nearest_on_line(tb, tc, p), nearest_on_line(tc, ta, p)};
            int best = 0;
            for (int i = 1; i < 3; i++) {
              if ((p - near_by[i]).length_squared() < (p - near_by[best]).length_squared()) { best = i; }
            }
            p = near_by[best];
          }
          const fan::vec2 part = in_corners(ta, tb, tc, p); // black, white
          v = clamp_of(1.0f - part.x, 0.0001f, 1.0f);
          s = clamp_of((1.0f - part.x - part.y) / v, 0.0001f, 1.0f);
          changed = changed_sv = true;
        }
      }
      options_on_right_click(flags);
    }
    else {
      invisible_button("sv", fan::vec2(size));
      if (is_item_active()) {
        s = saturate((mouse.x - at.x) / (size - 1));
        v = 1.0f - saturate((mouse.y - at.y) / (size - 1));
        if (is_saved_color(col)) { h = g.color_edit_saved_hue; }
        changed = changed_sv = true;
      }
      options_on_right_click(flags);
      set_cursor_screen_pos(fan::vec2(hue_x, at.y));
      invisible_button("hue", fan::vec2(side, size));
      if (is_item_active()) {
        h = saturate((mouse.y - at.y) / (size - 1));
        changed = changed_h = true;
      }
    }
    if (alpha_bar) {
      set_cursor_screen_pos(fan::vec2(alpha_x, at.y));
      invisible_button("alpha", fan::vec2(side, size));
      if (is_item_active()) {
        col[3] = 1.0f - saturate((mouse.y - at.y) / (size - 1));
        changed = true;
      }
    }
    pop_item_flag();

    // beside it: the name, the colour and the one before
    const bool beside = !(flags & color_edit_flags_no_side_preview);
    if (beside) {
      same_line(0, gap);
      begin_group();
    }
    const char* label_end = find_rendered_text_end(label);
    if (!(flags & color_edit_flags_no_label) && label != label_end) {
      if (!beside) { same_line(0, gap); }
      text_ex(label, label_end);
    }
    if (beside) {
      push_item_flag(item_flags_no_nav_default_focus, true);
      const flags_t pass =
        flags & (color_edit_flags_input_mask | color_edit_flags_hdr | alpha_flags | color_edit_flags_no_tooltip);
      const fan::vec2 field(side * 3, side * 2);
      if (flags & color_edit_flags_no_label) { text("Current"); }
      color_button("##current", color_of(col, no_alpha), pass, field);
      if (original) {
        text("Original");
        if (color_button("##original", color_of(original, no_alpha), pass, field)) {
          memcpy(col, original, components * sizeof(float));
          changed = true;
        }
      }
      pop_item_flag();
      end_group();
    }

    if (changed_h || changed_sv) {
      if (in_rgb) {
        hsv_to_rgb(h, s, v, col[0], col[1], col[2]);
        save_hs(h, s, col);
      }
      else {
        col[0] = h;
        col[1] = s;
        col[2] = v;
      }
    }

    // below it: the numbers
    bool keep_hue = false;
    if (!(flags & color_edit_flags_no_inputs)) {
      push_item_width((alpha_bar ? alpha_x : hue_x) + side - at.x);
      const flags_t pass = (flags & (color_edit_flags_data_type_mask | color_edit_flags_input_mask | color_edit_flags_hdr |
                                      color_edit_flags_no_alpha | color_edit_flags_no_options | color_edit_flags_no_tooltip |
                                      color_edit_flags_no_small_preview | alpha_flags)) |
                           color_edit_flags_no_picker;
      const flags_t shown = (flags & color_edit_flags_display_mask) ? flags : (flags_t)color_edit_flags_display_mask;
      if ((shown & color_edit_flags_display_rgb) && color_edit4("##rgb", col, pass | color_edit_flags_display_rgb)) {
        keep_hue = g.active_id != 0 && !g.active_id_allow_overlap;
        changed = true;
      }
      if (shown & color_edit_flags_display_hsv) { changed |= color_edit4("##hsv", col, pass | color_edit_flags_display_hsv); }
      if (shown & color_edit_flags_display_hex) { changed |= color_edit4("##hex", col, pass | color_edit_flags_display_hex); }
      pop_item_width();
    }
    // red, green or blue dragged to where the hue would be lost
    if (keep_hue && in_rgb) {
      float h2, s2, v2;
      rgb_to_hsv(col[0], col[1], col[2], h2, s2, v2);
      if (h2 <= 0 && h > 0) {
        if (v2 <= 0 && v != v2) { hsv_to_rgb(h, s, v * 0.5f, col[0], col[1], col[2]); }
        else if (s2 <= 0) { hsv_to_rgb(h, s * 0.5f, v2, col[0], col[1], col[2]); }
      }
    }
    if (changed) { read(); }

    const int a8 = f32_to_int8_sat(style.Alpha);
    const std::uint32_t black = col32(0, 0, 0, a8), white = col32(255, 255, 255, a8), grey = col32(128, 128, 128, a8);
    const std::uint32_t hues[7] = {col32(255, 0, 0, a8), col32(255, 255, 0, a8), col32(0, 255, 0, a8), col32(0, 255, 255, a8),
      col32(0, 0, 255, a8), col32(255, 0, 255, a8), col32(255, 0, 0, a8)};
    fan::color pure(1, 1, 1, style.Alpha);
    hsv_to_rgb(h, 1, 1, pure.r, pure.g, pure.b);
    const std::uint32_t hue = pure.get_gui_color(), solid = fan::color(rgb[0], rgb[1], rgb[2], style.Alpha).get_gui_color();
    auto cursor = [&](const fan::vec2& p, float r, std::uint32_t fill) {
      const int segments = list->_CalcCircleAutoSegmentCount(r);
      list->add_circle_filled(p, r, fill, segments);
      list->add_circle(p, r + 1, grey, segments);
      list->add_circle(p, r, white, segments);
    };
    fan::vec2 sv_at{};
    if (wheel) {
      const float overlap = 0.5f / r_outer; // no seams between the six
      for (int n = 0; n < 6; n++) {
        const int first = list->shapes.size;
        list->path_arc_to(
          center, r_mid, n / 6.0f * 2.0f * pi - overlap, (n + 1.0f) / 6.0f * 2.0f * pi + overlap, max_of(4, (int)r_outer / 12));
        list->path_stroke(white, 0, thick);
        const int count = list->shapes.size - first;
        const fan::color from = fan::color::from_abgr(hues[n]), to = fan::color::from_abgr(hues[n + 1]);
        for (int i = 0; i < count; i++) {
          list->shapes[first + i].col = lerp_of(from, to, (float)i / count).get_gui_color();
          list->shapes[first + i].col2 = lerp_of(from, to, (float)(i + 1) / count).get_gui_color();
        }
      }
      const float c = std::cos(h * 2.0f * pi), sn = std::sin(h * 2.0f * pi);
      cursor(center + fan::vec2(c, sn) * r_mid, thick * (changed_h ? 0.65f : 0.55f), hue);
      const fan::vec2 a = center + turn(ta, c, sn), b = center + turn(tb, c, sn), w = center + turn(tc, c, sn);
      list->add_triangle_filled_multi_color(a, b, w, hue, black, white);
      list->add_triangle(a, b, w, grey, 1.5f);
      sv_at = lerp_of(lerp_of(w, a, saturate(s)), b, saturate(1 - v));
    }
    else {
      const fan::vec2 end = at + size;
      list->add_rect_filled_multi_color(at, end, white, hue, hue, white);
      list->add_rect_filled_multi_color(at, end, 0, 0, black, black);
      render_frame_border(at, end);
      sv_at.x = clamp_of(round(at.x + saturate(s) * size), at.x + 2, end.x - 2);
      sv_at.y = clamp_of(round(at.y + saturate(1 - v) * size), at.y + 2, end.y - 2);
      for (int i = 0; i < 6; i++) {
        list->add_rect_filled_multi_color(fan::vec2(hue_x, at.y + i * (size / 6)),
          fan::vec2(hue_x + side, at.y + (i + 1) * (size / 6)), hues[i], hues[i], hues[i + 1], hues[i + 1]);
      }
      render_frame_border(fan::vec2(hue_x, at.y), fan::vec2(hue_x + side, end.y));
      bar_arrows(list, hue_x, round(at.y + h * size), arrow, side, style.Alpha);
    }
    cursor(sv_at, thick * (changed_sv ? 0.55f : 0.40f), solid);
    if (alpha_bar) {
      const fan::vec2 min(alpha_x, at.y), max(alpha_x + side, at.y + size);
      const std::uint32_t clear = solid & ~col32_a_mask;
      render_color_rect_with_alpha_checkerboard(list, min, max, 0, side / 2.0f, 0.0f);
      list->add_rect_filled_multi_color(min, max, solid, solid, clear, clear);
      render_frame_border(min, max);
      bar_arrows(list, alpha_x, round(at.y + (1.0f - saturate(col[3])) * size), arrow, side, style.Alpha);
    }

    end_group();
    if (changed && memcmp(before, col, components * sizeof(float)) == 0) { changed = false; }
    if (changed && g.last_item_data.id != 0) { mark_item_edited(g.last_item_data.id); }
    if (outermost) { g.color_edit_current_id = 0; }
    pop_id();
    return changed;
  }
}
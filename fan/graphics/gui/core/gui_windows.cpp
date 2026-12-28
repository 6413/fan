// Windows: which is hovered, moved and in front, Begin and End, popups, scrolling, the keyboard's way from item to item

module;

#include <float.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  extern bool g_popup_fade; // gui_widgets.cpp

  static const window_flags_t as_child = window_flags_child_window;

  //------------------------------------------------------- a window

  static char* copy_name(const char* name) {
    const size_t n = strlen(name) + 1;
    return (char*)memcpy(allocate(n), name, n);
  }

  window_t::window_t(context_t* ctx, const char* name) {
    Ctx = ctx;
    this->name = copy_name(name);
    id = hash_str(name);
    id_stack.push_back(id);
    move_id = get_id("#MOVE");
    tab_id = get_id("#TAB");
    viewport = &ctx->main_viewport;
    pos_conds = size_conds = collapsed_conds = cond_always | cond_once | cond_first_use_ever | cond_appearing;
    memset((void*)&dc, 0, sizeof(dc));
    dc.state_storage = &state_storage;
    draw_list = own_draw_list = new_<draw_list_t>(&ctx->draw_list_shared_data);
    draw_list->_OwnerName = this->name;
    root_window = root_window_popup_tree = root_window_dock_tree = root_window_for_title_bar_highlight = this;
  }
  window_t::~window_t() {
    delete_(own_draw_list);
    release(name);
  }
  float window_t::calc_font_size() const {
    return Ctx->font_base_size * font_window_scale * (parent_window ? parent_window->font_window_scale : 1.0f);
  }

  window_t* find_window_by_id(id_t id) { return (window_t*)gui_context->windows_by_id.get_void_ptr(id); }
  window_t* find_window_by_name(const char* name) { return find_window_by_id(hash_str(name)); }

  void set_current_window(window_t* window) {
    context_t& g = *gui_context;
    g.current_window = window;
    g.current_table = NULL;
    if (!window) { return; }
    g.current_table = table_of_window(window);
    g.font_size = g.draw_list_shared_data.font_size = window->calc_font_size();
    g.font_scale = g.draw_list_shared_data.font_scale = g.font_size / g.font->font_size;
  }

  static bool is_shown(window_t* w) { return w->active && !w->hidden; }
  static bool is_plain_child(window_flags_t flags) { return (flags & as_child) && !(flags & window_flags_popup); }

  static bool is_fitting(window_t* w) { return w->auto_fit_frames_x > 0 || w->auto_fit_frames_y > 0; }

  static window_t* root_for(window_t* w, bool popups, bool docks) {
    for (window_t* last = NULL; last != w;) {
      last = w;
      w = w->root_window;
      if (popups) { w = w->root_window_popup_tree; }
      if (docks) { w = w->root_window_dock_tree; }
    }
    return w;
  }
  bool is_window_child_of(window_t* window, window_t* parent, bool popups, bool docks) {
    if (root_for(window, popups, docks) == parent) { return true; }
    for (; window; window = window->parent_window) {
      if (window == parent) { return true; }
      if (window == root_for(window, popups, docks)) { return false; }
    }
    return false;
  }
  bool is_window_within_begin_stack_of(window_t* window, window_t* parent) {
    if (window->root_window == parent) { return true; }
    for (; window; window = window->parent_window_in_begin_stack) {
      if (window == parent) { return true; }
    }
    return false;
  }
  bool is_window_above(window_t* above, window_t* below) {
    context_t& g = *gui_context;
    const int layer = ((above->flags & window_flags_tooltip) != 0) - ((below->flags & window_flags_tooltip) != 0);
    if (layer != 0) { return layer > 0; }
    for (int i = g.windows.size - 1; i >= 0; i--) {
      if (g.windows[i] == above || g.windows[i] == below) { return g.windows[i] == above; }
    }
    return false;
  }

  void bring_window_to_focus_front(window_t* window) {
    context_t& g = *gui_context;
    if (window->focus_order < 0 || g.windows_focus_order.back() == window) { return; }
    for (int i = window->focus_order; i < g.windows_focus_order.size - 1; i++) {
      g.windows_focus_order[i] = g.windows_focus_order[i + 1];
      g.windows_focus_order[i]->focus_order = i;
    }
    g.windows_focus_order.back() = window;
    window->focus_order = g.windows_focus_order.size - 1;
  }
  void bring_window_to_display_front(window_t* window) {
    context_t& g = *gui_context;
    window_t* front = g.windows.back();
    if (front == window || front->root_window_dock_tree == window) { // its children are after it
      return;
    }
    if (g.windows.find_erase(window)) { g.windows.push_back(window); }
  }

  static window_t* top_modal(bool shown) {
    context_t& g = *gui_context;
    for (int i = g.open_popup_stack.size - 1; i >= 0; i--) {
      window_t* w = g.open_popup_stack[i].window;
      if (w && (w->flags & window_flags_modal) && (!shown || is_shown(w))) { return w; }
    }
    return NULL;
  }
  window_t* get_top_most_popup_modal() { return top_modal(false); }
  static window_t* blocking_modal(window_t* window) {
    for (popup_data_t& popup : gui_context->open_popup_stack) {
      window_t* w = popup.window;
      if (w && (w->flags & window_flags_modal) && (w->active || w->was_active) &&
          (window == NULL || !is_window_within_begin_stack_of(window, w))) {
        return w;
      }
    }
    return NULL;
  }

  static void set_nav_window(window_t* window) {
    context_t& g = *gui_context;
    if (g.nav_window == window) { return; }
    g.nav_window = window;
    g.nav_init_request = false;
    g.nav_in_menu = false;
    for (window_t* w = window; w; w = w->parent_window) {
      w->nav_last_child = window;
      if (!is_plain_child(w->flags)) { break; }
    }
  }

  void focus_window(window_t* window, focus_request_flags_t flags) {
    context_t& g = *gui_context;
    if ((flags & focus_request_flags_unless_below_modal) && g.nav_window != window) {
      if (window_t* modal = blocking_modal(window)) {
        if (window && window == window->root_window && !(window->flags & window_flags_no_bring_to_front_on_focus)) {
          g.windows.find_erase(window); // right behind the dialog
          g.windows.insert(g.windows.data + max_of(g.windows.find_index(modal), 0), window);
        }
        close_popups_over_window(get_top_most_popup_modal(), false);
        return;
      }
    }
    if ((flags & focus_request_flags_restore_focused_child) && window && window->nav_last_child &&
        window->nav_last_child->was_active) {
      window = window->nav_last_child;
    }
    if (g.nav_window != window) {
      set_nav_window(window);
      g.nav_id = window ? window->nav_last_id : 0;
      close_popups_over_window(window, false);
    }
    if (window && window->dock_node && window->dock_node->tab_bar) {
      window->dock_node->tab_bar->selected_tab_id = window->dock_node->tab_bar->next_selected_tab_id = window->tab_id;
    }
    window_t* root = window ? window->root_window : NULL;
    window_t* shown = window ? window->root_window_dock_tree : NULL;
    if (g.active_id != 0 && g.active_id_window && g.active_id_window->root_window != root &&
        !g.active_id_no_clear_on_focus_loss) {
      if (!(window && window->dock_node && window->dock_node->host_window == g.active_id_window)) { clear_active_id(); }
    }
    if (!window) { return; }
    window->last_frame_just_focused = g.frame_count;
    bring_window_to_focus_front(root);
    if (!((window->flags | root->flags | shown->flags) & window_flags_no_bring_to_front_on_focus)) {
      bring_window_to_display_front(shown);
    }
  }

  void focus_top_most_window_under_one(window_t* under, window_t* ignore) {
    context_t& g = *gui_context;
    int i = g.windows_focus_order.size - 1;
    if (under) {
      while (under->parent_window && (under->flags & as_child)) { under = under->parent_window; }
      i = under->focus_order - 1;
    }
    const window_flags_t no_input = window_flags_no_mouse_inputs | window_flags_no_nav_inputs;
    for (; i >= 0; i--) {
      window_t* w = g.windows_focus_order[i];
      if (w != ignore && w->was_active && (w->flags & no_input) != no_input) {
        focus_window(w, focus_request_flags_restore_focused_child);
        return;
      }
    }
    focus_window(NULL, focus_request_flags_restore_focused_child);
  }
  void set_window_focus() { focus_window(gui_context->current_window); }
  void set_window_focus(const char* name) {
    window_t* w = name ? find_window_by_name(name) : NULL;
    if (w || !name) { focus_window(w); }
  }

  static void window_conds(window_t* w, int cond, bool on) {
    int* all[3] = {&w->pos_conds, &w->size_conds, &w->collapsed_conds};
    for (int* c : all) { *c = on ? *c | cond : *c & ~cond; }
  }
  static const int once_conds = cond_once | cond_first_use_ever | cond_appearing;

  void set_window_pos(window_t* w, const fan::vec2& pos, cond_t cond) {
    if (cond && !(w->pos_conds & cond)) { return; }
    w->pos_conds &= ~once_conds;
    w->pivot_pos = fan::vec2(FLT_MAX, FLT_MAX);
    const fan::vec2 by = trunc(pos) - w->pos;
    if (by == fan::vec2(0, 0)) { return; }
    w->pos = trunc(pos);
    mark_ini_settings_dirty();
    w->dc.cursor_pos += by;
    w->dc.cursor_max_pos += by;
    w->dc.ideal_max_pos += by;
    w->dc.cursor_start_pos += by;
  }
  void set_window_size(window_t* w, const fan::vec2& size, cond_t cond) {
    if (cond && !(w->size_conds & cond)) { return; }
    w->size_conds &= ~once_conds;
    if (!(w->flags & as_child) || w->appearing || (w->child_flags & child_flags_always_auto_resize)) {
      w->auto_fit_frames_x = size.x <= 0.0f ? 2 : 0;
      w->auto_fit_frames_y = size.y <= 0.0f ? 2 : 0;
    }
    const fan::vec2 was = w->size_full;
    if (size.x <= 0.0f || size.y <= 0.0f) { w->auto_fit_only_grows = false; }
    if (size.x > 0.0f) { w->size_full.x = trunc_(size.x); }
    if (size.y > 0.0f) { w->size_full.y = trunc_(size.y); }
    if (was != w->size_full) { mark_ini_settings_dirty(); }
  }

  //------------------------------------------------------- set for the next window

  void set_next_window_pos(const fan::vec2& pos, cond_t cond, const fan::vec2& pivot) {
    auto& n = gui_context->next_window_data;
    n.has_pos = true;
    n.pos = pos;
    n.pivot = pivot;
    n.pos_cond = cond ? cond : cond_always;
  }
  void set_next_window_size(const fan::vec2& size, cond_t cond) {
    auto& n = gui_context->next_window_data;
    n.has_size = true;
    n.size = size;
    n.size_cond = cond ? cond : cond_always;
  }
  void set_next_window_size_constraints(const fan::vec2& min, const fan::vec2& max) {
    auto& n = gui_context->next_window_data;
    n.has_constraint = true;
    n.min_size = min;
    n.max_size = max;
  }
  void set_next_window_content_size(const fan::vec2& size) {
    auto& n = gui_context->next_window_data;
    n.has_content_size = true;
    n.content_size = trunc(size);
  }
  void set_next_window_collapsed(bool collapsed, cond_t cond) {
    auto& n = gui_context->next_window_data;
    n.has_collapsed = true;
    n.collapsed = collapsed;
    n.collapsed_cond = cond ? cond : cond_always;
  }
  void set_next_window_focus() { gui_context->next_window_data.has_focus = true; }
  void set_next_window_scroll(const fan::vec2& scroll) {
    auto& n = gui_context->next_window_data;
    n.has_scroll = true;
    n.scroll = scroll;
  }
  void set_next_window_bg_alpha(float alpha) {
    auto& n = gui_context->next_window_data;
    n.has_bg_alpha = true;
    n.bg_alpha = alpha;
  }
  void set_next_window_class(const window_class_t* c) {
    auto& n = gui_context->next_window_data;
    n.has_class = true;
    n.class_ = *c;
  }
  static void clear_next_window() { gui_context->next_window_data = context_t::next_window_t(); }

  //------------------------------------------------------- how large

  static fan::vec2 min_size(window_t* w) {
    const style_t& style = gui_context->style;
    const bool child = is_plain_child(w->flags), fits = (w->flags & window_flags_always_auto_resize) != 0;
    fan::vec2 size((child ? (w->child_flags & child_flags_resize_x) != 0 : !fits) ? style.WindowMinSize.x : 4.0f,
      (child ? (w->child_flags & child_flags_resize_y) != 0 : !fits) ? style.WindowMinSize.y : 4.0f);
    window_t* bars = w->dock_node_as_host && w->dock_node_as_host->visible_window ? w->dock_node_as_host->visible_window : w;
    size.y = max_of(size.y, bars->title_bar_height + bars->menu_bar_height + max_of(0.0f, style.WindowRounding - 1.0f));
    return size;
  }
  static fan::vec2 constrained(window_t* w, fan::vec2 size) {
    const auto& n = gui_context->next_window_data;
    if (n.has_constraint) {
      size.x = n.min_size.x >= 0 && n.max_size.x >= 0 ? clamp_of(size.x, n.min_size.x, n.max_size.x) : w->size_full.x;
      size.y = n.min_size.y >= 0 && n.max_size.y >= 0 ? clamp_of(size.y, n.min_size.y, n.max_size.y) : w->size_full.y;
      size = trunc(size);
    }
    return max_of(size, min_size(w));
  }
  static fan::vec2 fit_size(window_t* w, const fan::vec2& content) {
    const style_t& style = gui_context->style;
    const window_flags_t flags = w->flags;
    const fan::vec2 deco(w->deco_right - w->scrollbar_sizes.x, w->deco_top + w->deco_bottom - w->scrollbar_sizes.y),
      pad = w->WindowPadding * 2.0f;
    const fan::vec2 want = content + pad + deco;
    if (flags & window_flags_tooltip) { return want; }
    const fan::vec2 least = min_size(w);
    const fan::vec2 most = !is_plain_child(flags) ? gui_context->main_viewport.work_size - style.DisplaySafeAreaPadding * 2.0f
                                                  : fan::vec2(FLT_MAX, FLT_MAX);
    fan::vec2 fit = clamp_of(want, least, max_of(least, most));
    const bool x = (w->child_flags & child_flags_resize_x) != 0, y = (w->child_flags & child_flags_resize_y) != 0;
    if (x && !y) { fit.y = w->size_full.y; }
    if (y && !x) { fit.x = w->size_full.x; }
    const fan::vec2 c = constrained(w, fit);
    const bool bar_x =
      (c.x - pad.x - deco.x < content.x && !(flags & window_flags_no_scrollbar) && (flags & window_flags_horizontal_scrollbar)) ||
      (flags & window_flags_always_horizontal_scrollbar);
    const bool bar_y = (c.y - pad.y - deco.y < content.y && !(flags & window_flags_no_scrollbar)) ||
                       (flags & window_flags_always_vertical_scrollbar);
    if (bar_x) { fit.y += style.ScrollbarSize; }
    if (bar_y) { fit.x += style.ScrollbarSize; }
    return fit;
  }
  static fan::vec2 given_or(const fan::vec2& given, const fan::vec2& other) { // 0: not given
    return fan::vec2(given.x != 0.0f ? given.x : other.x, given.y != 0.0f ? given.y : other.y);
  }
  static void measure_content(window_t* w) {
    if ((w->collapsed && !is_fitting(w)) ||
        (w->hidden && w->hidden_frames_cannot_skip_items == 0 && w->hidden_frames_can_skip_items > 0)) {
      return; // nothing was drawn, the old size stays
    }
    const window_temp_data_t& dc = w->dc;
    w->content_size = given_or(w->content_size_explicit, trunc(dc.cursor_max_pos - dc.cursor_start_pos));
    w->content_size_ideal =
      given_or(w->content_size_explicit, trunc(max_of(dc.cursor_max_pos, dc.ideal_max_pos) - dc.cursor_start_pos));
  }
  fan::vec2 calc_window_next_auto_fit_size(window_t* w) {
    const fan::vec2 a = w->content_size, b = w->content_size_ideal;
    measure_content(w);
    const fan::vec2 fit = constrained(w, fit_size(w, w->content_size_ideal));
    w->content_size = a;
    w->content_size_ideal = b;
    return fit;
  }

  // left, right, up, down
  static fan::rect_t border_rect(window_t* w, int side, float pad, float thick) {
    fan::rect_t r = w->rect();
    if (thick == 0.0f) { r.max -= fan::vec2(1, 1); }
    const float x = side == dir_left ? r.min.x : r.max.x, y = side == dir_up ? r.min.y : r.max.y;
    if (side == dir_left || side == dir_right) { return fan::rect_t(x - thick, r.min.y + pad, x + thick, r.max.y - pad); }
    return fan::rect_t(r.min.x + pad, y - thick, r.max.x - pad, y + thick);
  }

  // Drags the window's edges and corners. Gives which axes were fitted to the content (a double click)
  static int resize_by_hand(
    window_t* w, const fan::vec2& fit, int grips, std::uint32_t grip_colors[2], const fan::rect_t& visible) {
    context_t& g = *gui_context;
    const window_flags_t flags = w->flags;
    w->resize_border_hovered = w->resize_border_held = -1;
    if ((flags & (window_flags_no_resize | window_flags_always_auto_resize)) || is_fitting(w) || !w->was_active) { return 0; }
    const float corner_size = trunc_(max_of(g.font_size * 1.35f, w->WindowRounding + 1.0f + g.font_size * 0.2f));
    const float inside = grips > 0 ? trunc_(corner_size * 0.75f) : 0.0f,
                outside = g.io.ConfigWindowsResizeFromEdges ? windows_hover_padding : 0.0f;
    const bool by_title = g.io.ConfigWindowsMoveFromTitleBarOnly && !(flags & window_flags_no_title_bar);
    fan::rect_t limit = visible;
    if (by_title) { limit.min.y -= w->title_bar_height; }
    int fitted = 0;
    fan::vec2 pos(FLT_MAX, FLT_MAX), size(FLT_MAX, FLT_MAX);
    // part: 0 or 1 for the side that moves
    auto drag_to = [&](const fan::vec2& to, const fan::vec2& part) {
      const fan::vec2 a = lerp_of(to, w->pos, part), b = lerp_of(w->pos + w->size, to, part), want = b - a;
      size = constrained(w, want);
      pos = a;
      if (part.x == 0.0f) { pos.x -= size.x - want.x; }
      if (part.y == 0.0f) { pos.y -= size.y - want.y; }
    };
    bool hovered, held;
    auto part_behavior = [&](const fan::rect_t& r, int n) {
      const id_t id = w->get_id(n);
      item_add(r, id, NULL, item_flags_no_nav);
      button_behavior(r, id, &hovered, &held, button_flags_flatten_children | button_flags_no_nav_focus);
    };
    w->clip_rect = g.main_viewport.get_main_rect();
    push_id("#RESIZE");
    for (int i = 0; i < grips; i++) // bottom right, bottom left
    {
      const fan::vec2 part(i == 0 ? 1.0f : 0.0f, 1.0f), in(i == 0 ? -1.0f : 1.0f, -1.0f),
        corner = lerp_of(w->pos, w->pos + w->size, part), a = corner - in * outside, b = corner + in * inside;
      part_behavior(fan::rect_t(a.min(b), a.max(b)), i);
      if (hovered || held) { set_mouse_cursor(i ? mouse_cursor_resize_nesw : mouse_cursor_resize_nwse); }
      if (held && g.io.MouseDoubleClicked[0]) {
        size = constrained(w, fit);
        fitted = 3;
        clear_active_id();
      }
      else if (held) {
        const fan::vec2 to = g.io.MousePos - g.active_id_click_offset + lerp_of(in * outside, in * -inside, part);
        drag_to(clamp_of(to, fan::vec2(part.x == 1.0f ? limit.min.x : -FLT_MAX, limit.min.y),
                  fan::vec2(part.x == 0.0f ? limit.max.x : FLT_MAX, FLT_MAX)),
          part);
      }
      if (i == 0 || held || hovered) {
        grip_colors[i] = get_color_u32(held ? col_resize_grip_active : hovered ? col_resize_grip_hovered : col_resize_grip);
      }
    }
    const int sides = flags & as_child
                        ? (w->child_flags & child_flags_resize_x ? 2 : 0) | (w->child_flags & child_flags_resize_y ? 8 : 0)
                      : g.io.ConfigWindowsResizeFromEdges ? 15
                                                          : 0;
    for (int side = 0; side < 4; side++) {
      if (!(sides & (1 << side))) { continue; }
      const int axis = side == dir_left || side == dir_right ? 0 : 1;
      const bool far_side = side == dir_right || side == dir_down;
      part_behavior(border_rect(w, side, inside, windows_hover_padding), side + 4);
      if (hovered && g.hovered_id_timer <= 0.04f) { // the mouse only passed by
        hovered = false;
      }
      if (hovered || held) { set_mouse_cursor(axis == 0 ? mouse_cursor_resize_ew : mouse_cursor_resize_ns); }
      if (held && g.io.MouseDoubleClicked[0]) {
        if (far_side) {
          size[axis] = constrained(w, fit)[axis];
          fitted |= 1 << axis;
          hovered = held = false;
        }
        clear_active_id();
      }
      else if (held) {
        fan::vec2 to = w->pos;
        to[axis] = g.io.MousePos[axis] - g.active_id_click_offset[axis] + windows_hover_padding;
        to = clamp_of(to,
          fan::vec2(side == dir_right ? limit.min.x : -FLT_MAX,
            side == dir_down || (side == dir_up && by_title) ? limit.min.y : -FLT_MAX),
          fan::vec2(side == dir_left ? limit.max.x : FLT_MAX, side == dir_up ? limit.max.y : FLT_MAX));
        if (flags & as_child) // stays in a parent that cannot scroll there
        {
          window_t* p = w->parent_window;
          fan::rect_t in = p->inner_rect;
          in.expand(
            fan::vec2(-max_of(p->WindowPadding.x, p->WindowBorderSize), -max_of(p->WindowPadding.y, p->WindowBorderSize)));
          const bool scrolls =
            !(p->flags & window_flags_no_scrollbar) &&
            (axis == 1 || (p->flags & (window_flags_horizontal_scrollbar | window_flags_always_horizontal_scrollbar)));
          if (!scrolls) { to[axis] = clamp_of(to[axis], in.min[axis], in.max[axis]); }
        }
        fan::vec2 part(0, 0);
        part[axis] = far_side ? 1.0f : 0.0f;
        drag_to(to, part);
        if (axis == 0) { size.y = pos.y = FLT_MAX; }
        else { size.x = pos.x = FLT_MAX; }
      }
      if (hovered) { w->resize_border_hovered = (signed char)side; }
      if (held) { w->resize_border_held = (signed char)side; }
    }
    pop_id();
    const fan::vec2 pos_was = w->pos, size_was = w->size_full;
    for (int a = 0; a < 2; a++) {
      if (size[a] != FLT_MAX) { w->size[a] = w->size_full[a] = size[a]; }
      if (pos[a] != FLT_MAX) { w->pos[a] = trunc(pos[a]); }
    }
    if (pos_was != w->pos || size_was != w->size_full) { mark_ini_settings_dirty(); }
    return fitted;
  }

  //------------------------------------------------------- how it looks

  std::uint32_t get_window_bg_color(window_t* w) {
    return get_color_u32(w->flags & (window_flags_tooltip | window_flags_popup) ? col_popup_bg
                         : (w->flags & as_child) && !w->dock_is_active          ? col_child_bg
                                                                                : col_window_bg);
  }

  static void draw_side(window_t* w, int side, std::uint32_t col, float thick) {
    static const struct {
      fan::vec2 in;
      float angle;
    } sides[4] = {{fan::vec2(1, 0), pi}, {fan::vec2(-1, 0), 0.0f}, {fan::vec2(0, 1), pi * 1.5f}, {fan::vec2(0, -1), pi * 0.5f}};
    const float round = w->WindowRounding, angle = sides[side].angle;
    const fan::rect_t r = border_rect(w, side, round, 0.0f); // a line. Clockwise: up on the left, down on the right
    const bool forward = side == dir_right || side == dir_up;
    const fan::vec2 by = sides[side].in * round, half(0.5f, 0.5f);
    w->draw_list->path_arc_to((forward ? r.min : r.max) + half + by, round, angle - pi * 0.25f, angle);
    w->draw_list->path_arc_to((forward ? r.max : r.min) + half + by, round, angle, angle + pi * 0.25f);
    w->draw_list->path_stroke(col, 0, thick);
  }

  void render_window_outer_borders(window_t* w) {
    const style_t& style = gui_context->style;
    const window_flags_t flags = w->flags;
    draw_list_t* list = w->draw_list;
    const float round = w->WindowRounding, border = w->WindowBorderSize;
    const std::uint32_t col = get_color_u32(col_border);
    if (border > 0.0f && !(flags & window_flags_no_background)) {
      list->add_rect(w->pos, w->pos + w->size, col, round, 0, border);
    }
    else if (border > 0.0f) {
      if (w->child_flags & child_flags_resize_x) { draw_side(w, dir_right, col, border); }
      if (w->child_flags & child_flags_resize_y) { draw_side(w, dir_down, col, border); }
    }
    if (w->resize_border_hovered != -1 || w->resize_border_held != -1) {
      const bool held = w->resize_border_held != -1;
      draw_side(w, held ? w->resize_border_held : w->resize_border_hovered,
        get_color_u32(held ? col_separator_active : col_separator_hovered), max_of(2.0f, border));
    }
    if (style.FrameBorderSize > 0 && !(flags & window_flags_no_title_bar) && !w->dock_is_active) {
      const float y = w->pos.y + w->title_bar_height - 1;
      list->add_line(fan::vec2(w->pos.x + border, y), fan::vec2(w->pos.x + w->size.x - border, y), col, style.FrameBorderSize);
    }
  }

  static void draw_frame(window_t* w, bool highlight, bool borders, int grips, const std::uint32_t grip_colors[2]) {
    context_t& g = *gui_context;
    style_t& style = g.style;
    const window_flags_t flags = w->flags;
    draw_list_t* list = w->draw_list;
    const fan::rect_t title = w->title_bar_rect();
    const float round = w->WindowRounding, border = w->WindowBorderSize;
    w->skip_items = false;
    if (w->collapsed) {
      const float was = style.FrameBorderSize;
      style.FrameBorderSize = border;
      render_frame(title.min, title.max,
        get_color_u32(highlight && g.nav_cursor_visible ? col_title_bg_active : col_title_bg_collapsed), true, round);
      style.FrameBorderSize = was;
      return;
    }
    if (!(flags & window_flags_no_background)) {
      std::uint32_t col = get_window_bg_color(w);
      if (g.next_window_data.has_bg_alpha) {
        col = (col & ~col32_a_mask) | ((std::uint32_t)f32_to_int8_sat(g.next_window_data.bg_alpha) << col32_a_shift);
      }
      // a dock's windows are drawn in its host, under all of them
      draw_list_t* bg = w->dock_is_active ? w->dock_node->host_window->draw_list : list;
      const bool in_host = w->dock_is_active || (flags & window_flags_dock_node_host);
      if (in_host) { bg->channels_set_current(0); }
      bg->add_rect_filled(w->pos + fan::vec2(0, w->title_bar_height), w->pos + w->size, col, round,
        flags & window_flags_no_title_bar ? 0 : draw_flags_round_corners_bottom);
      if (in_host) { bg->channels_set_current(1); }
    }
    if (!(flags & window_flags_no_title_bar) && !w->dock_is_active) {
      list->add_rect_filled(
        title.min, title.max, get_color_u32(highlight ? col_title_bg_active : col_title_bg), round, draw_flags_round_corners_top);
    }
    if (flags & window_flags_menu_bar) {
      fan::rect_t bar = w->menu_bar_rect();
      bar.clip_with(w->rect());
      list->add_rect_filled(bar.min + fan::vec2(border, 0), bar.max - fan::vec2(border, 0), get_color_u32(col_menu_bar_bg),
        flags & window_flags_no_title_bar ? round : 0.0f, draw_flags_round_corners_top);
      if (style.FrameBorderSize > 0.0f && bar.max.y < w->pos.y + w->size.y) {
        list->add_line(bar.get_bl(), bar.get_br(), get_color_u32(col_border), style.FrameBorderSize);
      }
    }
    if (w->dock_is_active && w->dock_node->is_hidden_tab_bar() &&
        !w->dock_node->is_no_tab_bar()) // the corner that brings the tabs back
    {
      const float draw = trunc(g.font_size * 0.70f), hit = trunc(g.font_size * 0.55f);
      const fan::vec2 p = w->dock_node->pos;
      const id_t id = w->get_id("#UNHIDE");
      bool hovered, held;
      keep_alive_id(id);
      if (button_behavior(fan::rect_t(p, p + fan::vec2(hit, hit)), id, &hovered, &held, button_flags_flatten_children)) {
        w->dock_node->want_hidden_tab_bar_toggle = true;
      }
      else if (held && is_mouse_dragging(0)) { start_mouse_moving_window_or_node(w, w->dock_node, true); }
      const std::uint32_t col = get_color_u32((held && hovered) || (w->dock_node->is_focused && !hovered) ? col_button_active
                                              : hovered                                                   ? col_button_hovered
                                                                                                          : col_button);
      list->add_triangle_filled(p, p + fan::vec2(draw, 0.0f), p + fan::vec2(0.0f, draw), col);
    }
    if (w->scrollbar_x) { scrollbar(axis_x); }
    if (w->scrollbar_y) { scrollbar(axis_y); }
    if (!borders) { return; }
    if (!(flags & window_flags_no_resize)) {
      const float size = trunc_(max_of(g.font_size * 1.10f, round + 1.0f + g.font_size * 0.2f));
      for (int i = 0; i < grips; i++) {
        if (!(grip_colors[i] & col32_a_mask)) { continue; }
        const fan::vec2 corner = w->pos + fan::vec2(i == 0 ? w->size.x : 0.0f, w->size.y), in(i == 0 ? -1.0f : 1.0f, -1.0f);
        list->path_line_to(corner + in * (i ? fan::vec2(border, size) : fan::vec2(size, border)));
        list->path_line_to(corner + in * (i ? fan::vec2(size, border) : fan::vec2(border, size)));
        list->path_arc_to_fast(corner + in * (round + border), round, i ? 3 : 0, i ? 6 : 3);
        list->path_fill_convex(grip_colors[i]);
      }
    }
    if (!w->dock_node_as_host) { // a host draws it over its windows, at the end
      render_window_outer_borders(w);
    }
  }

  void render_window_title_bar(window_t* w, const fan::rect_t& bar, const char* name, bool* p_open) {
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const window_flags_t flags = w->flags;
    const item_flags_t item_flags = g.current_item_flags;
    g.current_item_flags |= item_flags_no_nav_default_focus;
    w->dc.menu_layer = true;
    float left = style.FramePadding.x, right = left;
    const float size = g.font_size, step = size + style.ItemInnerSpacing.x, y = bar.min.y + style.FramePadding.y;
    fan::vec2 close{}, collapse{};
    const dir_t at = flags & window_flags_no_collapse ? dir_none : style.WindowMenuButtonPosition;
    if (p_open) {
      close = fan::vec2(bar.max.x - right - size, y);
      right += step;
    }
    if (at == dir_right) {
      collapse = fan::vec2(bar.max.x - right - size, y);
      right += step;
    }
    if (at == dir_left) {
      collapse = fan::vec2(bar.min.x + left, y);
      left += step;
    }
    if (at != dir_none && collapse_button(w->get_id("#COLLAPSE"), collapse, NULL)) { w->want_collapse_toggle = true; }
    if (p_open && close_button(w->get_id("#CLOSE"), close)) { *p_open = false; }
    w->dc.menu_layer = false;
    g.current_item_flags = item_flags;

    const float mark = flags & window_flags_unsaved_document ? size * 0.80f : 0.0f;
    const fan::vec2 text = calc_text_size(name, NULL, true) + fan::vec2(mark, 0.0f);
    if (left > style.FramePadding.x) { left += style.ItemInnerSpacing.x; }
    if (right > style.FramePadding.x) { right += style.ItemInnerSpacing.x; }
    if (style.WindowTitleAlign.x > 0.0f && style.WindowTitleAlign.x < 1.0f) // in the middle of the whole bar while there is room
    {
      const float centered = saturate(1.0f - std::fabs(style.WindowTitleAlign.x - 0.5f) * 2.0f);
      const float pad = min_of(max_of(left, right), bar.get_width() - left - right - text.x) * centered;
      left = max_of(left, pad);
      right = max_of(right, pad);
    }
    const fan::rect_t in(bar.min.x + left, bar.min.y, bar.max.x - right, bar.max.y);
    fan::rect_t clip(in.min.x, in.min.y, min_of(in.max.x + style.ItemInnerSpacing.x, bar.max.x), in.max.y);
    if (mark > 0.0f) {
      const fan::vec2 p(clamp_of(in.min.x + (in.get_width() - text.x) * style.WindowTitleAlign.x + text.x, in.min.x, in.max.x),
        (in.min.y + in.max.y) * 0.5f);
      if (p.x > in.min.x) {
        render_bullet(w->draw_list, p, get_color_u32(col_text));
        clip.max.x = min_of(clip.max.x, p.x - (int)(mark * 0.5f));
      }
    }
    render_text_clipped(in.min, in.max, name, NULL, &text, style.WindowTitleAlign, &clip);
  }

  //------------------------------------------------------- kept in the settings file

  struct window_settings_t {
    id_t id, dock_id = 0, class_id = 0;
    char* name;
    fan::vec2 pos{}, size{};
    int dock_order = -1;
    bool collapsed = false, is_child = false;
  };
  static vector_t<window_settings_t*> saved_windows;

  static window_settings_t* find_saved(id_t id) {
    for (window_settings_t* s : saved_windows) {
      if (s->id == id) { return s; }
    }
    return NULL;
  }
  static window_settings_t* make_saved(const char* name) {
    if (const char* id = strstr(name, "###")) { // what is before it may change
      name = id;
    }
    const id_t id = hash_str(name);
    window_settings_t* s = find_saved(id);
    if (s) { return s; }
    s = new_<window_settings_t>();
    s->id = id;
    s->name = copy_name(name);
    saved_windows.push_back(s);
    return s;
  }
  static void use_saved(window_t* w, window_settings_t* s) {
    w->pos = trunc(s->pos + gui_context->main_viewport.pos);
    if (s->size.x > 0 && s->size.y > 0) { w->size = w->size_full = trunc(s->size); }
    w->collapsed = s->collapsed;
    w->dock_id = s->dock_id;
    w->dock_order = (short)s->dock_order;
  }
  static void read_line(void* entry, const char* line) {
    window_settings_t* s = (window_settings_t*)entry;
    int x, y;
    unsigned int u;
    if (sscanf(line, "Pos=%i,%i", &x, &y) == 2) { s->pos = fan::vec2((float)x, (float)y); }
    else if (sscanf(line, "Size=%i,%i", &x, &y) == 2) { s->size = fan::vec2((float)x, (float)y); }
    else if (sscanf(line, "Collapsed=%d", &x) == 1) { s->collapsed = x != 0; }
    else if (sscanf(line, "IsChild=%d", &x) == 1) { s->is_child = x != 0; }
    else if (const int n = sscanf(line, "DockId=0x%X,%d", &u, &x); n >= 1) {
      s->dock_id = u;
      s->dock_order = n == 2 ? x : -1;
    }
    else if (sscanf(line, "ClassId=0x%X", &u) == 1) { s->class_id = u; }
  }
  static void write_windows(vector_t<char>* out) {
    context_t& g = *gui_context;
    for (window_t* w : g.windows) {
      if (w->flags & window_flags_no_saved_settings) { continue; }
      window_settings_t* s = make_saved(w->name);
      s->pos = w->pos - g.main_viewport.pos;
      s->size = w->size_full;
      s->dock_id = w->dock_id;
      s->class_id = w->window_class.class_id;
      s->dock_order = w->dock_order;
      s->collapsed = w->collapsed;
      s->is_child = w->root_window != w;
    }
    for (window_settings_t* s : saved_windows) {
      append_f(out, "[Window][%s]\n", s->name);
      if (s->is_child) { append_f(out, "IsChild=1\nSize=%d,%d\n", (int)s->size.x, (int)s->size.y); }
      else {
        append_f(out, "Pos=%d,%d\n", (int)s->pos.x, (int)s->pos.y);
        if (s->size.x != 0 || s->size.y != 0) { append_f(out, "Size=%d,%d\n", (int)s->size.x, (int)s->size.y); }
        append_f(out, "Collapsed=%d\n", s->collapsed);
        if (s->dock_id != 0) {
          append_f(out, "DockId=0x%08X", s->dock_id);
          if (s->dock_order != -1) { append_f(out, ",%d", s->dock_order); }
          append_f(out, "\n");
          if (s->class_id != 0) { append_f(out, "ClassId=0x%08X\n", s->class_id); }
        }
      }
      append_f(out, "\n");
    }
  }
  static void apply_windows() {
    for (window_settings_t* s : saved_windows) {
      if (window_t* w = find_window_by_id(s->id)) { use_saved(w, s); }
    }
  }
  void window_settings_startup() {
    settings_part_t part;
    part.type = "Window";
    part.clear = NULL;
    part.open = [](const char* name) -> void* { return make_saved(name); };
    part.line = read_line;
    part.write = write_windows;
    part.apply = apply_windows;
    add_settings_part(part);
    dock_rename_saved = [](id_t from, id_t to) {
      for (window_settings_t* s : saved_windows) {
        if (s->dock_id == from) { s->dock_id = to; }
      }
    };
    dock_count_saved = [](id_t id) {
      int n = 0;
      for (window_settings_t* s : saved_windows) { n += s->dock_id == id; }
      return n;
    };
  }
  void window_settings_shutdown() {
    for (window_settings_t* s : saved_windows) { release(s->name); }
    saved_windows.clear_delete();
  }

  //------------------------------------------------------- Begin

  static window_t* make_window(const char* name, window_flags_t flags) {
    context_t& g = *gui_context;
    window_t* w = new_<window_t>(&g, name);
    w->flags = flags;
    g.windows_by_id.set_void_ptr(w->id, w);
    w->pos = g.main_viewport.pos + fan::vec2(60, 60);
    window_settings_t* saved = flags & window_flags_no_saved_settings ? NULL : find_saved(w->id);
    if (saved) {
      window_conds(w, cond_first_use_ever, false);
      use_saved(w, saved);
    }
    w->dc.cursor_start_pos = w->dc.cursor_max_pos = w->dc.ideal_max_pos = w->pos;
    const bool fits = (flags & window_flags_always_auto_resize) != 0;
    if (fits || w->size.x <= 0.0f) { w->auto_fit_frames_x = 2; }
    if (fits || w->size.y <= 0.0f) { w->auto_fit_frames_y = 2; }
    w->auto_fit_only_grows = !fits && is_fitting(w);
    if (flags & window_flags_no_bring_to_front_on_focus) { g.windows.push_front(w); }
    else { g.windows.push_back(w); }
    return w;
  }

  // only what is no plain child can have the focus of its own
  static void update_focus_order(window_t* w, window_flags_t flags) {
    context_t& g = *gui_context;
    const bool child = (flags & as_child) && (!(flags & window_flags_popup) || (flags & window_flags_child_menu));
    if (!child && w->focus_order == -1) {
      g.windows_focus_order.push_back(w);
      w->focus_order = g.windows_focus_order.size - 1;
    }
    else if (child && w->focus_order != -1) {
      for (int i = w->focus_order + 1; i < g.windows_focus_order.size; i++) { g.windows_focus_order[i]->focus_order--; }
      g.windows_focus_order.erase(g.windows_focus_order.data + w->focus_order);
      w->focus_order = -1;
    }
  }

  static fan::vec2 popup_ref_pos();
  static fan::vec2 place_popup(window_t* w) {
    context_t& g = *gui_context;
    const fan::rect_t outer = get_popup_allowed_extent_rect(w);
    fan::rect_t avoid(w->pos, w->pos);
    if (w->flags & window_flags_child_menu) // beside its menu, or under its menu bar
    {
      window_t* p = w->parent_window;
      const float over = g.style.ItemInnerSpacing.x;
      avoid = p->dc.menu_bar_appending
                ? fan::rect_t(-FLT_MAX, p->clip_rect.min.y, FLT_MAX, p->clip_rect.max.y)
                : fan::rect_t(p->pos.x + over, -FLT_MAX, p->pos.x + p->size.x - over - p->scrollbar_sizes.x, FLT_MAX);
    }
    else if (w->flags & window_flags_tooltip) {
      const float scale = g.style.MouseCursorScale;
      const fan::vec2 ref = popup_ref_pos();
      const bool by_keys = g.nav_cursor_visible && g.nav_disable_mouse_hover;
      if (g.io.MouseSource == mouse_source_touch_screen && !by_keys) // over the finger
      {
        const fan::vec2 pos = ref + fan::vec2(0, -20) * scale - fan::vec2(0.5f, 1.0f) * w->size;
        if (outer.contains(fan::rect_t(pos, pos + w->size))) { return pos; }
      }
      avoid = fan::rect_t(ref.x - 16, ref.y - 8, ref.x + (by_keys ? 16 : 24 * scale), ref.y + (by_keys ? 8 : 24 * scale));
      return find_best_window_pos_for_popup_ex(
        ref + fan::vec2(16, 10) * scale, w->size, &w->auto_pos_last_direction, outer, avoid, popup_position_policy_tooltip);
    }
    return find_best_window_pos_for_popup_ex(
      w->pos, w->size, &w->auto_pos_last_direction, outer, avoid, popup_position_policy_default);
  }

  static void set_links(window_t* w, window_flags_t flags, window_t* parent) {
    w->parent_window = parent;
    w->root_window = w->root_window_popup_tree = w->root_window_dock_tree = w->root_window_for_title_bar_highlight = w;
    if (!parent) { return; }
    if ((flags & as_child) && !(flags & window_flags_tooltip)) {
      w->root_window_dock_tree = parent->root_window_dock_tree;
      if (!w->dock_is_active && !(parent->flags & window_flags_dock_node_host)) { w->root_window = parent->root_window; }
    }
    if (flags & window_flags_popup) { w->root_window_popup_tree = parent->root_window_popup_tree; }
    if (!(flags & window_flags_modal) && (flags & (as_child | window_flags_popup))) {
      w->root_window_for_title_bar_highlight = parent->root_window_for_title_bar_highlight;
    }
  }

  static void take_next_window_data(window_t* w, bool first, bool* pos_set, bool* size_x_set, bool* size_y_set) {
    context_t& g = *gui_context;
    auto& n = g.next_window_data;
    if (n.has_pos) {
      *pos_set = (w->pos_conds & n.pos_cond) != 0;
      if (*pos_set && n.pivot.length_squared() > 0.00001f) // when its size is known
      {
        w->pivot_pos = n.pos;
        w->pivot = n.pivot;
        w->pos_conds &= ~once_conds;
      }
      else { set_window_pos(w, n.pos, n.pos_cond); }
    }
    if (n.has_size) {
      const bool may = (w->size_conds & n.size_cond) != 0;
      *size_x_set = may && n.size.x > 0.0f;
      *size_y_set = may && n.size.y > 0.0f;
      if (!(w->size_conds & cond_first_use_ever)) // a child whose size is dragged keeps it
      {
        if (w->child_flags & child_flags_resize_x) { n.size.x = w->size_full.x; }
        if (w->child_flags & child_flags_resize_y) { n.size.y = w->size_full.y; }
      }
      set_window_size(w, n.size, n.size_cond);
    }
    if (n.has_scroll) {
      for (int a = 0; a < 2; a++) {
        if (n.scroll[a] >= 0.0f) {
          w->scroll_target[a] = n.scroll[a];
          w->scroll_target_center_ratio[a] = 0.0f;
        }
      }
    }
    if (n.has_content_size) { w->content_size_explicit = n.content_size; }
    else if (first) { w->content_size_explicit = fan::vec2(0, 0); }
    if (n.has_class) { w->window_class = n.class_; }
    if (n.has_collapsed && (w->collapsed_conds & n.collapsed_cond)) {
      w->collapsed_conds &= ~once_conds;
      w->collapsed = n.collapsed;
    }
    if (n.has_focus) { focus_window(w); }
  }

  static void nav_begin(window_t* w) {
    context_t& g = *gui_context;
    if (w->flags & window_flags_no_nav_inputs) { g.nav_id = 0; }
    else if (w == w->root_window || (w->flags & window_flags_popup) || w->nav_last_id == 0) {
      g.nav_id = 0;
      g.nav_init_request = true; // the first item, or the one with SetItemDefaultFocus
      g.nav_init_from_move = false;
      g.nav_init_result_id = 0;
    }
    else { g.nav_id = w->nav_last_id; }
  }

  static void scrollbars_and_rects(
    window_t* w, const fan::rect_t& host, bool now_x, bool now_y, bool made, const fan::vec2& bars_were) {
    const style_t& style = gui_context->style;
    const window_flags_t flags = w->flags;
    if (!w->collapsed) {
      const fan::vec2 now(w->size_full.x, w->size_full.y - w->deco_top - w->deco_bottom),
        before = w->inner_rect.get_size() + bars_were;
      const fan::vec2 needs = made ? fan::vec2(0, 0) : w->content_size + w->WindowPadding * 2.0f;
      const float x = now_x ? now.x : before.x, y = now_y ? now.y : before.y;
      const bool may = !(flags & window_flags_no_scrollbar);
      w->scrollbar_y = (flags & window_flags_always_vertical_scrollbar) || (may && needs.y > y);
      w->scrollbar_x =
        (flags & window_flags_always_horizontal_scrollbar) ||
        (may && (flags & window_flags_horizontal_scrollbar) && needs.x > x - (w->scrollbar_y ? style.ScrollbarSize : 0.0f));
      if (w->scrollbar_x && !w->scrollbar_y) { w->scrollbar_y = may && needs.y > y - style.ScrollbarSize; }
      w->scrollbar_sizes = fan::vec2(w->scrollbar_y ? style.ScrollbarSize : 0.0f, w->scrollbar_x ? style.ScrollbarSize : 0.0f);
      w->deco_right += w->scrollbar_sizes.x;
      w->deco_bottom += w->scrollbar_sizes.y;
    }
    w->outer_rect_clipped = w->rect();
    if (w->dock_is_active) { w->outer_rect_clipped.min.y += w->title_bar_height; }
    w->outer_rect_clipped.clip_with(host);
    w->inner_rect =
      fan::rect_t(w->pos + fan::vec2(0.0f, w->deco_top), w->pos + w->size - fan::vec2(w->deco_right, w->deco_bottom));
    const float top = (flags & window_flags_menu_bar) || !(flags & window_flags_no_title_bar) ? style.FrameBorderSize
                                                                                              : w->WindowBorderSize,
                half = w->WindowBorderSize * 0.5f;
    w->inner_clip_rect = fan::rect_t(floor(0.5f + w->inner_rect.min.x + half), floor(0.5f + w->inner_rect.min.y + top * 0.5f),
      floor(w->inner_rect.max.x - half), floor(w->inner_rect.max.y - half));
    w->inner_clip_rect.clip_with_full(host);
  }

  static void begin_layout(window_t* w, bool activated) {
    context_t& g = *gui_context;
    const window_flags_t flags = w->flags;
    const fan::vec2 pad = w->WindowPadding, given = w->content_size_explicit, deco(w->deco_right, w->deco_top + w->deco_bottom);
    const bool bar_y = !(flags & window_flags_no_scrollbar), bar_x = bar_y && (flags & window_flags_horizontal_scrollbar);
    const fan::vec2 room = w->size - pad * 2.0f - deco;
    const fan::vec2 size =
      given_or(given, max_of(fan::vec2(bar_x ? w->content_size.x : 0.0f, bar_y ? w->content_size.y : 0.0f), room));
    w->work_rect.min = trunc(w->inner_rect.min - w->scroll + max_of(pad, fan::vec2(w->WindowBorderSize, w->WindowBorderSize)));
    w->work_rect.max = w->work_rect.min + size;
    w->parent_work_rect = w->work_rect;
    w->content_region_rect.min = w->pos - w->scroll + pad + fan::vec2(0.0f, w->deco_top);
    w->content_region_rect.max = w->content_region_rect.min + given_or(given, room);

    window_temp_data_t& dc = w->dc;
    dc.indent = pad.x - w->scroll.x;
    dc.group_offset = dc.columns_offset = 0.0f;
    dc.cursor_start_pos = w->pos + pad - w->scroll + fan::vec2(0.0f, w->deco_top);
    dc.cursor_pos = dc.cursor_pos_prev_line = dc.cursor_max_pos = dc.ideal_max_pos = dc.cursor_start_pos;
    dc.curr_line_size = dc.prev_line_size = fan::vec2(0, 0);
    dc.curr_line_text_base_offset = dc.prev_line_text_base_offset = 0.0f;
    dc.is_same_line = dc.is_set_pos = dc.menu_layer = dc.menu_bar_appending = dc.horizontal = dc.has_nav_items = false;
    dc.menu_columns.update(g.style.ItemSpacing.x, activated);
    dc.tree_depth = 0;
    dc.child_windows.resize(0);
    dc.state_storage = &w->state_storage;
    dc.current_columns = NULL;
    dc.item_width = w->item_width_default;
    dc.text_wrap_pos = -1.0f;
    dc.item_width_stack.resize(0);
    dc.text_wrap_pos_stack.resize(0);
  }

  static void set_last_item_to_title(window_t* w) {
    context_t& g = *gui_context;
    const fan::rect_t r = w->dock_is_active ? w->dock_tab_item_rect : w->title_bar_rect();
    set_last_item_data(w->dock_is_active ? w->tab_id : w->move_id, g.current_item_flags,
      is_mouse_hovering_rect(r.min, r.max, false) ? item_status_flags_hovered_rect : 0, r);
  }

  static void update_hidden(window_t* w, window_flags_t flags, window_t* parent) {
    context_t& g = *gui_context;
    if (w->dock_is_active && !w->dock_tab_is_visible) {
      if (w->last_frame_just_focused == g.frame_count) { w->hidden_frames_cannot_skip_items = 1; }
      else { w->hidden_frames_can_skip_items = 1; }
    }
    if ((flags & as_child) && !(flags & window_flags_child_menu)) {
      const fan::rect_t& r = w->outer_rect_clipped;
      if (r.min.x >= r.max.x || r.min.y >= r.max.y) // out of sight
      {
        if (is_fitting(w)) { w->hidden_frames_cannot_skip_items = 1; }
        else { w->hidden_frames_can_skip_items = 1; }
      }
      if (parent && (parent->collapsed || parent->hidden_frames_can_skip_items > 0)) { w->hidden_frames_can_skip_items = 1; }
      if (parent && (parent->collapsed || parent->hidden_frames_cannot_skip_items > 0)) {
        w->hidden_frames_cannot_skip_items = 1;
      }
    }
    if (g.style.Alpha <= 0.0f) { w->hidden_frames_can_skip_items = 1; }
    w->hidden = w->hidden_frames_can_skip_items > 0 || w->hidden_frames_cannot_skip_items > 0;
    w->skip_items = (w->collapsed || w->hidden) && !is_fitting(w) && w->hidden_frames_cannot_skip_items <= 0;
  }

  bool begin(const char* name, bool* p_open, window_flags_t flags) {
    context_t& g = *gui_context;
    style_t& style = g.style;
    auto& next = g.next_window_data;
    window_t* w = find_window_by_name(name);
    const bool made = w == NULL;
    if (made) { w = make_window(name, flags); }
    if ((flags & window_flags_no_inputs) == window_flags_no_inputs) { flags |= window_flags_no_move | window_flags_no_resize; }
    const bool first = w->last_frame_active != g.frame_count;
    bool activated = w->last_frame_active < g.frame_count - 1;
    if (flags & window_flags_popup) {
      const popup_data_t& popup = g.open_popup_stack[g.begin_popup_stack.size];
      activated |= w->popup_id != popup.popup_id || w != popup.window;
    }
    const bool was_appearing = w->appearing;
    if (first) {
      update_focus_order(w, flags);
      w->appearing = activated;
      if (activated) { window_conds(w, cond_appearing, true); }
      w->flags = flags;
      w->child_flags = next.child_flags;
      w->begin_order = g.windows_begun++;
    }
    else { flags = w->flags; }

    if (next.has_dock) { dock_set_window(w, next.dock_id, next.dock_cond); }
    if (first) {
      const bool node_was = w->dock_node_is_visible, tab_was = w->dock_tab_is_visible;
      if (!(flags & (as_child | window_flags_popup | window_flags_tooltip))) {
        dock_begin_window(w, p_open);
        flags = w->flags;
        if (w->dock_is_active) { next.has_constraint = false; }
        if (w->dock_tab_is_visible && !tab_was && node_was && !w->appearing && !was_appearing) // its tab was clicked
        {
          w->appearing = true;
          window_conds(w, cond_appearing, true);
        }
      }
      else { w->dock_is_active = w->dock_node_is_visible = w->dock_tab_is_visible = false; }
      w->last_frame_active = g.frame_count;
    }

    window_t* in_stack = w->dock_is_active && w->dock_node->host_window ? w->dock_node->host_window
                         : g.current_window_stack.empty()               ? NULL
                                                                        : g.current_window_stack.back().window;
    window_t* parent = !first ? w->parent_window : flags & (as_child | window_flags_popup) ? in_stack : NULL;
    context_t::stack_item_t item;
    item.window = w;
    item.parent_item = g.last_item_data;
    item.reenabled =
      (flags & window_flags_tooltip) && (g.current_item_flags & item_flags_disabled); // a tooltip of something disabled is not
    item.DisabledAlpha = style.Alpha;
    g.current_window = w;
    if (flags & window_flags_child_menu) { g.begin_menu_depth++; }
    if (first) {
      set_links(w, flags, parent);
      w->parent_window_in_begin_stack = in_stack;
    }
    if (flags & window_flags_popup) {
      popup_data_t& popup = g.open_popup_stack[g.begin_popup_stack.size];
      popup.window = w;
      g.begin_popup_stack.push_back(popup);
      w->popup_id = popup.popup_id;
    }

    bool pos_set = false, size_x_set = false, size_y_set = false;
    take_next_window_data(w, first, &pos_set, &size_x_set, &size_y_set);
    if (w->appearing) { window_conds(w, cond_appearing, false); }
    if (item.reenabled) {
      style.Alpha = g.disabled_alpha_backup;
      push_item_flag(item_flags_disabled, false);
      g.disabled_stack_size++;
    }
    g.current_window_stack.push_back(item);

    if (first) {
      const bool child_tooltip = (flags & as_child) && (flags & window_flags_tooltip),
                 was_measured = w->hidden_frames_cannot_skip_items > 0;
      w->active = true;
      w->has_close_button = p_open != NULL;
      w->clip_rect = fan::rect_t(-FLT_MAX, -FLT_MAX, FLT_MAX, FLT_MAX);
      w->id_stack.resize(1);
      w->draw_list = w->own_draw_list;
      w->draw_list->_ResetForNewFrame();
      if (flags & window_flags_dock_node_host) // 0: backgrounds, 1: the rest
      {
        w->draw_list->channels_split(2);
        w->draw_list->channels_set_current(1);
      }
      if (!made && strcmp(name, w->name) != 0) // the same ###id with another title
      {
        release(w->name);
        w->name = copy_name(name);
        w->own_draw_list->_OwnerName = w->name;
      }

      measure_content(w);
      if (w->hidden_frames_can_skip_items > 0) { w->hidden_frames_can_skip_items--; }
      if (w->hidden_frames_cannot_skip_items > 0) { w->hidden_frames_cannot_skip_items--; }
      if (made && (!size_x_set || !size_y_set)) { // a frame unseen to find its size
        w->hidden_frames_cannot_skip_items = 1;
      }
      if (activated && (flags & (window_flags_popup | window_flags_tooltip))) {
        w->hidden_frames_cannot_skip_items = 1;
        if (flags & window_flags_always_auto_resize) {
          if (!size_x_set) { w->size.x = w->size_full.x = 0.0f; }
          if (!size_y_set) { w->size.y = w->size_full.y = 0.0f; }
          w->content_size = w->content_size_ideal = fan::vec2(0, 0);
        }
      }
      set_current_window(w);

      const bool plain_child = !w->dock_is_active && (flags & as_child),
                 small_popup = (flags & (window_flags_popup | window_flags_tooltip)) && !(flags & window_flags_modal);
      w->WindowBorderSize = plain_child ? style.ChildBorderSize : small_popup ? style.PopupBorderSize : style.WindowBorderSize;
      w->WindowPadding = style.WindowPadding;
      if (plain_child && !(flags & window_flags_popup) && !(w->child_flags & child_flags_always_use_window_padding) &&
          w->WindowBorderSize == 0.0f) {
        w->WindowPadding = fan::vec2(0.0f, flags & window_flags_menu_bar ? style.WindowPadding.y : 0.0f);
      }
      w->dc.menu_bar_offset =
        fan::vec2(max_of(max_of(w->WindowPadding.x, style.ItemSpacing.x), next.menu_bar_offset.x), next.menu_bar_offset.y);
      const float bar_height = g.font_size + style.FramePadding.y * 2.0f;
      w->title_bar_height = flags & window_flags_no_title_bar ? 0.0f : bar_height;
      w->menu_bar_height = flags & window_flags_menu_bar ? w->dc.menu_bar_offset.y + bar_height : 0.0f;
      bool now_x = made || (size_x_set && w->content_size_explicit.x != 0.0f),
           now_y = made || (size_y_set && w->content_size_explicit.y != 0.0f); // scrollbars by this frame's size

      if (!(flags & (window_flags_no_title_bar | window_flags_no_collapse)) && !w->dock_is_active) {
        const fan::rect_t title = w->title_bar_rect();
        if (g.hovered_window == w && g.hovered_id == 0 && g.hovered_id_previous_frame == 0 && g.active_id == 0 &&
            is_mouse_hovering_rect(title.min, title.max) && is_mouse_double_clicked(0, key_owner_no_owner)) {
          w->want_collapse_toggle = true;
        }
        if (w->want_collapse_toggle) {
          w->collapsed = !w->collapsed;
          now_y |= !w->collapsed;
          mark_ini_settings_dirty();
        }
      }
      else { w->collapsed = false; }
      w->want_collapse_toggle = false;

      const fan::vec2 bars_were = w->scrollbar_sizes;
      w->deco_right = w->deco_bottom = 0.0f;
      w->deco_top = w->title_bar_height + w->menu_bar_height;
      w->scrollbar_sizes = fan::vec2(0, 0);
      const fan::vec2 fit = fit_size(w, w->content_size_ideal);
      const bool always = (flags & window_flags_always_auto_resize) && !w->collapsed;
      if (always || is_fitting(w)) {
        const bool grows = !always && w->auto_fit_only_grows;
        if (!size_x_set && (always || w->auto_fit_frames_x > 0)) {
          w->size_full.x = grows ? max_of(w->size_full.x, fit.x) : fit.x;
          now_x = true;
        }
        if (!size_y_set && (always || w->auto_fit_frames_y > 0)) {
          w->size_full.y = grows ? max_of(w->size_full.y, fit.y) : fit.y;
          now_y = true;
        }
        if (!always && !w->collapsed) { mark_ini_settings_dirty(); }
      }
      w->size_full = constrained(w, w->size_full);
      w->size = w->collapsed && !(flags & as_child) ? w->title_bar_rect().get_size() : w->size_full;

      // where
      if (activated) {
        w->auto_pos_last_direction = dir_none;
        if ((flags & window_flags_popup) && !(flags & window_flags_modal) && !pos_set) {
          w->pos = g.begin_popup_stack.back().open_popup_pos;
        }
      }
      if (flags & as_child) {
        parent->dc.child_windows.push_back(w);
        if (!(flags & window_flags_popup) && !pos_set && !child_tooltip) { w->pos = parent->dc.cursor_pos; }
      }
      if (w->pivot_pos.x != FLT_MAX && w->hidden_frames_cannot_skip_items == 0) {
        set_window_pos(w, w->pivot_pos - w->size * w->pivot);
      }
      else if ((flags & window_flags_child_menu) || ((flags & window_flags_popup) && !pos_set && was_measured) ||
               ((flags & window_flags_tooltip) && !pos_set && !child_tooltip)) {
        w->pos = place_popup(w);
      }
      const fan::rect_t screen = g.main_viewport.get_main_rect(), work = g.main_viewport.get_work_rect();
      const fan::vec2 edge = max_of(style.DisplayWindowPadding, style.DisplaySafeAreaPadding);
      const fan::rect_t visible(work.min + edge, work.max - edge);
      if (!pos_set && !(flags & as_child) && screen.get_width() > 0.0f &&
          screen.get_height() > 0.0f) // a part of it stays on the screen
      {
        fan::vec2 size = w->size;
        if (g.io.ConfigWindowsMoveFromTitleBarOnly && (w->dock_node_as_host || !(flags & window_flags_no_title_bar))) {
          size.y = bar_height;
        }
        w->pos = clamp_of(w->pos, visible.min - size, visible.max);
      }
      w->pos = trunc(w->pos);
      w->WindowRounding = flags & as_child                                                ? style.ChildRounding
                          : (flags & window_flags_popup) && !(flags & window_flags_modal) ? style.PopupRounding
                                                                                          : style.WindowRounding;

      const bool want_focus =
        activated && !(flags & window_flags_no_focus_on_appearing) &&
        ((flags & window_flags_popup) || ((w->dock_is_active || !(flags & as_child)) && !(flags & window_flags_tooltip)));
      const bool borders = w->dock_node_as_host || !w->dock_is_active;
      const int grips = is_plain_child(flags) ? 0 : g.io.ConfigWindowsResizeFromEdges ? 2 : 1;
      std::uint32_t grip_colors[2] = {};
      if (borders && !w->collapsed) {
        const int fitted = resize_by_hand(w, fit, grips, grip_colors, visible);
        now_x |= (fitted & 1) != 0;
        now_y |= (fitted & 2) != 0;
      }

      const fan::rect_t host = is_plain_child(flags) && !child_tooltip ? parent->clip_rect : screen;
      scrollbars_and_rects(w, host, now_x, now_y, made, bars_were);
      w->item_width_default =
        trunc(w->size.x > 0.0f && !(flags & (window_flags_tooltip | window_flags_always_auto_resize)) ? w->size.x * 0.65f
                                                                                                      : g.font_size * 16.0f);
      w->scroll_max = max_of(fan::vec2(0, 0), w->content_size + w->WindowPadding * 2.0f - w->inner_rect.get_size());
      w->scroll = calc_next_scroll(w);
      w->scroll_target = fan::vec2(FLT_MAX, FLT_MAX);
      w->frozen_x = w->frozen_y = 0.0f;

      w->draw_list->push_texture_id(g.font->container_atlas->tex_id);
      push_clip_rect(host.min, host.max, false);
      if (!w->dock_is_active || w->dock_tab_is_visible) {
        // a child's frame goes in its parent's list when nothing is under it: fewer lists to change between
        const vector_t<window_t*>* others = is_plain_child(flags) && !child_tooltip ? &parent->dc.child_windows : NULL;
        window_t* before = others && others->size >= 2 ? (*others)[others->size - 2] : NULL;
        if (others && w->draw_list->cmd_buffer.back().elem_count == 0 && parent->draw_list->shapes.size > 0 &&
            !(before && before->rect().overlaps(w->rect()))) {
          w->draw_list = parent->draw_list;
        }
        window_t* nav = g.nav_window;
        draw_frame(w,
          want_focus || (nav && (w->root_window_for_title_bar_highlight == nav->root_window_for_title_bar_highlight ||
                                  (w->dock_node && w->dock_node == nav->dock_node))),
          borders, grips, grip_colors);
        w->draw_list = w->own_draw_list;
      }

      begin_layout(w, activated);
      if (flags & window_flags_modal) { w->modal_dim_color = style.Colors[col_modal_window_dim_bg].get_gui_color(); }
      if (w->auto_fit_frames_x > 0) { w->auto_fit_frames_x--; }
      if (w->auto_fit_frames_y > 0) { w->auto_fit_frames_y--; }
      clear_next_window();
      if (want_focus) {
        focus_window(w, focus_request_flags_unless_below_modal);
        if (w == g.nav_window) { nav_begin(w); }
      }
      const fan::rect_t title = w->title_bar_rect();
      if (!(flags & window_flags_no_title_bar) && !w->dock_is_active) {
        render_window_title_bar(w,
          fan::rect_t(title.min.x + w->WindowBorderSize, title.min.y, title.max.x - w->WindowBorderSize, title.max.y), name,
          p_open);
      }
      if (flags & window_flags_tooltip) { g.tooltip_previous_window = w; }
      if (g.io.ConfigFlags & config_flags_docking_enable) {
        if (g.moving_window == w && !(w->root_window_dock_tree->flags & window_flags_no_docking)) { dock_drag_window(w); }
        if (g.drag_drop_active && !(flags & window_flags_no_docking) &&
            (!g.moving_window || g.moving_window->root_window_dock_tree != w) && w == w->root_window_dock_tree &&
            !(w->flags & window_flags_dock_node_host)) {
          dock_drop_target(w);
        }
      }
      set_last_item_to_title(w);
      if (g.test_engine_hook_items && !(w->flags & window_flags_no_title_bar)) {
        if (g_test_item_add) { g_test_item_add(g.last_item_data.id, g.last_item_data.rect); }
        g_test_info(g.last_item_data.id, w->name);
      }
    }
    else {
      set_current_window(w);
      clear_next_window();
      set_last_item_to_title(w);
    }

    if (!(flags & window_flags_dock_node_host)) { push_clip_rect(w->inner_clip_rect.min, w->inner_clip_rect.max, true); }
    w->write_accessed = false;
    w->begin_count++;
    if (first) { update_hidden(w, flags, parent); }
    return !w->skip_items;
  }

  void end() {
    context_t& g = *gui_context;
    if (g.current_window_stack.size == 0) { return; }
    window_t* w = g.current_window;
    if (w->dc.current_columns) { columns(1); }
    if (!(w->flags & window_flags_dock_node_host)) { pop_clip_rect(); }
    const context_t::stack_item_t item = g.current_window_stack.back();
    if (item.reenabled) {
      g.disabled_stack_size--;
      pop_item_flag();
      g.style.Alpha = item.DisabledAlpha;
    }
    if (w->dock_node && w->dock_tab_is_visible) {
      if (window_t* host = w->dock_node->host_window) { // the host fits its size to it
        host->dc.cursor_max_pos = w->dc.cursor_max_pos + w->WindowPadding - host->WindowPadding;
      }
    }
    g.last_item_data = item.parent_item;
    if (w->flags & window_flags_child_menu) { g.begin_menu_depth--; }
    if (w->flags & window_flags_popup) { g.begin_popup_stack.pop_back(); }
    g.current_window_stack.pop_back();
    set_current_window(g.current_window_stack.size ? g.current_window_stack.back().window : NULL);
  }

  bool begin_child_ex(const char* name, id_t id, const fan::vec2& size_arg, child_flags_t child, window_flags_t flags) {
    context_t& g = *gui_context;
    window_t* parent = g.current_window;
    if (child & child_flags_auto_resize_x) { child &= ~child_flags_resize_x; }
    if (child & child_flags_auto_resize_y) { child &= ~child_flags_resize_y; }
    flags |= as_child | window_flags_no_title_bar | window_flags_no_docking | (parent->flags & window_flags_no_move);
    if (child & (child_flags_auto_resize_x | child_flags_auto_resize_y | child_flags_always_auto_resize)) {
      flags |= window_flags_always_auto_resize;
    }
    if (!(child & (child_flags_resize_x | child_flags_resize_y))) {
      flags |= window_flags_no_resize | window_flags_no_saved_settings;
    }
    const bool as_frame = (child & child_flags_frame_style) != 0;
    if (as_frame) // looks like a text field
    {
      push_style_color(col_child_bg, g.style.Colors[col_frame_bg]);
      push_style_var(style_var_child_rounding, g.style.FrameRounding);
      push_style_var(style_var_child_border_size, g.style.FrameBorderSize);
      push_style_var(style_var_window_padding, g.style.FramePadding);
      child |= child_flags_borders | child_flags_always_use_window_padding;
      flags |= window_flags_no_move;
    }
    const fan::vec2 room = get_content_region_avail();
    fan::vec2 size = calc_item_size(
      size_arg, child & child_flags_auto_resize_x ? 0.0f : room.x, child & child_flags_auto_resize_y ? 0.0f : room.y);
    auto& next = g.next_window_data;
    if (next.has_size && (next.size_cond & cond_always)) {
      if (next.size.x > 0.0f) {
        size.x = next.size.x;
        child &= ~child_flags_resize_x;
      }
      if (next.size.y > 0.0f) {
        size.y = next.size.y;
        child &= ~child_flags_resize_y;
      }
    }
    set_next_window_size(size);
    next.child_flags |= child;

    const float border = g.style.ChildBorderSize;
    if (!(child & child_flags_borders)) { g.style.ChildBorderSize = 0.0f; }
    static vector_t<char> full;
    full.resize(0);
    if (name) { append_f(&full, "%s/%s_%08X", parent->name, name, id); }
    else { append_f(&full, "%s/%08X", parent->name, id); }
    const bool open = begin(full.data, NULL, flags);
    g.style.ChildBorderSize = border;
    if (as_frame) {
      pop_style_var(3);
      pop_style_color();
    }
    window_t* w = g.current_window;
    w->child_id = id;
    if (w->begin_count == 1) { parent->dc.cursor_pos = w->pos; }
    return open;
  }
  bool begin_child(const char* id, const fan::vec2& size, child_flags_t child, window_flags_t flags) {
    return begin_child_ex(id, get_current_window()->get_id(id), size, child, flags);
  }
  bool begin_child(id_t id, const fan::vec2& size, child_flags_t child, window_flags_t flags) {
    return begin_child_ex(NULL, id, size, child, flags);
  }
  void end_child() {
    context_t& g = *gui_context;
    window_t* w = g.current_window;
    const fan::vec2 size = w->size;
    end();
    if (w->begin_count != 1) { return; }
    window_t* parent = g.current_window;
    const fan::rect_t bb(parent->dc.cursor_pos, parent->dc.cursor_pos + size);
    item_size(size);
    item_add(bb, w->child_id, NULL, item_flags_no_nav);
    if (g.hovered_window == w) { g.last_item_data.status_flags |= item_status_flags_hovered_window; }
  }

  //------------------------------------------------------- asked about the current window

  bool is_window_appearing() { return gui_context->current_window->appearing; }
  draw_list_t* get_window_draw_list() { return get_current_window()->draw_list; }
  fan::vec2 get_window_pos() { return gui_context->current_window->pos; }
  fan::vec2 get_window_size() { return gui_context->current_window->size; }
  float get_window_width() { return gui_context->current_window->size.x; }
  float get_window_height() { return gui_context->current_window->size.y; }
  storage_t* get_state_storage() { return gui_context->current_window->dc.state_storage; }
  void set_window_font_scale(float scale) {
    window_t* w = get_current_window();
    w->font_window_scale = scale;
    set_current_window(w);
  }

  bool is_window_focused(focused_flags_t flags) {
    context_t& g = *gui_context;
    window_t *nav = g.nav_window, *w = g.current_window;
    if (!nav || (flags & focused_flags_any_window)) { return nav != NULL; }
    const bool popups = !(flags & focused_flags_no_popup_hierarchy), docks = (flags & focused_flags_dock_hierarchy) != 0;
    if (flags & focused_flags_root_window) { w = root_for(w, popups, docks); }
    return flags & focused_flags_child_windows ? is_window_child_of(nav, w, popups, docks) : nav == w;
  }

  bool is_window_content_hoverable(window_t* w, hovered_flags_t flags) {
    window_t* nav = gui_context->nav_window ? gui_context->nav_window->root_window_dock_tree
                                            : NULL; // an open popup or dialog blocks what is under it
    if (!nav || !nav->was_active || nav == w->root_window_dock_tree) { return true; }
    if ((nav->flags & window_flags_modal) ||
        ((nav->flags & window_flags_popup) && !(flags & hovered_flags_allow_when_blocked_by_popup))) {
      return is_window_within_begin_stack_of(w->root_window, nav);
    }
    return true;
  }

  bool is_window_hovered(hovered_flags_t flags) {
    context_t& g = *gui_context;
    window_t *hovered = g.hovered_window, *w = g.current_window;
    if (!hovered) { return false; }
    if (!(flags & hovered_flags_any_window)) {
      const bool popups = !(flags & hovered_flags_no_popup_hierarchy), docks = (flags & hovered_flags_dock_hierarchy) != 0;
      if (flags & hovered_flags_root_window) { w = root_for(w, popups, docks); }
      if (!(flags & hovered_flags_child_windows ? is_window_child_of(hovered, w, popups, docks) : hovered == w)) { return false; }
    }
    if (!is_window_content_hoverable(hovered, flags)) { return false; }
    if (!(flags & hovered_flags_allow_when_blocked_by_active_item) && g.active_id != 0 && !g.active_id_allow_overlap &&
        g.active_id != hovered->move_id) {
      return false;
    }
    if (flags & hovered_flags_for_tooltip) { flags |= g.style.HoverFlagsForTooltipMouse; }
    return !(flags & hovered_flags_stationary) || g.hover_window_unlocked_stationary_id == hovered->id;
  }

  //------------------------------------------------------- scrolling

  fan::vec2 calc_next_scroll(window_t* w) {
    fan::vec2 scroll = w->scroll;
    const fan::vec2 deco(w->frozen_x + w->deco_right, w->deco_top + w->frozen_y + w->deco_bottom);
    for (int a = 0; a < 2; a++) {
      if (w->scroll_target[a] < FLT_MAX) {
        const float center = w->scroll_target_center_ratio[a], view = w->size_full[a] - deco[a], snap = w->scroll_target_snap[a];
        float target = w->scroll_target[a];
        if (snap > 0.0f) // near an end it goes all the way
        {
          if (target <= snap) { target = lerp_of(0.0f, target, center); }
          else if (target >= w->scroll_max[a] + view - snap) { target = lerp_of(target, w->scroll_max[a] + view, center); }
        }
        scroll[a] = target - center * view;
      }
      scroll[a] = round(max_of(scroll[a], 0.0f));
      if (!w->collapsed && !w->skip_items) { scroll[a] = min_of(scroll[a], w->scroll_max[a]); }
    }
    return scroll;
  }
  static void scroll_target(window_t* w, int a, float target, float center, float snap = 0.0f) {
    w->scroll_target[a] = target;
    w->scroll_target_center_ratio[a] = center;
    w->scroll_target_snap[a] = snap;
  }
  void set_scroll_x(window_t* w, float x) { scroll_target(w, 0, x, 0.0f); }
  void set_scroll_y(window_t* w, float y) { scroll_target(w, 1, y, 0.0f); }
  void set_scroll_x(float x) { set_scroll_x(gui_context->current_window, x); }
  void set_scroll_y(float y) { set_scroll_y(gui_context->current_window, y); }
  float get_scroll_x() { return gui_context->current_window->scroll.x; }
  float get_scroll_y() { return gui_context->current_window->scroll.y; }
  float get_scroll_max_y() { return gui_context->current_window->scroll_max.y; }
  void set_scroll_from_pos_x(window_t* w, float x, float center) {
    scroll_target(w, 0, trunc_(x - w->frozen_x + w->scroll.x), center);
  }
  void set_scroll_from_pos_y(window_t* w, float y, float center) {
    scroll_target(w, 1, trunc_(y - w->deco_top - w->frozen_y + w->scroll.y), center);
  }
  void set_scroll_here_y(float center) {
    context_t& g = *gui_context;
    window_t* w = g.current_window;
    const float space = max_of(w->WindowPadding.y, g.style.ItemSpacing.y), y = w->dc.cursor_pos_prev_line.y;
    set_scroll_from_pos_y(w, lerp_of(y - space, y + w->dc.prev_line_size.y + space, center) - w->pos.y, center);
    w->scroll_target_snap.y = max_of(0.0f, w->WindowPadding.y - space);
  }

  // 'keep': no further than it must, also in a window that has just come
  static fan::vec2 scroll_to(window_t* w, const fan::rect_t& item, bool keep) {
    const fan::vec2 space = gui_context->style.ItemSpacing;
    fan::rect_t view(w->inner_rect.min - 1, w->inner_rect.max + 1);
    view.min = min_of(view.min + fan::vec2(w->frozen_x, w->frozen_y), view.max);
    for (int a = keep || w->scrollbar_x ? 0 : 1; a < 2; a++) {
      auto to = [&](float at, float center) {
        a == 0 ? set_scroll_from_pos_x(w, at - w->pos.x, center) : set_scroll_from_pos_y(w, at - w->pos.y, center);
      };
      const float low = item.min[a], high = item.max[a];
      const bool has_room = high - low + space[a] * 2.0f <= view.max[a] - view.min[a] ||
                            (a == 0 ? w->auto_fit_frames_x : w->auto_fit_frames_y) > 0 ||
                            (w->flags & window_flags_always_auto_resize);
      if (a == 1 && !keep && w->appearing) {
        if (has_room) { to(trunc((low + high) * 0.5f), 0.5f); }
        else { to(low, 0.0f); }
      }
      else if (low < view.min[a] || (high > view.max[a] && !has_room)) { to(low - space[a], 0.0f); }
      else if (high > view.max[a]) { to(high + space[a], 1.0f); }
    }
    fan::vec2 by = calc_next_scroll(w) - w->scroll;
    if (w->flags & as_child) { by += scroll_to(w->parent_window, fan::rect_t(item.min - by, item.max - by), keep); }
    return by;
  }

  static void lock_wheel(window_t* w, float amount) // stays with the window it began in for a moment
  {
    context_t& g = *gui_context;
    const float most = 0.70f;
    g.wheeling_window_release_timer = w ? min_of(g.wheeling_window_release_timer + std::abs(amount) * most, most) : 0.0f;
    if (g.wheeling_window != w) {
      g.wheeling_window = w;
      g.wheeling_window_ref_mouse_pos = g.io.MousePos;
    }
  }
  static void update_wheel() {
    context_t& g = *gui_context;
    io_t& io = g.io;
    if (g.wheeling_window) {
      g.wheeling_window_release_timer -= io.DeltaTime;
      const bool moved = is_mouse_pos_valid() && (io.MousePos - g.wheeling_window_ref_mouse_pos).length_squared() >
                                                   io.MouseDragThreshold * io.MouseDragThreshold;
      if (moved || g.wheeling_window_release_timer <= 0.0f) { lock_wheel(NULL, 0.0f); }
    }
    auto free_axis = [&](key_t key) { return g.key_owner[key - key_named_key_begin] == key_owner_no_owner; };
    fan::vec2 wheel(free_axis(key_mouse_wheel_x) ? io.MouseWheelH : 0.0f, free_axis(key_mouse_wheel_y) ? io.MouseWheel : 0.0f);
    window_t* over = g.wheeling_window ? g.wheeling_window : g.hovered_window;
    if (!over || over->collapsed || io.KeyCtrl) { return; }
    if (io.KeyShift && !io.ConfigMacOSXBehaviors) { wheel = fan::vec2(wheel.y, 0.0f); }
    const int a = std::abs(wheel.x) > std::abs(wheel.y) ? 0 : 1; // one way at a time
    if (wheel[a] == 0.0f) { return; }
    window_t* w = over;
    if (!g.wheeling_window) { // the first one around it that scrolls
      while ((w->flags & as_child) && !(w->scroll_max[a] != 0.0f && !((w->flags & window_flags_no_scroll_with_mouse) &&
                                                                      !(w->flags & window_flags_no_mouse_inputs)))) {
        w = w->parent_window;
      }
    }
    if ((w->flags & (window_flags_no_scroll_with_mouse | window_flags_no_mouse_inputs)) || w->scroll_max[a] == 0.0f) { return; }
    lock_wheel(w, wheel[a]);
    const float step =
      trunc(min_of((a == 0 ? 2 : 5) * w->calc_font_size(), (w->inner_rect.max[a] - w->inner_rect.min[a]) * 0.67f));
    scroll_target(w, a, w->scroll[a] - wheel[a] * step, 0.0f);
  }

  //------------------------------------------------------- the mouse on windows

  static void find_hovered() {
    context_t& g = *gui_context;
    window_t *hovered = NULL, *under = NULL;
    if (g.moving_window && !(g.moving_window->flags & window_flags_no_mouse_inputs)) { hovered = g.moving_window; }
    const fan::vec2 pad = g.style.TouchExtraPadding,
                    edge = g.io.ConfigWindowsResizeFromEdges
                             ? max_of(pad, fan::vec2(windows_hover_padding, windows_hover_padding))
                             : pad;
    for (int i = g.windows.size - 1; i >= 0 && !(hovered && under); i--) {
      window_t* w = g.windows[i];
      if (!w->was_active || w->hidden || (w->flags & window_flags_no_mouse_inputs)) { continue; }
      const fan::vec2 p = w->flags & (window_flags_no_resize | window_flags_always_auto_resize) ? pad : edge;
      const fan::rect_t& r = w->outer_rect_clipped;
      if (!fan::rect_t(r.min - p, r.max + p).contains(g.io.MousePos)) { continue; }
      if (dock_window_hole(w, g.io.MousePos)) { continue; }
      if (!hovered) { hovered = w; }
      if (!g.moving_window || w->root_window_dock_tree != g.moving_window->root_window_dock_tree) { under = w; }
    }
    g.hovered_window = hovered;
    g.hovered_window_under_moving_window = under;
  }

  static void update_hovered_window() {
    context_t& g = *gui_context;
    io_t& io = g.io;
    find_hovered();
    window_t* modal = get_top_most_popup_modal();
    bool clear = (io.ConfigFlags & config_flags_no_mouse) ||
                 (modal && g.hovered_window && !is_window_within_begin_stack_of(g.hovered_window->root_window, modal));
    const bool popup = g.open_popup_stack.size > 0;
    // a press that began outside the gui stays outside until it ends
    int earliest = -1;
    bool down = false;
    for (int i = 0; i < 5; i++) {
      if (io.MouseClicked[i]) {
        io.MouseDownOwned[i] = g.hovered_window != NULL || popup;
        io.MouseDownOwnedUnlessPopupClose[i] = g.hovered_window != NULL || modal != NULL;
      }
      down |= io.MouseDown[i];
      if ((io.MouseDown[i] || io.MouseReleased[i]) &&
          (earliest == -1 || io.MouseClickedTime[i] < io.MouseClickedTime[earliest])) {
        earliest = i;
      }
    }
    const bool ours = earliest == -1 || io.MouseDownOwned[earliest];
    clear |= !ours && !(g.drag_drop_active && (g.drag_drop_source_flags & drag_drop_flags_source_extern));
    if (clear) { g.hovered_window = g.hovered_window_under_moving_window = NULL; }
    io.WantCaptureMouse = g.want_capture_mouse_next_frame != -1 ? g.want_capture_mouse_next_frame != 0
                                                                : (ours && (g.hovered_window != NULL || down)) || popup;
    io.WantCaptureKeyboard = !(io.ConfigFlags & config_flags_no_keyboard) &&
                             (g.active_id != 0 || modal || (io.NavActive && (io.ConfigFlags & config_flags_nav_enable_keyboard)));
    if (g.want_capture_keyboard_next_frame != -1) { io.WantCaptureKeyboard = g.want_capture_keyboard_next_frame != 0; }
    io.WantTextInput = g.want_text_input_next_frame == 1;
  }

  void start_mouse_moving_window(window_t* w) {
    context_t& g = *gui_context;
    focus_window(w);
    set_active_id(w->move_id, w);
    g.nav_cursor_visible = false;
    g.active_id_click_offset = g.io.MouseClickedPos[0] - w->root_window_dock_tree->pos;
    g.active_id_no_clear_on_focus_loss = g.active_id_uses_arrows = true;
    window_t* shown = w->dock_node_as_host ? w->dock_node_as_host->visible_window : NULL;
    if (!((w->flags | w->root_window_dock_tree->flags | (shown ? shown->flags : 0)) & window_flags_no_move)) {
      g.moving_window = w;
    }
  }

  static void move_window() {
    context_t& g = *gui_context;
    if (g.moving_window) {
      keep_alive_id(g.active_id);
      window_t* w = g.moving_window->root_window_dock_tree;
      if (g.io.MouseDown[0] && is_mouse_pos_valid() && (w->was_active || w->active)) {
        set_window_pos(w, g.io.MousePos - g.active_id_click_offset, cond_always);
        focus_window(g.moving_window);
      }
      else {
        g.moving_window = NULL;
        clear_active_id();
      }
    }
    else if (g.active_id_window && g.active_id_window->move_id == g.active_id) // held, but it cannot move
    {
      keep_alive_id(g.active_id);
      if (!g.io.MouseDown[0]) { clear_active_id(); }
    }
  }

  void windows_new_frame() {
    context_t& g = *gui_context;
    dock_undock_requested();
    update_hovered_window();
    move_window();
    g.dim_bg_ratio = get_top_most_popup_modal() ? min_of(g.dim_bg_ratio + g.io.DeltaTime * 6.0f, 1.0f)
                                                : max_of(g.dim_bg_ratio - g.io.DeltaTime * 10.0f, 0.0f);
    update_wheel();
    if (g.nav_window && !g.nav_window->was_active) { focus_top_most_window_under_one(NULL, NULL); }
  }

  // a click that nothing took: on a window's empty part it moves the window
  static void click_nothing() {
    context_t& g = *gui_context;
    if (g.active_id != 0 || (g.hovered_id != 0 && !g.hovered_id_is_disabled) || (g.nav_window && g.nav_window->appearing)) {
      return;
    }
    if (g.io.MouseClicked[0]) {
      window_t* root = g.hovered_window ? g.hovered_window->root_window : NULL;
      const bool closed =
        root && (root->flags & window_flags_popup) && !is_popup_open(root->popup_id, popup_flags_any_popup_level);
      if (root && !closed) {
        start_mouse_moving_window(g.hovered_window);
        const bool on_title = root->title_bar_rect().contains(g.io.MouseClickedPos[0]);
        if (g.hovered_id_is_disabled || (g.io.ConfigWindowsMoveFromTitleBarOnly &&
                                          (!(root->flags & window_flags_no_title_bar) || root->dock_is_active) && !on_title)) {
          g.moving_window = NULL;
        }
      }
      else if (!root && g.nav_window) { focus_window(NULL, focus_request_flags_unless_below_modal); }
    }
    if (g.io.MouseClicked[1] && g.hovered_id == 0) {
      window_t* modal = get_top_most_popup_modal();
      const bool above = g.hovered_window && (!modal || is_window_above(g.hovered_window, modal));
      close_popups_over_window(above ? g.hovered_window : modal, true);
    }
  }

  static void add_sorted(vector_t<window_t*>* out, window_t* w) {
    out->push_back(w);
    if (!w->active) { return; }
    vector_t<window_t*>& c = w->dc.child_windows;
    auto weight = [](window_t* c) { return (c->flags & window_flags_popup ? 2 : 0) + (c->flags & window_flags_tooltip ? 1 : 0); };
    for (int i = 1; i < c.size; i++) { // popups over the others, else in the order they came
      for (int k = i; k > 0 && weight(c[k - 1]) > weight(c[k]); k--) { std::swap(c[k - 1], c[k]); }
    }
    for (window_t* child : c) {
      if (child->active) { add_sorted(out, child); }
    }
  }
  void windows_end_frame() {
    context_t& g = *gui_context;
    click_nothing();
    static vector_t<window_t*> sorted;
    sorted.resize(0);
    sorted.reserve(g.windows.size);
    for (window_t* w : g.windows) {
      if (!(w->active && (w->flags & as_child))) { add_sorted(&sorted, w); }
    }
    if (sorted.size == g.windows.size) { g.windows.swap(sorted); }
  }

  //------------------------------------------------------- drawing them

  static void add_window(window_t* w) {
    context_t& g = *gui_context;
    if (w->draw_list->_Splitter._Count > 1) { w->draw_list->channels_merge(); }
    add_draw_list_to_draw_data_ex(&g.draw_data, &g.draw_data.cmd_lists, w->draw_list);
    for (window_t* child : w->dc.child_windows) {
      if (is_shown(child)) { add_window(child); }
    }
  }

  // popups, and windows that ask for it (FadeInWindow), come in over 0.12 s. Done on what they drew: whatever is in them
  static void fade_in() {
    context_t& g = *gui_context;
    static const id_t from_id = hash_str("##fade_from"), shown_id = hash_str("##fade_in");
    for (window_t* w : g.windows) {
      if (!w->active) { continue; }
      const int from = w->state_storage.get_int(from_id, 0);
      if (from == 0 && !(g_popup_fade && (w->flags & window_flags_popup))) { continue; }
      float* shown = w->state_storage.get_float_ref(shown_id, 0.0f);
      if (w->appearing) { *shown = 0.0f; }
      if (w->hidden || *shown >= 1.0f) { continue; }
      const float speed = get_animation_speed();
      *shown = speed <= 0.0f ? 1.0f : min_of(*shown + min_of(g.io.DeltaTime, 0.05f) * speed / 0.12f, 1.0f);
      const float alpha = 1.0f - (1.0f - *shown) * (1.0f - *shown);
      for (window_t* c : g.windows) {
        if (is_shown(c) && c->root_window == w) { c->draw_list->fade_shapes(c == w && from > 0 ? from - 1 : 0, alpha); }
      }
    }
  }

  // behind a dialog. A layer of its own in the first window over it
  static void dim_behind(window_t* modal) {
    context_t& g = *gui_context;
    const std::uint32_t col = get_color_u32(modal->modal_dim_color, g.dim_bg_ratio);
    if (!(col & col32_a_mask)) { return; }
    window_t* lowest = modal;
    for (int i = g.windows.find_index(modal); i >= 0; i--) {
      window_t* w = g.windows[i];
      if (w->flags & as_child) { continue; }
      if (!is_window_within_begin_stack_of(w, modal)) { break; }
      if (is_shown(w) && !(w->flags & window_flags_tooltip)) { lowest = w; }
    }
    const fan::rect_t screen = g.main_viewport.get_main_rect();
    draw_list_t* list = lowest->root_window_dock_tree->draw_list;
    list->channels_merge();
    if (list->cmd_buffer.size == 0) { list->add_draw_cmd(); }
    list->push_clip_rect(screen.min - fan::vec2(1, 1), screen.max + fan::vec2(1, 1), false);
    list->add_rect_filled(screen.min, screen.max, col);
    const draw_cmd_t cmd = list->cmd_buffer.back();
    list->cmd_buffer.pop_back();
    list->cmd_buffer.push_front(cmd);
    list->add_draw_cmd();
    list->pop_clip_rect();
  }

  void windows_render() {
    context_t& g = *gui_context;
    fade_in();
    window_t* modal = top_modal(true);
    if (modal && g.dim_bg_ratio > 0.0f) { dim_behind(modal); }
    for (int layer = 0; layer < 2; layer++) { // tooltips over all others
      for (window_t* w : g.windows) {
        if (is_shown(w) && !(w->flags & as_child) && ((w->flags & window_flags_tooltip) != 0) == (layer == 1)) { add_window(w); }
      }
    }
  }

  //------------------------------------------------------- popups

  static fan::vec2 popup_ref_pos() // at the mouse, or at the item the keyboard is on
  {
    context_t& g = *gui_context;
    if (!g.nav_cursor_visible || !g.nav_disable_mouse_hover || !g.nav_window || g.nav_id == 0) {
      const fan::vec2 p = is_mouse_pos_valid(&g.io.MousePos) ? g.io.MousePos : g.mouse_last_valid_pos;
      return fan::vec2(p.x + 1.0f, p.y);
    }
    fan::rect_t r = g.nav_rect;
    r.translate(g.nav_window->pos - g.nav_window->scroll);
    const fan::vec2 pad = g.style.FramePadding,
                    p(r.min.x + min_of(pad.x * 4, r.get_width()), r.max.y - min_of(pad.y, r.get_height()));
    return trunc(clamp_of(p, g.main_viewport.pos, g.main_viewport.pos + g.main_viewport.size));
  }

  fan::rect_t get_popup_allowed_extent_rect(window_t*) {
    context_t& g = *gui_context;
    fan::rect_t r = g.main_viewport.get_main_rect();
    const fan::vec2 pad = g.style.DisplaySafeAreaPadding;
    r.expand(fan::vec2(r.get_width() > pad.x * 2 ? -pad.x : 0.0f, r.get_height() > pad.y * 2 ? -pad.y : 0.0f));
    return r;
  }

  // next to 'avoid', on the first side with room: the last one, then in the policy's order
  fan::vec2 find_best_window_pos_for_popup_ex(const fan::vec2& ref, const fan::vec2& size, dir_t* last, const fan::rect_t& outer,
    const fan::rect_t& avoid, popup_position_policy_t policy) {
    const bool combo = policy == popup_position_policy_combo_box;
    static const dir_t orders[2][4] = {{dir_right, dir_down, dir_up, dir_left}, {dir_down, dir_right, dir_left, dir_up}};
    const fan::vec2 near_ref = clamp_of(ref, outer.min, outer.max - size);
    for (int n = *last != dir_none ? -1 : 0; n < 4; n++) {
      const dir_t dir = n == -1 ? *last : orders[combo][n];
      if (n != -1 && dir == *last) { continue; }
      fan::vec2 pos{};
      if (combo) // under or over it, by its left or right side
      {
        pos.x = dir == dir_down || dir == dir_right ? avoid.min.x : avoid.max.x - size.x;
        pos.y = dir == dir_down || dir == dir_left ? avoid.max.y : avoid.min.y - size.y;
        if (!outer.contains(fan::rect_t(pos, pos + size))) { continue; }
      }
      else {
        const float w = (dir == dir_left ? avoid.min.x : outer.max.x) - (dir == dir_right ? avoid.max.x : outer.min.x);
        const float h = (dir == dir_up ? avoid.min.y : outer.max.y) - (dir == dir_down ? avoid.max.y : outer.min.y);
        const bool aside = dir == dir_left || dir == dir_right;
        if (aside ? w < size.x : h < size.y) { continue; }
        pos.x = max_of(dir == dir_left ? avoid.min.x - size.x : dir == dir_right ? avoid.max.x : near_ref.x, outer.min.x);
        pos.y = max_of(dir == dir_up ? avoid.min.y - size.y : dir == dir_down ? avoid.max.y : near_ref.y, outer.min.y);
      }
      *last = dir;
      return pos;
    }
    *last = dir_none;
    if (policy == popup_position_policy_tooltip) { return ref + fan::vec2(2, 2); }
    return max_of(min_of(ref + size, outer.max) - size, outer.min);
  }

  bool is_popup_open(id_t id, popup_flags_t flags) {
    context_t& g = *gui_context;
    const int level = g.begin_popup_stack.size;
    if (flags & popup_flags_any_popup_id) { return g.open_popup_stack.size > (flags & popup_flags_any_popup_level ? 0 : level); }
    if (!(flags & popup_flags_any_popup_level)) {
      return g.open_popup_stack.size > level && g.open_popup_stack[level].popup_id == id;
    }
    for (popup_data_t& popup : g.open_popup_stack) {
      if (popup.popup_id == id) { return true; }
    }
    return false;
  }
  bool is_popup_open(const char* id, popup_flags_t flags) {
    return is_popup_open(flags & popup_flags_any_popup_id ? 0 : gui_context->current_window->get_id(id), flags);
  }
  void open_popup(const char* id, popup_flags_t flags) { open_popup_ex(gui_context->current_window->get_id(id), flags); }
  void open_popup(id_t id, popup_flags_t flags) { open_popup_ex(id, flags); }

  void open_popup_ex(id_t id, popup_flags_t flags) {
    context_t& g = *gui_context;
    const int level = g.begin_popup_stack.size;
    if ((flags & popup_flags_no_open_over_existing_popup) && is_popup_open((id_t)0, popup_flags_any_popup_id)) { return; }
    popup_data_t popup;
    popup.popup_id = id;
    popup.restore_nav_window = g.nav_window;
    popup.open_frame_count = g.frame_count;
    popup.open_parent_id = g.current_window->id_stack.back();
    popup.open_popup_pos = popup_ref_pos();
    if (g.open_popup_stack.size > level) {
      popup_data_t& open = g.open_popup_stack[level];
      if (open.popup_id == id &&
          (open.open_frame_count == g.frame_count - 1 || (flags & popup_flags_no_reopen))) // told each frame
      {
        open.open_frame_count = g.frame_count;
        return;
      }
      close_popup_to_level(level, true);
    }
    g.open_popup_stack.push_back(popup);
  }
  void close_popup_to_level(int remaining, bool restore_focus) {
    context_t& g = *gui_context;
    const popup_data_t popup = g.open_popup_stack[remaining];
    g.open_popup_stack.resize(remaining);
    if (!restore_focus || !popup.window) { return; }
    window_t* to = popup.window->flags & window_flags_child_menu ? popup.window->parent_window : popup.restore_nav_window;
    if (to && !to->was_active) { focus_top_most_window_under_one(popup.window, NULL); }
    else { focus_window(to, focus_request_flags_restore_focused_child); }
  }
  void close_popups_over_window(window_t* w, bool restore_focus) {
    context_t& g = *gui_context;
    int keep = 0;
    for (; w && keep < g.open_popup_stack.size; keep++) {
      if (!g.open_popup_stack[keep].window) { continue; }
      bool in = false; // in this popup or in one it opened
      for (int i = keep; i < g.open_popup_stack.size && !in; i++) {
        in = g.open_popup_stack[i].window && is_window_within_begin_stack_of(w, g.open_popup_stack[i].window);
      }
      if (!in) { break; }
    }
    if (keep < g.open_popup_stack.size) { close_popup_to_level(keep, restore_focus); }
  }
  void close_current_popup() {
    context_t& g = *gui_context;
    int i = g.begin_popup_stack.size - 1;
    if (i < 0 || i >= g.open_popup_stack.size || g.begin_popup_stack[i].popup_id != g.open_popup_stack[i].popup_id) { return; }
    for (; i > 0; i--) // a chosen menu item closes the menus around it too
    {
      window_t *w = g.open_popup_stack[i].window, *p = g.open_popup_stack[i - 1].window;
      if (!(w && (w->flags & window_flags_child_menu) && p && !(p->flags & window_flags_menu_bar))) { break; }
    }
    close_popup_to_level(i, true);
  }

  static bool begin_popup(id_t id, const char* name, window_flags_t flags) {
    if (!is_popup_open(id, 0)) {
      clear_next_window();
      return false;
    }
    const bool open = begin(name, NULL, flags | window_flags_popup | window_flags_no_docking);
    if (!open) { end_popup(); }
    return open;
  }
  bool begin_popup_ex(id_t id, window_flags_t flags) {
    char name[20];
    format_string(name, arraysize(name), "##Popup_%08x", id);
    return begin_popup(id, name, flags);
  }
  bool begin_popup_menu_ex(id_t id, const char* label, window_flags_t flags) {
    (void)label;
    char name[20];
    format_string(name, arraysize(name), "##Menu_%02d", gui_context->begin_menu_depth);
    return begin_popup(id, name, flags);
  }
  bool begin_popup(const char* id, window_flags_t flags) {
    context_t& g = *gui_context;
    if (g.open_popup_stack.size <= g.begin_popup_stack.size) {
      clear_next_window();
      return false;
    }
    return begin_popup_ex(g.current_window->get_id(id),
      flags | window_flags_always_auto_resize | window_flags_no_title_bar | window_flags_no_saved_settings);
  }
  bool begin_popup_modal(const char* name, bool* p_open, window_flags_t flags) {
    context_t& g = *gui_context;
    if (!is_popup_open(g.current_window->get_id(name), 0)) {
      clear_next_window();
      if (p_open && *p_open) { *p_open = false; }
      return false;
    }
    if (!g.next_window_data.has_pos) {
      set_next_window_pos(g.main_viewport.get_center(), cond_first_use_ever, fan::vec2(0.5f, 0.5f));
    }
    const bool open =
      begin(name, p_open, flags | window_flags_popup | window_flags_modal | window_flags_no_collapse | window_flags_no_docking);
    if (!open || (p_open && !*p_open)) {
      end_popup();
      if (open) { close_popup_to_level(g.begin_popup_stack.size, true); }
      return false;
    }
    return true;
  }
  void end_popup() { end(); }

  static bool is_carried() { return gui_context->drag_drop_within_source || gui_context->drag_drop_within_target; }
  static void replace_tooltip() { // the next takes the place of the one before
    context_t& g = *gui_context;
    window_t* w = g.tooltip_previous_window;
    if (!w || !w->active) { return; }
    w->hidden = w->skip_items = true;
    w->hidden_frames_can_skip_items = 1;
    g.tooltip_count++;
  }
  bool begin_tooltip() {
    context_t& g = *gui_context;
    const bool carried = is_carried();
    if (carried) // beside the mouse, not where there is room
    {
      const bool touch = g.io.MouseSource == mouse_source_touch_screen;
      if (!g.next_window_data.has_pos) {
        set_next_window_pos(g.io.MousePos + (touch ? fan::vec2(0, -20) : fan::vec2(16, 10)) * g.style.MouseCursorScale, 0,
          touch ? fan::vec2(0.5f, 1.0f) : fan::vec2(0, 0));
      }
      set_next_window_bg_alpha(g.style.Colors[col_popup_bg].a * 0.60f);
      replace_tooltip();
    }
    char name[32];
    format_string(name, arraysize(name), carried ? "##Tooltip_DragDrop_%02d" : "##Tooltip_%02d", g.tooltip_count);
    begin(name, NULL,
      window_flags_tooltip | window_flags_no_inputs | window_flags_no_title_bar | window_flags_no_move | window_flags_no_resize |
        window_flags_no_saved_settings | window_flags_always_auto_resize | window_flags_no_docking);
    return true;
  }
  void end_tooltip() { end(); }
  void set_tooltip(const char* fmt, ...) {
    if (!is_carried()) { replace_tooltip(); }
    va_list args;
    va_start(args, fmt);
    begin_tooltip();
    text_v(fmt, args);
    end_tooltip();
    va_end(args);
  }

  //------------------------------------------------------- the keyboard's way from item to item
  // Every item of the focused window and its children is written down as it is made. At the next frame's beginning the keys
  // pick one of them: there is no searching while the items are made

  static window_t* nav_root(window_t* w) {
    while (is_plain_child(w->flags) && w->parent_window) { w = w->parent_window; }
    return w;
  }
  static fan::rect_t relative(window_t* w, const fan::rect_t& r) {
    const fan::vec2 by = w->pos - w->scroll;
    return fan::rect_t(r.min - by, r.max - by);
  }

  void nav_add_item(window_t* window, id_t id, const fan::rect_t& rect, item_flags_t flags) {
    context_t& g = *gui_context;
    if (g.focus_next_window == window && g.focus_next_item >= 0 && (flags & item_flags_inputable) &&
        g.focus_next_item-- == 0) // SetKeyboardFocusHere
    {
      g.focus_next_window = NULL;
      g.nav_next_activate_id = id;
      g.nav_next_activate_is_typing = true;
      set_nav_id(id, window);
    }
    if (g.nav_id == id && g.nav_window == window) { g.nav_rect = relative(window, rect); }
    if (!g.nav_window || (flags & item_flags_disabled) ||
        (window != g.nav_window && nav_root(window) != nav_root(g.nav_window))) {
      return;
    }
    context_t::nav_item_t item;
    item.id = id;
    item.rect = rect;
    item.window = window;
    item.flags = flags;
    item.menu = window->dc.menu_layer;
    g.nav_items.push_back(item);
  }

  void set_nav_id(id_t id, window_t* window) {
    context_t& g = *gui_context;
    set_nav_window(window);
    g.nav_id = id;
    g.nav_in_menu = window->dc.menu_layer;
    if (!g.nav_in_menu) { window->nav_last_id = id; }
    if (g.last_item_data.id == id) { g.nav_rect = relative(window, g.last_item_data.nav_rect); }
    if (g.active_id_source == input_source_keyboard || g.active_id_source == input_source_gamepad) { g.nav_disable_mouse_hover = true; }
    else { g.nav_cursor_visible = false; }
  }
  void set_nav_cursor_visible_after_move() { gui_context->nav_cursor_visible = gui_context->nav_disable_mouse_hover = true; }

  void ask_gamepad_nav() { gui_context->nav_gamepad_asked = true; }

  void set_item_default_focus() {
    context_t& g = *gui_context;
    window_t* w = g.current_window;
    if (!w->appearing || !g.nav_window || nav_root(g.nav_window) != nav_root(w) || !g.nav_init_request) { return; }
    g.nav_init_result_id = g.last_item_data.id;
    if (!w->clip_rect.contains(g.last_item_data.rect)) { scroll_to(w, g.last_item_data.rect, false); }
  }
  void set_keyboard_focus_here(int offset) {
    context_t& g = *gui_context;
    window_t* w = g.current_window;
    if (g.drag_drop_active || g.moving_window) { return; }
    set_nav_window(w);
    if (offset < 0) // the item before
    {
      g.nav_next_activate_id = g.last_item_data.id;
      g.nav_next_activate_is_typing = true;
      set_nav_id(g.last_item_data.id, w);
    }
    else {
      g.focus_next_window = w;
      g.focus_next_item = offset;
    }
  }

  void render_nav_cursor(const fan::rect_t& bb, id_t id, nav_render_cursor_flags_t flags) {
    context_t& g = *gui_context;
    if (id != g.nav_id || !g.nav_cursor_visible ||
        (id == g.last_item_data.id && (g.last_item_data.item_flags & item_flags_no_nav))) {
      return;
    }
    window_t* w = g.current_window;
    const float round = flags & nav_render_cursor_flags_no_rounding ? 0.0f : g.style.FrameRounding, thick = 2.0f;
    fan::rect_t r = bb;
    r.clip_with(w->clip_rect);
    const bool compact = (flags & nav_render_cursor_flags_compact) != 0;
    if (!compact) { r.expand(3.0f + thick * 0.5f); }
    const bool outside = !compact && !w->clip_rect.contains(r);
    if (outside) { w->draw_list->push_clip_rect(r.min, r.max); }
    w->draw_list->add_rect(r.min, r.max, get_color_u32(col_nav_cursor), round, 0, thick);
    if (outside) { w->draw_list->pop_clip_rect(); }
  }

  // how far one is in that direction, FLT_MAX: not there
  static float nav_distance(const fan::rect_t& from, const fan::rect_t& to, dir_t dir, float* tie) {
    auto gap = [](float a0, float a1, float b0, float b1) { return a1 < b0 ? a1 - b0 : b1 < a0 ? a0 - b1 : 0.0f; };
    float dx = gap(to.min.x, to.max.x, from.min.x, from.max.x);
    // by the middle part: rows that only touch are not beside each other
    const float dy = gap(lerp_of(to.min.y, to.max.y, 0.2f), lerp_of(to.min.y, to.max.y, 0.8f),
      lerp_of(from.min.y, from.max.y, 0.2f), lerp_of(from.min.y, from.max.y, 0.8f));
    if (dy != 0.0f && dx != 0.0f) { // up and down first
      dx = dx / 1000.0f + (dx > 0.0f ? 1.0f : -1.0f);
    }
    const fan::vec2 c = (to.min + to.max) - (from.min + from.max);
    const fan::vec2 d = dx != 0.0f || dy != 0.0f ? fan::vec2(dx, dy) : c;
    if (d.x == 0.0f && d.y == 0.0f) { return FLT_MAX; }
    const dir_t is = std::fabs(d.x) > std::fabs(d.y) ? (d.x > 0.0f ? dir_right : dir_left) : d.y > 0.0f ? dir_down : dir_up;
    *tie = std::fabs(c.x) + std::fabs(c.y);
    return is == dir ? std::fabs(dx) + std::fabs(dy) : FLT_MAX;
  }

  static void nav_go(const context_t::nav_item_t& item, bool activate) {
    context_t& g = *gui_context;
    if (g.active_id != 0 && g.active_id != item.id) { clear_active_id(); }
    set_nav_window(item.window);
    g.nav_id = item.id;
    g.nav_in_menu = item.menu;
    g.nav_rect = relative(item.window, item.rect);
    g.nav_just_moved_to_id = item.id;
    if (!item.menu) {
      item.window->nav_last_id = item.id;
      scroll_to(item.window, item.rect, true);
    }
    if (activate && (item.flags & item_flags_inputable)) {
      g.nav_next_activate_id = item.id;
      g.nav_next_activate_is_typing = true;
    }
  }

  static int nav_find(id_t id) {
    vector_t<context_t::nav_item_t>& items = gui_context->nav_items;
    for (int i = 0; i < items.size; i++) {
      if (items[i].id == id) { return i; }
    }
    return -1;
  }

  static void nav_tab(bool keys) {
    context_t& g = *gui_context;
    const int now = nav_find(g.nav_id), n = g.nav_items.size;
    if (n == 0) { return; }
    const bool back = g.io.KeyShift;
    // the first press shows where it is
    const int from = now == -1 ? (back ? n : -1) : now;
    const bool stay = now != -1 && !back && ((keys && !g.nav_cursor_visible && g.active_id == 0) || (!keys && g.active_id == 0));
    for (int k = stay ? 0 : 1; k <= n; k++) {
      const context_t::nav_item_t& item = g.nav_items[((from + (back ? -k : k)) % n + n) % n];
      if (item.menu || (item.flags & item_flags_no_tab_stop) || (!keys && !(item.flags & item_flags_inputable))) { continue; }
      nav_go(item, true);
      if (keys) { set_nav_cursor_visible_after_move(); }
      return;
    }
  }

  struct nav_keys_t {
    dir_t dir = dir_none;
    bool page_up, page_down, home, end;
  };

  static void nav_scroll(window_t* w, const nav_keys_t& keys) {
    const auto [dir, page_up, page_down, home, end] = keys;
    if (dir != dir_none) {
      const int a = dir == dir_left || dir == dir_right ? 0 : 1;
      const float step = round(w->calc_font_size() * 100 * gui_context->io.DeltaTime);
      if (w->scroll_max[a] > 0.0f) {
        scroll_target(w, a, w->scroll[a] + (dir == dir_right || dir == dir_down ? step : -step), 0.0f);
      }
    }
    if (page_up || page_down) { set_scroll_y(w, w->scroll.y + (page_down ? 1 : -1) * w->inner_rect.get_height()); }
    if (home) { set_scroll_y(w, 0.0f); }
    if (end) { set_scroll_y(w, w->scroll_max.y); }
  }

  static void nav_move(const nav_keys_t& keys) {
    const auto [dir, page_up, page_down, home, end] = keys;
    context_t& g = *gui_context;
    window_t* w = g.nav_window;
    int now = nav_find(g.nav_id);
    if (now == -1) // on nothing yet
    {
      g.nav_init_request = g.nav_init_from_move = true;
      g.nav_init_result_id = 0;
      return;
    }
    const fan::rect_t from = g.nav_items[now].rect;
    const bool in_menu = g.nav_items[now].menu;
    int best = -1;
    float best_far = FLT_MAX, best_tie = FLT_MAX;
    const float page = max_of(0.0f, w->inner_rect.get_height() - g.font_size);
    for (int i = 0; i < g.nav_items.size; i++) {
      const context_t::nav_item_t& item = g.nav_items[i];
      if (item.menu != in_menu || item.id == g.nav_id) { continue; }
      float far_away = FLT_MAX, tie = 0.0f;
      if (home || end) { // the first or the last
        far_away = home ? item.rect.min.y : -item.rect.min.y, tie = item.rect.min.x;
      }
      else if (page_up || page_down) {
        const float down = (item.rect.min.y - from.min.y) * (page_down ? 1.0f : -1.0f);
        if (down > 0.0f) { far_away = down <= page ? page - down : page + down, tie = std::fabs(item.rect.min.x - from.min.x); }
      }
      else { far_away = nav_distance(from, item.rect, dir, &tie); }
      if (far_away < best_far || (far_away == best_far && far_away != FLT_MAX && tie < best_tie)) {
        best = i;
        best_far = far_away;
        best_tie = tie;
      }
    }
    if (best == -1 && (w->flags & window_flags_popup) && (dir == dir_up || dir == dir_down)) { // around in a menu
      for (int i = 0; i < g.nav_items.size; i++) {
        const float y = g.nav_items[i].rect.min.y * (dir == dir_up ? -1.0f : 1.0f);
        if (g.nav_items[i].id != g.nav_id && g.nav_items[i].menu == in_menu && y < best_far) {
          best = i;
          best_far = y;
        }
      }
    }
    if (best != -1) { nav_go(g.nav_items[best], false); }
    set_nav_cursor_visible_after_move();
  }

  static void nav_escape() {
    context_t& g = *gui_context;
    window_t* w = g.nav_window;
    if (g.active_id != 0) { clear_active_id(); }
    else if (g.nav_in_menu && w) {
      g.nav_in_menu = false;
      g.nav_id = w->nav_last_id;
    }
    else if (g.open_popup_stack.size > 0 && g.open_popup_stack.back().window &&
             !(g.open_popup_stack.back().window->flags & window_flags_modal)) {
      close_popup_to_level(g.open_popup_stack.size - 1, true);
    }
    else {
      if (w) { w->nav_last_id = 0; }
      g.nav_id = 0;
      g.nav_cursor_visible = false;
    }
  }

  static void nav_menu_key() // Alt alone: to the menu bar and back
  {
    context_t& g = *gui_context;
    static bool alone = false;
    if (is_key_pressed(mod_alt, 0, key_owner_no_owner)) { alone = g.key_mods == mod_alt; }
    if (g.io.InputQueueCharacters.size > 0 || g.key_mods & ~mod_alt || g.io.MouseDown[0] || g.active_id != 0) { alone = false; }
    for (int i = key_left_arrow; i <= key_f24 && alone; i++) {
      if (i != key_left_alt && i != key_right_alt && is_key_down((key_t)i)) { alone = false; }
    }
    if (!alone || !is_key_released(mod_alt)) { return; }
    alone = false;
    if (g.nav_in_menu) {
      nav_escape();
      return;
    }
    for (const context_t::nav_item_t& item : g.nav_items) {
      if (item.menu && !(item.flags & item_flags_no_nav_default_focus)) {
        nav_go(item, false);
        set_nav_cursor_visible_after_move();
        return;
      }
    }
  }

  // the next window by its place on the screen, or the one before
  static void nav_next_window(bool back) {
    context_t& g = *gui_context;
    window_t* now = g.nav_window ? nav_root(g.nav_window) : NULL;
    auto before = [](window_t* a, window_t* b) {
      if (a->pos.y != b->pos.y) { return a->pos.y < b->pos.y; }
      return a->pos.x != b->pos.x ? a->pos.x < b->pos.x : a->id < b->id;
    };
    window_t *next = NULL, *first = NULL;
    for (window_t* w : g.windows_focus_order) {
      if (w == now || !w->was_active || w->hidden || (w->flags & (window_flags_no_nav_focus | window_flags_no_nav_inputs))) { continue; }
      auto sooner = [&](window_t* a, window_t* b) { return !b || (back ? before(b, a) : before(a, b)); };
      if (sooner(w, first)) { first = w; }
      if (now && (back ? before(w, now) : before(now, w)) && sooner(w, next)) { next = w; }
    }
    if (!next) { next = first; }
    if (!next) { return; }
    focus_window(next, focus_request_flags_restore_focused_child | focus_request_flags_unless_below_modal);
    if (g.nav_id == 0) {
      g.nav_init_request = g.nav_init_from_move = true;
      g.nav_init_result_id = 0;
    }
    set_nav_cursor_visible_after_move();
  }

  void nav_new_frame() {
    context_t& g = *gui_context;
    io_t& io = g.io;
    const id_t no_owner = key_owner_no_owner;
    window_t* w = g.nav_window;
    const bool keys = (io.ConfigFlags & config_flags_nav_enable_keyboard) != 0, pads = g.nav_gamepad;
    auto pad_pressed = [&](key_t key, input_flags_t repeat = 0) { return pads && is_key_pressed(key, repeat, no_owner); };
    for (key_t key : {key_gamepad_dpad_left, key_gamepad_dpad_right, key_gamepad_dpad_up, key_gamepad_dpad_down, key_gamepad_face_down}) {
      if (pads && is_key_pressed(key, 0, key_owner_any)) { g.nav_input_source = input_source_gamepad; }
    }
    for (key_t key : {key_left_arrow, key_right_arrow, key_up_arrow, key_down_arrow, key_space, key_enter, key_tab}) {
      if (is_key_pressed(key, 0, key_owner_any)) { g.nav_input_source = input_source_keyboard; }
    }
    // without a mouse: into the first window, L1 and R1 go to the others
    if (g.active_id == 0 && !(w && (w->flags & window_flags_popup))) {
      const bool back = pad_pressed(key_gamepad_l1);
      if (back || pad_pressed(key_gamepad_r1) || (!w && (pad_pressed(key_gamepad_dpad_up) || pad_pressed(key_gamepad_dpad_down) ||
          pad_pressed(key_gamepad_dpad_left) || pad_pressed(key_gamepad_dpad_right)))) {
        nav_next_window(back);
        w = g.nav_window;
      }
    }
    const bool ours = w && !(w->flags & window_flags_no_nav_inputs);
    g.nav_just_moved_to_id = 0;

    // another window may have got the focus after its first items
    int kept = 0;
    window_t* root = w ? nav_root(w) : NULL;
    for (int i = 0; w && i < g.nav_items.size; i++) {
      if (nav_root(g.nav_items[i].window) != root) { continue; }
      if (kept != i) { g.nav_items[kept] = g.nav_items[i]; }
      kept++;
    }
    g.nav_items.resize(kept);

    // a window that has just come
    if (g.nav_init_request && w && g.nav_items.size > 0) {
      int to = g.nav_init_result_id ? nav_find(g.nav_init_result_id) : -1;
      for (int pass = 0; pass < 2 && to == -1; pass++) {
        for (int i = 0; i < g.nav_items.size && to == -1; i++) {
          if (!g.nav_items[i].menu && (pass == 1 || !(g.nav_items[i].flags & item_flags_no_nav_default_focus))) { to = i; }
        }
      }
      if (to != -1) {
        const context_t::nav_item_t& item = g.nav_items[to];
        g.nav_id = item.id;
        g.nav_window = item.window;
        item.window->nav_last_id = item.id;
        g.nav_rect = relative(item.window, item.rect);
        g.nav_just_moved_to_id = item.id;
        if (g.nav_init_from_move) {
          scroll_to(item.window, item.rect, false);
          set_nav_cursor_visible_after_move();
        }
      }
      g.nav_init_request = false;
    }

    if ((g.nav_id != 0 || w) && ((keys && is_key_pressed(key_escape, 0, no_owner)) || pad_pressed(key_gamepad_face_right))) { nav_escape(); }
    if (keys && ours) { nav_menu_key(); }
    w = g.nav_window;

    if (ours && w) {
      if (!io.KeyCtrl && !io.KeyAlt && is_key_pressed(key_tab, input_flags_repeat, no_owner)) { nav_tab(keys); }
      else if ((keys || pads) && !g.active_id_uses_arrows && !g.moving_window) {
        auto pressed = [&](key_t key) { return keys && g.active_id == 0 && is_key_pressed(key, input_flags_repeat, no_owner); };
        nav_keys_t k{dir_none, pressed(key_page_up), pressed(key_page_down), pressed(key_home), pressed(key_end)};
        const key_t arrows[4] = {key_left_arrow, key_right_arrow, key_up_arrow, key_down_arrow};
        const key_t pad_arrows[4] = {key_gamepad_dpad_left, key_gamepad_dpad_right, key_gamepad_dpad_up, key_gamepad_dpad_down};
        const bool nothing = g.nav_items.size == 0; // then they scroll, while they are down
        for (int i = 0; i < 4; i++) {
          if ((keys && is_key_pressed(arrows[i], input_flags_repeat, no_owner)) || pad_pressed(pad_arrows[i], input_flags_repeat)) { k.dir = (dir_t)i; }
        }
        for (int i = 0; i < 4 && nothing; i++) {
          if ((keys && is_key_down(arrows[i], no_owner)) || (pads && is_key_down(pad_arrows[i], no_owner))) { k.dir = (dir_t)i; }
        }
        if (nothing) { nav_scroll(w, k); }
        else if (k.dir != dir_none || k.page_up || k.page_down || k.home || k.end) { nav_move(k); }
      }
    }

    // the right stick scrolls what the focus is in, or what that is in
    if (pads && w && (is_key_down(key_gamepad_r_stick_up) || is_key_down(key_gamepad_r_stick_down))) {
      window_t* scrolled = w;
      while (scrolled->scroll_max.y <= 0.0f && is_plain_child(scrolled->flags) && scrolled->parent_window) { scrolled = scrolled->parent_window; }
      nav_scroll(scrolled, {is_key_down(key_gamepad_r_stick_up) ? dir_up : dir_down, false, false, false, false});
    }

    // pressing it
    g.nav_activate_id = g.nav_activate_down_id = g.nav_activate_pressed_id = 0;
    g.nav_activate_is_typing = false;
    if ((keys || pads) && ours && g.nav_id != 0 && g.nav_cursor_visible) {
      const bool space_down = (keys && is_key_down(key_space, no_owner)) || (pads && is_key_down(key_gamepad_face_down, no_owner)),
                 space = (keys && is_key_pressed(key_space, 0, no_owner)) || pad_pressed(key_gamepad_face_down);
      const bool enter_down = keys && (is_key_down(key_enter, no_owner) || is_key_down(key_keypad_enter, no_owner)),
                 enter = keys && (is_key_pressed(key_enter, 0, no_owner) || is_key_pressed(key_keypad_enter, 0, no_owner));
      const bool free_or_same = g.active_id == 0 || g.active_id == g.nav_id;
      if (g.active_id == 0 && space) { g.nav_activate_id = g.nav_id; }
      if (free_or_same && enter) {
        g.nav_activate_id = g.nav_id;
        g.nav_activate_is_typing = true;
      }
      if (free_or_same && (space_down || enter_down)) { g.nav_activate_down_id = g.nav_id; }
      if (free_or_same && (space || enter)) { g.nav_activate_pressed_id = g.nav_id; }
    }
    if (g.nav_next_activate_id != 0) {
      g.nav_activate_id = g.nav_activate_down_id = g.nav_activate_pressed_id = g.nav_next_activate_id;
      g.nav_activate_is_typing = g.nav_next_activate_is_typing;
      g.nav_next_activate_id = 0;
      g.nav_next_activate_is_typing = false;
    }
    g.nav_items.resize(0);
    io.NavActive = keys && g.nav_window && !(g.nav_window->flags & window_flags_no_nav_inputs);
    io.NavVisible = (io.NavActive && g.nav_id != 0 && g.nav_cursor_visible);
  }
}
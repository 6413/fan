// Tab bars: the ones of a window and the ones of docked windows

module;

#include <string.h>

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  // what the layout keeps besides the shared part. Every bar is made here
  struct own_tab_bar_t : tab_bar_t {
    float scroll_speed = 0.0f, scroll_jump = 0.0f; // jump: how far away the wanted tab was
    float scroll_min_x = 0.0f, scroll_max_x = 0.0f; // the middle tabs are cut here
    float spacing_y = 0.0f;
    int tabs_active = 0;
  };
  static own_tab_bar_t* own(tab_bar_t* bar) { return (own_tab_bar_t*)bar; }

  // leading tabs, middle ones, trailing ones
  struct tab_section_t {
    int count = 0;
    float width = 0.0f, spacing = 0.0f;
    float total() const { return width + spacing; }
  };
  struct tab_shrink_t {
    int index;
    float width, first;
  };

  static int section_of(const tab_item_t& tab) {
    return (tab.flags & tab_item_flags_leading) ? 0 : (tab.flags & tab_item_flags_trailing) ? 2 : 1;
  }
  static bool is_middle(const tab_item_t& tab) { return (tab.flags & tab_item_flags_section_mask) == 0; }
  static bool is_button(const tab_item_t& tab) { return (tab.flags & tab_item_flags_button) != 0; }

  // also used by gui_dock.cpp
  tab_bar_t* tab_bar_create() { return new_<own_tab_bar_t>(); }

  tab_item_t* tab_bar_find_tab_by_id(tab_bar_t* bar, id_t id) {
    if (id != 0) {
      for (tab_item_t& tab : bar->tabs) {
        if (tab.id == id) { return &tab; }
      }
    }
    return NULL;
  }

  const char* tab_bar_get_tab_name(tab_bar_t* bar, tab_item_t* tab) {
    if (tab->window) { return tab->window->name; }
    return tab->name_offset == -1 ? "N/A" : bar->tabs_names.data + tab->name_offset;
  }

  void tab_bar_add_tab(tab_bar_t* bar, tab_item_flags_t flags, window_t* window) {
    tab_item_t tab;
    tab.id = window->tab_id;
    tab.flags = flags | (window->has_close_button ? 0 : tab_item_flags_no_close_button);
    tab.last_frame_visible = bar->curr_frame_visible != -1 ? bar->curr_frame_visible : gui_context->frame_count - 1;
    tab.window = window;
    bar->tabs.push_back(tab);
  }

  static void forget_tab(tab_bar_t* bar, id_t id) {
    if (bar->visible_tab_id == id) { bar->visible_tab_id = 0; }
    if (bar->selected_tab_id == id) { bar->selected_tab_id = 0; }
    if (bar->next_selected_tab_id == id) { bar->next_selected_tab_id = 0; }
  }

  void tab_bar_remove_tab(tab_bar_t* bar, id_t id) {
    if (tab_item_t* tab = tab_bar_find_tab_by_id(bar, id)) { bar->tabs.erase(tab); }
    forget_tab(bar, id);
  }

  void tab_bar_close_tab(tab_bar_t* bar, tab_item_t* tab) {
    if (is_button(*tab)) { return; }
    if (tab->flags & (tab_item_flags_unsaved_document | tab_item_flags_no_assumed_closure)) {
      // the program asks first: show what it asks about
      if (bar->visible_tab_id != tab->id) { bar->next_selected_tab_id = tab->id; }
      return;
    }
    // gone at once, not a frame later
    tab->want_close = true;
    if (bar->visible_tab_id == tab->id) {
      tab->last_frame_visible = -1;
      bar->selected_tab_id = bar->next_selected_tab_id = 0;
    }
  }

  fan::vec2 tab_item_calc_size(const char* label, bool has_close_button_or_mark) {
    context_t& g = *gui_context;
    const fan::vec2 text = calc_text_size(label, NULL, true), pad = g.style.FramePadding;
    const float extra = has_close_button_or_mark ? g.style.ItemInnerSpacing.x + g.font_size : 1.0f;
    return fan::vec2(min_of(text.x + pad.x + pad.x + extra, g.font_size * 20.0f), text.y + pad.y * 2.0f);
  }

  //------------------------------------------------------- moving tabs

  void tab_bar_queue_reorder_from_mouse_pos(tab_bar_t* bar, tab_item_t* tab, fan::vec2 mouse) {
    if (!(bar->flags & tab_bar_flags_reorderable)) { return; }
    const float gap = gui_context->style.ItemInnerSpacing.x;
    const float x = bar->bar_rect.min.x - (is_middle(*tab) ? bar->scroll_target : 0.0f);
    const int dir = x + tab->offset > mouse.x ? -1 : 1;
    const int from = bar->tabs.index_from_ptr(tab);
    int to = from;
    // the furthest tab on that side the mouse has gone past
    for (int i = from; i >= 0 && i < bar->tabs.size; i += dir) {
      const tab_item_t& over = bar->tabs[i];
      if ((over.flags & tab_item_flags_no_reorder) || section_of(over) != section_of(*tab)) { break; }
      to = i;
      if (dir < 0 ? mouse.x > x + over.offset - gap : mouse.x < x + over.offset + over.width + gap) { break; }
    }
    if (to != from) {
      bar->reorder_request_tab_id = tab->id;
      bar->reorder_offset = to - from;
    }
  }

  static bool move_requested_tab(tab_bar_t* bar) {
    tab_item_t* tab = tab_bar_find_tab_by_id(bar, bar->reorder_request_tab_id);
    if (tab == NULL || (tab->flags & tab_item_flags_no_reorder)) { return false; }
    const int from = bar->tabs.index_from_ptr(tab), to = from + bar->reorder_offset;
    if (to < 0 || to >= bar->tabs.size) { return false; }
    const tab_item_t& other = bar->tabs[to];
    if ((other.flags & tab_item_flags_no_reorder) || section_of(other) != section_of(*tab)) { return false; }
    tab_item_t* t = bar->tabs.data;
    if (to > from) { std::rotate(t + from, t + from + 1, t + to + 1); }
    else { std::rotate(t + to, t + from, t + from + 1); }
    if (bar->flags & tab_bar_flags_save_settings) { mark_ini_settings_dirty(); }
    return true;
  }

  //------------------------------------------------------- layout

  // takes from the widest ones first, until they are as wide as the next
  static void shrink_tabs(tab_shrink_t* items, int count, float excess) {
    if (count == 1) {
      items[0].width = max_of(items[0].width - excess, 1.0f);
      return;
    }
    std::sort(items, items + count,
      [](const tab_shrink_t& a, const tab_shrink_t& b) { return a.width != b.width ? a.width > b.width : a.index > b.index; });
    int same = 1;
    while (excess > 0.0f && same < count) {
      while (same < count && items[0].width <= items[same].width) { same++; }
      const float most = same < count ? items[0].width - items[same].width : items[0].width - 1.0f;
      if (most <= 0.0f) { break; }
      const float each = min_of(excess / same, most);
      for (int i = 0; i < same; i++) { items[i].width -= each; }
      excess -= each * same;
    }
    // whole pixels, what is left over goes to the first ones
    float rest = 0.0f;
    for (int i = 0; i < count; i++) {
      const float whole = trunc(items[i].width);
      rest += items[i].width - whole;
      items[i].width = whole;
    }
    while (rest > 0.0f) {
      const float before = rest;
      for (int i = 0; i < count && rest > 0.0f; i++) {
        const float add = min_of(items[i].first - items[i].width, 1.0f);
        items[i].width += add;
        rest -= add;
      }
      if (rest == before) { break; }
    }
  }

  static float clamp_scroll(tab_bar_t* bar, float x) {
    return max_of(min_of(x, bar->width_all_tabs - bar->bar_rect.get_width()), 0.0f);
  }

  static void push_dim_buttons() {
    fan::color col = gui_context->style.Colors[col_text];
    col.a *= 0.5f;
    push_style_color(col_text, col);
    push_style_color(col_button, fan::color(0, 0, 0, 0));
  }

  // < > at the end of a bar that is too short. Gives the tab to go to
  static tab_item_t* scroll_buttons(tab_bar_t* bar) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    const fan::vec2 size(g.font_size - 2.0f, g.font_size + g.style.FramePadding.y * 2.0f), old_pos = window->dc.cursor_pos;
    const float old_delay = g.io.KeyRepeatDelay, old_rate = g.io.KeyRepeatRate;
    int dir = 0;
    push_dim_buttons();
    push_item_flag(item_flags_button_repeat, true);
    g.io.KeyRepeatDelay = 0.250f;
    g.io.KeyRepeatRate = 0.200f;
    const float x = max_of(bar->bar_rect.min.x, bar->bar_rect.max.x - size.x * 2.0f);
    window->dc.cursor_pos = fan::vec2(x, bar->bar_rect.min.y);
    if (arrow_button_ex("##<", dir_left, size, button_flags_pressed_on_click)) { dir = -1; }
    window->dc.cursor_pos = fan::vec2(x + size.x, bar->bar_rect.min.y);
    if (arrow_button_ex("##>", dir_right, size, button_flags_pressed_on_click)) { dir = 1; }
    g.io.KeyRepeatDelay = old_delay;
    g.io.KeyRepeatRate = old_rate;
    pop_item_flag();
    pop_style_color(2);
    window->dc.cursor_pos = old_pos;
    bar->bar_rect.max.x -= size.x * 2.0f + 1.0f;

    tab_item_t* selected = dir ? tab_bar_find_tab_by_id(bar, bar->selected_tab_id) : NULL;
    if (selected == NULL) { return NULL; }
    // the next one that is not a button, else the last button before the end
    int at = bar->tabs.index_from_ptr(selected);
    while (at + dir >= 0 && at + dir < bar->tabs.size) {
      at += dir;
      if (!is_button(bar->tabs[at])) { break; }
    }
    return &bar->tabs[at];
  }

  // a list of all tabs before the first one
  static tab_item_t* tab_list_button(tab_bar_t* bar) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    const fan::vec2 old_pos = window->dc.cursor_pos;
    window->dc.cursor_pos = fan::vec2(bar->bar_rect.min.x - g.style.FramePadding.y, bar->bar_rect.min.y);
    bar->bar_rect.min.x += g.font_size + g.style.FramePadding.y;
    push_dim_buttons();
    const bool open = begin_combo("##v", NULL, combo_flags_no_preview | combo_flags_height_largest);
    pop_style_color(2);
    tab_item_t* picked = NULL;
    if (open) {
      for (tab_item_t& tab : bar->tabs) {
        if (!is_button(tab) && selectable(tab_bar_get_tab_name(bar, &tab), bar->selected_tab_id == tab.id)) { picked = &tab; }
      }
      end_combo();
    }
    window->dc.cursor_pos = old_pos;
    return picked;
  }

  static void scroll_to_tab(tab_bar_t* bar, id_t id, const tab_section_t* s) {
    tab_item_t* tab = tab_bar_find_tab_by_id(bar, id);
    if (tab == NULL || !is_middle(*tab)) { return; }
    // a bit of the next one shows too
    const float margin = gui_context->font_size;
    const int order = bar->tabs.index_from_ptr(tab);
    const float x1 = tab->offset - s[0].width + (order > s[0].count - 1 ? -margin : 0.0f);
    const float x2 = tab->offset - s[0].width + tab->width + (order + 1 < bar->tabs.size - s[2].count ? margin : 1.0f);
    own(bar)->scroll_jump = 0.0f;
    if (bar->scroll_target > x1 || x2 - x1 >= bar->room) {
      own(bar)->scroll_jump = max_of(bar->scroll_anim - x2, 0.0f);
      bar->scroll_target = x1;
    }
    else if (bar->scroll_target < x2 - bar->room) {
      own(bar)->scroll_jump = max_of(x1 - bar->room - bar->scroll_anim, 0.0f);
      bar->scroll_target = x2 - bar->room;
    }
  }

  // once a frame, before the first tab
  static void tab_bar_layout(tab_bar_t* bar) {
    context_t& g = *gui_context;
    const float gap = g.style.ItemInnerSpacing.x;
    bar->want_layout = false;

    // drop the ones that were not there last frame, leading ones first and trailing ones last
    tab_section_t s[3];
    int kept = 0;
    bool sorted = true;
    for (int i = 0; i < bar->tabs.size; i++) {
      if (bar->tabs[i].last_frame_visible < bar->prev_frame_visible || bar->tabs[i].want_close) {
        forget_tab(bar, bar->tabs[i].id);
        continue;
      }
      if (kept != i) { bar->tabs[kept] = bar->tabs[i]; }
      const int section = section_of(bar->tabs[kept]);
      if (kept > 0 && section < section_of(bar->tabs[kept - 1])) { sorted = false; }
      s[section].count++;
      kept++;
    }
    bar->tabs.resize(kept);
    if (!sorted) {
      std::stable_sort(bar->tabs.begin(), bar->tabs.end(),
        [](const tab_item_t& a, const tab_item_t& b) { return section_of(a) < section_of(b); });
    }
    s[0].spacing = s[0].count > 0 && s[1].count + s[2].count > 0 ? gap : 0.0f;
    s[1].spacing = s[1].count > 0 && s[2].count > 0 ? gap : 0.0f;

    // what was asked for since
    id_t scroll_to = 0;
    if (bar->next_selected_tab_id) {
      scroll_to = bar->selected_tab_id = bar->next_selected_tab_id;
      bar->next_selected_tab_id = 0;
    }
    if (bar->reorder_request_tab_id) {
      if (move_requested_tab(bar) && bar->reorder_request_tab_id == bar->selected_tab_id) {
        scroll_to = bar->reorder_request_tab_id;
      }
      bar->reorder_request_tab_id = 0;
    }
    if (bar->flags & tab_bar_flags_tab_list_popup_button) {
      if (tab_item_t* tab = tab_list_button(bar)) { scroll_to = bar->selected_tab_id = tab->id; }
    }

    // the width each wants. The middle ones are last in the list, they shrink apart from the others
    static vector_t<tab_shrink_t> shrink;
    shrink.resize(bar->tabs.size);
    int shrink_at[3] = {0, s[0].count + s[2].count, s[0].count};
    tab_item_t* recent = NULL;
    bool found_selected = false;
    int last_section = -1;
    for (int i = 0; i < bar->tabs.size; i++) {
      tab_item_t& tab = bar->tabs[i];
      if (!is_button(tab) && (recent == NULL || recent->last_frame_selected < tab.last_frame_selected)) { recent = &tab; }
      found_selected |= tab.id == bar->selected_tab_id;
      if (scroll_to == 0 && g.nav_just_moved_to_id == tab.id) { scroll_to = tab.id; }
      const bool button_or_mark = !(tab.flags & tab_item_flags_no_close_button) || (tab.flags & tab_item_flags_unsaved_document);
      tab.content_width =
        tab.requested_width >= 0.0f ? tab.requested_width : tab_item_calc_size(tab_bar_get_tab_name(bar, &tab), button_or_mark).x;
      tab.width = max_of(tab.content_width, 1.0f);
      const int section = section_of(tab);
      s[section].width += tab.content_width + (section == last_section ? gap : 0.0f);
      last_section = section;
      shrink[shrink_at[section]++] = {i, tab.content_width, tab.content_width};
    }
    bar->width_all_tabs_ideal = s[0].total() + s[1].total() + s[2].total();

    if (bar->width_all_tabs_ideal > bar->bar_rect.get_width() && bar->tabs.size > 1 &&
        !(bar->flags & tab_bar_flags_no_tab_list_scrolling_buttons) && (bar->flags & tab_bar_flags_fitting_policy_scroll)) {
      if (tab_item_t* tab = scroll_buttons(bar)) {
        scroll_to = tab->id;
        if (!is_button(*tab)) { bar->selected_tab_id = scroll_to; }
      }
    }

    // too wide: the middle ones give in, or the others once there is no room for the middle at all
    const float width = bar->bar_rect.get_width(), sides = s[0].total() + s[2].total();
    const bool middle_fits = sides < width;
    const float excess = middle_fits ? max_of(s[1].total() - (width - s[0].total() - s[2].total()), 0.0f) : sides - width;
    if (excess >= 1.0f && ((bar->flags & tab_bar_flags_fitting_policy_resize_down) || !middle_fits)) {
      const int first = middle_fits ? s[0].count + s[2].count : 0, count = middle_fits ? s[1].count : s[0].count + s[2].count;
      shrink_tabs(shrink.data + first, count, excess);
      for (int i = first; i < first + count; i++) {
        tab_item_t& tab = bar->tabs[shrink[i].index];
        const float w = max_of(1.0f, trunc_(shrink[i].width));
        s[section_of(tab)].width -= tab.width - w;
        tab.width = w;
      }
    }

    // places
    float x = 0.0f;
    int at = 0;
    bar->width_all_tabs = 0.0f;
    for (int section = 0; section < 3; section++) {
      if (section == 2) { x = min_of(max_of(0.0f, bar->bar_rect.get_width() - s[2].width), x); }
      for (int i = 0; i < s[section].count; i++) {
        tab_item_t& tab = bar->tabs[at++];
        tab.offset = x;
        tab.name_offset = -1;
        x += tab.width + (i < s[section].count - 1 ? gap : 0.0f);
      }
      bar->width_all_tabs += max_of(s[section].total(), 0.0f);
      x += s[section].spacing;
    }
    bar->tabs_names.resize(0);
    bar->room = bar->bar_rect.get_width() - s[0].width - s[2].width - s[1].spacing;

    // a closed one gives way to the one selected before it
    if (!found_selected) { bar->selected_tab_id = 0; }
    if (bar->selected_tab_id == 0 && bar->next_selected_tab_id == 0 && recent) { scroll_to = bar->selected_tab_id = recent->id; }
    bar->visible_tab_id = bar->selected_tab_id;
    bar->visible_tab_was_submitted = false;

    own_tab_bar_t* own = core::own(bar);
    if (scroll_to) { scroll_to_tab(bar, scroll_to, s); }
    else if ((bar->flags & tab_bar_flags_fitting_policy_scroll) &&
             is_mouse_hovering_rect(bar->bar_rect.min, bar->bar_rect.max, true) &&
             is_window_content_hoverable(g.current_window)) {
      // the wheel sideways, or with shift. The window below does not get it
      const key_t key = g.io.KeyShift ? key_mouse_wheel_y : key_mouse_wheel_x;
      const float wheel = g.io.KeyShift ? g.io.MouseWheel : g.io.MouseWheelH;
      const id_t owner = g.key_owner[key - key_named_key_begin];
      if (wheel != 0.0f && (owner == bar->id || owner == key_owner_no_owner)) {
        own->scroll_jump = 0.0f;
        bar->scroll_target = clamp_scroll(bar, bar->scroll_target - wheel * bar->room / 3.0f);
      }
      set_key_owner(key, bar->id);
    }
    bar->scroll_anim = clamp_scroll(bar, bar->scroll_anim);
    bar->scroll_target = clamp_scroll(bar, bar->scroll_target);
    if (bar->scroll_anim != bar->scroll_target) {
      const float left = bar->scroll_target - bar->scroll_anim;
      own->scroll_speed = max_of(max_of(own->scroll_speed, 70.0f * g.font_size), std::fabs(left) / 0.3f);
      const float step = g.io.DeltaTime * own->scroll_speed;
      if (bar->prev_frame_visible + 1 < g.frame_count || own->scroll_jump > 10.0f * g.font_size || std::fabs(left) <= step) {
        bar->scroll_anim = bar->scroll_target;
      }
      else { bar->scroll_anim += left < 0.0f ? -step : step; }
    }
    else { own->scroll_speed = 0.0f; }
    own->scroll_min_x = bar->bar_rect.min.x + s[0].total();
    own->scroll_max_x = bar->bar_rect.max.x - s[2].width - s[1].spacing;

    window_t* window = g.current_window;
    window->dc.cursor_pos = bar->bar_rect.min;
    item_size(fan::vec2(bar->width_all_tabs, bar->bar_rect.get_height()), bar->FramePadding.y);
    window->dc.ideal_max_pos.x = max_of(window->dc.ideal_max_pos.x, bar->bar_rect.min.x + bar->width_all_tabs_ideal);
  }

  //------------------------------------------------------- the bar

  bool begin_tab_bar(const char* str_id, tab_bar_flags_t flags) {
    context_t& g = *gui_context;
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    const id_t id = window->get_id(str_id);
    tab_bar_t* bar = NULL;
    for (tab_bar_t* b : g.tab_bars) {
      if (b->id == id) { bar = b; }
    }
    if (bar == NULL) {
      bar = tab_bar_create();
      bar->id = id;
      g.tab_bars.push_back(bar);
    }
    // the line goes half way into the window's padding, by last frame's place
    const float out = trunc_(window->WindowPadding.x * 0.5f);
    bar->separator_min_x = bar->bar_rect.min.x - out;
    bar->separator_max_x = bar->bar_rect.max.x + out;
    const fan::vec2 pos = window->dc.cursor_pos;
    return begin_tab_bar_ex(bar,
      fan::rect_t(pos.x, pos.y, window->work_rect.max.x, pos.y + g.font_size + g.style.FramePadding.y * 2),
      flags | tab_bar_flags_is_focused);
  }

  bool begin_tab_bar_ex(tab_bar_t* bar, const fan::rect_t& bb, tab_bar_flags_t flags) {
    context_t& g = *gui_context;
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    own_tab_bar_t* own = core::own(bar);
    const bool of_dock = (flags & tab_bar_flags_dock_node) != 0;
    if (!of_dock) { push_override_id(bar->id); }
    g.tab_bar_stack.push_back(bar);
    g.current_tab_bar = bar;
    bar->window = window;
    bar->backup_cursor_pos = window->dc.cursor_pos;

    // the same bar again in one frame: more tabs for it
    if (bar->curr_frame_visible == g.frame_count) {
      window->dc.cursor_pos = fan::vec2(bar->bar_rect.min.x, bar->bar_rect.max.y + own->spacing_y);
      bar->begin_count++;
      return true;
    }

    // tabs keep the program's order unless the user moves them
    const tab_bar_flags_t reorder = flags & tab_bar_flags_reorderable;
    if (!of_dock && (reorder != (bar->flags & tab_bar_flags_reorderable) || (bar->tabs_added_new && !reorder))) {
      std::stable_sort(bar->tabs.begin(), bar->tabs.end(),
        [](const tab_item_t& a, const tab_item_t& b) { return a.begin_order < b.begin_order; });
    }
    bar->tabs_added_new = false;
    if (!(flags & tab_bar_flags_fitting_policy_mask)) { flags |= tab_bar_flags_fitting_policy_default_e; }
    bar->flags = flags;
    bar->bar_rect = bb;
    bar->want_layout = true;
    bar->prev_frame_visible = bar->curr_frame_visible;
    bar->curr_frame_visible = g.frame_count;
    bar->prev_contents_height = bar->curr_contents_height;
    bar->curr_contents_height = 0.0f;
    bar->FramePadding = g.style.FramePadding;
    bar->last_tab_item_idx = -1;
    bar->begin_count = 1;
    own->spacing_y = g.style.ItemSpacing.y;
    own->tabs_active = 0;
    window->dc.cursor_pos = fan::vec2(bb.min.x, bb.max.y + own->spacing_y);
    if (g.style.TabBarBorderSize > 0.0f) {
      window->draw_list->add_rect_filled(fan::vec2(bar->separator_min_x, bb.max.y - g.style.TabBarBorderSize),
        fan::vec2(bar->separator_max_x, bb.max.y),
        get_color_u32((flags & tab_bar_flags_is_focused) ? col_tab_selected : col_tab_dimmed_selected));
    }
    return true;
  }

  void end_tab_bar() {
    context_t& g = *gui_context;
    window_t* window = get_current_window();
    tab_bar_t* bar = g.current_tab_bar;
    if (window->skip_items || bar == NULL) { return; }
    if (bar->want_layout) { tab_bar_layout(bar); }

    // a tab that was not drawn this frame keeps the height of the last one, nothing jumps
    if (bar->visible_tab_was_submitted || bar->visible_tab_id == 0 || bar->prev_frame_visible + 1 < g.frame_count) {
      bar->curr_contents_height = max_of(window->dc.cursor_pos.y - bar->bar_rect.max.y, bar->curr_contents_height);
      window->dc.cursor_pos.y = bar->bar_rect.max.y + bar->curr_contents_height;
    }
    else { window->dc.cursor_pos.y = bar->bar_rect.max.y + bar->prev_contents_height; }
    if (bar->begin_count > 1) { window->dc.cursor_pos = bar->backup_cursor_pos; }
    bar->last_tab_item_idx = -1;
    if (!(bar->flags & tab_bar_flags_dock_node)) { pop_id(); }
    g.tab_bar_stack.pop_back();
    g.current_tab_bar = g.tab_bar_stack.empty() ? NULL : g.tab_bar_stack.back();
  }

  //------------------------------------------------------- a tab

  void tab_item_background(draw_list_t* list, const fan::rect_t& bb, tab_item_flags_t flags, std::uint32_t col) {
    const style_t& style = gui_context->style;
    const float y1 = bb.min.y + 1.0f, y2 = bb.max.y - style.TabBarBorderSize;
    if (g_soft_widgets) {
      // a pill
      const fan::vec2 a(bb.min.x + 1.0f, y1 + 1.0f), b(bb.max.x - 1.0f, y2 - 1.0f);
      if (b.x > a.x && b.y > a.y) { list->add_rect_filled(a, b, col, (b.y - a.y) * 0.5f); }
      return;
    }
    // round above, open below
    const float r = max_of(
      0.0f, min_of((flags & tab_item_flags_button) ? style.FrameRounding : style.TabRounding, bb.get_width() * 0.5f - 1.0f));
    const auto path = [&](float in) {
      list->path_line_to(fan::vec2(bb.min.x + in, y2));
      list->path_arc_to_fast(fan::vec2(bb.min.x + r + in, y1 + r + in), r, 6, 9);
      list->path_arc_to_fast(fan::vec2(bb.max.x - r - in, y1 + r + in), r, 9, 12);
      list->path_line_to(fan::vec2(bb.max.x - in, y2));
    };
    path(0.0f);
    list->path_fill_convex(col);
    if (style.TabBorderSize > 0.0f) {
      path(0.5f);
      list->path_stroke(get_color_u32(col_border), 0, style.TabBorderSize);
    }
  }

  // name, and at the end the close button while the mouse is on the tab, or a dot when it is not saved
  void tab_item_label(draw_list_t* list, const fan::rect_t& bb, tab_item_flags_t flags, fan::vec2 padding, const char* label,
    id_t tab_id, id_t close_id, bool visible, bool* closed, bool* clipped) {
    context_t& g = *gui_context;
    if (closed) { *closed = false; }
    if (clipped) { *clipped = false; }
    if (bb.get_width() <= 1.0f) { return; }
    const fan::vec2 text = calc_text_size(label, NULL, true);
    const fan::vec2 min = bb.min + padding;
    float max_x = bb.max.x - padding.x, clip_x = max_x; // clip_x: letters may be cut here
    if (clipped) { *clipped = min.x + text.x > clip_x; }

    const float size = g.font_size;
    const fan::vec2 at(max_of(bb.min.x, bb.max.x - padding.x - size), min.y);
    const bool mouse_on = g.hovered_id == tab_id || g.hovered_id == close_id || g.active_id == tab_id || g.active_id == close_id;
    const bool close =
      close_id != 0 && mouse_on && (visible || bb.get_width() >= max_of(size, g.style.TabMinWidthForCloseButton));
    const bool mark = (flags & tab_item_flags_unsaved_document) && at.x + size <= bb.max.x;
    if (close) {
      const last_item_data_t last = g.last_item_data;
      const bool pressed = close_button(close_id, at);
      g.last_item_data = last;
      if (closed) { *closed = pressed || (!(flags & tab_item_flags_no_close_with_middle_button) && is_mouse_clicked(2)); }
    }
    else if (mark) { render_bullet(list, at + fan::vec2(size, size) * 0.5f, get_color_u32(col_text)); }

    float ellipsis_x = close ? clip_x : bb.max.x - 1.0f;
    if (close || mark) {
      clip_x -= close ? size : size * 0.80f;
      max_x -= mark ? size * 0.80f : 0.0f;
      ellipsis_x = clip_x;
    }
    push_text_outline_off();
    render_text_ellipsis(list, min, fan::vec2(max_x, bb.max.y), clip_x, ellipsis_x, label, NULL, &text);
    pop_text_outline_off();
  }

  bool begin_tab_item(cstr_t label, bool* p_open, tab_item_flags_t flags) {
    context_t& g = *gui_context;
    tab_bar_t* bar = g.current_tab_bar;
    if (get_current_window()->skip_items || bar == NULL) { return false; }
    const bool visible = tab_item_ex(bar, label, p_open, flags, NULL);
    if (visible && !(flags & tab_item_flags_no_push_id)) { push_override_id(bar->tabs[bar->last_tab_item_idx].id); }
    return visible;
  }

  void end_tab_item() {
    tab_bar_t* bar = gui_context->current_tab_bar;
    if (get_current_window()->skip_items || bar == NULL || bar->last_tab_item_idx < 0) { return; }
    if (!(bar->tabs[bar->last_tab_item_idx].flags & tab_item_flags_no_push_id)) { pop_id(); }
  }

  // the tab is held and the mouse moves: along the bar it changes places, away from it the window comes out
  static void drag_tab(tab_bar_t* bar, tab_item_t* tab, const fan::rect_t& bb, window_t* docked) {
    context_t& g = *gui_context;
    const fan::vec2 mouse = g.io.MousePos;
    int dir = 0;
    float out_x = 0.0f;
    if (!g.drag_drop_active && ((bar->flags & tab_bar_flags_reorderable) || docked)) {
      if (g.io.MouseDelta.x < 0.0f && mouse.x < bb.min.x) { dir = -1, out_x = bb.min.x - mouse.x; }
      else if (g.io.MouseDelta.x > 0.0f && mouse.x > bb.max.x) { dir = 1, out_x = mouse.x - bb.max.x; }
      if (dir) { tab_bar_queue_reorder_from_mouse_pos(bar, tab, mouse); }
    }
    if (docked == NULL || (docked->flags & window_flags_no_move) ||
        (docked->dock_node && (docked->dock_node->merged_flags & dock_node_flags_no_undocking))) {
      return;
    }

    // further up or down once the mouse has gone far along the bar
    static float far_x = 0.0f;
    static double far_since = -1.0;
    if (far_since != g.io.MouseClickedTime[0]) { far_since = g.io.MouseClickedTime[0], far_x = 0.0f; }
    far_x = max_of(far_x, std::fabs(mouse.x - g.io.MouseClickedPos[0].x));
    const float size = g.font_size;
    const float need_y = size * 1.5f + clamp_of((far_x - size * 2.0f) * 0.20f, 0.0f, size * 4.0f);
    const int order = bar->tabs.index_from_ptr(tab);
    const bool past_end = out_x > size * 2.2f && ((dir < 0 && order == 0) || (dir > 0 && order == bar->tabs.size - 1));
    if (!(g.drag_drop_active && g.drag_drop_payload.source_id == tab->id) &&
        max_of(bb.min.y - mouse.y, mouse.y - bb.max.y) < need_y && !past_end) {
      return;
    }
    extern void dock_queue_undock_window(window_t * window);
    dock_queue_undock_window(docked);
    g.moving_window = docked;
    set_active_id(docked->move_id, docked);
    g.active_id_click_offset -= docked->pos - bb.min;
  }

  bool tab_item_ex(tab_bar_t* bar, const char* label, bool* p_open, tab_item_flags_t flags, window_t* docked) {
    context_t& g = *gui_context;
    if (bar->want_layout) {
      const auto next = g.next_item_data;
      tab_bar_layout(bar);
      g.next_item_data = next;
    }
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    const style_t& style = g.style;
    const id_t id = docked ? docked->tab_id : window->get_id(label);
    if (docked) { keep_alive_id(id); }
    if (p_open && !*p_open) {
      item_add(fan::rect_t(), id, NULL, item_flags_no_nav);
      return false;
    }
    if (flags & tab_item_flags_no_close_button) { p_open = NULL; }
    else if (p_open == NULL) { flags |= tab_item_flags_no_close_button; }

    tab_item_t* tab = tab_bar_find_tab_by_id(bar, id);
    const bool is_new = tab == NULL;
    if (is_new) {
      bar->tabs.push_back(tab_item_t());
      tab = &bar->tabs.back();
      tab->id = id;
      bar->tabs_added_new = true;
    }
    bar->last_tab_item_idx = bar->tabs.index_from_ptr(tab);

    fan::vec2 size = tab_item_calc_size(label, p_open != NULL || (flags & tab_item_flags_unsaved_document));
    tab->requested_width = -1.0f;
    if (g.next_item_data.has_width) { size.x = tab->requested_width = g.next_item_data.width; }
    if (is_new) { tab->width = max_of(1.0f, size.x); }
    tab->content_width = size.x;
    tab->begin_order = (short)own(bar)->tabs_active++;

    const bool bar_appearing = bar->prev_frame_visible + 1 < g.frame_count;
    const bool appearing = tab->last_frame_visible + 1 < g.frame_count;
    const bool focused = (bar->flags & tab_bar_flags_is_focused) != 0;
    const bool just_unsaved = (flags & tab_item_flags_unsaved_document) && !(tab->flags & tab_item_flags_unsaved_document);
    const bool is_button = (flags & tab_item_flags_button) != 0;
    tab->last_frame_visible = g.frame_count;
    tab->flags = flags;
    tab->window = docked;
    tab->name_offset = -1;
    if (docked == NULL) {
      const int at = bar->tabs_names.size, length = (int)strlen(label) + 1;
      bar->tabs_names.resize(at + length);
      memcpy(bar->tabs_names.data + at, label, (size_t)length);
      tab->name_offset = at;
    }

    if (!is_button) {
      if (appearing && (bar->flags & tab_bar_flags_auto_select_new_tabs) && bar->next_selected_tab_id == 0 &&
          (!bar_appearing || bar->selected_tab_id == 0)) {
        bar->next_selected_tab_id = id;
      }
      if ((flags & tab_item_flags_set_selected) && bar->selected_tab_id != id) { bar->next_selected_tab_id = id; }
    }
    bool visible = bar->visible_tab_id == id;
    if (visible) { bar->visible_tab_was_submitted = true; }
    // the first tab shows at once, in the bar's first frame
    if (!visible && bar->selected_tab_id == 0 && bar_appearing && docked == NULL && bar->tabs.size == 1 &&
        !(bar->flags & tab_bar_flags_auto_select_new_tabs)) {
      visible = true;
    }
    // it has no place yet
    if (appearing && (!bar_appearing || is_new)) {
      item_add(fan::rect_t(), id, NULL, item_flags_no_nav);
      return !is_button && visible;
    }
    if (bar->selected_tab_id == id) { tab->last_frame_selected = g.frame_count; }

    const fan::vec2 old_pos = window->dc.cursor_pos;
    const bool middle = is_middle(*tab);
    size.x = tab->width;
    const fan::vec2 pos = bar->bar_rect.min + fan::vec2(middle ? trunc_(tab->offset - bar->scroll_anim) : tab->offset, 0.0f);
    const fan::rect_t bb(pos, pos + size);
    const float clip_x1 = own(bar)->scroll_min_x, clip_x2 = own(bar)->scroll_max_x;
    const bool clip = middle && (bb.min.x < clip_x1 || bb.max.x > clip_x2);
    if (clip) { push_clip_rect(fan::vec2(max_of(bb.min.x, clip_x1), bb.min.y - 1), fan::vec2(clip_x2, bb.max.y), true); }
    const fan::vec2 old_max = window->dc.cursor_max_pos;
    window->dc.cursor_pos = pos;
    item_size(bb.get_size(), style.FramePadding.y);
    window->dc.cursor_max_pos = old_max;
    if (!item_add(bb, id)) {
      if (clip) { pop_clip_rect(); }
      window->dc.cursor_pos = old_pos;
      return visible;
    }

    button_flags_t button =
      (is_button ? button_flags_pressed_on_click_release : button_flags_pressed_on_click) | button_flags_allow_overlap;
    if (g.drag_drop_active && !g.drag_drop_payload.is_data_type("_IMWINDOW")) {
      button |= button_flags_pressed_on_drag_drop_hold;
    }
    bool hovered, held;
    const bool pressed = button_behavior(bb, id, &hovered, &held, button);
    if (pressed && !is_button) { bar->next_selected_tab_id = id; }
    // the bar is in the host's window, the tab is of its own
    if (held && docked && g.active_id == id && g.active_id_is_just_activated) { g.active_id_window = docked; }

    // a floating window's only tab moves the window
    dock_node_t* node = docked ? docked->dock_node : NULL;
    if (held && node && node->is_floating_node() && node->windows.size == 1 && is_mouse_dragging(0, 0.0f)) {
      start_mouse_moving_window(docked);
    }
    else if (held && !appearing && is_mouse_dragging(0)) { drag_tab(bar, tab, bb, docked); }

    draw_list_t* list = window->draw_list;
    const col_t col = (held || hovered) ? col_tab_hovered
                      : visible         ? (focused ? col_tab_selected : col_tab_dimmed_selected)
                                        : (focused ? col_tab : col_tab_dimmed);
    tab_item_background(list, bb, flags, get_color_u32(col));
    if (visible && (bar->flags & tab_bar_flags_draw_selected_overline) && style.TabBarOverlineSize > 0.0f) {
      // begins where the corner's curve ends
      const float scale = g.main_viewport.dpi_scale;
      float x = trunc_(0.4f * style.TabRounding);
      if (x < 2.0f * scale) { x = 0.0f; }
      list->add_line(bb.get_tl() + fan::vec2(x, scale), bb.get_tr() + fan::vec2(-x, scale),
        get_color_u32(focused ? col_tab_selected_overline : col_tab_dimmed_selected_overline), style.TabBarOverlineSize);
    }
    render_nav_cursor(bb, id);

    // the right button selects too, for a menu of the tab
    if (bar->selected_tab_id != id && !is_button && is_item_hovered(hovered_flags_allow_when_blocked_by_popup) &&
        (is_mouse_clicked(1) || is_mouse_released(1))) {
      bar->next_selected_tab_id = id;
    }
    if (bar->flags & tab_bar_flags_no_close_with_middle_mouse_button) { flags |= tab_item_flags_no_close_with_middle_button; }

    const id_t close_id = p_open ? hash_str("#CLOSE", 0, docked ? docked->id : id) : 0;
    bool closed, clipped;
    tab_item_label(list, bb, just_unsaved ? (flags & ~tab_item_flags_unsaved_document) : flags, bar->FramePadding, label, id,
      close_id, visible, &closed, &clipped);
    if (closed && p_open) {
      *p_open = false;
      tab_bar_close_tab(bar, tab);
    }
    if (docked && (hovered || g.hovered_id == close_id)) { g.last_item_data.status_flags |= item_status_flags_hovered_window; }
    if (clip) { pop_clip_rect(); }
    window->dc.cursor_pos = old_pos;

    // the whole name when it does not fit
    if (clipped && g.hovered_id == id && !held && !(bar->flags & tab_bar_flags_no_tooltip) &&
        !(tab->flags & tab_item_flags_no_tooltip) && is_item_hovered(hovered_flags_for_tooltip)) {
      set_tooltip("%.*s", (int)(find_rendered_text_end(label) - label), label);
    }
    g_test_info(id, label);
    return is_button ? pressed : visible;
  }
}
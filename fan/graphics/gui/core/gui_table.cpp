// Tables, the older columns, and long lists of which only a part is seen

module;

#include <float.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  static const float border_size = 1.0f;
  static const float resize_half_width = 4.0f; // the mouse takes a border from this far
  static const float resize_hover_time = 0.06f; // before a border under the mouse is shown
  static const std::uint32_t no_color = col32(0, 0, 0, 1);

  //------------------------------------------------------- tables

  struct table_column_t {
    bool is_fixed() const { return (flags & table_column_flags_width_fixed) != 0; }
    bool is_stretched() const { return (flags & table_column_flags_width_stretch) != 0; }
    bool can_resize() const { return !(flags & table_column_flags_no_resize); }
    // its right border can be dragged
    bool can_drag() const { return !(flags & (table_column_flags_no_resize | table_column_flags_no_direct_resize_e)); }

    table_column_flags_t flags = 0;
    float width_request = -1.0f, width_given = 0.0f, width_max = 0.0f, width_auto = 0.0f;
    float stretch_weight = -1.0f, init_width_or_weight = 0.0f;
    float min_x = 0.0f, max_x = 0.0f, work_min_x = 0.0f, work_max_x = 0.0f, item_width = 0.0f;
    fan::rect_t clip_rect;
    float content_max_x = 0.0f, header_max_x = 0.0f, header_ideal_max_x = 0.0f; // how far right something was drawn
    int name_offset = -1, display_order = -1, place_among_enabled = -1, prev = -1, next = -1;
    int sort_order = -1, channel = 0;
    std::uint8_t sort_direction = sort_direction_none, sort_count = 0, sort_mask = 0,
                 sort_list = 0; // the directions a click goes through
    std::uint8_t auto_fit_frames = 0, keep_drawing_frames = 0; // a bit for each frame still to come
    bool enabled = false, user_enabled = true, user_enabled_next = true, visible = false, skip_items = false, wants_items = false;
    bool keep_width_auto = false;
  };

  struct table_t {
    struct cell_color_t {
      std::uint32_t color;
      int column;
    };
    struct instance_t {
      id_t id;
      float outer_height, header_height;
    }; // the same table can be drawn in many places

    instance_t& instance() { return instances[instance_now]; }
    bool is_used_here() const { return instance_used == instance_now; }
    const char* name(int n) const { return columns[n].name_offset < 0 ? "" : &names[columns[n].name_offset]; }

    id_t id = 0;
    table_flags_t flags = 0, loaded_flags = 0; // loaded_flags: what the settings file knew of
    vector_t<table_column_t> columns;
    vector_t<int> order; // left to right
    vector_t<char> names;
    vector_t<cell_color_t> cell_colors; // of this row
    vector_t<instance_t> instances;
    int instance_now = 0, instance_used = -1; // instance_used: the one the mouse did something in
    int last_frame_active = -1, declared_count = 0;
    int enabled_count = 0, enabled_fixed_count = 0, first_enabled = -1, last_enabled = -1, first_stretched = -1,
        last_stretched = -1;
    int current_row = -1, current_column = -1, row_color_counter = 0;
    table_row_flags_t row_flags = 0, last_row_flags = 0;
    std::uint32_t row_color = 0, border_strong = 0, border_light = 0;
    float row_y1 = 0.0f, row_y2 = 0.0f, row_min_height = 0.0f, row_padding_y = 0.0f, row_baseline = 0.0f, row_indent = 0.0f;
    float outer_padding_x = 0.0f, cell_padding_x = 0.0f, spacing_x1 = 0.0f, spacing_x2 = 0.0f;
    float host_indent = 0.0f, min_column_width = 0.0f, inner_width = 0.0f, stretch_sum = 0.0f, ref_scale = 0.0f;
    float resize_keep_x2 = 0.0f, resized_next_width = FLT_MAX;
    fan::rect_t outer_rect, inner_rect, work_rect, inner_clip_rect, host_clip_rect, clip_before_background, outer_clip_rect;
    window_t* outer = NULL;
    window_t* inner = NULL; // itself, or a scrolling window in it
    draw_list_splitter_t splitter; // the background, over it what spans all columns, then each column
    int hovered_body = -1, hovered_border = -1, highlighted = -1;
    int resized = -1, last_resized = -1, auto_fit_one = -1;
    int held_header = -1, reordered = -1, reorder_dir = 0, menu_column = -1;
    bool is_layout_locked = false, is_inside_row = false, is_initializing = false, is_sort_dirty = false,
         is_using_headers = false;
    bool is_menu_open = false, is_settings_wanted = false, is_settings_dirty = false, is_default_order = true,
         is_reset_order_wanted = false;
    bool is_active_id_in_table = false, was_active_id_alive = false, scrollbar_y_prev = false, scrollbar_y = false,
         host_skip_items = false;

    // put back at the end
    fan::vec2 user_outer_size{};
    fan::rect_t old_work_rect, old_parent_work_rect;
    fan::vec2 old_prev_line_size{}, old_curr_line_size{}, old_cursor_max_pos{};
    float old_columns_offset = 0.0f, old_item_width = 0.0f;
    int old_item_width_stack_size = 0;
  };

  static storage_t tables_by_id;

  //--- the settings file

  struct saved_column_t {
    float width_or_weight = 0.0f;
    id_t user_id = 0;
    int order = -1, sort_order = -1;
    std::uint8_t sort_direction = 0;
    bool enabled = true, stretch = false;
  };
  struct saved_table_t {
    id_t id = 0;
    table_flags_t flags = 0;
    float ref_scale = 0.0f;
    vector_t<saved_column_t> columns;
  };
  static vector_t<saved_table_t*> saved_tables;

  static saved_table_t* find_saved(id_t id) {
    for (saved_table_t* t : saved_tables) {
      if (t->id == id) { return t; }
    }
    return NULL;
  }
  static saved_table_t* make_saved(id_t id, int columns) {
    saved_table_t* t = find_saved(id);
    if (!t) { saved_tables.push_back(t = new_<saved_table_t>()); }
    t->id = id;
    t->flags = 0;
    t->ref_scale = 0.0f;
    t->columns.resize(0);
    t->columns.resize(columns, saved_column_t());
    for (int i = 0; i < columns; i++) { t->columns[i].order = i; }
    return t;
  }

  static void settings_clear() { saved_tables.clear_delete(); }

  static void* settings_open(const char* name) {
    id_t id = 0;
    int columns = 0;
    if (sscanf(name, "0x%08X,%d", &id, &columns) < 2 || columns <= 0 || columns > 512) { return NULL; }
    return make_saved(id, columns);
  }

  static void settings_line(void* entry, const char* line) {
    saved_table_t* t = (saved_table_t*)entry;
    float f = 0.0f;
    int n = 0, r = 0;
    char c = 0;
    if (sscanf(line, "RefScale=%f", &f) == 1) {
      t->ref_scale = f;
      return;
    }
    if (sscanf(line, "Column %d%n", &n, &r) != 1 || n < 0 || n >= t->columns.size) { return; }
    saved_column_t& col = t->columns[n];
    auto go_on = [&] {
      line += r;
      while (char_is_blank_a(*line)) { line++; }
    };
    auto read = [&](const char* format, auto* to) {
      if (sscanf(line, format, to, &r) != 1) { return false; }
      go_on();
      return true;
    };
    go_on();
    read("UserID=%x%n", &col.user_id);
    if (read("Width=%d%n", &n)) {
      col.width_or_weight = (float)n;
      col.stretch = false;
      t->flags |= table_flags_resizable;
    }
    if (read("Weight=%f%n", &f)) {
      col.width_or_weight = f;
      col.stretch = true;
      t->flags |= table_flags_resizable;
    }
    if (read("Visible=%d%n", &n)) {
      col.enabled = n != 0;
      t->flags |= table_flags_hideable;
    }
    if (read("Order=%d%n", &n)) {
      col.order = n;
      t->flags |= table_flags_reorderable;
    }
    if (sscanf(line, "Sort=%d%c%n", &n, &c, &r) == 2) {
      col.sort_order = n;
      col.sort_direction = c == '^' ? sort_direction_descending : sort_direction_ascending;
      t->flags |= table_flags_sortable;
    }
  }

  static void settings_write(vector_t<char>* out) {
    for (saved_table_t* t : saved_tables) {
      const bool size = (t->flags & table_flags_resizable) != 0, visible = (t->flags & table_flags_hideable) != 0;
      const bool order = (t->flags & table_flags_reorderable) != 0, sort = (t->flags & table_flags_sortable) != 0;
      if (!size && !visible && !order && !sort) { continue; }
      append_f(out, "[Table][0x%08X,%d]\n", t->id, t->columns.size);
      if (t->ref_scale != 0.0f) { append_f(out, "RefScale=%g\n", t->ref_scale); }
      for (int i = 0; i < t->columns.size; i++) {
        const saved_column_t& c = t->columns[i];
        const bool sorted = sort && c.sort_order != -1;
        if (c.user_id == 0 && !size && !visible && !order && !sorted) { continue; }
        append_f(out, "Column %-2d", i);
        if (c.user_id != 0) { append_f(out, " UserID=%08X", c.user_id); }
        if (size && c.stretch) { append_f(out, " Weight=%.4f", c.width_or_weight); }
        if (size && !c.stretch) { append_f(out, " Width=%d", (int)c.width_or_weight); }
        if (visible) { append_f(out, " Visible=%d", c.enabled ? 1 : 0); }
        if (order) { append_f(out, " Order=%d", c.order); }
        if (sorted) { append_f(out, " Sort=%d%c", c.sort_order, c.sort_direction == sort_direction_ascending ? 'v' : '^'); }
        append_f(out, "\n");
      }
      append_f(out, "\n");
    }
  }

  static void settings_apply() {
    for (table_t* t : gui_context->tables) { t->is_settings_wanted = true; }
  }

  static void load_settings(table_t* t) {
    t->is_settings_wanted = false;
    saved_table_t* saved = (t->flags & table_flags_no_saved_settings) ? NULL : find_saved(t->id);
    if (!saved) { return; }
    const int count = t->columns.size;
    if (saved->columns.size != count) { t->is_settings_dirty = true; }
    t->loaded_flags = saved->flags;
    t->ref_scale = saved->ref_scale;
    for (int i = 0; i < count && i < saved->columns.size; i++) {
      const saved_column_t& from = saved->columns[i];
      table_column_t& c = t->columns[i];
      if (saved->flags & table_flags_resizable) {
        (from.stretch ? c.stretch_weight : c.width_request) = from.width_or_weight;
        c.auto_fit_frames = 0;
      }
      c.display_order = (saved->flags & table_flags_reorderable) ? from.order : i;
      c.user_enabled = c.user_enabled_next = from.enabled;
      c.sort_order = from.sort_order;
      c.sort_direction = from.sort_direction;
    }
    // each place once, or none of it is believed
    for (int& o : t->order) { o = -1; }
    bool good = true;
    for (int i = 0; i < count && good; i++) {
      const int o = t->columns[i].display_order;
      good = o >= 0 && o < count && t->order[o] == -1;
      if (good) { t->order[o] = i; }
    }
    for (int i = 0; i < count && !good; i++) { t->order[i] = t->columns[i].display_order = i; }
  }

  static void save_settings(table_t* t) {
    t->is_settings_dirty = false;
    if (t->flags & table_flags_no_saved_settings) { return; }
    saved_table_t* saved = make_saved(t->id, t->columns.size);
    for (int i = 0; i < t->columns.size; i++) {
      const table_column_t& c = t->columns[i];
      saved_column_t& to = saved->columns[i];
      to.stretch = c.is_stretched();
      to.width_or_weight = to.stretch ? c.stretch_weight : c.width_request;
      to.order = c.display_order;
      to.sort_order = c.sort_order;
      to.sort_direction = c.sort_direction;
      to.enabled = c.user_enabled;
      if (!to.stretch) { saved->ref_scale = t->ref_scale; }
      // only what differs from the program's own is worth a line
      if (to.width_or_weight != c.init_width_or_weight) { saved->flags |= table_flags_resizable; }
      if (c.display_order != i) { saved->flags |= table_flags_reorderable; }
      if (c.sort_order != -1) { saved->flags |= table_flags_sortable; }
      if (c.user_enabled != ((c.flags & table_column_flags_default_hide) == 0)) { saved->flags |= table_flags_hideable; }
    }
    saved->flags &= t->flags;
    mark_ini_settings_dirty();
  }

  void table_startup() {
    add_settings_part({"Table", settings_clear, settings_open, settings_line, settings_write, settings_apply});
  }

  void table_shutdown() {
    context_t& g = *gui_context;
    for (window_t* w : g.windows) { columns_forget(w); }
    g.tables.clear_delete();
    g.table_stack.clear();
    g.current_table = NULL;
    tables_by_id.clear();
    settings_clear();
  }

  void table_new_frame() {
    // the lists of a table not drawn for a while
    context_t& g = *gui_context;
    if (g.frame_count % 600 == 0) {
      for (table_t* t : g.tables) {
        if (t->last_frame_active + 600 < g.frame_count && t->splitter._Channels.size > 0) { t->splitter.clear_free_memory(); }
      }
    }
  }

  // the table a window is in the middle of
  table_t* table_of_window(window_t* window) {
    context_t& g = *gui_context;
    for (int i = g.table_stack.size - 1; i >= 0 && window; i--) {
      if (g.table_stack[i]->outer == window || g.table_stack[i]->inner == window) { return g.table_stack[i]; }
    }
    return NULL;
  }

  //--- sorting

  static std::uint8_t sort_direction(const table_column_t& c, int n) { return (c.sort_list >> (n * 2)) & 3; }

  static void fix_sort_direction(table_t* t, table_column_t& c) {
    if (c.sort_order == -1 || (c.sort_mask & (1 << c.sort_direction))) { return; }
    c.sort_direction = sort_direction(c, 0);
    t->is_sort_dirty = true;
  }

  // orders are 0, 1, 2.. without holes, only one column without SortMulti, at least one without SortTristate
  static void clean_sorting(table_t* t) {
    t->is_sort_dirty = false;
    vector_t<table_column_t*> sorted;
    for (table_column_t& c : t->columns) {
      if (c.enabled && c.sort_order != -1) { sorted.push_back(&c); }
    }
    // stable: two can have the same order
    std::stable_sort(sorted.begin(), sorted.end(),
      [](const table_column_t* a, const table_column_t* b) { return a->sort_order < b->sort_order; });
    for (table_column_t& c : t->columns) { c.sort_order = -1; }
    const int count = (t->flags & table_flags_sort_multi) ? sorted.size : min_of(sorted.size, 1);
    for (int i = 0; i < count; i++) { sorted[i]->sort_order = i; }
    if (count == 0 && !(t->flags & table_flags_sort_tristate)) {
      for (table_column_t& c : t->columns) {
        if (c.enabled && !(c.flags & table_column_flags_no_sort)) {
          c.sort_order = 0;
          c.sort_direction = sort_direction(c, 0);
          break;
        }
      }
    }
  }

  static void sort_clicked(table_t* t, int column, bool append) {
    table_column_t& c = t->columns[column];
    std::uint8_t dir = sort_direction(c, 0);
    if (c.sort_order != -1) {
      for (int n = 0; n < c.sort_count; n++) {
        if (c.sort_direction == sort_direction(c, n)) {
          dir = sort_direction(c, (n + 1) % c.sort_count);
          break;
        }
      }
    }

    append = append && (t->flags & table_flags_sort_multi);
    int last = 0;
    if (append) {
      for (const table_column_t& o : t->columns) { last = max_of(last, o.sort_order); }
    }
    c.sort_direction = dir;
    if (dir == sort_direction_none) { c.sort_order = -1; }
    else if (c.sort_order == -1 || !append) { c.sort_order = append ? last + 1 : 0; }
    for (table_column_t& o : t->columns) {
      if (&o != &c && !append) { o.sort_order = -1; }
      fix_sort_direction(t, o);
    }
    t->is_settings_dirty = t->is_sort_dirty = true;
  }

  //--- widths

  static float width_auto(const table_t* t, const table_column_t& c) {
    float w = c.content_max_x - c.work_min_x;
    if (!(c.flags & table_column_flags_no_header_width)) { w = max_of(w, c.header_ideal_max_x - c.work_min_x); }
    // one that cannot be resized keeps what the program asked for
    if (c.is_fixed() && c.init_width_or_weight > 0.0f) {
      if (!(t->flags & table_flags_resizable) || !c.can_resize()) { w = c.init_width_or_weight; }
    }
    return max_of(w, t->min_column_width);
  }

  // the columns right of it stay in the table
  static float width_max(const table_t* t, const table_column_t& c) {
    if (t->flags & (table_flags_scroll_x | table_flags_no_keep_columns_visible)) { return FLT_MAX; }
    const float least = t->min_column_width + t->cell_padding_x * 2.0f + t->spacing_x1 + t->spacing_x2;
    return t->work_rect.max.x - (t->enabled_count - c.place_among_enabled - 1) * least - c.min_x - t->spacing_x2 -
           t->cell_padding_x * 2.0f - t->outer_padding_x;
  }

  static void set_width(table_t* t, int column, float width) {
    table_column_t& c = t->columns[column];
    width = clamp_of(width, t->min_column_width, max_of(t->min_column_width, c.width_max));
    if (c.width_given == width || c.width_request == width) { return; }

    // a fixed column moves all after it, unless a stretched one before it would take that back
    int other = c.next;
    if (c.is_fixed() &&
        (other == -1 || t->first_stretched == -1 || t->columns[t->first_stretched].display_order >= c.display_order)) {
      c.width_request = width;
      t->is_settings_dirty = true;
      return;
    }
    // else its neighbour gives the room
    if (other == -1) { other = c.prev; }
    if (other == -1) { return; }
    table_column_t& o = t->columns[other];
    const float o_width = max_of(o.width_request - (width - c.width_request), t->min_column_width);
    c.width_request = c.width_request + o.width_request - o_width;
    o.width_request = o_width;
    if (c.is_stretched() || o.is_stretched()) {
      float weights = 0.0f, widths = 0.0f;
      for (int pass = 0; pass < 2; pass++) {
        for (table_column_t& s : t->columns) {
          if (s.enabled && s.is_stretched()) {
            if (pass == 0) { weights += s.stretch_weight, widths += s.width_request; }
            else { s.stretch_weight = s.width_request / widths * weights; }
          }
        }
      }
    }
    t->is_settings_dirty = true;
  }

  static void fit_one(table_t* t, int column) {
    if (!t->columns[column].enabled) { return; }
    t->columns[column].keep_drawing_frames = 1;
    t->auto_fit_one = column;
  }

  static void fit_all(table_t* t) {
    for (table_column_t& c : t->columns) {
      if (c.enabled || c.is_stretched()) {
        c.keep_drawing_frames = 1;
        c.auto_fit_frames = 1 << 1;
      }
    }
  }

  static void set_column_flags(table_t* t, table_column_t& c, table_column_flags_t flags) {
    if (!(flags & table_column_flags_width_mask)) {
      const int sizing = t->flags & table_flags_sizing_mask;
      const bool fixed = sizing == table_flags_sizing_fixed_fit || sizing == table_flags_sizing_fixed_same;
      flags |= fixed ? table_column_flags_width_fixed : table_column_flags_width_stretch;
    }
    if (!(t->flags & table_flags_resizable)) { flags |= table_column_flags_no_resize; }
    const int no_sort = table_column_flags_no_sort_ascending | table_column_flags_no_sort_descending;
    if ((flags & no_sort) == no_sort) { flags |= table_column_flags_no_sort; }
    if (!(flags & table_column_flags_indent_mask)) {
      flags |= t->columns.index_from_ptr(&c) == 0 ? table_column_flags_indent_enable : table_column_flags_indent_disable;
    }
    c.flags = flags;

    c.sort_count = c.sort_mask = c.sort_list = 0;
    if (!(t->flags & table_flags_sortable)) { return; }
    auto add = [&](std::uint8_t dir) {
      c.sort_mask |= 1 << dir;
      c.sort_list |= dir << (c.sort_count * 2);
      c.sort_count++;
    };
    const bool up = !(flags & table_column_flags_no_sort_ascending), down = !(flags & table_column_flags_no_sort_descending);
    const bool up_first = (flags & table_column_flags_prefer_sort_ascending) != 0,
               down_first = (flags & table_column_flags_prefer_sort_descending) != 0;
    if (up && up_first) { add(sort_direction_ascending); }
    if (down && down_first) { add(sort_direction_descending); }
    if (up && !up_first) { add(sort_direction_ascending); }
    if (down && !down_first) { add(sort_direction_descending); }
    if ((t->flags & table_flags_sort_tristate) || c.sort_count == 0) { add(sort_direction_none); }
    fix_sort_direction(t, c);
  }

  //--- begin

  // what was dragged in the last frame
  static void apply_requests(table_t* t) {
    if (t->instance_now == 0) {
      if (t->resized != -1 && t->resized_next_width != FLT_MAX) { set_width(t, t->resized, t->resized_next_width); }
      t->last_resized = t->resized;
      t->resized_next_width = FLT_MAX;
      t->resized = -1;
      if (t->auto_fit_one != -1) { set_width(t, t->auto_fit_one, t->columns[t->auto_fit_one].width_auto); }
      t->auto_fit_one = -1;

      if (t->held_header == -1) { t->reordered = -1; }
      t->held_header = -1;
      if (t->reordered != -1 && t->reorder_dir != 0) {
        const table_column_t& c = t->columns[t->reordered];
        const int other = t->reorder_dir < 0 ? c.prev : c.next;
        const int to = other == -1 ? c.display_order : t->columns[other].display_order;
        for (int o = c.display_order; o != to; o += t->reorder_dir) { t->order[o] = t->order[o + t->reorder_dir]; }
        t->order[to] = t->reordered;
        for (int o = 0; o < t->order.size; o++) { t->columns[t->order[o]].display_order = o; }
        t->reorder_dir = 0;
        t->is_settings_dirty = true;
      }
    }
    if (t->is_reset_order_wanted) {
      for (int i = 0; i < t->order.size; i++) { t->order[i] = t->columns[i].display_order = i; }
      t->is_reset_order_wanted = false;
      t->is_settings_dirty = true;
    }
  }

  bool begin_table(const char* str_id, int columns, table_flags_t flags, const fan::vec2& outer_size, float inner_width) {
    context_t& g = *gui_context;
    window_t* outer = get_current_window();
    const id_t id = outer->get_id(str_id);
    if (outer->skip_items || columns <= 0) { return false; }

    const bool scrolls = (flags & (table_flags_scroll_x | table_flags_scroll_y)) != 0;
    const fan::vec2 avail = get_content_region_avail();
    const fan::vec2 size = trunc(calc_item_size(outer_size, max_of(avail.x, 1.0f), scrolls ? max_of(avail.y, 1.0f) : 0.0f));
    const fan::rect_t outer_rect(outer->dc.cursor_pos, outer->dc.cursor_pos + size);
    const bool is_measured = outer->auto_fit_frames_x > 0 || outer->auto_fit_frames_y > 0;
    if (scrolls && is_clipped_ex(outer_rect, 0) && !is_measured) {
      item_size(outer_rect);
      item_add(outer_rect, id);
      return false;
    }

    table_t* t = (table_t*)tables_by_id.get_void_ptr(id);
    if (!t) {
      t = new_<table_t>();
      t->id = id;
      g.tables.push_back(t);
      tables_by_id.set_void_ptr(id, t);
    }

    //--- flags that follow from others
    if (!(flags & table_flags_sizing_mask)) {
      flags |= (flags & table_flags_scroll_x) || (outer->flags & window_flags_always_auto_resize)
                 ? table_flags_sizing_fixed_fit
                 : table_flags_sizing_stretch_same;
    }
    if ((flags & table_flags_sizing_mask) == table_flags_sizing_fixed_same) { flags |= table_flags_no_keep_columns_visible; }
    if (flags & table_flags_resizable) { flags |= table_flags_borders_inner_v; }
    if (scrolls) { flags &= ~(table_flags_no_host_extend_x | table_flags_no_host_extend_y); }
    if (flags & table_flags_no_borders_in_body_until_resize) { flags &= ~table_flags_no_borders_in_body; }
    if (!(flags & (table_flags_resizable | table_flags_hideable | table_flags_reorderable | table_flags_sortable)) ||
        (outer->root_window->flags & window_flags_no_saved_settings)) {
      flags |= table_flags_no_saved_settings;
    }

    const int last_frame = t->last_frame_active;
    const table_flags_t last_flags = t->flags;
    t->instance_now = last_frame == g.frame_count ? t->instance_now + 1 : 0;
    t->flags = flags;
    t->last_frame_active = g.frame_count;
    t->outer = t->inner = outer;
    t->is_layout_locked = t->is_inside_row = false;
    t->inner_width = inner_width;
    t->user_outer_size = outer_size;
    t->splitter.clear();
    if (t->instances.size <= t->instance_now) { t->instances.push_back({}); }
    id_t instance_id = id;
    if (t->instance_now > 0) { instance_id = hash_data(&t->instance_now, sizeof(int), hash_str("##Instances", 0, id)); }
    t->instance().id = instance_id;

    //--- a scrolling one has a window
    if (scrolls) {
      const bool only_x = !(flags & table_flags_scroll_y);
      const float content_x = (flags & table_flags_scroll_x) && inner_width > 0.0f ? inner_width : 0.0f;
      if (only_x || content_x > 0.0f) {
        set_next_window_content_size(fan::vec2(content_x, only_x ? FLT_MIN : 0.0f)); // no bar down the side for a line too much
      }
      if (!(last_flags & (table_flags_scroll_x | table_flags_scroll_y)) && !g.next_window_data.has_scroll) {
        set_next_window_scroll(fan::vec2(0.0f, 0.0f));
      }
      begin_child_ex(
        str_id, instance_id, outer_rect.get_size(), 0, (flags & table_flags_scroll_x) ? window_flags_horizontal_scrollbar : 0);
      t->inner = g.current_window;
      t->work_rect = t->inner->work_rect;
      t->outer_rect = t->inner->rect();
      t->inner_rect = t->inner->inner_rect;
      if (t->inner->skip_items && is_measured) { t->inner->skip_items = false; }
      if (t->instance_now == 0) {
        t->scrollbar_y_prev = t->scrollbar_y;
        t->scrollbar_y = false;
      }
      t->scrollbar_y |= t->inner->scrollbar_y;
    }
    else {
      t->work_rect = t->outer_rect = t->inner_rect = outer_rect;
      t->scrollbar_y_prev = t->scrollbar_y = false;
    }
    push_override_id(id);
    if (t->instance_now > 0) { push_override_id(instance_id); }

    window_t* inner = t->inner;
    t->host_indent = inner->dc.indent;
    t->host_clip_rect = inner->clip_rect;
    t->host_skip_items = inner->skip_items;
    t->old_work_rect = inner->work_rect;
    t->old_parent_work_rect = inner->parent_work_rect;
    t->old_columns_offset = outer->dc.columns_offset;
    t->old_prev_line_size = inner->dc.prev_line_size;
    t->old_curr_line_size = inner->dc.curr_line_size;
    t->old_cursor_max_pos = inner->dc.cursor_max_pos;
    t->old_item_width = outer->dc.item_width;
    t->old_item_width_stack_size = outer->dc.item_width_stack.size;
    inner->dc.prev_line_size = inner->dc.curr_line_size = fan::vec2(0.0f, 0.0f);

    // what scrolls stays inside of the outer border
    if (inner != outer) {
      fan::rect_t& r = t->host_clip_rect;
      if (flags & table_flags_borders_outer_v) {
        r.min.x = min_of(r.min.x + border_size, r.max.x);
        if (inner->deco_right == 0.0f) { r.max.x = max_of(r.max.x - border_size, r.min.x); }
      }
      if (flags & table_flags_borders_outer_h) {
        r.min.y = min_of(r.min.y + border_size, r.max.y);
        if (inner->deco_bottom == 0.0f) { r.max.y = max_of(r.max.y - border_size, r.min.y); }
      }
    }

    //--- padding: beside a border it is in the cell, without one between them
    const bool pad_outer =
      (flags & table_flags_no_pad_outer_x) ? false : (flags & (table_flags_pad_outer_x | table_flags_borders_outer_v)) != 0;
    const float pad_inner = (flags & table_flags_no_pad_inner_x) ? 0.0f : g.style.CellPadding.x;
    const bool inner_borders = (flags & table_flags_borders_inner_v) != 0;
    t->spacing_x2 = inner_borders ? 0.0f : pad_inner;
    t->spacing_x1 = t->spacing_x2 + (inner_borders ? border_size : 0.0f);
    t->cell_padding_x = inner_borders ? pad_inner : 0.0f;
    t->outer_padding_x = ((flags & table_flags_borders_outer_v) ? border_size : 0.0f) +
                         (pad_outer ? g.style.CellPadding.x : 0.0f) - t->cell_padding_x;

    t->current_column = t->current_row = -1;
    t->row_color_counter = 0;
    t->row_flags = t->last_row_flags = 0;
    t->inner_clip_rect = inner == outer ? t->work_rect : inner->clip_rect;
    t->inner_clip_rect.clip_with(t->work_rect);
    t->inner_clip_rect.clip_with_full(t->host_clip_rect);
    t->inner_clip_rect.max.y =
      (flags & table_flags_no_host_extend_y) ? min_of(t->inner_clip_rect.max.y, inner->work_rect.max.y) : t->host_clip_rect.max.y;
    t->row_y1 = t->row_y2 = t->work_rect.min.y;
    t->row_baseline = t->row_padding_y = 0.0f;
    t->declared_count = 0;
    if (last_frame + 1 < g.frame_count) { t->is_active_id_in_table = false; }
    t->border_strong = get_color_u32(col_table_border_strong);
    t->border_light = get_color_u32(col_table_border_light);
    g.table_stack.push_back(t);
    g.current_table = t;
    if ((last_flags & table_flags_reorderable) && !(flags & table_flags_reorderable)) { t->is_reset_order_wanted = true; }

    //--- a new table, or another number of columns
    if (t->columns.size != columns) {
      const int had = t->columns.size;
      t->columns.resize(columns, table_column_t());
      t->order.resize(columns);
      for (int i = 0; i < columns; i++) {
        t->order[i] = t->columns[i].display_order = i;
        if (i >= had) { t->columns[i].keep_width_auto = true; }
      }
      t->is_initializing = t->is_settings_wanted = t->is_sort_dirty = true;
      t->instance_used = t->menu_column = t->reordered = t->resized = t->last_resized = t->auto_fit_one = t->hovered_body =
        t->hovered_border = -1;
    }
    if (t->is_settings_wanted) { load_settings(t); }

    // widths follow the text size
    if (t->ref_scale != 0.0f && t->ref_scale != g.font_size) {
      for (table_column_t& c : t->columns) { c.width_request *= g.font_size / t->ref_scale; }
    }
    t->ref_scale = g.font_size;

    inner->skip_items = true; // until the first cell
    t->names.resize(0);
    apply_requests(t);
    return true;
  }

  void table_setup_column(cstr_t label, table_column_flags_t flags, float init_width_or_weight, id_t) {
    table_t* t = gui_context->current_table;
    if (!t || t->declared_count >= t->columns.size) { return; }
    table_column_t& c = t->columns[t->declared_count++];

    const int sizing = t->flags & table_flags_sizing_mask;
    if (!(flags & table_column_flags_width_mask) && init_width_or_weight > 0.0f &&
        (sizing == table_flags_sizing_fixed_fit || sizing == table_flags_sizing_fixed_same)) {
      flags |= table_column_flags_width_fixed;
    }
    if (flags & table_column_flags_angled_header) { flags |= table_column_flags_no_header_label; }
    set_column_flags(t, c, flags);
    c.init_width_or_weight = init_width_or_weight;

    if (t->is_initializing) {
      if (c.width_request < 0.0f && c.stretch_weight < 0.0f && init_width_or_weight > 0.0f) {
        (c.is_fixed() ? c.width_request : c.stretch_weight) = init_width_or_weight;
        c.auto_fit_frames = 0;
      }
      if ((c.flags & table_column_flags_default_hide) && !(t->loaded_flags & table_flags_hideable)) {
        c.user_enabled = c.user_enabled_next = false;
      }
      if ((c.flags & table_column_flags_default_sort) && !(t->loaded_flags & table_flags_sortable)) {
        c.sort_order = 0;
        c.sort_direction =
          (c.flags & table_column_flags_prefer_sort_descending) ? sort_direction_descending : sort_direction_ascending;
      }
    }

    c.name_offset = -1;
    if (label && label[0]) {
      c.name_offset = t->names.size;
      const int len = (int)strlen(label) + 1;
      t->names.resize(t->names.size + len);
      memcpy(&t->names[c.name_offset], label, (size_t)len);
    }
  }

  //--- the layout, at the first row

  static id_t menu_id(const table_t* t) { return hash_str("##ContextMenu", 0, t->id); }

  static void open_menu(table_t* t, int column) {
    if (!(t->flags & (table_flags_resizable | table_flags_reorderable | table_flags_hideable))) { return; }
    t->is_menu_open = true;
    t->menu_column = column == t->columns.size ? -1 : column;
    t->instance_used = t->instance_now;
    open_popup_ex(menu_id(t));
  }

  static void draw_menu(table_t* t) {
    if (!t->is_menu_open || !t->is_used_here()) { return; }
    if (!begin_popup_ex(
          menu_id(t), window_flags_always_auto_resize | window_flags_no_title_bar | window_flags_no_saved_settings)) {
      t->is_menu_open = false;
      return;
    }
    if (gui_context->current_window->skip_items) {
      end_popup();
      return;
    }
    bool separate = false;
    if (t->flags & table_flags_resizable) {
      if (t->menu_column >= 0 && t->menu_column < t->columns.size) {
        const table_column_t& c = t->columns[t->menu_column];
        if (menu_item("Size column to fit###SizeOne", NULL, false, c.can_resize() && c.enabled)) { fit_one(t, t->menu_column); }
      }
      const bool all_fixed =
        t->enabled_fixed_count == t->enabled_count && (t->flags & table_flags_sizing_mask) != table_flags_sizing_fixed_same;
      if (menu_item(all_fixed ? "Size all columns to fit###SizeAll" : "Size all columns to default###SizeAll")) { fit_all(t); }
      separate = true;
    }
    if (t->flags & table_flags_reorderable) {
      if (menu_item("Reset order###ResetOrder", NULL, false, !t->is_default_order)) { t->is_reset_order_wanted = true; }
      separate = true;
    }
    if (t->flags & table_flags_hideable) {
      if (separate) { separator(); }
      push_item_flag(item_flags_auto_close_popups, false);
      for (int i = 0; i < t->columns.size; i++) {
        table_column_t& c = t->columns[i];
        if (c.flags & table_column_flags_disabled) { continue; }
        const bool is_last = c.user_enabled && t->enabled_count <= 1;
        const char* name = t->name(i)[0] ? t->name(i) : "<Unknown>";
        if (menu_item(name, NULL, c.user_enabled, !(c.flags & table_column_flags_no_hide) && !is_last)) {
          c.user_enabled_next = !c.user_enabled;
        }
      }
      pop_item_flag();
    }
    end_popup();
  }

  static void drag_borders(table_t* t) {
    const float y1 = t->work_rect.min.y;
    const bool only_header = (t->flags & table_flags_no_borders_in_body) != 0;
    const float y2 =
      only_header ? y1 + t->instance().header_height : max_of(t->outer_rect.max.y, y1 + t->instance().outer_height);
    if (only_header && !t->is_using_headers) { return; }
    for (int i : t->order) {
      const table_column_t& c = t->columns[i];
      if (!c.enabled || !c.can_drag() || (!c.visible && t->last_resized != i)) { continue; }
      const id_t id = t->instance().id + 1 + i;
      const fan::rect_t r(c.max_x - resize_half_width, y1, c.max_x + resize_half_width, y2);
      item_add(r, id, NULL, item_flags_no_nav);
      bool hovered = false, held = false;
      const bool pressed = button_behavior(r, id, &hovered, &held,
        button_flags_flatten_children | button_flags_pressed_on_click | button_flags_pressed_on_double_click |
          button_flags_no_nav_focus);
      if (pressed && is_mouse_double_clicked(0)) {
        fit_one(t, i);
        clear_active_id();
        held = false;
      }
      if (held) {
        if (t->last_resized == -1) { t->resize_keep_x2 = t->last_enabled != -1 ? t->columns[t->last_enabled].max_x : -FLT_MAX; }
        t->resized = i;
        t->instance_used = t->instance_now;
      }
      if (held || (hovered && gui_context->hovered_id_timer > resize_hover_time)) {
        t->hovered_border = i;
        set_mouse_cursor(mouse_cursor_resize_ew);
      }
    }
  }

  static void update_layout(table_t* t) {
    context_t& g = *gui_context;
    const int count = t->columns.size;
    const int sizing = t->flags & table_flags_sizing_mask;
    const float around_cell = t->cell_padding_x * 2.0f;

    //--- who is there, and how wide they would like to be
    t->is_default_order = true;
    t->enabled_count = 0;
    t->first_enabled = t->last_enabled = -1;
    t->min_column_width = max_of(1.0f, g.style.FramePadding.x);
    int fixed = 0, stretched = 0;
    bool is_fitting = false, has_resizable = false;
    float stretch_auto_sum = 0.0f, fixed_auto_max = 0.0f;
    for (int o = 0; o < count; o++) {
      const int i = t->order[o];
      table_column_t& c = t->columns[i];
      if (i != o) { t->is_default_order = false; }
      if (i >= t->declared_count) {
        set_column_flags(t, c, 0);
        c.name_offset = -1;
        c.init_width_or_weight = -1.0f;
      }
      if (!(t->flags & table_flags_hideable) || (c.flags & table_column_flags_no_hide)) { c.user_enabled_next = true; }
      if (c.user_enabled != c.user_enabled_next) {
        c.user_enabled = c.user_enabled_next;
        t->is_settings_dirty = true;
      }
      c.enabled = c.user_enabled && !(c.flags & table_column_flags_disabled);
      if ((c.sort_order != -1 && !c.enabled) || (c.sort_order > 0 && !(t->flags & table_flags_sort_multi))) {
        t->is_sort_dirty = true;
      }
      const bool is_fixed = c.is_fixed();
      if ((is_fixed ? c.width_request : c.stretch_weight) < 0.0f) { c.auto_fit_frames = c.keep_drawing_frames = 7; }
      if (!c.enabled) {
        c.place_among_enabled = -1;
        continue;
      }

      c.prev = t->last_enabled;
      c.next = -1;
      (t->last_enabled != -1 ? t->columns[t->last_enabled].next : t->first_enabled) = i;
      t->last_enabled = i;
      c.place_among_enabled = t->enabled_count++;

      if (!c.keep_width_auto && t->instance_now == 0) { c.width_auto = width_auto(t, c); }
      const bool resizable = c.can_resize();
      has_resizable |= resizable;
      if (is_fixed && c.init_width_or_weight > 0.0f && !resizable) { c.width_auto = c.init_width_or_weight; }
      is_fitting |= c.auto_fit_frames != 0;
      if (is_fixed) {
        fixed_auto_max = max_of(fixed_auto_max, c.width_auto);
        fixed++;
      }
      else {
        stretch_auto_sum += c.width_auto;
        stretched++;
      }
    }
    t->enabled_fixed_count = fixed;
    if ((t->flags & table_flags_sortable) && !(t->flags & table_flags_sort_tristate)) {
      bool sorted = false;
      for (const table_column_t& c : t->columns) { sorted |= c.sort_order != -1; }
      t->is_sort_dirty |= !sorted;
    }
    if (is_fitting) {
      if (t->outer != t->inner) { t->inner->skip_items = false; }
      t->is_settings_dirty = true;
    }

    //--- fixed ones get that, the stretched share the rest
    float taken = 0.0f, weights = 0.0f;
    t->first_stretched = t->last_stretched = -1;
    for (int i : t->order) {
      table_column_t& c = t->columns[i];
      if (!c.enabled) { continue; }
      const bool resizable = c.can_resize();
      if (c.is_fixed()) {
        const bool same = sizing == table_flags_sizing_fixed_same && (c.auto_fit_frames != 0 || !resizable);
        if (c.auto_fit_frames != 0 || (!resizable && c.wants_items)) { c.width_request = same ? fixed_auto_max : c.width_auto; }
        // text that is wrapped has no width before it has some room
        if (c.auto_fit_frames > 1 && t->is_initializing && !c.keep_width_auto) {
          c.width_request = max_of(c.width_request, t->min_column_width * 4.0f);
        }
        taken += c.width_request;
      }
      else {
        if (c.auto_fit_frames != 0 || c.stretch_weight < 0.0f || !resizable) {
          c.stretch_weight = c.init_width_or_weight > 0.0f               ? c.init_width_or_weight
                             : sizing == table_flags_sizing_stretch_prop ? c.width_auto / stretch_auto_sum * stretched
                                                                         : 1.0f;
        }
        weights += c.stretch_weight;
        if (t->first_stretched == -1) { t->first_stretched = i; }
        t->last_stretched = i;
      }
      c.keep_width_auto = false;
      taken += around_cell;
    }
    t->stretch_sum = weights;

    const fan::rect_t work = t->work_rect;
    const float spacings = t->outer_padding_x * 2.0f + (t->spacing_x1 + t->spacing_x2) * (t->enabled_count - 1);
    // the bar comes back in the next frame: no jump to and fro
    const float bar = t->scrollbar_y_prev && !t->inner->scrollbar_y ? g.style.ScrollbarSize : 0.0f;
    const bool in_view = (t->flags & table_flags_scroll_x) && t->inner_width == 0.0f;
    const float room = max_of(1.0f, (in_view ? t->inner_clip_rect.get_width() : work.get_width()) - bar) - spacings - taken;
    float left = room;
    for (table_column_t& c : t->columns) {
      if (!c.enabled) { continue; }
      if (c.is_stretched()) {
        c.width_request = trunc_(max_of(room * (c.stretch_weight / weights), t->min_column_width) + 0.01f);
        left -= c.width_request;
      }
      if (c.next == -1 && t->first_stretched != -1) { c.flags |= table_column_flags_no_direct_resize_e; }
      c.width_given = trunc(max_of(c.width_request, t->min_column_width));
    }
    // the pixels lost to rounding, from the right
    if (!(t->flags & table_flags_precise_widths) && weights > 0.0f) {
      for (int o = count - 1; o >= 0 && left >= 1.0f; o--) {
        table_column_t& c = t->columns[t->order[o]];
        if (!c.enabled || !c.is_stretched()) { continue; }
        c.width_request += 1.0f;
        c.width_given += 1.0f;
        left -= 1.0f;
      }
    }

    //--- places
    table_t::instance_t& here = t->instance();
    t->hovered_body = t->hovered_border = -1;
    const fan::rect_t mouse_rect(
      t->outer_rect.min, fan::vec2(t->outer_rect.max.x, max_of(t->outer_rect.max.y, t->outer_rect.min.y + here.outer_height)));
    const id_t active = g.active_id;
    g.active_id = 0; // also while something is held
    const bool is_hovered = item_hoverable(mouse_rect, 0, 0);
    g.active_id = active;
    const float mouse_x = g.io.MousePos.x;

    bool any_items = false;
    float x = work.min.x + t->outer_padding_x - t->spacing_x1;
    for (int i : t->order) {
      table_column_t& c = t->columns[i];
      if (!c.enabled) {
        c.min_x = c.max_x = c.work_min_x = x;
        c.width_given = 0.0f;
        c.clip_rect = fan::rect_t(x, work.min.y, x, FLT_MAX);
        c.clip_rect.clip_with_full(t->inner_clip_rect);
        c.visible = c.wants_items = false;
        c.skip_items = true;
        c.item_width = 1.0f;
        continue;
      }
      const float last_work_x = c.work_min_x;
      c.min_x = x;
      c.width_max = width_max(t, c);
      c.width_given = max_of(min_of(c.width_given, c.width_max), min_of(c.width_request, t->min_column_width));
      c.max_x = x + c.width_given + t->spacing_x1 + t->spacing_x2 + around_cell;
      c.work_min_x = c.min_x + t->cell_padding_x + t->spacing_x1;
      c.work_max_x = c.max_x - t->cell_padding_x - t->spacing_x2;
      c.item_width = trunc(c.width_given * 0.65f);
      c.clip_rect = fan::rect_t(c.min_x, work.min.y, c.max_x, FLT_MAX);
      c.clip_rect.clip_with_full(t->inner_clip_rect);
      c.visible = c.clip_rect.max.x > c.clip_rect.min.x;
      c.wants_items = c.visible || c.auto_fit_frames != 0 || c.keep_drawing_frames != 0;
      c.skip_items = t->host_skip_items;
      any_items |= c.wants_items && !c.skip_items;

      if (is_hovered && mouse_x >= c.clip_rect.min.x && mouse_x < c.clip_rect.max.x) { t->hovered_body = i; }

      if (t->instance_now == 0) {
        c.content_max_x = c.header_max_x = c.header_ideal_max_x = c.work_min_x;
        if (!t->host_skip_items) {
          c.auto_fit_frames >>= 1;
          c.keep_drawing_frames >>= 1;
        }
      }
      else {
        const float moved = c.work_min_x - last_work_x;
        c.content_max_x += moved;
        c.header_max_x += moved;
        c.header_ideal_max_x += moved;
      }
      x = c.max_x;
    }
    // something has to be drawn to know how high the rows are
    if (!any_items && t->first_enabled != -1) {
      t->columns[t->first_enabled].wants_items = true;
      t->columns[t->first_enabled].skip_items = false;
    }

    const float right = t->last_enabled != -1 ? max_of(work.min.x, t->columns[t->last_enabled].clip_rect.max.x) : work.min.x;
    if (is_hovered && t->hovered_body == -1 && mouse_x >= right) { t->hovered_body = count; }
    if (!has_resizable) { t->flags &= ~table_flags_resizable; }
    t->was_active_id_alive = g.active_id_is_alive != 0;
    if (t->last_stretched != -1) { t->flags &= ~table_flags_no_host_extend_x; }
    if (t->flags & table_flags_no_host_extend_x) {
      t->outer_rect.max.x = t->work_rect.max.x = right;
      t->inner_clip_rect.max.x = min_of(t->inner_clip_rect.max.x, right);
    }
    window_t* inner = t->inner;
    inner->parent_work_rect = t->work_rect;
    float bottom = t->outer_rect.max.y;
    if (!(t->flags & table_flags_no_host_extend_y)) {
      bottom = max_of(inner->content_region_rect.max.y, (t->flags & table_flags_scroll_y) ? 0.0f : bottom);
    }
    inner->work_rect.max.y = clamp_of(bottom - g.style.CellPadding.y, inner->work_rect.min.y, inner->work_rect.max.y);

    //--- a channel for each column that is seen, one for all the others
    const bool one = (t->flags & table_flags_no_clip) != 0;
    int channel = 2;
    for (table_column_t& c : t->columns) {
      if (c.visible) { c.channel = one ? 2 : channel++; }
    }
    if (one) { channel = 3; }
    for (table_column_t& c : t->columns) {
      if (!c.visible) { c.channel = channel; }
    }
    t->splitter.split(inner->draw_list, channel + 1);
    t->outer_clip_rect = t->outer->clip_rect;

    if (t->flags & table_flags_resizable) { drag_borders(t); }
    here.header_height = 0.0f;
    t->is_layout_locked = true;
    t->is_using_headers = false;

    t->highlighted = -1;
    if (t->is_menu_open && t->menu_column != -1 && t->is_used_here()) { t->highlighted = t->menu_column; }
    else if ((t->flags & table_flags_highlight_hovered_column) && t->hovered_body != count && t->hovered_border == -1 &&
             (g.active_id == 0 || t->is_active_id_in_table || g.drag_drop_active)) {
      t->highlighted = t->hovered_body;
    }

    draw_menu(t);
    if (t->is_sort_dirty && (t->flags & table_flags_sortable)) { clean_sorting(t); }

    if (one) { t->splitter.set_current_channel(inner->draw_list, 2); }
    else { inner->draw_list->push_clip_rect(inner->inner_clip_rect.min, inner->inner_clip_rect.max, false); }
  }

  //--- rows and cells

  static void end_cell(table_t* t) {
    window_t* w = t->inner;
    table_column_t& c = t->columns[t->current_column];
    float& right = (t->row_flags & table_row_flags_headers) ? c.header_max_x : c.content_max_x;
    right = max_of(right, w->dc.cursor_max_pos.x);
    if (c.enabled) { t->row_y2 = max_of(t->row_y2, w->dc.cursor_max_pos.y + t->row_padding_y); }
    c.item_width = w->dc.item_width;
    t->row_baseline = max_of(t->row_baseline, w->dc.prev_line_text_base_offset);
  }

  static void go_to_cell(table_t* t, int column) {
    if (t->current_column != -1) { end_cell(t); }
    context_t& g = *gui_context;
    window_t* w = t->inner;
    table_column_t& c = t->columns[column];
    t->current_column = column;

    window_temp_data_t& dc = w->dc;
    const float x = c.work_min_x + ((c.flags & table_column_flags_indent_enable) ? t->row_indent : 0.0f);
    dc.cursor_pos = fan::vec2(x, t->row_y1 + t->row_padding_y);
    dc.cursor_max_pos.x = dc.cursor_pos_prev_line.x = x;
    dc.columns_offset = x - w->pos.x - dc.indent;
    dc.curr_line_text_base_offset = t->row_baseline;
    dc.item_width = c.item_width;
    w->work_rect.min = fan::vec2(c.work_min_x, dc.cursor_pos.y);
    w->work_rect.max.x = c.work_max_x;
    w->skip_items = c.skip_items;
    if (c.skip_items) {
      g.last_item_data.id = 0;
      g.last_item_data.status_flags = 0;
    }
    if (!(t->flags & table_flags_no_clip)) { set_window_clip_rect_before_set_channel(w, c.clip_rect); }
    t->splitter.set_current_channel(w->draw_list, c.channel);
  }

  static void set_cell_color(table_t* t, int column, std::uint32_t color) {
    if (t->row_y1 > t->inner_clip_rect.max.y || !t->columns[column].visible) { return; }
    if (t->cell_colors.size == 0 || t->cell_colors.back().column != column) { t->cell_colors.push_back({color, column}); }
    else { t->cell_colors.back().color = color; }
  }

  static fan::rect_t cell_rect(const table_t* t, int column) {
    const table_column_t& c = t->columns[column];
    return fan::rect_t(max_of(c.min_x, t->work_rect.min.x), t->row_y1, min_of(c.max_x, t->work_rect.max.x), t->row_y2);
  }

  void table_end_row(table_t* t) {
    context_t& g = *gui_context;
    if (!t) { t = g.current_table; }
    if (!t || !t->is_inside_row) { return; }
    window_t* w = t->inner;
    if (t->current_column != -1) { end_cell(t); }
    w->dc.cursor_pos.y = t->row_y2;

    const float y1 = t->row_y1, y2 = t->row_y2;
    const bool is_header = (t->row_flags & table_row_flags_headers) != 0,
               after_header = (t->last_row_flags & table_row_flags_headers) != 0;
    if (is_header && (t->current_row == 0 || after_header)) { t->instance().header_height += y2 - y1; }

    if (y2 >= t->inner_clip_rect.min.y && y1 <= t->inner_clip_rect.max.y) {
      std::uint32_t color = 0, border = 0;
      if (t->row_color != no_color) { color = t->row_color; }
      else if (t->flags & table_flags_row_bg) {
        color = get_color_u32((t->row_color_counter & 1) ? col_table_row_bg_alt : col_table_row_bg);
      }
      if (t->current_row > 0 && (t->flags & table_flags_borders_inner_h)) {
        border = after_header ? t->border_strong : t->border_light;
      }

      draw_list_t* list = w->draw_list;
      if (color || border || t->cell_colors.size > 0) {
        if (!(t->flags & table_flags_no_clip)) { list->_CmdHeader.clip_rect = t->outer_clip_rect.to_vec4(); }
        t->splitter.set_current_channel(list, 0);
      }
      fan::rect_t row(t->work_rect.min.x, y1, t->work_rect.max.x, y2);
      row.clip_with(t->inner_clip_rect);
      if (color && row.min.y < row.max.y) { list->add_rect_filled(row.min, row.max, color); }
      for (const table_t::cell_color_t& cell : t->cell_colors) {
        const table_column_t& c = t->columns[cell.column];
        fan::rect_t r = cell_rect(t, cell.column);
        r.clip_with(t->inner_clip_rect);
        r.min.x = max_of(r.min.x, c.clip_rect.min.x);
        r.max.x = min_of(r.max.x, c.max_x);
        if (r.min.y < r.max.y) { list->add_rect_filled(r.min, r.max, cell.color); }
      }
      if (border && y1 >= t->inner_clip_rect.min.y && y1 < t->inner_clip_rect.max.y) {
        list->add_line(fan::vec2(t->inner_clip_rect.min.x, y1), fan::vec2(t->inner_clip_rect.max.x, y1), border, border_size);
      }
    }
    if (!is_header) { t->row_color_counter++; }
    t->is_inside_row = false;
  }

  void table_next_row(table_row_flags_t row_flags, float min_height) {
    context_t& g = *gui_context;
    table_t* t = g.current_table;
    if (!t) { return; }
    if (!t->is_layout_locked) { update_layout(t); }
    table_end_row(t);

    window_t* w = t->inner;
    t->last_row_flags = t->row_flags;
    t->row_flags = row_flags;
    t->row_padding_y = g.style.CellPadding.y;
    t->row_min_height = min_height;
    t->current_row++;
    t->current_column = -1;
    t->row_color = no_color;
    t->cell_colors.resize(0);
    t->is_inside_row = true;
    t->row_baseline = 0.0f;
    t->row_indent = w->dc.indent - t->host_indent;
    t->row_y1 = t->row_y2;

    window_temp_data_t& dc = w->dc;
    dc.prev_line_text_base_offset = 0.0f;
    dc.cursor_pos_prev_line = fan::vec2(dc.cursor_pos.x, dc.cursor_pos.y + t->row_padding_y);
    dc.prev_line_size = dc.curr_line_size = fan::vec2(0.0f, 0.0f);
    dc.is_same_line = dc.is_set_pos = false;
    dc.cursor_max_pos.y = t->row_y1;

    if (row_flags & table_row_flags_headers) {
      if (t->row_y1 <= t->inner_clip_rect.max.y) { t->row_color = get_color_u32(col_table_header_bg); }
      if (t->current_row == 0) { t->is_using_headers = true; }
    }
    t->row_y2 = max_of(t->row_y1 + t->row_padding_y * 2.0f, t->row_y1 + min_height);
    w->skip_items = true; // until a cell
  }

  bool table_next_column() {
    table_t* t = gui_context->current_table;
    if (!t) { return false; }
    if (!t->is_inside_row || t->current_column + 1 >= t->columns.size) { table_next_row(); }
    go_to_cell(t, t->current_column + 1);
    return t->columns[t->current_column].wants_items;
  }

  bool table_set_column_index(int column) {
    table_t* t = gui_context->current_table;
    if (!t || column < 0 || column >= t->columns.size) { return false; }
    if (t->current_column != column) { go_to_cell(t, column); }
    return t->columns[column].wants_items;
  }

  void table_push_background_channel() {
    window_t* w = gui_context->current_window;
    table_t* t = gui_context->current_table;
    t->clip_before_background = w->clip_rect;
    set_window_clip_rect_before_set_channel(w, t->host_clip_rect);
    t->splitter.set_current_channel(w->draw_list, 1);
  }

  void table_pop_background_channel() {
    window_t* w = gui_context->current_window;
    table_t* t = gui_context->current_table;
    set_window_clip_rect_before_set_channel(w, t->clip_before_background);
    t->splitter.set_current_channel(w->draw_list, t->columns[t->current_column].channel);
  }

  //--- headers

  static void draw_header(table_t* t, const char* label) {
    context_t& g = *gui_context;
    window_t* w = g.current_window;
    if (w->skip_items) { return; }
    const int column = t->current_column;
    table_column_t& c = t->columns[column];
    const char* label_end = find_rendered_text_end(label);
    const fan::vec2 label_size = calc_text_size(label, label_end, true);
    const fan::vec2 label_pos = w->dc.cursor_pos;
    const fan::rect_t cell = cell_rect(t, column);
    const float label_height = max_of(label_size.y, t->row_min_height - t->row_padding_y * 2.0f);

    //--- room for the arrow and, when more are sorted, its number
    const bool sortable = (t->flags & table_flags_sortable) && !(c.flags & table_column_flags_no_sort);
    const float arrow_scale = 0.65f;
    float arrow_width = 0.0f, number_width = 0.0f;
    char number[12] = "";
    if (sortable) {
      arrow_width = trunc(g.font_size * arrow_scale + g.style.FramePadding.x);
      if (c.sort_order > 0) {
        format_string(number, sizeof(number), "%d", c.sort_order + 1);
        number_width = g.style.ItemInnerSpacing.x + calc_text_size(number).x;
      }
    }
    const float right = label_pos.x + label_size.x + number_width + arrow_width;
    c.header_max_x = max_of(c.header_max_x, sortable && c.sort_order != -1 ? cell.max.x : min_of(right, cell.max.x));
    c.header_ideal_max_x = max_of(c.header_ideal_max_x, right);

    const id_t id = w->get_id(label);
    const fan::rect_t bb(
      cell.min, fan::vec2(cell.max.x, max_of(cell.max.y, cell.min.y + label_height + g.style.CellPadding.y * 2.0f)));
    item_size(fan::vec2(0.0f, label_height));
    if (!item_add(bb, id)) { return; }

    bool hovered, held;
    const bool pressed = button_behavior(bb, id, &hovered, &held, button_flags_allow_overlap);
    if (held || hovered || t->highlighted == column) {
      set_cell_color(t, column, get_color_u32(held ? col_header_active : hovered ? col_header_hovered : col_header));
    }
    render_nav_cursor(bb, id, nav_render_cursor_flags_compact | nav_render_cursor_flags_no_rounding);
    if (held) { t->held_header = column; }
    w->dc.cursor_pos.y -= g.style.ItemSpacing.y * 0.5f;

    // dragged over its neighbour they change places
    if (held && (t->flags & table_flags_reorderable) && is_mouse_dragging(0) && !g.drag_drop_active) {
      t->reordered = column;
      t->instance_used = t->instance_now;
      const float dx = g.io.MouseDelta.x, x = g.io.MousePos.x;
      const int dir = dx < 0.0f && x < cell.min.x ? -1 : dx > 0.0f && x > cell.max.x ? 1 : 0;
      const int other = dir < 0 ? c.prev : dir > 0 ? c.next : -1;
      if (other != -1 && !((c.flags | t->columns[other].flags) & table_column_flags_no_reorder)) { t->reorder_dir = dir; }
    }

    const float text_right = max_of(cell.max.x - arrow_width - number_width, label_pos.x);
    if (sortable) {
      if (c.sort_order != -1) {
        float x = max_of(cell.min.x, cell.max.x - arrow_width - number_width);
        if (c.sort_order > 0) {
          push_style_color(col_text, get_color_u32(col_text, 0.70f));
          render_text(fan::vec2(x + g.style.ItemInnerSpacing.x, label_pos.y), number);
          pop_style_color();
          x += number_width;
        }
        render_arrow(w->draw_list, fan::vec2(x, label_pos.y), get_color_u32(col_text),
          c.sort_direction == sort_direction_ascending ? dir_up : dir_down, arrow_scale);
      }
      if (pressed && t->reordered != column) { sort_clicked(t, column, g.io.KeyShift); }
    }

    render_text_ellipsis(w->draw_list, label_pos, fan::vec2(text_right, label_pos.y + label_height + g.style.FramePadding.y),
      text_right, text_right, label, label_end, &label_size);
    if (label_size.x > text_right - label_pos.x && hovered && g.active_id == 0 && is_item_hovered(hovered_flags_for_tooltip)) {
      set_tooltip("%.*s", (int)(label_end - label), label);
    }
    if (is_mouse_released(1) && is_item_hovered()) { open_menu(t, column); }
    g_test_info(id, label);
  }

  void table_headers_row() {
    context_t& g = *gui_context;
    table_t* t = g.current_table;
    if (!t) { return; }
    if (!t->is_layout_locked) { update_layout(t); }

    float height = g.font_size;
    for (int i = 0; i < t->columns.size; i++) {
      const table_column_t& c = t->columns[i];
      // one line is as high as the font, only more need measuring
      if (c.enabled && !(c.flags & table_column_flags_no_header_label) && strchr(t->name(i), '\n')) {
        height = max_of(height, calc_text_size(t->name(i)).y);
      }
    }
    height += g.style.CellPadding.y * 2.0f;

    table_next_row(table_row_flags_headers, height);
    const float y = t->inner->dc.cursor_pos.y;
    if (t->host_skip_items) { return; }
    for (int i = 0; i < t->columns.size; i++) {
      if (!table_set_column_index(i)) { continue; }
      push_id(i);
      draw_header(t, (t->columns[i].flags & table_column_flags_no_header_label) ? "" : t->name(i));
      pop_id();
    }
    // right of the last one
    if (is_mouse_released(1) && t->hovered_body == t->columns.size && g.io.MousePos.y >= y && g.io.MousePos.y < y + height) {
      open_menu(t, t->columns.size);
    }
  }

  //--- end

  static void draw_borders(table_t* t) {
    if (!t->outer->clip_rect.overlaps(t->outer_rect)) { return; }
    draw_list_t* list = t->inner->draw_list;
    t->splitter.set_current_channel(list, 0);
    list->push_clip_rect(t->outer->clip_rect.min, t->outer->clip_rect.max, false);

    auto line = [&](const fan::vec2& from, const fan::vec2& to, std::uint32_t color) {
      list->add_line(from, to, color, border_size);
    };

    const float y1 = max_of(t->inner_rect.min.y, t->work_rect.min.y) + ((t->flags & table_flags_borders_outer_h) ? 1.0f : 0.0f);
    const float y2_body = t->inner_rect.max.y;
    const float y2_head = t->is_using_headers ? min_of(y2_body, t->work_rect.min.y + t->instance().header_height) : y1;
    const bool only_header = (t->flags & (table_flags_no_borders_in_body | table_flags_no_borders_in_body_until_resize)) != 0;
    if (t->flags & table_flags_borders_inner_v) {
      for (int i : t->order) {
        const table_column_t& c = t->columns[i];
        const bool hovered = t->hovered_border == i, resized = t->resized == i && t->is_used_here();
        if (!c.enabled || (c.max_x > t->inner_clip_rect.max.x && !resized) || c.max_x <= c.clip_rect.min.x) { continue; }
        // the last one only has a border that can be dragged
        if (c.next == -1 && !c.can_drag() &&
            ((t->flags & table_flags_sizing_mask) != table_flags_sizing_fixed_same ||
              (t->flags & table_flags_no_host_extend_x))) {
          continue;
        }
        const float y2 = hovered || resized || !only_header ? y2_body : y2_head;
        const std::uint32_t col = resized       ? get_color_u32(col_separator_active)
                                  : hovered     ? get_color_u32(col_separator_hovered)
                                  : only_header ? t->border_strong
                                                : t->border_light;
        if (y2 > y1) { line(fan::vec2(c.max_x, y1), fan::vec2(c.max_x, y2), col); }
      }
    }

    const fan::rect_t& r = t->outer_rect;
    const int outer = t->flags & table_flags_borders_outer;
    if (outer == table_flags_borders_outer) { list->add_rect(r.min, r.max, t->border_strong, 0.0f, 0, border_size); }
    else if (outer == table_flags_borders_outer_v) {
      line(r.min, r.get_bl(), t->border_strong);
      line(r.get_tr(), r.max, t->border_strong);
    }
    else if (outer == table_flags_borders_outer_h) {
      line(r.min, r.get_tr(), t->border_strong);
      line(r.get_bl(), r.max, t->border_strong);
    }
    // below the last row
    const float y = t->row_y2;
    if ((t->flags & table_flags_borders_inner_h) && y < r.max.y && y >= t->inner_clip_rect.min.y &&
        y < t->inner_clip_rect.max.y) {
      line(fan::vec2(t->inner_clip_rect.min.x, y), fan::vec2(t->inner_clip_rect.max.x, y), t->border_light);
    }
    list->pop_clip_rect();
  }

  // Columns whose content fits need no clipping of their own: with the same clip rect they become one draw
  static void join_channels(table_t* t) {
    struct joined_t {
      draw_cmd_t* cmd;
      int channel;
    };
    static vector_t<joined_t> joined;
    joined.resize(0);
    vector_t<draw_channel_t>& channels = t->splitter._Channels;
    fan::rect_t all(FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (const table_column_t& c : t->columns) {
      const bool fits = (c.flags & table_column_flags_no_clip) || max_of(c.content_max_x, c.header_max_x) <= c.clip_rect.max.x;
      if (!c.visible || !fits) { continue; }
      draw_cmd_t* only = NULL;
      int drawn = 0;
      for (draw_cmd_t& cmd : channels[c.channel]._CmdBuffer) {
        if (cmd.user_callback) { drawn = 2; }
        if (cmd.elem_count > 0) { only = &cmd, drawn++; }
      }
      if (drawn != 1) { continue; }
      joined.push_back({only, c.channel});
      all.add(fan::rect_t(only->clip_rect));
    }
    if (all.is_inverted()) { return; }
    all.min = min_of(all.min, t->host_clip_rect.min);
    all.max.x = max_of(all.max.x, t->host_clip_rect.max.x);
    if (!(t->flags & table_flags_no_host_extend_y)) { all.max.y = max_of(all.max.y, t->host_clip_rect.max.y); }

    // these first, their channels are in rising order
    int first = 2;
    for (const joined_t& j : joined) {
      j.cmd->clip_rect = all.to_vec4();
      if (j.channel != first) {
        char moved[sizeof(draw_channel_t)];
        memcpy(moved, (void*)&channels[j.channel], sizeof(moved));
        memmove((void*)&channels[first + 1], (void*)&channels[first], sizeof(draw_channel_t) * (size_t)(j.channel - first));
        memcpy((void*)&channels[first], moved, sizeof(moved));
      }
      first++;
    }
  }

  void end_table() {
    context_t& g = *gui_context;
    table_t* t = g.current_table;
    if (!t) { return; }
    if (!t->is_layout_locked) { update_layout(t); }
    table_end_row(t);

    const table_flags_t flags = t->flags;
    window_t* inner = t->inner;
    window_t* outer = t->outer;
    window_temp_data_t& dc = inner->dc;
    if ((flags & table_flags_context_menu_in_body) && t->hovered_body != -1 && !is_any_item_hovered() &&
        is_mouse_released(mouse_button_right)) {
      open_menu(t, t->hovered_body);
    }

    //--- how large it became
    dc.prev_line_size = t->old_prev_line_size;
    dc.curr_line_size = t->old_curr_line_size;
    dc.cursor_max_pos = t->old_cursor_max_pos;
    const float content_y = t->row_y2;
    if (inner != outer) { dc.cursor_max_pos.y = content_y; }
    else if (!(flags & table_flags_no_host_extend_y)) {
      t->outer_rect.max.y = t->inner_rect.max.y = max_of(t->outer_rect.max.y, content_y);
    }
    t->work_rect.max.y = max_of(t->work_rect.max.y, t->outer_rect.max.y);
    t->instance().outer_height = t->outer_rect.get_height();
    if (flags & table_flags_scroll_x) {
      float x = dc.cursor_max_pos.x;
      if (t->last_enabled != -1) {
        x = max_of(x, t->columns[t->last_enabled].work_max_x + t->cell_padding_x + t->outer_padding_x -
                        ((flags & table_flags_borders_outer_v) ? border_size : 0.0f));
      }
      if (t->resized != -1) {
        x = max_of(x, t->resize_keep_x2); // it does not scroll while a border is dragged
      }
      dc.cursor_max_pos.x = x;
    }

    //--- all channels into one list
    if (!(flags & table_flags_no_clip)) { inner->draw_list->pop_clip_rect(); }
    inner->clip_rect = fan::rect_t(inner->draw_list->_ClipRectStack.back());
    if (flags & table_flags_borders) { draw_borders(t); }
    t->splitter.set_current_channel(inner->draw_list, 0);
    if (!(flags & table_flags_no_clip)) { join_channels(t); }
    t->splitter.merge(inner->draw_list);

    //--- how wide it would like to be
    float fixed = 0.0f, stretched = 0.0f, stretched_least = 0.0f;
    for (const table_column_t& c : t->columns) {
      if (!c.enabled) { continue; }
      const bool is_fixed = c.is_fixed(), resizable = c.can_resize();
      const float w = is_fixed && resizable ? c.width_request : width_auto(t, c);
      (is_fixed ? fixed : stretched) += w;
      if (!is_fixed && !resizable) { stretched_least = max_of(stretched_least, w / (c.stretch_weight / t->stretch_sum)); }
    }
    const float auto_fit_width = t->outer_padding_x * 2.0f + (t->spacing_x1 + t->spacing_x2) * (t->enabled_count - 1) +
                                 t->cell_padding_x * 2.0f * t->enabled_count + fixed + max_of(stretched, stretched_least);

    //--- a column just resized stays in view
    if (!(flags & table_flags_scroll_x) && inner != outer) { inner->scroll.x = 0.0f; }
    else if (t->last_resized != -1 && t->resized == -1 && inner->scrollbar_x && t->is_used_here()) {
      const float neighbour = t->min_column_width + t->cell_padding_x * 2.0f;
      const table_column_t& c = t->columns[t->last_resized];
      if (c.max_x < t->inner_clip_rect.min.x) { set_scroll_from_pos_x(inner, c.max_x - inner->pos.x - neighbour, 1.0f); }
      else if (c.max_x > t->inner_clip_rect.max.x) { set_scroll_from_pos_x(inner, c.max_x - inner->pos.x + neighbour, 1.0f); }
    }
    if (t->resized != -1 && t->is_used_here()) {
      const float x = g.io.MousePos.x - g.active_id_click_offset.x + resize_half_width;
      t->resized_next_width = trunc(x - t->columns[t->resized].min_x - t->spacing_x1 - t->cell_padding_x * 2.0f);
    }
    t->is_active_id_in_table = g.active_id_is_alive != 0 && !t->was_active_id_alive;

    if (t->instance_now > 0) { pop_id(); }
    pop_id();

    //--- back to the window it is in
    const float old_max_x = outer->dc.cursor_max_pos.x, old_max_y = outer->dc.cursor_max_pos.y;
    inner->work_rect = t->old_work_rect;
    inner->parent_work_rect = t->old_parent_work_rect;
    inner->skip_items = t->host_skip_items;
    outer->dc.cursor_pos = t->outer_rect.min;
    outer->dc.item_width = t->old_item_width;
    outer->dc.item_width_stack.size = t->old_item_width_stack_size;
    outer->dc.columns_offset = t->old_columns_offset;
    g.table_stack.find_erase(t);
    g.current_table = NULL;
    if (inner != outer) {
      dc.has_nav_items = true; // the keyboard can scroll it
      end_child();
    }
    else {
      item_size(t->outer_rect.get_size());
      item_add(t->outer_rect, 0);
    }

    // a window that fits its content goes by the columns, not by what they were stretched to
    window_temp_data_t& odc = outer->dc;
    const float right = t->outer_rect.min.x + auto_fit_width;
    if (flags & table_flags_no_host_extend_x) { odc.cursor_max_pos.x = max_of(old_max_x, right); }
    else if (t->user_outer_size.x <= 0.0f) {
      const float bar = (flags & table_flags_scroll_y) ? inner->scrollbar_sizes.x : 0.0f;
      odc.ideal_max_pos.x = max_of(odc.ideal_max_pos.x, right + bar - t->user_outer_size.x);
      odc.cursor_max_pos.x = max_of(old_max_x, min_of(t->outer_rect.max.x, right + bar));
    }
    else { odc.cursor_max_pos.x = max_of(old_max_x, t->outer_rect.max.x); }
    if (t->user_outer_size.y <= 0.0f) {
      const float bar = (flags & table_flags_scroll_x) ? inner->scrollbar_sizes.y : 0.0f;
      odc.ideal_max_pos.y = max_of(odc.ideal_max_pos.y, content_y + bar - t->user_outer_size.y);
      odc.cursor_max_pos.y = max_of(old_max_y, min_of(t->outer_rect.max.y, content_y + bar));
    }
    else { odc.cursor_max_pos.y = max_of(old_max_y, t->outer_rect.max.y); }

    if (t->is_settings_dirty) { save_settings(t); }
    t->is_initializing = false;
    g.current_table = table_of_window(outer);
  }

  //------------------------------------------------------- the older columns

  struct old_columns_t {
    struct column_t {
      float offset = 0.0f, offset_before = 0.0f;
      fan::rect_t clip_rect;
    }; // offset: 0..1 of the width, before: as the drag began

    id_t id = 0;
    bool has_borders = true, is_resized = false;
    int current = 0, count = 1;
    float min_x = 0.0f, max_x = 0.0f, line_min_y = 0.0f, line_max_y = 0.0f;
    float host_cursor_pos_y = 0.0f, host_cursor_max_pos_x = 0.0f;
    fan::rect_t host_clip_rect, host_parent_work_rect, clip_before_background;
    vector_t<column_t> columns; // one more than there are, for the right edge
    draw_list_splitter_t splitter;

    float offset(int n) const { return lerp_of(min_x, max_x, columns[n].offset); }
  };

  void columns_forget(window_t* window) { window->columns_storage.clear_delete(); }

  static void set_column_offset(old_columns_t* c, int n, float offset) {
    // the ones after it keep their width
    const float least = gui_context->style.ColumnsMinSpacing;
    const bool has_next = n < c->count - 1;
    float width = 0.0f;
    if (has_next) {
      width = (c->is_resized ? c->columns[n + 1].offset_before - c->columns[n].offset_before
                             : c->columns[n + 1].offset - c->columns[n].offset) *
              (c->max_x - c->min_x);
    }
    offset = min_of(offset, c->max_x - least * (c->count - n));
    c->columns[n].offset = (offset - c->min_x) / (c->max_x - c->min_x);
    if (has_next) { set_column_offset(c, n + 1, offset + max_of(least, width)); }
  }

  static void columns_at(window_t* w, old_columns_t* c) {
    const float x1 = c->offset(c->current), x2 = c->offset(c->current + 1);
    push_item_width((x2 - x1) * 0.65f);
    w->dc.cursor_pos.x = trunc_(w->pos.x + w->dc.indent + w->dc.columns_offset);
    w->work_rect.max.x = w->pos.x + x2 - gui_context->style.ItemSpacing.x;
  }

  static void begin_columns(const char* str_id, int count, bool borders) {
    context_t& g = *gui_context;
    window_t* w = get_current_window();
    push_id(0x11223347 + (str_id ? 0 : count));
    const id_t id = w->get_id(str_id ? str_id : "columns");
    pop_id();
    old_columns_t* c = NULL;
    for (old_columns_t* had : w->columns_storage) {
      if (had->id == id) { c = had; }
    }
    if (!c) {
      w->columns_storage.push_back(c = new_<old_columns_t>());
      c->id = id;
    }
    c->current = 0;
    c->count = count;
    c->has_borders = borders;
    w->dc.current_columns = c;
    c->host_cursor_pos_y = w->dc.cursor_pos.y;
    c->host_cursor_max_pos_x = w->dc.cursor_max_pos.x;
    c->host_clip_rect = w->clip_rect;
    c->host_parent_work_rect = w->parent_work_rect;
    w->parent_work_rect = w->work_rect;

    const float padding = g.style.ItemSpacing.x, beyond = max_of(padding - w->WindowPadding.x, 0.0f);
    const float max_1 = w->work_rect.max.x + padding - beyond;
    const float max_2 = w->work_rect.max.x + trunc(max_of(w->WindowPadding.x * 0.5f, w->WindowBorderSize));
    c->min_x = w->dc.indent - padding + beyond;
    c->max_x = max_of(min_of(max_1, max_2) - w->pos.x, c->min_x + 1.0f);
    c->line_min_y = c->line_max_y = w->dc.cursor_pos.y;
    if (c->columns.size != count + 1) {
      c->columns.resize(0);
      c->columns.resize(count + 1, old_columns_t::column_t());
      for (int n = 0; n <= count; n++) { c->columns[n].offset = n / (float)count; }
    }
    for (int n = 0; n < count; n++) {
      fan::rect_t& r = c->columns[n].clip_rect;
      r = fan::rect_t(round(w->pos.x + c->offset(n)), -FLT_MAX, round(w->pos.x + c->offset(n + 1) - 1.0f), FLT_MAX);
      r.clip_with_full(w->clip_rect);
    }
    if (count > 1) {
      c->splitter.split(w->draw_list, 1 + count);
      c->splitter.set_current_channel(w->draw_list, 1);
      push_clip_rect(c->columns[0].clip_rect.min, c->columns[0].clip_rect.max, false);
    }
    w->dc.columns_offset = beyond;
    columns_at(w, c);
    w->work_rect.max.y = w->content_region_rect.max.y;
  }

  static void end_columns() {
    context_t& g = *gui_context;
    window_t* w = get_current_window();
    old_columns_t* c = w->dc.current_columns;
    pop_item_width();
    if (c->count > 1) {
      pop_clip_rect();
      c->splitter.merge(w->draw_list);
    }
    c->line_max_y = max_of(c->line_max_y, w->dc.cursor_pos.y);
    w->dc.cursor_pos.y = c->line_max_y;
    w->dc.cursor_max_pos.x = c->host_cursor_max_pos_x;

    int dragged = -1;
    if (c->has_borders && !w->skip_items) {
      const float y1 = max_of(c->host_cursor_pos_y, w->clip_rect.min.y), y2 = min_of(w->dc.cursor_pos.y, w->clip_rect.max.y);
      for (int n = 1; n < c->count; n++) {
        const float x = w->pos.x + c->offset(n);
        const fan::rect_t r(x - resize_half_width, y1, x + resize_half_width, y2);
        const id_t id = c->id + (id_t)n;
        if (!item_add(r, id, NULL, item_flags_no_nav)) { continue; }
        bool hovered = false, held = false;
        button_behavior(r, id, &hovered, &held);
        if (hovered || held) { set_mouse_cursor(mouse_cursor_resize_ew); }
        if (held) { dragged = n; }
        const float xi = trunc_(x);
        w->draw_list->add_line(fan::vec2(xi, y1 + 1.0f), fan::vec2(xi, y2),
          get_color_u32(held      ? col_separator_active
                        : hovered ? col_separator_hovered
                                  : col_separator));
      }
    }
    if (dragged != -1) {
      if (!c->is_resized) {
        for (old_columns_t::column_t& column : c->columns) { column.offset_before = column.offset; }
      }
      c->is_resized = true;
      const float x = g.io.MousePos.x - g.active_id_click_offset.x + resize_half_width - w->pos.x;
      set_column_offset(c, dragged, max_of(x, c->offset(dragged - 1) + g.style.ColumnsMinSpacing));
    }
    c->is_resized = dragged != -1;

    w->work_rect = w->parent_work_rect;
    w->parent_work_rect = c->host_parent_work_rect;
    w->dc.current_columns = NULL;
    w->dc.columns_offset = 0.0f;
    w->dc.cursor_pos.x = trunc_(w->pos.x + w->dc.indent);
  }

  void columns(int count, const char* id, bool borders) {
    old_columns_t* c = get_current_window()->dc.current_columns;
    if (c && c->count == count && c->has_borders == borders) { return; }
    if (c) { end_columns(); }
    if (count > 1) { begin_columns(id, count, borders); }
  }

  void next_column() {
    context_t& g = *gui_context;
    window_t* w = get_current_window();
    old_columns_t* c = w->dc.current_columns;
    if (w->skip_items || !c) { return; }
    c->current = (c->current + 1) % c->count;
    pop_item_width();
    set_window_clip_rect_before_set_channel(w, c->columns[c->current].clip_rect);
    c->splitter.set_current_channel(w->draw_list, c->current + 1);

    c->line_max_y = max_of(c->line_max_y, w->dc.cursor_pos.y);
    const float padding = g.style.ItemSpacing.x;
    if (c->current > 0) { w->dc.columns_offset = c->offset(c->current) - w->dc.indent + padding; }
    else {
      w->dc.columns_offset = max_of(padding - w->WindowPadding.x, 0.0f);
      w->dc.is_same_line = false;
      c->line_min_y = c->line_max_y;
    }
    w->dc.cursor_pos.y = c->line_min_y;
    w->dc.curr_line_size = fan::vec2(0.0f, 0.0f);
    w->dc.curr_line_text_base_offset = 0.0f;
    columns_at(w, c);
  }

  float get_column_width(int n) {
    const old_columns_t* c = gui_context->current_window->dc.current_columns;
    if (!c) { return get_content_region_avail().x; }
    if (n < 0) { n = c->current; }
    return (c->columns[n + 1].offset - c->columns[n].offset) * (c->max_x - c->min_x);
  }

  void set_column_width(int n, float width) {
    old_columns_t* c = gui_context->current_window->dc.current_columns;
    if (!c) { return; }
    if (n < 0) { n = c->current; }
    set_column_offset(c, n + 1, c->offset(n) + width);
  }

  void push_columns_background() {
    window_t* w = gui_context->current_window;
    old_columns_t* c = w->dc.current_columns;
    if (!c || c->count == 1) { return; }
    c->clip_before_background = w->clip_rect;
    set_window_clip_rect_before_set_channel(w, c->host_clip_rect);
    c->splitter.set_current_channel(w->draw_list, 0);
  }

  void pop_columns_background() {
    window_t* w = gui_context->current_window;
    old_columns_t* c = w->dc.current_columns;
    if (!c || c->count == 1) { return; }
    set_window_clip_rect_before_set_channel(w, c->clip_before_background);
    c->splitter.set_current_channel(w->draw_list, c->current + 1);
  }

  //------------------------------------------------------- long lists

  // The first step draws one row to know its height, then those in view and those asked for.
  // step_no: 0 nothing yet, 1 the first row was drawn, 2 the ranges are known

  void list_clipper_t::begin(int items_count, float items_height) {
    Ctx = gui_context;
    table_end_row(NULL);
    start_pos_y = Ctx->current_window->dc.cursor_pos.y;
    this->items_height = items_height;
    this->items_count = items_count;
    display_start = -1;
    display_end = 0;
    step_no = range_count = range_no = 0;
    include = fan::vec2(-1, -1);
  }

  void list_clipper_t::include_items_by_index(int begin, int end) {
    if (begin >= end) { return; }
    const bool first = include.x < 0.0f;
    include = fan::vec2(first ? (float)begin : min_of(include.x, (float)begin), max_of(include.y, (float)end));
  }

  // as if all rows before it had been drawn
  void list_clipper_t::seek_cursor_for_item(int i) {
    window_t* w = Ctx->current_window;
    const float spacing = Ctx->style.ItemSpacing.y;
    const float y = (float)((double)start_pos_y + (double)i * items_height), skipped = y - w->dc.cursor_pos.y;
    w->dc.cursor_pos.y = y;
    w->dc.cursor_max_pos.y = max_of(w->dc.cursor_max_pos.y, y - spacing);
    w->dc.cursor_pos_prev_line.y = y - items_height;
    w->dc.prev_line_size.y = items_height - spacing;
    if (old_columns_t* c = w->dc.current_columns) { c->line_min_y = y; }
    if (table_t* t = Ctx->current_table) {
      table_end_row(t);
      t->row_y2 = w->dc.cursor_pos.y = y;
      t->row_color_counter += (int)(skipped / items_height + 0.5f);
    }
  }

  static id_t clipper_id(window_t* w) { return hash_str("##ListClipper", 0, w->id_stack.back()); }

  void list_clipper_t::end() {
    if (items_count < 0) { return; }
    context_t& g = *Ctx;
    window_t* w = g.current_window;
    if (items_count < INT_MAX && display_start >= 0 && items_height > 0.0f) {
      // the row the keyboard is on is drawn next time too, wherever the list is scrolled to
      int row = -1;
      if (g.nav_id != 0) {
        for (int i = g.nav_items.size - 1; i >= 0 && row == -1; i--) {
          if (g.nav_items[i].id == g.nav_id && g.nav_items[i].window == w) {
            row = (int)floor((g.nav_items[i].rect.get_center().y - start_pos_y) / items_height);
          }
        }
      }
      const bool in_list = row >= 0 && row < items_count;
      if (in_list || w->state_storage.get_int(clipper_id(w)) != 0) {
        w->state_storage.set_int(clipper_id(w), in_list ? row + 1 : 0);
      }
      seek_cursor_for_item(items_count);
    }
    items_count = -1;
  }

  bool list_clipper_t::step() {
    if (items_count < 0) { return false; }
    context_t& g = *Ctx;
    window_t* w = g.current_window;
    table_end_row(NULL);
    if (items_count == 0 || (g.current_table ? g.current_table->host_skip_items : w->skip_items)) {
      end();
      return false;
    }

    if (step_no == 0) {
      start_pos_y = w->dc.cursor_pos.y;
      if (items_height <= 0.0f) {
        display_start = 0;
        display_end = 1;
        step_no = 1;
        return true;
      }
    }
    if (step_no == 1) {
      items_height = w->dc.cursor_pos.y - start_pos_y;
      if (std::fabs(w->dc.cursor_pos.y) >= 8388608.0f) { // too far down for a float to tell
        items_height = w->dc.prev_line_size.y + g.style.ItemSpacing.y;
      }
      if (items_height <= 0.0f) {
        end();
        return false;
      }
    }
    const int drawn = display_end;
    if (step_no < 2) {
      step_no = 2;
      auto add = [&](int from, int to) {
        from = clamp_of(from, drawn, items_count - 1);
        to = clamp_of(to, from + 1, items_count);
        ranges[range_count++] = fan::vec2((float)from, (float)to);
      };
      // with the keyboard one more on each side, to go to
      const int more = g.nav_id != 0 && g.nav_window && g.nav_window->root_window == w->root_window ? 1 : 0;
      const double top = ((double)w->clip_rect.min.y - w->dc.cursor_pos.y) / items_height,
                   bottom = ((double)w->clip_rect.max.y - w->dc.cursor_pos.y) / items_height;
      add(drawn + (int)top - more, drawn + (int)(bottom + 0.999999f) + more);
      if (include.x >= 0.0f) { add((int)include.x, (int)include.y); }
      const int row = g.nav_id != 0 ? w->state_storage.get_int(clipper_id(w)) : 0;
      if (row > 0 && row <= items_count) { add(row - 1, row); }

      // in order, those that touch are one
      std::sort(ranges, ranges + range_count, [](const fan::vec2& a, const fan::vec2& b) { return a.x < b.x; });
      int n = 0;
      for (int i = 1; i < range_count; i++) {
        if (ranges[i].x <= ranges[n].y) { ranges[n].y = max_of(ranges[n].y, ranges[i].y); }
        else { ranges[++n] = ranges[i]; }
      }
      range_count = n + 1;
    }

    while (range_no < range_count) {
      const fan::vec2 r = ranges[range_no++];
      display_start = max_of((int)r.x, drawn);
      display_end = min_of((int)r.y, items_count);
      if (display_start >= display_end) {
        display_end = drawn;
        continue;
      }
      if (display_start > drawn) { seek_cursor_for_item(display_start); }
      return true;
    }
    end();
    return false;
  }
}
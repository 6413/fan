// Text that can be typed in: one line, many lines, numbers

module;

#include <stdio.h>
#include <string.h>

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  //------------------------------------------------------- the text being edited

  // One at a time, it stays after the field is left until another one is typed in.
  // All positions are bytes and at the beginning of a character
  struct input_text_state_t {
    struct change_t {
      int at, old, new_;
      char* text; // what was there, then what is there now
    };

    id_t id = 0;
    input_text_flags_t flags = 0;
    vector_t<char> text, before; // before: as it was when the field was entered
    const char* src = NULL; // what is shown: text, or the program's own when it is read only
    int len = 0, capacity = 0;
    int caret = 0, from = 0, to = 0; // the selection, to is where the caret is
    float wanted_x = -1.0f; // up and down try to stay in this column
    vector_t<change_t> changes;
    int done = 0; // changes after this one were undone
    fan::vec2 scroll{};
    float blink = 0.0f;
    bool single_line = true, follow = false, edited = false;
    bool keep_all_selected = false; // until the mouse button is up
    bool held = false; // it was active when last drawn
    id_t left_id = 0; // left with something typed that its program may not have yet
    vector_t<char> left_text;

    ~input_text_state_t() { forget_from(0); }

    //--- characters
    int next(int i) const {
      unsigned int c;
      return i >= len ? len : min_of(len, i + max_of(1, text_char_from_utf8(&c, src + i, src + len)));
    }
    int prev(int i) const { return i <= 0 ? 0 : (int)(text_find_previous_utf8_codepoint(src, src + i) - src); }
    unsigned int at(int i) const {
      unsigned int c = 0;
      if (i < len) { text_char_from_utf8(&c, src + i, src + len); }
      return c;
    }
    int line_begin(int i) const {
      while (!single_line && i > 0 && src[i - 1] != '\n') { i--; }
      return single_line ? 0 : i;
    }
    int line_end(int i) const {
      const char* e = single_line ? NULL : (const char*)memchr(src + i, '\n', (size_t)(len - i));
      return e ? (int)(e - src) : len;
    }

    //--- words. A hidden password is one
    static bool separates(unsigned int c) {
      static constexpr std::u32string_view all =
        U",.;(){}[]|!\\/\n\r\u3001\u3002\uFF1B\uFF08\uFF09\uFF5B\uFF5D\u300C\u300D\uFF5C\uFF01\uFFE5\u30FB\uFF0F";
      return all.find((char32_t)c) != all.npos;
    }
    // a word begins here, or ends
    bool word_edge(int i, bool end) const {
      if ((flags & input_text_flags_password) || i <= 0) { return false; }
      const unsigned int before = at(prev(i)), now = at(i);
      const bool now_sep = separates(now), before_sep = separates(before);
      const bool now_blank = char_is_blank_w(now), before_blank = char_is_blank_w(before);
      if (end) { return (now_blank && !before_sep && !before_blank) || (before_sep && !now_sep); }
      return ((before_blank || before_sep) && !now_sep && !now_blank) || (now_sep && !before_sep);
    }
    int word_left(int i) const {
      do { i = prev(i); } while (i > 0 && !word_edge(i, false));
      return i;
    }
    int word_right(int i, bool to_end) const {
      do { i = next(i); } while (i < len && !word_edge(i, to_end));
      return i;
    }

    //--- selection
    bool selected() const { return from != to; }
    int first() const { return min_of(from, to); }
    int last() const { return max_of(from, to); }
    void select_all() {
      from = 0;
      caret = to = len;
      wanted_x = -1.0f;
    }
    void clamp() {
      caret = min_of(caret, len);
      from = min_of(from, len);
      to = min_of(to, len);
    }
    // the caret is seen for a while before it blinks
    void wake() {
      blink = -0.30f;
      follow = true;
    }
    void go(int i, bool select) {
      if (!select) { from = i; }
      else if (!selected()) { from = caret; }
      caret = to = i;
      wanted_x = -1.0f;
    }

    //--- changes
    void forget_from(int n) {
      for (int i = n; i < changes.size; i++) { release(changes[i].text); }
      changes.resize(n);
      done = min_of(done, n);
    }
    void remember(int at, const char* old_text, int old_len, const char* new_text, int new_len) {
      forget_from(done);
      if (changes.size >= 1000) {
        release(changes[0].text);
        changes.erase(changes.data);
      }
      change_t c = {at, old_len, new_len, (char*)allocate((size_t)(old_len + new_len + 1))};
      memcpy(c.text, old_text, (size_t)old_len);
      memcpy(c.text + old_len, new_text, (size_t)new_len);
      changes.push_back(c);
      done = changes.size;
    }
    void swap_text(int at, int old_len, const char* now, int new_len) {
      if (len - old_len + new_len + 1 > text.size) { text.resize(len - old_len + max_of(new_len, 32) + 1); }
      src = text.data;
      memmove(text.data + at + new_len, text.data + at + old_len, (size_t)(len - at - old_len));
      memcpy(text.data + at, now, (size_t)new_len);
      len += new_len - old_len;
      text[len] = 0;
      edited = true;
    }
    void replace(int at, int old_len, const char* text, int new_len) {
      // no room for the new text: only the old one goes
      if (!(flags & input_text_flags_callback_resize) && len - old_len + new_len + 1 > capacity) { new_len = 0; }
      if (old_len == 0 && new_len == 0) { return; }
      remember(at, src + at, old_len, text, new_len);
      swap_text(at, old_len, text, new_len);
      go(at + new_len, false);
    }
    void remove_selected() {
      clamp();
      replace(first(), last() - first(), "", 0);
    }
    void type(const char* text, int len) {
      clamp();
      if (selected()) { replace(first(), last() - first(), text, len); }
      else if ((flags & input_text_flags_always_overwrite) && caret < this->len) {
        replace(caret, next(caret) - caret, text, len);
      }
      else { replace(caret, 0, text, len); }
    }
    void type(unsigned int c) {
      char utf8[5];
      text_char_to_utf8(utf8, c);
      type(utf8, (int)strlen(utf8));
      wake();
    }
    void undo() {
      if (done == 0) { return; }
      const change_t& c = changes[--done];
      swap_text(c.at, c.new_, c.text, c.old);
      go(c.at + c.old, false);
    }
    void redo() {
      if (done == changes.size) { return; }
      const change_t& c = changes[done++];
      swap_text(c.at, c.old, c.text + c.old, c.new_);
      go(c.at + c.new_, false);
    }
    // the program wrote into the text: that can be undone too
    void remember_difference(const char* was, int was_len, const char* now, int now_len) {
      int a = 0;
      while (a < was_len && a < now_len && was[a] == now[a]) { a++; }
      while (was_len > a && now_len > a && was[was_len - 1] == now[now_len - 1]) { was_len--, now_len--; }
      if (was_len > a || now_len > a) { remember(a, was + a, was_len - a, now + a, now_len - a); }
    }

    //--- where things are, with the font in use
    static float char_width(unsigned int c) {
      context_t& g = *gui_context;
      return c == '\r' ? 0.0f : g.font->get_char_advance((code_t)c) * (g.font_size / g.font->font_size);
    }
    static float width(const char* a, const char* end) {
      context_t& g = *gui_context;
      const float scale = g.font_size / g.font->font_size;
      float w = 0.0f;
      while (a < end) {
        unsigned int c = (unsigned char)*a;
        a += c < 0x80 ? 1 : max_of(1, text_char_from_utf8(&c, a, end));
        if (c != '\r') { w += g.font->get_char_advance((code_t)c) * scale; }
      }
      return w;
    }
    int from_mouse(fan::vec2 p) const {
      const float line = gui_context->font_size;
      int i = 0;
      if (!single_line) {
        if (p.y < 0.0f) { return 0; }
        for (float y = line; p.y >= y; y += line) {
          const int e = line_end(i);
          if (e == len) { return len; }
          i = e + 1;
        }
      }
      const int end = line_end(i);
      for (float x = 0.0f; i < end; i = next(i)) {
        const float w = char_width(at(i));
        if (p.x < x + w) { return p.x < x + w * 0.5f ? i : next(i); }
        x += w;
      }
      return end;
    }
    void move_lines(int lines, bool select) {
      clamp();
      const bool leaves = !select && selected();
      int i = !leaves ? caret : lines < 0 ? first() : last();
      const float x = wanted_x >= 0.0f && !leaves ? wanted_x : width(src + line_begin(i), src + i);
      for (; lines != 0; lines += lines < 0 ? 1 : -1) {
        const int edge = lines < 0 ? line_begin(i) : line_end(i);
        if (edge == (lines < 0 ? 0 : len)) { break; }
        i = lines < 0 ? line_begin(edge - 1) : edge + 1;
        const int end = line_end(i);
        for (float w = 0.0f; i < end; i = next(i)) {
          if ((w += char_width(at(i))) > x) { break; }
        }
      }
      go(i, select);
      wanted_x = x;
    }
  };

  typedef input_text_state_t state_t;

  //------------------------------------------------------- the field

  // false: this character is not for this field
  static bool accept_character(
    unsigned int& c, input_text_flags_t flags, input_text_callback callback, void* user_data, bool pasted = false) {
    if (c < 0x20) {
      const int needs = c == '\n' ? input_text_flags_multiline : c == '\t' ? input_text_flags_allow_tab_input : 0;
      if (!(flags & needs)) { return false; }
    }
    else {
      // systems send keys without a letter as these
      if (!pasted && (c == 127 || (c >= 0xE000 && c <= 0xF8FF))) { return false; }
      if (c > 0x10FFFF) { return false; }

      const bool decimal = (flags & input_text_flags_chars_decimal) != 0;
      const bool scientific = (flags & input_text_flags_chars_scientific) != 0;
      const bool hex = (flags & input_text_flags_chars_hexadecimal) != 0;
      if ((decimal || scientific || (flags & input_text_flags_localize_decimal_point)) && c == ',') { c = '.'; }
      if ((decimal || scientific || hex) && c >= 0xFF01 && c <= 0xFF5E) { c = c - 0xFF01 + 0x21; } // full width ones
      const bool digit = c >= '0' && c <= '9', in_number = digit || c == '.' || c == '-' || c == '+' || c == '*' || c == '/';
      if (decimal && !in_number) { return false; }
      if (scientific && !in_number && c != 'e' && c != 'E') { return false; }
      if (hex && !digit && !(c >= 'a' && c <= 'f') && !(c >= 'A' && c <= 'F')) { return false; }
      if ((flags & input_text_flags_chars_uppercase) && c >= 'a' && c <= 'z') { c -= 'a' - 'A'; }
      if ((flags & input_text_flags_chars_no_blank) && char_is_blank_w(c)) { return false; }
    }
    if (flags & input_text_flags_callback_char_filter) {
      input_text_callback_data_t d;
      d.Ctx = gui_context;
      d.event_flag = input_text_flags_callback_char_filter;
      d.event_char = (code_t)c;
      d.flags = flags;
      d.UserData = user_data;
      if (callback(&d) != 0 || d.event_char == 0) { return false; }
      c = d.event_char;
    }
    return true;
  }

  static void edit_with_mouse(state_t* s, fan::vec2 mouse, bool hovered, bool select_all) {
    const io_t& io = gui_context->io;
    if (select_all) {
      s->select_all();
      s->keep_all_selected = true;
    }
    else if (hovered && io.MouseClickedCount[0] >= 2 && !io.KeyShift) {
      const int i = s->from_mouse(mouse);
      s->wake();
      if (io.MouseClickedCount[0] % 2 == 0) { // the word
        const bool begins = i == 0 || s->src[i - 1] == '\n';
        const int a = begins ? i : s->word_left(i);
        s->go(a, false);
        s->go(s->word_right(a, true), true);
      }
      else { // the line, the caret before it to not scroll away
        const int a = s->line_begin(i), e = s->line_end(i);
        s->go(a, false);
        s->go(s->next(e), true);
        if (!s->single_line && s->src[i] != '\n') {
          std::swap(s->from, s->to);
          s->caret = s->to;
        }
        s->follow = false;
      }
    }
    else if (io.MouseClicked[0] && !s->keep_all_selected) {
      if (hovered) {
        s->go(s->from_mouse(mouse), io.KeyShift);
        s->blink = -0.30f;
      }
    }
    else if (io.MouseDown[0] && !s->keep_all_selected && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
      s->go(s->from_mouse(mouse), true);
      s->wake();
    }
    if (!io.MouseDown[0]) { s->keep_all_selected = false; }
  }

  // arrows, home, end, page up and down, delete and backspace. false: none of them
  static bool edit_with_keys(state_t* s, window_t* window, int page_lines, bool is_readonly, float& scroll_y) {
    const io_t& io = gui_context->io;
    const float line = gui_context->font_size;
    const bool mac = io.ConfigMacOSXBehaviors, shift = io.KeyShift, many = !s->single_line;
    const bool by_word = mac ? io.KeyAlt : io.KeyCtrl;
    const bool to_edge = mac && io.KeyCtrl && !io.KeySuper && !io.KeyAlt;
    auto pressed = [](key_t key) { return is_key_pressed(key, true); };

    s->clamp();
    const int at = s->caret, on_line = shift || !s->selected() ? at : s->first();
    if (pressed(key_left_arrow)) {
      if (to_edge) { s->go(s->line_begin(on_line), shift); }
      else if (!shift && s->selected()) { s->go(s->first(), false); }
      else { s->go(by_word ? s->word_left(at) : s->prev(at), shift); }
    }
    else if (pressed(key_right_arrow)) {
      if (to_edge) { s->go(s->line_end(on_line), shift); }
      else if (!shift && s->selected()) { s->go(s->last(), false); }
      else { s->go(by_word ? s->word_right(at, mac) : s->next(at), shift); }
    }
    else if (many && (pressed(key_up_arrow) || pressed(key_down_arrow))) {
      const bool up = pressed(key_up_arrow);
      if (to_edge) { s->go(up ? 0 : s->len, shift); }
      else if (io.KeyCtrl) {
        const float y = window->scroll.y;
        set_scroll_y(window, up ? max_of(y - line, 0.0f) : min_of(y + line, window->scroll_max.y));
        return true;
      }
      else { s->move_lines(up ? -1 : 1, shift); }
    }
    else if (many && (pressed(key_page_up) || pressed(key_page_down))) {
      const int lines = pressed(key_page_up) ? -page_lines : page_lines;
      s->move_lines(lines, shift);
      scroll_y += lines * line;
    }
    else if (pressed(key_home)) { s->go(io.KeyCtrl ? 0 : s->line_begin(on_line), shift); }
    else if (pressed(key_end)) { s->go(io.KeyCtrl ? s->len : s->line_end(on_line), shift); }
    else if (!is_readonly && pressed(key_delete)) {
      if (!s->selected()) { s->go(by_word ? s->word_right(at, mac) : s->next(at), true); }
      s->remove_selected();
    }
    else if (!is_readonly && pressed(key_backspace)) {
      if (!s->selected()) { s->go(by_word ? s->word_left(at) : to_edge ? s->line_begin(at) : s->prev(at), true); }
      s->remove_selected();
    }
    else { return false; }
    s->wake();
    return true;
  }

  static void copy_selected(state_t* s) {
    context_t& g = *gui_context;
    const int a = s->selected() ? s->first() : 0, e = s->selected() ? s->last() : s->len;
    g.temp_buffer.resize(e - a + 1);
    memcpy(g.temp_buffer.data, s->src + a, (size_t)(e - a));
    g.temp_buffer[e - a] = 0;
    set_clipboard_text(g.temp_buffer.data);
  }

  static void paste(state_t* s, input_text_flags_t flags, input_text_callback callback, void* user_data) {
    const char* text = get_clipboard_text();
    if (!text) { return; }
    const char* end = text + strlen(text);
    vector_t<char> good;
    good.reserve((int)(end - text) + 1);
    while (text < end) {
      unsigned int c;
      text += max_of(1, text_char_from_utf8(&c, text, end));
      if (!accept_character(c, flags, callback, user_data, true)) { continue; }
      char utf8[5];
      text_char_to_utf8(utf8, c);
      for (const char* u = utf8; *u; u++) { good.push_back(*u); }
    }
    if (good.size == 0) { return; }
    s->type(good.data, good.size);
    s->follow = true;
  }

  // completion, history, edited, always: at most one of them a frame
  static void tell_program(
    state_t* s, char* buf, bool is_readonly, input_text_flags_t flags, input_text_callback callback, void* user_data) {
    input_text_callback_data_t d;
    const bool history = (flags & input_text_flags_callback_history) != 0;
    if ((flags & input_text_flags_callback_completion) && is_key_chord_pressed(key_tab)) { d.event_key = key_tab; }
    else if (history && is_key_pressed(key_up_arrow, true)) { d.event_key = key_up_arrow; }
    else if (history && is_key_pressed(key_down_arrow, true)) { d.event_key = key_down_arrow; }

    if (d.event_key != key_none) {
      d.event_flag = d.event_key == key_tab ? input_text_flags_callback_completion : input_text_flags_callback_history;
    }
    else if ((flags & input_text_flags_callback_edit) && s->edited) { d.event_flag = input_text_flags_callback_edit; }
    else if (flags & input_text_flags_callback_always) { d.event_flag = input_text_flags_callback_always; }
    else { return; }

    s->clamp();
    d.Ctx = gui_context;
    d.flags = flags;
    d.UserData = user_data;
    d.buf = is_readonly ? buf : s->text.data;
    d.buf_text_len = s->len;
    d.buf_size = s->capacity;
    const int caret = d.cursor_pos = s->caret, from = d.selection_start = s->from, to = d.selection_end = s->to;
    vector_t<char> was;
    was.resize(s->len + 1);
    memcpy(was.data, d.buf, (size_t)s->len + 1);

    callback(&d);

    if (d.buf_dirty && !is_readonly) {
      s->remember_difference(was.data, was.size - 1, d.buf, d.buf_text_len);
      s->len = d.buf_text_len;
      s->wake();
    }
    if (d.cursor_pos != caret || d.buf_dirty) { s->caret = d.cursor_pos, s->follow = true; }
    if (d.selection_start != from || d.buf_dirty) { s->from = d.selection_start; }
    if (d.selection_end != to || d.buf_dirty) { s->to = d.selection_end; }
    if (!s->selected()) { s->from = s->to = s->caret; }
    s->clamp();
  }

  static void draw_field(window_t* window, const fan::rect_t& bb, id_t id) {
    context_t& g = *gui_context;
    fan::color fill = g.style.Colors[col_frame_bg];
    if (!g_soft_widgets || fill.a <= 0.0f) {
      render_frame(bb.min, bb.max, get_color_u32(col_frame_bg), true, g.style.FrameRounding);
      return;
    }
    // a soft field with a line below, the line of the one typed in grows from the middle
    fill.a *= 0.55f;
    draw_list_t* list = window->draw_list;
    list->add_rect_filled(bb.min, bb.max, get_color_u32(fill), max_of(g.style.FrameRounding, 4.0f), draw_flags_round_corners_top);
    const float line = max_of(1.0f, trunc_(g.font_size * 0.08f));
    list->add_rect_filled(fan::vec2(bb.min.x, bb.max.y - line), bb.max, get_color_u32(col_text_disabled, 0.6f));
    const float focus = soft_animate(id, g.active_id == id ? 1.0f : 0.0f, 16.0f);
    if (focus > 0.0f) {
      const float mid = (bb.min.x + bb.max.x) * 0.5f, half = bb.get_width() * 0.5f * focus;
      list->add_rect_filled(
        fan::vec2(mid - half, bb.max.y - line * 2.0f), fan::vec2(mid + half, bb.max.y), get_color_u32(col_text, 0.7f));
    }
  }

  static bool edit_field(const char* label, char* buf, int buf_size, const fan::vec2& size_arg, input_text_flags_t flags,
    input_text_callback callback = NULL, void* user_data = NULL) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    io_t& io = g.io;
    const style_t& style = g.style;
    const bool is_multiline = (flags & input_text_flags_multiline) != 0;

    if (is_multiline) { begin_group(); }
    const id_t id = window->get_id(label);
    const fan::vec2 label_size = calc_text_size(label, NULL, true);
    const fan::vec2 frame_size = calc_item_size(
      size_arg, calc_item_width(), (is_multiline ? g.font_size * 8.0f : label_size.y) + style.FramePadding.y * 2.0f);
    const fan::rect_t frame_bb(window->dc.cursor_pos, window->dc.cursor_pos + frame_size);
    const fan::rect_t total_bb(
      frame_bb.min, frame_bb.max + fan::vec2(label_size.x > 0.0f ? style.ItemInnerSpacing.x + label_size.x : 0.0f, 0.0f));

    window_t* draw_window = window;
    fan::vec2 inner_size = frame_size;
    last_item_data_t item;
    if (is_multiline) {
      // many lines are in a window of their own, for its scrollbar
      const fan::vec2 pos = window->dc.cursor_pos;
      item_size(total_bb, style.FramePadding.y);
      if (!item_add(total_bb, id, &frame_bb, item_flags_inputable)) {
        end_group();
        return false;
      }
      item = g.last_item_data;
      window->dc.cursor_pos = pos;

      // Tab goes past a field that takes tabs
      const bool by_enter = is_key_pressed(key_enter, false) || is_key_pressed(key_keypad_enter, false);
      if (g.nav_activate_id == id && g.nav_activate_is_typing && !by_enter && (flags & input_text_flags_allow_tab_input)) {
        g.nav_activate_id = 0;
      }
      const id_t activate = g.nav_activate_id;
      if (g.active_id == id) { g.nav_activate_id = 0; } // Enter is for the text, not to go into the window
      push_style_color(col_child_bg, style.Colors[col_frame_bg]);
      push_style_var(style_var_child_rounding, style.FrameRounding);
      push_style_var(style_var_child_border_size, style.FrameBorderSize);
      push_style_var(style_var_window_padding, fan::vec2(0, 0));
      const bool visible = begin_child_ex(label, id, frame_bb.get_size(), child_flags_borders, window_flags_no_move);
      g.nav_activate_id = activate;
      pop_style_var(3);
      pop_style_color();
      if (!visible) {
        end_child();
        end_group();
        return false;
      }
      draw_window = g.current_window;
      draw_window->dc.has_nav_items = true;
      draw_window->dc.cursor_pos += style.FramePadding;
      inner_size.x -= draw_window->scrollbar_sizes.x;
      g.last_item_data = item;
    }
    else {
      item_size(total_bb, style.FramePadding.y);
      if (!(flags & input_text_flags_merged_item) && !item_add(total_bb, id, &frame_bb, item_flags_inputable)) { return false; }
    }

    bool hovered = item_hoverable(frame_bb, id, g.last_item_data.item_flags | item_flags_no_nav_disable_mouse_hover);
    if (hovered) { set_mouse_cursor(mouse_cursor_text_input); }
    if (g.nav_disable_mouse_hover) { hovered = false; }

    if (g.last_item_data.item_flags & item_flags_read_only) { flags |= input_text_flags_read_only; }
    const bool is_readonly = (flags & input_text_flags_read_only) != 0;
    const bool is_password = (flags & input_text_flags_password) != 0;
    const bool is_undoable = (flags & input_text_flags_no_undo_redo) == 0;

    //--- begin to type, or not any more
    state_t* s = g.input_text_state && g.input_text_state->id == id ? g.input_text_state : NULL;
    const id_t bar_id = is_multiline ? get_window_scrollbar_id(draw_window, axis_y) : 0;
    const bool by_keyboard =
      g.active_id != id && g.nav_activate_id == id && (g.nav_activate_is_typing || g.nav_input_source == input_source_keyboard);
    const bool clicked = hovered && io.MouseClicked[0];
    const bool scrolling = is_multiline && s && g.active_id == bar_id;
    const bool scrolled = is_multiline && s && g.active_id == 0 && g.active_id_previous_frame == bar_id;
    const bool become_active = clicked || scrolled || by_keyboard;
    bool select_all = false, clear_active_id = false;

    if (((become_active || scrolling) && g.active_id != id) || (s && s->single_line == is_multiline)) {
      if (!g.input_text_state) { g.input_text_state = new_<state_t>(); }
      s = g.input_text_state;
      const int len = (int)strlen(buf);
      const bool same = s->id == id && s->single_line == !is_multiline && s->len == len && s->text.size > len &&
                        memcmp(s->text.data, buf, (size_t)len) == 0;
      if (s->held) {
        s->left_id = (s->flags & input_text_flags_read_only) ? 0 : s->id;
        s->left_text.swap(s->text);
        s->held = false;
      }
      s->before.resize(len + 1);
      memcpy(s->before.data, buf, (size_t)len + 1);
      if (!is_readonly) {
        s->text.resize(max_of(buf_size, len + 1) + 1);
        memcpy(s->text.data, buf, (size_t)len + 1);
      }
      s->id = id;
      s->len = len;
      s->single_line = !is_multiline;
      s->blink = -0.30f;
      s->scroll = fan::vec2(0.0f, 0.0f);
      if (flags & input_text_flags_elide_left) {
        s->scroll.x = max_of(0.0f, calc_text_size(buf).x - frame_size.x + style.FramePadding.x * 2.0f);
      }
      if (same) { s->clamp(); }
      else {
        s->forget_from(0);
        s->caret = s->from = s->to = 0;
        s->wanted_x = -1.0f;
        s->keep_all_selected = false;
      }
      if (by_keyboard && (flags & input_text_flags_caret_at_end)) { s->caret = s->from = s->to = s->len; }
      else if (!is_multiline) {
        const bool by_tab =
          g.nav_activate_is_typing && !is_key_pressed(key_enter, false) && !is_key_pressed(key_keypad_enter, false);
        select_all = (flags & input_text_flags_auto_select_all) || (by_keyboard && !(same && by_tab)) || (clicked && io.KeyCtrl);
      }
    }

    if (g.active_id != id && become_active) {
      set_active_id(id, window);
      set_nav_id(id, window);
      focus_window(window);
    }
    else if (g.active_id == id && io.MouseClicked[0] && !become_active) {
      clear_active_id = true; // somewhere else
    }

    if (g.active_id == id && !s) { gui::core::clear_active_id(); }
    const bool is_active = g.active_id == id;
    if (s) {
      s->flags = flags;
      if (is_readonly) { s->len = (int)strlen(buf); }
      s->src = is_readonly ? buf : s->text.data;
      s->clamp();
    }
    if (is_active) {
      s->held = true;
      // these keys do not move the keyboard to another item
      g.active_id_uses_arrows = true;
      const auto own = [&](std::initializer_list<key_t> keys) {
        for (key_t key : keys) { set_key_owner(key, id); }
      };
      own(
        {key_left_arrow, key_right_arrow, key_enter, key_keypad_enter, key_delete, key_backspace, key_home, key_end, key_escape});
      if (is_multiline || (flags & input_text_flags_callback_history)) { own({key_up_arrow, key_down_arrow}); }
      if (is_multiline) { own({key_page_up, key_page_down}); }
      if (((flags & input_text_flags_allow_tab_input) && !is_readonly) || (flags & input_text_flags_callback_completion)) {
        set_key_owner(key_tab, id);
      }
      if (clicked) { set_key_owner(key_mouse_left, id); }
    }

    bool render_caret = is_active || (s && scrolling);
    bool value_changed = false, validated = false, revert = false;
    float scroll_y = is_multiline ? draw_window->scroll.y : 0.0f;

    // from here on all sizes are of stars
    if (is_password) {
      font_t* stars = &g.input_text_password_font;
      stars->font_size = g.font->font_size;
      stars->scale = g.font->scale;
      stars->ascent = g.font->ascent;
      stars->descent = g.font->descent;
      stars->container_atlas = g.font->container_atlas;
      stars->only = '*';
      stars->only_from = g.font;
      push_font(stars);
    }

    //--- the mouse, letters
    if (is_active) {
      s->edited = false;
      s->capacity = buf_size;
      g.active_id_allow_overlap = !io.MouseDown[0];
      const fan::vec2 mouse(io.MousePos.x - frame_bb.min.x - style.FramePadding.x + s->scroll.x,
        is_multiline ? io.MousePos.y - draw_window->dc.cursor_pos.y : 0.0f);
      edit_with_mouse(s, mouse, hovered, select_all);

      if ((flags & input_text_flags_allow_tab_input) && !is_readonly && is_key_chord_pressed(key_tab, true)) {
        unsigned int c = '\t';
        if (accept_character(c, flags, callback, user_data)) { s->type(c); }
      }
      // Ctrl with a key is no letter, Alt Gr is Ctrl with Alt
      const bool is_shortcut = io.KeyCtrl && (!io.KeyAlt || io.ConfigMacOSXBehaviors);
      if (!is_shortcut && !is_readonly && !by_keyboard) {
        for (code_t typed : io.InputQueueCharacters) {
          unsigned int c = typed;
          if (c != '\t' && accept_character(c, flags, callback, user_data)) { s->type(c); }
        }
      }
      io.InputQueueCharacters.resize(0);
    }

    //--- keys
    if (is_active && !g.active_id_is_just_activated && !clear_active_id) {
      const bool can_copy = !is_password && (!is_multiline || s->selected());
      const bool cut = (is_key_chord_pressed(mod_ctrl | key_x, true) || is_key_chord_pressed(mod_shift | key_delete, true)) &&
                       !is_readonly && can_copy;
      const bool copy = (is_key_chord_pressed(mod_ctrl | key_c) || is_key_chord_pressed(mod_ctrl | key_insert)) && can_copy;
      const int page_lines = max_of((int)((inner_size.y - style.FramePadding.y) / g.font_size), 1);
      const bool enter = is_key_pressed(key_enter, true) || is_key_pressed(key_keypad_enter, true);

      if (cut || copy) {
        copy_selected(s);
        if (cut) {
          if (!s->selected()) { s->select_all(); }
          s->remove_selected();
          s->follow = true;
        }
      }
      else if (edit_with_keys(s, draw_window, page_lines, is_readonly, scroll_y)) {}
      else if (enter) {
        const bool ctrl_is_new_line = (flags & input_text_flags_ctrl_enter_for_new_line) != 0;
        unsigned int c = '\n';
        if (!is_multiline || ctrl_is_new_line != io.KeyCtrl) {
          validated = true;
          if (io.ConfigInputTextEnterKeepActive && !is_multiline) { s->select_all(); }
          else { clear_active_id = true; }
        }
        else if (!is_readonly && accept_character(c, flags, callback, user_data)) { s->type(c); }
      }
      else if (is_key_chord_pressed(key_escape, true)) {
        const bool clears = (flags & input_text_flags_escape_clears_all) != 0;
        revert = !clears || buf[0] != 0;
        if (!clears || buf[0] == 0) {
          clear_active_id = true;
          render_caret = false;
        }
      }
      else if (is_key_chord_pressed(mod_ctrl | key_v, true) || is_key_chord_pressed(mod_shift | key_insert, true)) {
        if (!is_readonly) { paste(s, flags, callback, user_data); }
      }
      else if (is_key_chord_pressed(mod_ctrl | key_a)) {
        s->select_all();
        s->follow = true;
      }
      else if (!is_readonly && is_undoable) {
        const bool undo = is_key_chord_pressed(mod_ctrl | key_z, true);
        const bool redo = is_key_chord_pressed(mod_ctrl | key_y, true) ||
                          (io.ConfigMacOSXBehaviors && is_key_chord_pressed(mod_ctrl | mod_shift | key_z, true));
        if (undo || redo) {
          undo ? s->undo() : s->redo();
          s->wake();
        }
      }
    }

    //--- what was typed goes to the program
    const char* new_text = NULL;
    int new_len = 0;
    if (is_active) {
      if (revert && !is_readonly) {
        const char* to = (flags & input_text_flags_escape_clears_all) ? "" : s->before.data;
        if (strcmp(s->text.data, to) != 0) { s->replace(0, s->len, to, (int)strlen(to)); }
      }
      if (flags & (input_text_flags_callback_completion | input_text_flags_callback_history | input_text_flags_callback_edit |
                    input_text_flags_callback_always)) {
        tell_program(s, buf, is_readonly, flags, callback, user_data);
      }
      if (!is_readonly && strcmp(s->text.data, buf) != 0) {
        new_text = s->text.data;
        new_len = s->len;
      }
    }
    else if (g.input_text_state) {
      // left since the last frame. A field made anew each frame from a value has forgotten what was typed
      state_t* old = g.input_text_state;
      const bool just_left = old->id == id && old->held;
      if (just_left) { old->held = false; }
      const char* text = just_left ? old->text.data : old->left_id == id ? old->left_text.data : NULL;
      if (text && !is_readonly && g.deactivated_id == id && g.deactivated_was_edited && strcmp(text, buf) != 0) {
        new_text = text;
        new_len = (int)strlen(text);
      }
      if (old->left_id == id) { old->left_id = 0; }
    }
    if (new_text) {
      value_changed = true;
      if (flags & input_text_flags_callback_resize) {
        input_text_callback_data_t d;
        d.Ctx = &g;
        d.event_flag = input_text_flags_callback_resize;
        d.flags = flags;
        d.UserData = user_data;
        d.buf = buf;
        d.buf_text_len = new_len;
        d.buf_size = max_of(buf_size, new_len + 1);
        callback(&d);
        buf = d.buf;
        buf_size = d.buf_size;
        new_len = min_of(d.buf_text_len, buf_size - 1);
      }
      copy_text(buf, new_text, (size_t)min_of(new_len + 1, buf_size));
    }
    if (g.active_id == id) {
      if (clear_active_id) { gui::core::clear_active_id(); }
      else { io.WantTextInput = true; }
    }

    //--- draw
    if (!is_multiline) {
      render_nav_cursor(frame_bb, id);
      draw_field(draw_window, frame_bb, id);
    }
    const fan::vec4 clip(frame_bb.min.x, frame_bb.min.y, frame_bb.min.x + inner_size.x, frame_bb.min.y + inner_size.y);
    fan::vec2 draw_pos = is_multiline ? draw_window->dc.cursor_pos : frame_bb.min + style.FramePadding;
    const char* text = render_caret && !is_readonly ? s->text.data : buf;
    const char* text_end = render_caret ? text + s->len : text + strlen(text);
    float text_height = 0.0f;
    draw_list_t* list = draw_window->draw_list;

    const auto lines_to = [&](const char* end) { return is_multiline ? 1 + (int)std::count(text, end, '\n') : 1; };
    if (is_multiline) { text_height = lines_to(text_end) * g.font_size; }

    // the bottom left of a place in the text, from draw_pos
    auto place = [&](int i) {
      const int a = s->line_begin(i);
      return fan::vec2(state_t::width(text + a, text + i), lines_to(text + a) * g.font_size);
    };
    fan::vec2 caret{};
    if (render_caret) {
      s->src = text;
      caret = place(s->caret);
      if (s->follow) {
        if (!(flags & input_text_flags_no_horizontal_scroll)) {
          const float step = inner_size.x * 0.25f, visible = inner_size.x - style.FramePadding.x;
          if (caret.x < s->scroll.x) { s->scroll.x = trunc_(max_of(0.0f, caret.x - step)); }
          else if (caret.x - visible >= s->scroll.x) { s->scroll.x = trunc_(caret.x - visible + step); }
        }
        if (is_multiline) {
          const float visible = inner_size.y - style.FramePadding.y * 2.0f;
          if (caret.y - g.font_size < scroll_y) { scroll_y = max_of(0.0f, caret.y - g.font_size); }
          else if (caret.y - visible >= scroll_y) { scroll_y = caret.y - visible; }
          scroll_y = clamp_of(scroll_y, 0.0f, max_of(text_height - visible, 0.0f));
          draw_pos.y += draw_window->scroll.y - scroll_y;
          draw_window->scroll.y = scroll_y;
        }
        s->follow = false;
      }
      draw_pos.x -= s->scroll.x;

      if (s->selected()) {
        const std::uint32_t col = get_color_u32(col_text_selected_bg);
        const float up = is_multiline ? 0.0f : -1.0f, down = is_multiline ? 0.0f : 2.0f;
        const float blank = trunc_(g.font->get_char_advance(' ') * 0.50f); // an empty line
        fan::vec2 at = draw_pos + place(s->first());
        for (int i = s->first(); i < s->last() && at.y <= clip.w + g.font_size; at = fan::vec2(draw_pos.x, at.y + g.font_size)) {
          const int e = min_of(s->line_end(i), s->last());
          if (at.y >= clip.y) {
            float w = state_t::width(text + i, text + e);
            if (w <= 0.0f) { w = blank; }
            fan::rect_t r(at.x, at.y + up - g.font_size, at.x + w, at.y + down);
            r.clip_with(clip);
            if (r.overlaps(clip)) { list->add_rect_filled(r.min, r.max, col); }
          }
          i = e + 1;
        }
      }
    }
    else if (flags & input_text_flags_elide_left) {
      draw_pos.x = min_of(draw_pos.x, frame_bb.max.x - calc_text_size(text).x - style.FramePadding.x);
    }

    if (is_multiline || text_end - text < 2 * 1024 * 1024) {
      push_text_outline_off();
      list->add_text(g.font, g.font_size, draw_pos, get_color_u32(col_text), text, text_end, 0.0f, is_multiline ? NULL : &clip);
      pop_text_outline_off();
    }

    if (render_caret) {
      s->blink += io.DeltaTime;
      const bool visible = !io.ConfigInputTextCursorBlink || s->blink <= 0.0f || std::fmod(s->blink, 1.20f) <= 0.80f;
      const fan::vec2 at = trunc(draw_pos + caret);
      const fan::rect_t r(at.x, at.y - g.font_size + 0.5f, at.x + 1.0f, at.y - 1.5f);
      if (visible && r.overlaps(clip)) { list->add_line(r.min, r.get_bl(), get_color_u32(col_text)); }
      if (!is_readonly) {
        g.platform_ime_data.want_visible = true;
        g.platform_ime_data.input_pos = fan::vec2(at.x - 1.0f, at.y - g.font_size);
        g.platform_ime_data.input_line_height = g.font_size;
      }
    }

    if (is_password) { pop_font(); }

    if (is_multiline) {
      dummy(fan::vec2(inner_size.x, text_height + style.FramePadding.y));
      push_item_flag(item_flags_no_nav | item_flags_no_tab_stop | item_flags_allow_duplicate_id, true);
      end_child();
      pop_item_flag();
      item.status_flags |= g.last_item_data.status_flags & item_status_flags_hovered_window;
      end_group();
      // the group is the item, unless its scrollbar is used
      if (g.last_item_data.id == 0 || g.last_item_data.id != bar_id) {
        g.last_item_data.id = id;
        g.last_item_data.item_flags = item.item_flags;
        g.last_item_data.status_flags = item.status_flags;
      }
    }
    if (s) { s->src = NULL; }

    if (label_size.x > 0.0f) {
      render_text(fan::vec2(frame_bb.max.x + style.ItemInnerSpacing.x, frame_bb.min.y + style.FramePadding.y), label);
    }
    if (value_changed) { mark_item_edited(id); }
    g_test_info(id, label);
    return (flags & input_text_flags_enter_returns_true) ? validated : value_changed;
  }

  bool input_text(
    const char* label, char* buf, size_t buf_size, input_text_flags_t flags, input_text_callback callback, void* user_data) {
    return edit_field(label, buf, (int)buf_size, fan::vec2(0, 0), flags, callback, user_data);
  }

  bool input_text_multiline(const char* label, char* buf, size_t buf_size, const fan::vec2& size, input_text_flags_t flags,
    input_text_callback callback, void* user_data) {
    return edit_field(label, buf, (int)buf_size, size, flags | input_text_flags_multiline, callback, user_data);
  }

  void edit_shutdown() {
    delete_(gui_context->input_text_state);
    gui_context->input_text_state = NULL;
  }

  //------------------------------------------------------- numbers

  static constexpr input_text_flags_t number_flags =
    (int)input_text_flags_auto_select_all | (int)input_text_flags_localize_decimal_point;

  static void label_after(const char* label) {
    const char* end = find_rendered_text_end(label);
    if (label == end) { return; }
    same_line(0.0f, gui_context->style.ItemInnerSpacing.x);
    text_ex(label, end);
  }

  bool input_scalar(const char* label, data_type_t type, void* v, const void* step, const void* step_fast, const char* format,
    input_text_flags_t flags) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    style_t& style = g.style;
    if (!format) { format = data_type_get_info(type)->print_fmt; }

    std::uint64_t zero = 0;
    char buf[64];
    if ((flags & input_text_flags_display_empty_ref_val) && data_type_compare(type, v, &zero) == 0) { buf[0] = 0; }
    else { data_type_format_string(buf, arraysize(buf), type, v, format); }
    flags |= number_flags;

    // edited is only said of another value, not of another text
    auto field = [&](const char* name) {
      push_item_flag(item_flags_no_mark_edited, true);
      const bool typed = input_text(name, buf, arraysize(buf), flags);
      pop_item_flag();
      return typed &&
             data_type_apply_from_text(buf, type, v, format, (flags & input_text_flags_parse_empty_ref_val) ? &zero : NULL);
    };

    bool changed = false;
    if (!step) { changed = field(label); }
    else {
      const float size = get_frame_height();
      begin_group();
      push_id(label);
      set_next_item_width(max_of(1.0f, calc_item_width() - (size + style.ItemInnerSpacing.x) * 2));
      changed = field("");

      const fan::vec2 padding = style.FramePadding;
      style.FramePadding.x = style.FramePadding.y;
      const bool is_readonly = (flags & input_text_flags_read_only) != 0;
      if (is_readonly) { begin_disabled(); }
      push_item_flag(item_flags_button_repeat, true);
      for (const char* op : {"-", "+"}) {
        same_line(0, style.ItemInnerSpacing.x);
        if (button_ex(op, fan::vec2(size, size))) {
          data_type_apply_op(type, op[0], v, v, g.io.KeyCtrl && step_fast ? step_fast : step);
          changed = true;
        }
      }
      pop_item_flag();
      if (is_readonly) { end_disabled(); }

      label_after(label);
      style.FramePadding = padding;
      pop_id();
      end_group();
    }
    g.last_item_data.item_flags &= ~item_flags_no_mark_edited;
    if (changed) { mark_item_edited(g.last_item_data.id); }
    return changed;
  }

  bool input_scalar_n(const char* label, data_type_t type, void* v, int components, const void* step, const void* step_fast,
    const char* format, input_text_flags_t flags) {
    window_t* window = get_current_window();
    if (window->skip_items) { return false; }
    context_t& g = *gui_context;
    bool changed = false;
    begin_group();
    push_id(label);
    push_multi_items_widths(components, calc_item_width());
    for (int i = 0; i < components; i++) {
      push_id(i);
      if (i > 0) { same_line(0, g.style.ItemInnerSpacing.x); }
      changed |= input_scalar("", type, (char*)v + i * data_type_get_info(type)->size, step, step_fast, format, flags);
      pop_id();
      pop_item_width();
    }
    pop_id();
    label_after(label);
    end_group();
    return changed;
  }

  bool input_float(cstr_t label, float* v, float step, float step_fast, const char* format, input_text_flags_t flags) {
    return input_scalar(
      label, data_type_float, v, step > 0.0f ? &step : NULL, step_fast > 0.0f ? &step_fast : NULL, format, flags);
  }
  bool input_float2(const char* label, float v[2], const char* format, input_text_flags_t flags) {
    return input_scalar_n(label, data_type_float, v, 2, NULL, NULL, format, flags);
  }
  bool input_float3(const char* label, float v[3], const char* format, input_text_flags_t flags) {
    return input_scalar_n(label, data_type_float, v, 3, NULL, NULL, format, flags);
  }
  bool input_float4(const char* label, float v[4], const char* format, input_text_flags_t flags) {
    return input_scalar_n(label, data_type_float, v, 4, NULL, NULL, format, flags);
  }

  bool input_int(cstr_t label, int* v, int step, int step_fast, input_text_flags_t flags) {
    const char* format = (flags & input_text_flags_chars_hexadecimal) ? "%08X" : "%d";
    return input_scalar(label, data_type_s32, v, step > 0 ? &step : NULL, step_fast > 0 ? &step_fast : NULL, format, flags);
  }
  bool input_int2(const char* label, int v[2], input_text_flags_t flags) {
    return input_scalar_n(label, data_type_s32, v, 2, NULL, NULL, "%d", flags);
  }
  bool input_int3(const char* label, int v[3], input_text_flags_t flags) {
    return input_scalar_n(label, data_type_s32, v, 3, NULL, NULL, "%d", flags);
  }
  bool input_int4(const char* label, int v[4], input_text_flags_t flags) {
    return input_scalar_n(label, data_type_s32, v, 4, NULL, NULL, "%d", flags);
  }

  // "Speed: %.2f m/s" is typed in as "%.2f"
  static void only_the_number(char* out, size_t size, const char* format) {
    while (format[0] && !(format[0] == '%' && format[1] != '%')) { format += format[0] == '%' ? 2 : 1; }
    const char* end = format;
    if (*end) {
      for (end++; *end; end++) {
        const char c = *end;
        const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        if (letter && !strchr("hjltwzIL", c)) {
          end++;
          break;
        }
      }
    }
    copy_text(out, format, min_of((size_t)(end - format) + 1, size));
  }

  bool temp_input_scalar(const fan::rect_t& bb, id_t id, const char* label, data_type_t type, void* v, const char* format,
    const void* min, const void* max) {
    context_t& g = *gui_context;
    const data_type_info_t* info = data_type_get_info(type);
    char number[32], buf[32];
    only_the_number(number, sizeof(number), format);
    if (number[0] == 0) { copy_text(number, info->print_fmt, sizeof(number)); }
    data_type_format_string(buf, sizeof(buf), type, v, number);
    char* a = buf;
    while (char_is_blank_a(*a)) { a++; }
    char* e = a + strlen(a);
    while (e > a && char_is_blank_a(e[-1])) { e--; }
    *e = 0;
    memmove(buf, a, (size_t)(e - a) + 1);

    // the field takes the slider's place and id
    const bool begins = g.temp_input_id != id;
    if (begins) { clear_active_id(); }
    g.current_window->dc.cursor_pos = bb.min;
    g.last_item_data.item_flags |= item_flags_no_mark_edited | item_flags_allow_duplicate_id;
    const bool typed = edit_field(label, buf, sizeof(buf), bb.get_size(), number_flags | input_text_flags_merged_item);
    if (begins) { g.temp_input_id = g.active_id; }
    g.last_item_data.item_flags &= ~item_flags_no_mark_edited;
    if (!typed) { return false; }

    std::uint64_t was = 0;
    memcpy(&was, v, info->size);
    data_type_apply_from_text(buf, type, v, number);
    if (min || max) {
      if (min && max && data_type_compare(type, min, max) > 0) { std::swap(min, max); }
      data_type_clamp(type, v, min, max);
    }
    if (memcmp(&was, v, info->size) == 0) { return false; }
    mark_item_edited(id);
    return true;
  }
}
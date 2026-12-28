// The frame, the input, what an item is, where things go in a window, drag and drop, the settings file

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
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <imm.h>
#endif

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  context_t* gui_context = NULL;
  void (*g_test_item_add)(id_t id, const fan::rect_t& bb) = NULL;
  void (*g_test_item_info)(id_t id, const char* label) = NULL;

  // in gui_windows.cpp

  void windows_new_frame(); // hovered window, moving, the wheel
  void windows_end_frame();
  void windows_render();
  void nav_new_frame();
  void window_settings_startup();
  void window_settings_shutdown();

  void nav_add_item(window_t* window, id_t id, const fan::rect_t& rect, item_flags_t flags);

  //------------------------------------------------------- memory, text, numbers

  static mem_alloc_func alloc_func = [](size_t size, void*) -> void* { return malloc(size); };
  static mem_free_func free_func = [](void* p, void*) { free(p); };
  static void* alloc_data = NULL;

  void* mem_alloc(size_t size) { return alloc_func(size, alloc_data); }
  void mem_free(void* p) {
    if (p) { free_func(p, alloc_data); }
  }

  struct crc_table_t {
    std::uint32_t at[256];
    constexpr crc_table_t() : at() {
      for (std::uint32_t i = 0; i < 256; i++) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; k++) { c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; }
        at[i] = c;
      }
    }
  };
  static constexpr crc_table_t crc_table;

  id_t hash_data(const void* data, size_t size, id_t seed) {
    std::uint32_t crc = ~seed;
    for (const unsigned char *p = (const unsigned char*)data, *end = p + size; p < end; p++) {
      crc = (crc >> 8) ^ crc_table.at[(crc & 0xFF) ^ *p];
    }
    return ~crc;
  }

  id_t hash_str(const char* text, size_t size, id_t seed) {
    seed = ~seed;
    std::uint32_t crc = seed;
    const char* end = size ? text + size : NULL;
    for (const char* p = text; end ? p < end : *p != 0; p++) {
      if (p[0] == '#' && (!end || end - p >= 3) && p[1] == '#' && p[2] == '#') { crc = seed; }
      crc = (crc >> 8) ^ crc_table.at[(crc & 0xFF) ^ (unsigned char)*p];
    }
    return ~crc;
  }

  int format_string_v(char* buf, size_t size, const char* fmt, va_list args) {
    int n = vsnprintf(buf, size, fmt, args);
    if (buf == NULL) { return n; }
    if (n < 0 || n >= (int)size) { n = (int)size - 1; }
    buf[n] = 0;
    return n;
  }
  int format_string(char* buf, size_t size, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    const int n = format_string_v(buf, size, fmt, args);
    va_end(args);
    return n;
  }
  void copy_text(char* to, const char* from, size_t size) {
    if (size == 0) { return; }
    const size_t n = min_of(strlen(from), size - 1);
    memmove(to, from, n);
    to[n] = 0;
  }

  // what is not a letter comes as one byte of U+FFFD
  int text_char_from_utf8(unsigned int* out, const char* text, const char* end) {
    const unsigned char* s = (const unsigned char*)text;
    const int n = s[0] < 0x80 ? 1 : s[0] < 0xC2 ? 0 : s[0] < 0xE0 ? 2 : s[0] < 0xF0 ? 3 : s[0] < 0xF5 ? 4 : 0;
    if (n == 1) {
      *out = s[0];
      return s[0] ? 1 : 0;
    }
    *out = unicode_codepoint_invalid;
    if (n == 0) { return 1; }
    unsigned int c = s[0] & (0xFF >> (n + 1));
    for (int i = 1; i < n; i++) {
      if ((end && text + i >= end) || (s[i] & 0xC0) != 0x80) { return i; }
      c = c << 6 | (s[i] & 0x3F);
    }
    if (!(n == 3 && c < 0x800) && !(n == 4 && (c < 0x10000 || c > unicode_codepoint_max)) && !(c >= 0xD800 && c < 0xE000)) {
      *out = c;
    }
    return n;
  }
  int text_count_utf8_bytes_from_char(unsigned int c) {
    return c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : c <= unicode_codepoint_max ? 4 : 3;
  }
  const char* text_char_to_utf8(char out[5], unsigned int c) {
    const int n = text_count_utf8_bytes_from_char(c);
    if (c > unicode_codepoint_max) { c = unicode_codepoint_invalid; }
    for (int i = n - 1; i > 0; i--, c >>= 6) { out[i] = (char)(0x80 | (c & 0x3F)); }
    out[0] = (char)(n == 1 ? c : (0xF00 >> n & 0xFF) | c);
    out[n] = 0;
    return out;
  }
  const char* text_find_previous_utf8_codepoint(const char* begin, const char* at) {
    while (at > begin) {
      if ((*--at & 0xC0) != 0x80) { return at; }
    }
    return begin;
  }

  const char* format_temp(const char** end, const char* fmt, va_list args) {
    context_t& g = *gui_context;
    if (fmt[0] == '%' && fmt[1] == 's' && fmt[2] == 0) // as it is, however long
    {
      const char* text = va_arg(args, const char*);
      if (text == NULL) { text = "(null)"; }
      if (end) { *end = text + strlen(text); }
      return text;
    }
    va_list again;
    va_copy(again, args);
    if (g.temp_buffer.size < 1024) { g.temp_buffer.resize(1024); }
    int n = vsnprintf(g.temp_buffer.data, (size_t)g.temp_buffer.size, fmt, args);
    if (n >= g.temp_buffer.size) {
      g.temp_buffer.resize(n + 1);
      n = vsnprintf(g.temp_buffer.data, (size_t)g.temp_buffer.size, fmt, again);
    }
    va_end(again);
    n = max_of(n, 0);
    g.temp_buffer.data[n] = 0;
    if (end) { *end = g.temp_buffer.data + n; }
    return g.temp_buffer.data;
  }

  void append_f(vector_t<char>* out, const char* fmt, ...) {
    va_list args, again;
    va_start(args, fmt);
    va_copy(again, args);
    const int n = vsnprintf(NULL, 0, fmt, args), at = out->size;
    if (n > 0) {
      out->resize(at + n + 1);
      vsnprintf(out->data + at, (size_t)n + 1, fmt, again);
      out->size--;
    }
    va_end(again);
    va_end(args);
  }

  storage_t::pair_t* storage_t::find(id_t key) const {
    int a = 0, b = data.size;
    while (a < b) {
      const int m = (a + b) / 2;
      if (data.data[m].key < key) { a = m + 1; }
      else { b = m; }
    }
    return a < data.size && data.data[a].key == key ? data.data + a : NULL;
  }
  storage_t::pair_t* storage_t::make(id_t key, bool* added) {
    int a = 0, b = data.size;
    while (a < b) {
      const int m = (a + b) / 2;
      if (data.data[m].key < key) { a = m + 1; }
      else { b = m; }
    }
    *added = a == data.size || data.data[a].key != key;
    if (*added) {
      pair_t p;
      p.key = key;
      p.P = NULL;
      data.insert(data.data + a, p);
    }
    return data.data + a;
  }

  //------------------------------------------------------- input

  io_t::io_t() {
    for (int i = 0; i < 5; i++) { MouseDownDuration[i] = MouseDownDurationPrev[i] = -1.0f; }
  }

  static io_t::key_data_t* key_data(key_t key) {
    if (key & mod_mask) {
      key = key == mod_ctrl    ? key_reserved_for_mod_ctrl
            : key == mod_shift ? key_reserved_for_mod_shift
            : key == mod_alt   ? key_reserved_for_mod_alt
                               : key_reserved_for_mod_super;
    }
    return &gui_context->io.KeysData[key - key_named_key_begin];
  }
  static int key_index(key_t key) { return (int)(key_data(key) - gui_context->io.KeysData); }
  static bool is_named(key_t key) { return (key & mod_mask) != 0 || (key >= key_named_key_begin && key < key_named_key_end); }
  static key_t mouse_key(int button) { return (key_t)(key_mouse_left + button); }

  static input_event_t* last_event(context_t& g, input_event_t::type_t kind, int code) {
    for (int i = g.input_events.size - 1; i >= 0; i--) {
      if (g.input_events[i].kind == kind && g.input_events[i].code == code) { return &g.input_events[i]; }
    }
    return NULL;
  }
  static void push_event(context_t& g, input_event_t::type_t kind, int code, bool down, float x = 0.0f, float y = 0.0f) {
    input_event_t e;
    e.kind = kind;
    e.code = code;
    e.Down = down;
    e.X = x;
    e.Y = y;
    e.source = g.event_mouse_source;
    g.input_events.push_back(e);
  }

  void io_t::add_key_event(key_t key, bool down) {
    if (key == key_none || !is_named(key)) { return; }
    const input_event_t* e = last_event(*Ctx, input_event_t::key, key);
    if ((e ? e->Down : key_data(key)->Down) != down) { push_event(*Ctx, input_event_t::key, key, down); }
  }
  void io_t::add_mouse_pos_event(float x, float y) {
    const fan::vec2 p(x > -FLT_MAX ? floor(x) : x, y > -FLT_MAX ? floor(y) : y);
    const input_event_t* e = last_event(*Ctx, input_event_t::mouse_pos, 0);
    if ((e ? fan::vec2(e->X, e->Y) : MousePos) != p) { push_event(*Ctx, input_event_t::mouse_pos, 0, false, p.x, p.y); }
  }
  void io_t::add_mouse_button_event(int button, bool down) {
    if (button < 0 || button >= 5) { return; }
    const input_event_t* e = last_event(*Ctx, input_event_t::mouse_button, button);
    if ((e ? e->Down : MouseDown[button]) != down) { push_event(*Ctx, input_event_t::mouse_button, button, down); }
  }
  void io_t::add_mouse_wheel_event(float x, float y) {
    if (x != 0.0f || y != 0.0f) { push_event(*Ctx, input_event_t::mouse_wheel, 0, false, x, y); }
  }
  void io_t::add_mouse_source_event(mouse_source_t source) { Ctx->event_mouse_source = source; }
  void io_t::add_focus_event(bool focused) {
    const input_event_t* e = last_event(*Ctx, input_event_t::focus, 0);
    if ((e ? e->Down : !AppFocusLost) != focused || !focused) { push_event(*Ctx, input_event_t::focus, 0, focused); }
  }
  void io_t::add_input_character(unsigned int c) {
    if (c != 0) { push_event(*Ctx, input_event_t::char_, (int)c, false); }
  }
  void io_t::clear_input_keys() {
    for (int i = 0; i < key_named_key_count; i++) {
      if (i < key_mouse_left - key_named_key_begin || i > key_mouse_wheel_y - key_named_key_begin) {
        KeysData[i] = io_t::key_data_t();
      }
    }
    KeyCtrl = KeyShift = KeyAlt = KeySuper = false;
    Ctx->key_mods = 0;
    InputQueueCharacters.resize(0);
  }
  void io_t::clear_input_mouse() {
    MousePos = fan::vec2(-FLT_MAX, -FLT_MAX);
    for (int i = 0; i < 5; i++) {
      MouseDown[i] = false;
      MouseDownDuration[i] = MouseDownDurationPrev[i] = -1.0f;
      KeysData[key_mouse_left - key_named_key_begin + i] = io_t::key_data_t();
    }
    MouseWheel = MouseWheelH = 0.0f;
  }

  static bool can_type(const io_t& io, key_t key) {
    if (io.KeyCtrl && !io.KeyAlt) { return false; }
    return key == key_space || (key >= key_0 && key <= key_z) || (key >= key_apostrophe && key <= key_grave_accent) ||
           (key >= key_keypad0 && key <= key_keypad_add) || key == key_keypad_equal;
  }

  // Takes the events in. What would be lost within one frame (a click shorter than a frame, moving before a click) waits
  // for the next one
  static void take_events() {
    context_t& g = *gui_context;
    io_t& io = g.io;
    const bool one_by_one = io.ConfigInputTrickleEventQueue, typing = one_by_one && io.WantTextInput;
    bool moved = false, wheeled = false, keyed = false, other_key = false, typed = false;
    int buttons = 0, n = 0;
    std::uint64_t keys[4] = {};
    for (; n < g.input_events.size; n++) {
      const input_event_t& e = g.input_events[n];
      if (e.kind == input_event_t::mouse_pos) {
        if (one_by_one && (buttons || wheeled || keyed || typed)) { break; }
        io.MousePos = fan::vec2(e.X, e.Y);
        io.MouseSource = e.source;
        moved = true;
      }
      else if (e.kind == input_event_t::mouse_button) {
        if (one_by_one && ((buttons & (1 << e.code)) || wheeled || (e.source == mouse_source_touch_screen && moved))) { break; }
        io.MouseDown[e.code] = e.Down;
        io.MouseSource = e.source;
        buttons |= 1 << e.code;
      }
      else if (e.kind == input_event_t::mouse_wheel) {
        if (one_by_one && (moved || buttons)) { break; }
        io.MouseWheelH += e.X;
        io.MouseWheel += e.Y;
        io.MouseSource = e.source;
        wheeled = true;
      }
      else if (e.kind == input_event_t::key) {
        if (io.ConfigFlags & config_flags_no_keyboard) { continue; }
        io_t::key_data_t* key = key_data((key_t)e.code);
        const int i = key_index((key_t)e.code);
        const bool types = can_type(io, (key_t)e.code);
        if (one_by_one && key->Down != e.Down && ((keys[i / 64] >> (i % 64) & 1) || buttons)) { break; }
        if (typing && typed && !types) { break; }
        key->Down = e.Down;
        keys[i / 64] |= 1ull << (i % 64);
        keyed = true;
        other_key |= typing && !types;
      }
      else if (e.kind == input_event_t::char_) {
        if (io.ConfigFlags & config_flags_no_keyboard) { continue; }
        if (one_by_one && (buttons || moved || wheeled || other_key)) { break; }
        io.InputQueueCharacters.push_back(e.code <= unicode_codepoint_max ? (code_t)e.code : unicode_codepoint_invalid);
        typed |= typing;
      }
      else if (e.kind == input_event_t::focus) { io.AppFocusLost = !e.Down; }
    }
    if (n == g.input_events.size) { g.input_events.resize(0); }
    else if (n > 0) {
      memmove((void*)g.input_events.data, g.input_events.data + n, (size_t)(g.input_events.size - n) * sizeof(input_event_t));
      g.input_events.size -= n;
    }
    if (io.AppFocusLost) {
      io.clear_input_keys();
      io.clear_input_mouse();
    }
  }

  static void update_keys() {
    context_t& g = *gui_context;
    io_t& io = g.io;
    for (int i = 0; i < 5; i++) { key_data(mouse_key(i))->Down = io.MouseDown[i]; }
    key_data(key_mouse_wheel_x)->Down = io.MouseWheelH != 0.0f;
    key_data(key_mouse_wheel_y)->Down = io.MouseWheel != 0.0f;
    io.KeyCtrl = key_data(mod_ctrl)->Down;
    io.KeyShift = key_data(mod_shift)->Down;
    io.KeyAlt = key_data(mod_alt)->Down;
    io.KeySuper = key_data(mod_super)->Down;
    g.key_mods =
      (io.KeyCtrl ? mod_ctrl : 0) | (io.KeyShift ? mod_shift : 0) | (io.KeyAlt ? mod_alt : 0) | (io.KeySuper ? mod_super : 0);
    for (int i = 0; i < key_named_key_count; i++) {
      io_t::key_data_t& key = io.KeysData[i];
      key.DownDurationPrev = key.DownDuration;
      key.DownDuration = !key.Down ? -1.0f : key.DownDuration < 0.0f ? 0.0f : key.DownDuration + io.DeltaTime;
      g.key_owner[i] = g.key_owner_next[i];
      if (!key.Down) { g.key_owner_next[i] = key_owner_no_owner; }
    }
  }

  static void update_mouse() {
    context_t& g = *gui_context;
    io_t& io = g.io;
    if (is_mouse_pos_valid(&io.MousePos)) { io.MousePos = g.mouse_last_valid_pos = floor(io.MousePos); }
    io.MouseDelta =
      is_mouse_pos_valid(&io.MousePos) && is_mouse_pos_valid(&io.MousePosPrev) ? io.MousePos - io.MousePosPrev : fan::vec2(0, 0);
    const float still = io.MouseSource == mouse_source_mouse ? 2.0f : 3.0f;
    g.mouse_stationary_timer = io.MouseDelta.length_squared() <= still * still ? g.mouse_stationary_timer + io.DeltaTime : 0.0f;
    if (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f) { g.nav_disable_mouse_hover = false; }
    for (int i = 0; i < 5; i++) {
      io.MouseClicked[i] = io.MouseDown[i] && io.MouseDownDuration[i] < 0.0f;
      io.MouseReleased[i] = !io.MouseDown[i] && io.MouseDownDuration[i] >= 0.0f;
      io.MouseClickedCount[i] = 0;
      io.MouseDownDurationPrev[i] = io.MouseDownDuration[i];
      io.MouseDownDuration[i] = !io.MouseDown[i]                 ? -1.0f
                                : io.MouseDownDuration[i] < 0.0f ? 0.0f
                                                                 : io.MouseDownDuration[i] + io.DeltaTime;
      const fan::vec2 from_click = is_mouse_pos_valid(&io.MousePos) ? io.MousePos - io.MouseClickedPos[i] : fan::vec2(0, 0);
      if (io.MouseClicked[i]) {
        const bool again = (float)(g.time - io.MouseClickedTime[i]) < io.MouseDoubleClickTime &&
                           from_click.length_squared() < io.MouseDoubleClickMaxDist * io.MouseDoubleClickMaxDist;
        io.MouseClickedLastCount[i] = again ? io.MouseClickedLastCount[i] + 1 : 1;
        io.MouseClickedCount[i] = io.MouseClickedLastCount[i];
        io.MouseClickedTime[i] = g.time;
        io.MouseClickedPos[i] = io.MousePos;
        io.MouseDragMaxDistanceSqr[i] = 0.0f;
        g.nav_disable_mouse_hover = false;
      }
      else if (io.MouseDown[i]) { io.MouseDragMaxDistanceSqr[i] = max_of(io.MouseDragMaxDistanceSqr[i], from_click.length_squared()); }
      io.MouseDoubleClicked[i] = io.MouseClickedCount[i] == 2;
    }
  }

  // a key somebody took is only theirs
  static bool may_use(key_t key, id_t owner) {
    if (owner == key_owner_any) { return true; }
    const id_t has = gui_context->key_owner[key_index(key)];
    return has == owner || has == key_owner_no_owner;
  }

  int calc_typematic_repeat_amount(float t0, float t1, float delay, float rate) {
    if (t1 == 0.0f) { return 1; }
    if (t0 >= t1) { return 0; }
    if (rate <= 0.0f) { return t0 < delay && t1 >= delay; }
    return (t1 < delay ? -1 : (int)((t1 - delay) / rate)) - (t0 < delay ? -1 : (int)((t0 - delay) / rate));
  }

  bool is_key_down(key_t key, id_t owner) { return is_named(key) && key_data(key)->Down && may_use(key, owner); }
  bool is_key_down(key_t key) { return is_key_down(key, key_owner_any); }
  bool is_key_pressed(key_t key, input_flags_t flags, id_t owner) {
    if (!is_named(key)) { return false; }
    const io_t& io = gui_context->io;
    const float t = key_data(key)->DownDuration;
    if (t < 0.0f || !may_use(key, owner)) { return false; }
    if (t == 0.0f) { return true; }
    return (flags & input_flags_repeat) && t > io.KeyRepeatDelay &&
           calc_typematic_repeat_amount(t - io.DeltaTime, t, io.KeyRepeatDelay, io.KeyRepeatRate) > 0;
  }
  bool is_key_pressed(key_t key, bool repeat) { return is_key_pressed(key, repeat ? input_flags_repeat : 0, key_owner_any); }
  bool is_key_released(key_t key) { return is_named(key) && key_data(key)->DownDurationPrev >= 0.0f && !key_data(key)->Down; }
  bool is_key_chord_pressed(key_chord_t chord, bool repeat) {
    return gui_context->key_mods == (chord & mod_mask) && is_key_pressed((key_t)(chord & ~mod_mask), repeat);
  }
  void set_key_owner(key_t key, id_t owner, input_flags_t) {
    gui_context->key_owner[key_index(key)] = gui_context->key_owner_next[key_index(key)] = owner;
  }
  float get_nav_tweak_pressed_amount(axis_t axis) {
    const key_t less = axis == axis_x ? key_left_arrow : key_up_arrow, more = axis == axis_x ? key_right_arrow : key_down_arrow;
    const io_t& io = gui_context->io;
    auto amount = [&](key_t key) {
      const float t = key_data(key)->DownDuration;
      return t < 0.0f || (key >= key_gamepad_start && !gui_context->nav_gamepad)
               ? 0.0f
               : (float)calc_typematic_repeat_amount(t - io.DeltaTime, t, io.KeyRepeatDelay * 0.72f, io.KeyRepeatRate * 0.30f);
    };
    const key_t pad_less = axis == axis_x ? key_gamepad_dpad_left : key_gamepad_dpad_up,
                pad_more = axis == axis_x ? key_gamepad_dpad_right : key_gamepad_dpad_down;
    return amount(more) - amount(less) + amount(pad_more) - amount(pad_less);
  }

  bool is_mouse_down(mouse_button_t button, id_t owner) {
    return gui_context->io.MouseDown[button] && may_use(mouse_key(button), owner);
  }
  bool is_mouse_down(mouse_button_t button) { return gui_context->io.MouseDown[button]; }
  bool is_mouse_clicked(mouse_button_t button, input_flags_t flags, id_t owner) {
    const io_t& io = gui_context->io;
    const float t = io.MouseDownDuration[button];
    if (t < 0.0f || !may_use(mouse_key(button), owner)) { return false; }
    return t == 0.0f || ((flags & input_flags_repeat) && t > io.KeyRepeatDelay &&
                          calc_typematic_repeat_amount(t - io.DeltaTime, t, io.KeyRepeatDelay, io.KeyRepeatRate) > 0);
  }
  bool is_mouse_clicked(mouse_button_t button, bool repeat) {
    return is_mouse_clicked(button, repeat ? input_flags_repeat : 0, key_owner_any);
  }
  bool is_mouse_released(mouse_button_t button) { return gui_context->io.MouseReleased[button]; }
  bool is_mouse_double_clicked(mouse_button_t button, id_t owner) {
    return gui_context->io.MouseClickedCount[button] == 2 && may_use(mouse_key(button), owner);
  }
  bool is_mouse_double_clicked(mouse_button_t button) { return gui_context->io.MouseClickedCount[button] == 2; }
  bool is_mouse_hovering_rect(const fan::vec2& min, const fan::vec2& max, bool clip) {
    context_t& g = *gui_context;
    fan::rect_t r(min, max);
    if (clip && g.current_window) { r.clip_with(g.current_window->clip_rect); }
    const fan::vec2 pad = g.style.TouchExtraPadding;
    return fan::rect_t(r.min - pad, r.max + pad).contains(g.io.MousePos) && g.main_viewport.get_main_rect().overlaps(r);
  }
  bool is_mouse_pos_valid(const fan::vec2* p) {
    if (!p) { p = &gui_context->io.MousePos; }
    return p->x >= -256000.0f && p->y >= -256000.0f;
  }
  fan::vec2 get_mouse_pos() { return gui_context->io.MousePos; }
  bool is_mouse_drag_past_threshold(mouse_button_t button, float threshold) {
    const io_t& io = gui_context->io;
    threshold = threshold < 0.0f ? io.MouseDragThreshold : threshold;
    return io.MouseDragMaxDistanceSqr[button] >= threshold * threshold;
  }
  bool is_mouse_dragging(mouse_button_t button, float threshold) {
    return gui_context->io.MouseDown[button] && is_mouse_drag_past_threshold(button, threshold);
  }
  fan::vec2 get_mouse_drag_delta(mouse_button_t button, float threshold) {
    const io_t& io = gui_context->io;
    if ((io.MouseDown[button] || io.MouseReleased[button]) && is_mouse_drag_past_threshold(button, threshold) &&
        is_mouse_pos_valid(&io.MousePos) && is_mouse_pos_valid(&io.MouseClickedPos[button])) {
      return io.MousePos - io.MouseClickedPos[button];
    }
    return fan::vec2(0, 0);
  }
  void reset_mouse_drag_delta(mouse_button_t button) { gui_context->io.MouseClickedPos[button] = gui_context->io.MousePos; }
  mouse_cursor_t get_mouse_cursor() { return gui_context->mouse_cursor; }
  void set_mouse_cursor(mouse_cursor_t cursor) { gui_context->mouse_cursor = cursor; }
  void set_next_frame_want_capture_mouse(bool want) { gui_context->want_capture_mouse_next_frame = want; }

  const char* get_clipboard_text() {
    context_t& g = *gui_context;
    return g.platform_io.platform_get_clipboard_text_fn ? g.platform_io.platform_get_clipboard_text_fn(&g) : "";
  }
  void set_clipboard_text(const char* text) {
    context_t& g = *gui_context;
    if (g.platform_io.platform_set_clipboard_text_fn) { g.platform_io.platform_set_clipboard_text_fn(&g, text); }
  }

  //------------------------------------------------------- the frame

  static void set_ime_position(context_t* ctx, viewport_t* viewport, platform_ime_data_t* data);

  context_t* create_context(font_atlas_t* atlas) {
    context_t* before = gui_context;
    context_t* ctx = new_<context_t>(atlas ? atlas : new_<font_atlas_t>());
    gui_context = ctx;
    context_t& g = *ctx;
    g.platform_ime_data_prev.input_pos = fan::vec2(-1.0f, -1.0f); // another one, so the first is given
    g.platform_io.platform_set_ime_data_fn = set_ime_position;
    g.platform_io.viewports.push_back(&g.main_viewport);
    g.main_viewport.flags = viewport_flags_is_platform_window;
    g.background_draw_list = new_<draw_list_t>(&g.draw_list_shared_data);
    g.foreground_draw_list = new_<draw_list_t>(&g.draw_list_shared_data);
    g.background_draw_list->_OwnerName = "##Background";
    g.foreground_draw_list->_OwnerName = "##Foreground";
#ifdef __APPLE__
    g.io.ConfigMacOSXBehaviors = true;
#endif
    window_settings_startup();
    table_startup();
    dock_startup();
    g.initialized = true;
    if (before) { gui_context = before; }
    return ctx;
  }

  static vector_t<settings_part_t> settings_parts;
  static void save_settings(const char* path);

  void destroy_context(context_t* ctx) {
    context_t* before = gui_context;
    if (ctx == NULL) { ctx = before; }
    if (ctx == NULL) { return; }
    gui_context = ctx;
    context_t& g = *ctx;
    if (g.settings_loaded && g.io.IniFilename) { save_settings(g.io.IniFilename); }
    edit_shutdown();
    dock_shutdown();
    table_shutdown();
    window_settings_shutdown();
    settings_parts.clear();
    g.windows.clear_delete();
    g.tab_bars.clear_delete();
    delete_(g.background_draw_list);
    delete_(g.foreground_draw_list);
    delete_(g.io.Fonts);
    delete_(ctx);
    gui_context = before != ctx ? before : NULL;
  }
  context_t* get_current_context() { return gui_context; }
  io_t& get_io() { return gui_context->io; }
  platform_io_t& get_platform_io() { return gui_context->platform_io; }
  style_t& get_style() { return gui_context->style; }
  draw_data_t* get_draw_data() { return gui_context->draw_data.valid ? &gui_context->draw_data : NULL; }
  double get_time() { return gui_context->time; }
  int get_frame_count() { return gui_context->frame_count; }
  viewport_t* get_main_viewport() { return &gui_context->main_viewport; }

  // drawn in for the first time in this frame
  static draw_list_t* fresh_list(draw_list_t* list) {
    context_t& g = *gui_context;
    if (list->cmd_buffer.size == 0) {
      list->_ResetForNewFrame();
      list->push_texture_id(g.io.Fonts->tex_id);
      list->push_clip_rect(g.main_viewport.pos, g.main_viewport.pos + g.main_viewport.size, false);
    }
    return list;
  }
  draw_list_t* get_background_draw_list(viewport_t*) { return fresh_list(gui_context->background_draw_list); }
  draw_list_t* get_foreground_draw_list(viewport_t*) { return fresh_list(gui_context->foreground_draw_list); }

  static void set_font(font_t* font) {
    context_t& g = *gui_context;
    g.font = font;
    g.font_base_size = max_of(1.0f, g.io.FontGlobalScale * font->font_size * font->scale);
    g.font_size = g.current_window ? g.current_window->calc_font_size() : 0.0f;
    g.font_scale = g.font_size / font->font_size;
    g.draw_list_shared_data.font = font;
    g.draw_list_shared_data.font_size = g.font_size;
    g.draw_list_shared_data.font_scale = g.font_scale;
  }
  static font_t* default_font() {
    io_t& io = gui_context->io;
    return io.FontDefault ? io.FontDefault : io.Fonts->Fonts[0];
  }

  static void update_hovered_and_active() {
    context_t& g = *gui_context;
    const float dt = g.io.DeltaTime;
    if (g.drag_drop_active && g.drag_drop_payload.source_id == g.active_id) { // it may not be drawn any more
      keep_alive_id(g.active_id);
    }

    if (!g.hovered_id_previous_frame) { g.hovered_id_timer = 0.0f; }
    if (g.hovered_id) { g.hovered_id_timer += dt; }
    g.hovered_id_previous_frame = g.hovered_id;
    g.hovered_id_previous_frame_item_count = 0;
    g.hovered_id = 0;
    g.hovered_id_allow_overlap = g.hovered_id_is_disabled = false;

    if (g.active_id != 0 && g.active_id_is_alive != g.active_id && g.active_id_previous_frame == g.active_id) { // it is gone
      clear_active_id();
    }
    if (g.active_id) { g.active_id_timer += dt; }
    g.last_active_id_timer += dt;
    g.active_id_previous_frame = g.active_id;
    g.active_id_is_alive = 0;
    g.active_id_has_been_edited_this_frame = g.active_id_is_just_activated = false;
    if (g.temp_input_id != 0 && g.active_id != g.temp_input_id) { g.temp_input_id = 0; }
    if (g.deactivated_frame < g.frame_count) { g.deactivated_id = 0; }
    g.deactivated_is_alive = false;

    // hovered for long enough
    const bool still = g.mouse_stationary_timer >= g.style.HoverStationaryDelay;
    if (g.hover_item_delay_id == 0) { g.hover_item_unlocked_stationary_id = 0; }
    else if (still) { g.hover_item_unlocked_stationary_id = g.hover_item_delay_id; }
    if (g.hovered_window == NULL) { g.hover_window_unlocked_stationary_id = 0; }
    else if (still) { g.hover_window_unlocked_stationary_id = g.hovered_window->id; }
    g.hover_item_delay_id_previous_frame = g.hover_item_delay_id;
    if (g.hover_item_delay_id != 0) {
      g.hover_item_delay_timer += dt;
      g.hover_item_delay_clear_timer = 0.0f;
      g.hover_item_delay_id = 0;
    }
    else if (g.hover_item_delay_timer > 0.0f) {
      g.hover_item_delay_clear_timer += dt;
      if (g.hover_item_delay_clear_timer >= max_of(0.25f, dt * 2.0f)) {
        g.hover_item_delay_timer = g.hover_item_delay_clear_timer = 0.0f;
      }
    }
  }

  static void load_settings(const char* path);

  void new_frame() {
    context_t& g = *gui_context;
    io_t& io = g.io;
    if (!g.settings_loaded) {
      if (io.IniFilename) { load_settings(io.IniFilename); }
      g.settings_loaded = true;
    }
    if (g.settings_dirty_timer > 0.0f && (g.settings_dirty_timer -= io.DeltaTime) <= 0.0f) {
      g.settings_dirty_timer = 0.0f;
      if (io.IniFilename) { save_settings(io.IniFilename); }
      else { io.WantSaveIniSettings = true; }
    }

    g.time += io.DeltaTime;
    g.within_frame_scope = true;
    g.frame_count++;
    g.tooltip_count = g.windows_begun = 0;
    g.tooltip_previous_window = NULL;
    g.menus_id_submitted_this_frame.resize(0);
    g.framerate_times[g.framerate_index++ % arraysize(g.framerate_times)] = io.DeltaTime;
    const int frames = min_of(g.framerate_index, arraysize(g.framerate_times));
    float time = 0.0f;
    for (int i = 0; i < frames; i++) { time += g.framerate_times[i]; }
    io.Framerate = time > 0.0f ? frames / time : FLT_MAX;
    if (g.framerate_index == arraysize(g.framerate_times) * 2) { g.framerate_index = arraysize(g.framerate_times); }

    take_events();

    viewport_t& v = g.main_viewport;
    v.size = io.DisplaySize;
    g.work_inset_min = g.work_inset_min_next;
    g.work_inset_max = g.work_inset_max_next;
    g.work_inset_min_next = g.work_inset_max_next = fan::vec2(0, 0);
    v.work_pos = v.pos + g.work_inset_min;
    v.work_size = max_of(fan::vec2(0, 0), v.size - g.work_inset_min - g.work_inset_max);

    io.Fonts->locked = true;
    draw_list_shared_data_t& shared = g.draw_list_shared_data;
    shared.clip_rect_fullscreen = v.get_main_rect().to_vec4();
    shared.CurveTessellationTol = g.style.CurveTessellationTol;
    shared.set_circle_tessellation_max_error(g.style.CircleTessellationMaxError);
    shared.initial_flags = (g.style.AntiAliasedLines ? draw_list_flags_anti_aliased_lines : 0) |
                           (g.style.AntiAliasedLinesUseTex ? draw_list_flags_anti_aliased_lines_use_tex : 0) |
                           (g.style.AntiAliasedFill ? draw_list_flags_anti_aliased_fill : 0) |
                           (io.BackendFlags & backend_flags_renderer_has_vtx_offset ? draw_list_flags_allow_vtx_offset : 0);
    g.current_window = NULL;
    set_font(default_font());
    g.draw_data.valid = false;
    g.background_draw_list->cmd_buffer.resize(0);
    g.foreground_draw_list->cmd_buffer.resize(0);

    update_hovered_and_active();
    g.drag_drop_accept_id_prev = g.drag_drop_accept_id_curr;
    g.drag_drop_accept_id_curr = 0;
    g.drag_drop_accept_id_curr_rect_surface = FLT_MAX;
    g.drag_drop_within_source = g.drag_drop_within_target = false;
    g.drag_drop_hold_just_pressed_id = 0;

    update_keys();
    nav_new_frame();
    update_mouse();

    for (window_t* w : g.windows) {
      w->was_active = w->active;
      w->active = w->write_accessed = false;
      w->begin_count = 0;
    }
    g.mouse_cursor = mouse_cursor_arrow;
    windows_new_frame();
    g.want_capture_mouse_next_frame = g.want_capture_keyboard_next_frame = g.want_text_input_next_frame = -1;
    g.platform_ime_data_prev = g.platform_ime_data;
    g.platform_ime_data.want_visible = false;
    table_new_frame();

    g.current_window_stack.resize(0);
    g.begin_popup_stack.resize(0);
    g.item_flags_stack.resize(0);
    g.item_flags_stack.push_back(item_flags_default_e);
    g.current_item_flags = item_flags_default_e;
    g.group_stack.resize(0);
    dock_new_frame();

    // what is drawn outside any window goes here
    set_next_window_size(fan::vec2(400, 400), cond_first_use_ever);
    begin("Debug##Default");
  }

  void end_frame() {
    context_t& g = *gui_context;
    if (g.frame_count_ended == g.frame_count) { return; }
    while (g.current_window_stack.size > 1) { // a forgotten End
      end();
    }
    const platform_ime_data_t& ime = g.platform_ime_data;
    const platform_ime_data_t& was = g.platform_ime_data_prev;
    if (g.platform_io.platform_set_ime_data_fn && (ime.want_visible != was.want_visible || ime.input_pos != was.input_pos ||
                                                    ime.input_line_height != was.input_line_height)) {
      g.platform_io.platform_set_ime_data_fn(&g, &g.main_viewport, &g.platform_ime_data);
    }
    if (g.current_window && !g.current_window->write_accessed) { g.current_window->active = false; }
    end();
    dock_end_frame();

    if (g.drag_drop_active) {
      const bool source_gone = g.drag_drop_source_frame_count + 1 < g.frame_count;
      if (g.drag_drop_payload.delivery ||
          (source_gone && ((g.drag_drop_source_flags & drag_drop_flags_payload_auto_expire) || g.drag_drop_mouse_button == -1 ||
                            !is_mouse_down(g.drag_drop_mouse_button)))) {
        clear_drag_drop();
      }
      else if (source_gone && !(g.drag_drop_source_flags & drag_drop_flags_source_no_preview_tooltip)) {
        g.drag_drop_within_source = true;
        set_tooltip("...");
        g.drag_drop_within_source = false;
      }
    }
    g.within_frame_scope = false;
    g.frame_count_ended = g.frame_count;
    windows_end_frame();

    g.io.Fonts->locked = false;
    g.io.MousePosPrev = g.io.MousePos;
    g.io.AppFocusLost = false;
    g.io.MouseWheel = g.io.MouseWheelH = 0.0f;
    g.io.InputQueueCharacters.resize(0);
  }

  void render() {
    context_t& g = *gui_context;
    end_frame();
    if (g.frame_count_rendered == g.frame_count) { return; }
    g.frame_count_rendered = g.frame_count;
    draw_data_t& data = g.draw_data;
    data.clear();
    data.valid = true;
    data.display_pos = g.main_viewport.pos;
    data.DisplaySize = g.main_viewport.size;
    data.framebuffer_scale = g.io.DisplayFramebufferScale;
    data.owner_viewport = &g.main_viewport;
    g.main_viewport.draw_data = &data;
    if (g.background_draw_list->cmd_buffer.size) {
      add_draw_list_to_draw_data_ex(&data, &data.cmd_lists, g.background_draw_list);
    }
    windows_render();
    if (g.io.MouseDrawCursor && g.mouse_cursor != mouse_cursor_none) {
      const fan::vec2 points[] = {fan::vec2(0, 0), fan::vec2(11, 11), fan::vec2(6.5f, 11.5f), fan::vec2(9, 17),
        fan::vec2(6.5f, 18), fan::vec2(4, 12.5f), fan::vec2(0, 16)};
      fan::vec2 at[7]{};
      for (int i = 0; i < 7; i++) { at[i] = g.io.MousePos + points[i] * g.style.MouseCursorScale; }
      get_foreground_draw_list()->add_concave_poly_filled(at, 7, col32_white);
      get_foreground_draw_list()->add_polyline(at, 7, col32_black, draw_flags_closed, 1.0f);
    }
    if (g.foreground_draw_list->cmd_buffer.size) {
      add_draw_list_to_draw_data_ex(&data, &data.cmd_lists, g.foreground_draw_list);
    }
    for (draw_list_t* list : data.cmd_lists) { list->_PopUnusedDrawCmd(); }
  }

  //------------------------------------------------------- items

  void keep_alive_id(id_t id) {
    context_t& g = *gui_context;
    if (g.active_id == id) { g.active_id_is_alive = id; }
    if (g.deactivated_id == id) { g.deactivated_is_alive = true; }
  }

  void set_active_id(id_t id, window_t* window) {
    context_t& g = *gui_context;
    if (g.active_id != 0) {
      if (g.moving_window && g.active_id == g.moving_window->move_id) { g.moving_window = NULL; }
      g.deactivated_id = g.active_id;
      g.deactivated_frame = g.last_item_data.id == g.active_id ? g.frame_count : g.frame_count + 1;
      g.deactivated_was_edited = g.active_id_has_been_edited_before;
      g.deactivated_is_alive = g.active_id_is_alive == g.active_id;
    }
    g.active_id_is_just_activated = g.active_id != id;
    if (g.active_id_is_just_activated) {
      g.active_id_timer = 0.0f;
      g.active_id_has_been_pressed_before = g.active_id_has_been_edited_before = false;
      g.active_id_mouse_button = -1;
      if (id != 0) {
        g.last_active_id = id;
        g.last_active_id_timer = 0.0f;
      }
    }
    g.active_id = id;
    g.active_id_allow_overlap = g.active_id_no_clear_on_focus_loss = g.active_id_has_been_edited_this_frame =
      g.active_id_uses_arrows = false;
    g.active_id_window = window;
    if (id) {
      g.active_id_is_alive = id;
      g.active_id_source = g.nav_activate_id == id || g.nav_just_moved_to_id == id ? g.nav_input_source : input_source_mouse;
    }
  }
  void clear_active_id() { set_active_id(0, NULL); }
  void set_hovered_id(id_t id) {
    context_t& g = *gui_context;
    g.hovered_id = id;
    g.hovered_id_allow_overlap = false;
    if (id != 0 && g.hovered_id_previous_frame != id) { g.hovered_id_timer = 0.0f; }
  }
  void mark_item_edited(id_t id) {
    context_t& g = *gui_context;
    if (g.last_item_data.item_flags & item_flags_no_mark_edited) { return; }
    if (g.active_id == id || g.active_id == 0) {
      g.active_id_has_been_edited_this_frame = g.active_id_has_been_edited_before = true;
    }
    g.last_item_data.status_flags |= item_status_flags_edited;
  }
  bool is_clipped_ex(const fan::rect_t& bb, id_t id) {
    context_t& g = *gui_context;
    return !bb.overlaps(g.current_window->clip_rect) &&
           (id == 0 || (id != g.active_id && id != g.active_id_previous_frame && id != g.nav_id && id != g.nav_activate_id));
  }
  void set_last_item_data(id_t id, item_flags_t flags, item_status_flags_t status, const fan::rect_t& rect) {
    last_item_data_t& last = gui_context->last_item_data;
    last.id = id;
    last.item_flags = flags;
    last.status_flags = status;
    last.rect = last.nav_rect = rect;
  }

  bool item_add(const fan::rect_t& bb, id_t id, const fan::rect_t* nav_bb, item_flags_t extra_flags) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    last_item_data_t& last = g.last_item_data;
    last.id = id;
    last.rect = bb;
    last.nav_rect = nav_bb ? *nav_bb : bb;
    last.item_flags = g.current_item_flags | extra_flags;
    last.status_flags = 0;
    if (id != 0) {
      keep_alive_id(id);
      if (!(last.item_flags & item_flags_no_nav)) {
        window->dc.has_nav_items = true;
        nav_add_item(window, id, last.nav_rect, last.item_flags);
      }
      if (g.test_engine_hook_items && g_test_item_add) { g_test_item_add(id, last.nav_rect); }
      if (g.deactivated_id == id) { g.deactivated_frame = g.frame_count; }
    }
    g.next_item_data.has_width = g.next_item_data.has_open = false;
    const bool visible = bb.overlaps(window->clip_rect);
    if (!visible && is_clipped_ex(bb, id)) { return false; }
    if (visible) { last.status_flags |= item_status_flags_visible; }
    if (is_mouse_hovering_rect(bb.min, bb.max)) { last.status_flags |= item_status_flags_hovered_rect; }
    return true;
  }

  bool item_hoverable(const fan::rect_t& bb, id_t id, item_flags_t flags) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    if (id != 0 && g.hovered_id_previous_frame == id && !(flags & item_flags_allow_duplicate_id) &&
        ++g.hovered_id_previous_frame_item_count >= 2 && g.FanConflictId != id) {
      g.FanConflictId = id;
      copy_text(g.FanConflictWindow, window->name, arraysize(g.FanConflictWindow));
    }
    if (g.hovered_window != window || !is_mouse_hovering_rect(bb.min, bb.max)) { return false; }
    if (g.hovered_id != 0 && g.hovered_id != id && !g.hovered_id_allow_overlap) { return false; }
    if (g.active_id != 0 && g.active_id != id && !g.active_id_allow_overlap) { return false; }
    if (!(flags & item_flags_no_window_hoverable_check) && !is_window_content_hoverable(window)) {
      g.hovered_id_is_disabled = true;
      return false;
    }
    if (id != 0) {
      if (g.drag_drop_active && g.drag_drop_payload.source_id == id &&
          !(g.drag_drop_source_flags & drag_drop_flags_source_no_disable_hover)) {
        return false;
      }
      set_hovered_id(id);
      if (flags & item_flags_allow_overlap) {
        g.hovered_id_allow_overlap = true;
        if (g.hovered_id_previous_frame != id) { return false; }
      }
    }
    if (flags & item_flags_disabled) {
      if (g.active_id == id && id != 0) { clear_active_id(); }
      g.hovered_id_is_disabled = true;
      return false;
    }
    return !g.nav_disable_mouse_hover || (flags & item_flags_no_nav_disable_mouse_hover);
  }

  static hovered_flags_t with_tooltip_flags(hovered_flags_t flags, hovered_flags_t shared) {
    const hovered_flags_t delays = hovered_flags_delay_none | hovered_flags_delay_short | hovered_flags_delay_normal;
    return flags | (flags & delays ? shared & ~delays : shared);
  }

  bool is_item_hovered(hovered_flags_t flags) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    const last_item_data_t& last = g.last_item_data;
    if (g.nav_disable_mouse_hover && g.nav_cursor_visible && !(flags & hovered_flags_no_nav_override)) // the keyboard is on it
    {
      if (!is_item_focused() || ((last.item_flags & item_flags_disabled) && !(flags & hovered_flags_allow_when_disabled))) {
        return false;
      }
      if (flags & hovered_flags_for_tooltip) { flags = with_tooltip_flags(flags, g.style.HoverFlagsForTooltipNav); }
    }
    else {
      if (!(last.status_flags & item_status_flags_hovered_rect)) { return false; }
      if (flags & hovered_flags_for_tooltip) { flags = with_tooltip_flags(flags, g.style.HoverFlagsForTooltipMouse); }
      if (g.hovered_window != window && !(last.status_flags & item_status_flags_hovered_window) &&
          !(flags & hovered_flags_allow_when_overlapped_by_window)) {
        return false;
      }
      if (!(flags & hovered_flags_allow_when_blocked_by_active_item) && g.active_id != 0 && g.active_id != last.id &&
          !g.active_id_allow_overlap && g.active_id != window->move_id && g.active_id != window->tab_id) {
        return false;
      }
      if (!is_window_content_hoverable(window, flags) && !(last.item_flags & item_flags_no_window_hoverable_check)) {
        return false;
      }
      if ((last.item_flags & item_flags_disabled) && !(flags & hovered_flags_allow_when_disabled)) { return false; }
      if (last.id == window->move_id && window->write_accessed) { // the title bar, only right after Begin
        return false;
      }
      if ((last.item_flags & item_flags_allow_overlap) && last.id != 0 &&
          !(flags & hovered_flags_allow_when_overlapped_by_item) && g.hovered_id_previous_frame != last.id) {
        return false;
      }
    }
    const float delay = flags & hovered_flags_delay_normal  ? g.style.HoverDelayNormal
                        : flags & hovered_flags_delay_short ? g.style.HoverDelayShort
                                                            : 0.0f;
    if (delay > 0.0f || (flags & hovered_flags_stationary)) {
      const id_t id = last.id != 0 ? last.id : window->get_id_from_pos(last.rect.min);
      if ((flags & hovered_flags_no_shared_delay) && g.hover_item_delay_id_previous_frame != id) {
        g.hover_item_delay_timer = 0.0f;
      }
      g.hover_item_delay_id = id;
      if ((flags & hovered_flags_stationary) && g.hover_item_unlocked_stationary_id != id) { return false; }
      if (g.hover_item_delay_timer < delay) { return false; }
    }
    return true;
  }

  bool is_item_active() {
    context_t& g = *gui_context;
    return g.active_id != 0 && g.active_id == g.last_item_data.id;
  }
  bool is_item_focused() {
    context_t& g = *gui_context;
    return g.nav_id != 0 && g.nav_id == g.last_item_data.id;
  }
  bool is_item_clicked(mouse_button_t button) { return is_mouse_clicked(button) && is_item_hovered(); }
  bool is_item_visible() { return (gui_context->last_item_data.status_flags & item_status_flags_visible) != 0; }
  bool is_item_edited() { return (gui_context->last_item_data.status_flags & item_status_flags_edited) != 0; }
  bool is_item_toggled_open() { return (gui_context->last_item_data.status_flags & item_status_flags_toggled_open) != 0; }
  bool is_item_deactivated() {
    context_t& g = *gui_context;
    if (g.last_item_data.status_flags & item_status_flags_has_deactivated) {
      return (g.last_item_data.status_flags & item_status_flags_deactivated) != 0;
    }
    return g.deactivated_id != 0 && g.deactivated_id == g.last_item_data.id && g.deactivated_frame >= g.frame_count;
  }
  bool is_item_deactivated_after_edit() { return is_item_deactivated() && gui_context->deactivated_was_edited; }
  bool is_any_item_hovered() { return gui_context->hovered_id != 0 || gui_context->hovered_id_previous_frame != 0; }
  bool is_any_item_active() { return gui_context->active_id != 0; }
  id_t get_item_id() { return gui_context->last_item_data.id; }
  fan::vec2 get_item_rect_min() { return gui_context->last_item_data.rect.min; }
  fan::vec2 get_item_rect_max() { return gui_context->last_item_data.rect.max; }

  void push_item_flag(item_flags_t flag, bool on) {
    context_t& g = *gui_context;
    g.current_item_flags = on ? g.current_item_flags | flag : g.current_item_flags & ~flag;
    g.item_flags_stack.push_back(g.current_item_flags);
  }
  void pop_item_flag() {
    context_t& g = *gui_context;
    if (g.item_flags_stack.size <= 1) { return; }
    g.item_flags_stack.pop_back();
    g.current_item_flags = g.item_flags_stack.back();
  }
  void begin_disabled(bool disabled) {
    context_t& g = *gui_context;
    const bool was = (g.current_item_flags & item_flags_disabled) != 0;
    if (!was && disabled) {
      g.disabled_alpha_backup = g.style.Alpha;
      g.style.Alpha *= g.style.DisabledAlpha;
    }
    push_item_flag(item_flags_disabled, was || disabled);
    g.disabled_stack_size++;
  }
  void end_disabled() {
    context_t& g = *gui_context;
    if (g.disabled_stack_size <= 0) { return; }
    g.disabled_stack_size--;
    const bool was = (g.current_item_flags & item_flags_disabled) != 0;
    pop_item_flag();
    if (was && !(g.current_item_flags & item_flags_disabled)) { g.style.Alpha = g.disabled_alpha_backup; }
  }

  bool button_behavior(const fan::rect_t& bb, id_t id, bool* out_hovered, bool* out_held, button_flags_t flags) {
    context_t& g = *gui_context;
    window_t* window = get_current_window();
    item_flags_t item_flags = g.last_item_data.id == id ? g.last_item_data.item_flags : g.current_item_flags;
    if (flags & button_flags_allow_overlap) { item_flags |= item_flags_allow_overlap; }
    const bool repeats = (item_flags & item_flags_button_repeat) != 0;
    if (!(flags & button_flags_mouse_button_mask)) { flags |= button_flags_mouse_button_left; }
    if (!(flags & button_flags_pressed_on_mask)) {
      flags |= repeats ? button_flags_pressed_on_click : button_flags_pressed_on_default_e;
    }
    if (g.test_engine_hook_items && g_test_item_add && g.last_item_data.id != id) { g_test_item_add(id, bb); }

    // a child window over it does not count
    window_t* hovered_window = g.hovered_window;
    const bool flatten = (flags & button_flags_flatten_children) && hovered_window &&
                         hovered_window->root_window_dock_tree == window->root_window_dock_tree;
    if (flatten) { g.hovered_window = window; }
    bool pressed = false, hovered = item_hoverable(bb, id, item_flags);
    if (g.drag_drop_active && (flags & button_flags_pressed_on_drag_drop_hold) &&
        !(g.drag_drop_source_flags & drag_drop_flags_source_no_hold_to_open_others) &&
        is_item_hovered(hovered_flags_allow_when_blocked_by_active_item)) {
      const float hold = 0.70f;
      hovered = true;
      set_hovered_id(id);
      if (g.hovered_id_timer - g.io.DeltaTime <= hold && g.hovered_id_timer >= hold) {
        pressed = true;
        g.drag_drop_hold_just_pressed_id = id;
        focus_window(window);
      }
    }
    if (flatten) { g.hovered_window = hovered_window; }

    const id_t owner = flags & button_flags_no_test_key_owner ? key_owner_any : id;
    auto focus = [&] {
      if (!(flags & button_flags_no_nav_focus)) {
        set_nav_id(id, window);
        focus_window(window);
      }
      else { focus_window(window, focus_request_flags_restore_focused_child); }
    };
    if (hovered) {
      int clicked = -1, released = -1;
      for (int b = 0; b < 3; b++) {
        if (flags & (button_flags_mouse_button_left << b)) {
          if (clicked == -1 && is_mouse_clicked(b, input_flags_none, owner)) { clicked = b; }
          if (released == -1 && g.io.MouseReleased[b] && may_use(mouse_key(b), owner)) { released = b; }
        }
      }
      if (!(flags & button_flags_no_key_mods_allowed) || (!g.io.KeyCtrl && !g.io.KeyShift && !g.io.KeyAlt)) {
        if (clicked != -1 && g.active_id != id) {
          if (!(flags & button_flags_no_set_key_owner)) { set_key_owner(mouse_key(clicked), id); }
          if (flags & (button_flags_pressed_on_click_release | button_flags_pressed_on_click_release_anywhere)) {
            set_active_id(id, window);
            g.active_id_mouse_button = clicked;
            focus();
          }
          if ((flags & button_flags_pressed_on_click) ||
              ((flags & button_flags_pressed_on_double_click) && g.io.MouseClickedCount[clicked] == 2)) {
            pressed = true;
            if (flags & button_flags_no_holding_active_id) { clear_active_id(); }
            else { set_active_id(id, window); }
            g.active_id_mouse_button = clicked;
            focus();
          }
        }
        if ((flags & button_flags_pressed_on_release) && released != -1) {
          if (!(repeats && g.io.MouseDownDurationPrev[released] >= g.io.KeyRepeatDelay)) { pressed = true; }
          if (!(flags & button_flags_no_nav_focus)) { set_nav_id(id, window); }
          clear_active_id();
        }
        if (g.active_id == id && repeats && g.active_id_mouse_button != -1 &&
            g.io.MouseDownDuration[g.active_id_mouse_button] > 0.0f &&
            is_mouse_clicked(g.active_id_mouse_button, input_flags_repeat, owner)) {
          pressed = true;
        }
      }
      if (pressed) { g.nav_cursor_visible = false; }
    }

    // the keyboard
    if (g.nav_id == id && g.nav_cursor_visible && g.nav_disable_mouse_hover && !(flags & button_flags_no_hovered_on_focus)) {
      hovered = true;
    }
    if (g.nav_activate_down_id == id) {
      bool by_key = g.nav_activate_pressed_id == id;
      if (!by_key && repeats) {
        const float t = max_of(max_of(key_data(key_space)->DownDuration, key_data(key_enter)->DownDuration),
          key_data(key_gamepad_face_down)->DownDuration);
        by_key = calc_typematic_repeat_amount(t - g.io.DeltaTime, t, g.io.KeyRepeatDelay, g.io.KeyRepeatRate) > 0;
      }
      if (g.nav_activate_id == id || by_key) {
        pressed = true;
        set_active_id(id, window);
        g.active_id_source = g.nav_input_source;
        if (!(flags & button_flags_no_nav_focus)) { set_nav_id(id, window); }
      }
    }

    bool held = false;
    if (g.active_id == id) {
      if (g.active_id_source == input_source_mouse) {
        if (g.active_id_is_just_activated) { g.active_id_click_offset = g.io.MousePos - bb.min; }
        const int b = g.active_id_mouse_button;
        if (b == -1) { clear_active_id(); }
        else if (is_mouse_down(b, owner)) { held = true; }
        else {
          const bool on_release = (hovered && (flags & button_flags_pressed_on_click_release)) ||
                                  (flags & button_flags_pressed_on_click_release_anywhere);
          const bool second =
            (flags & button_flags_pressed_on_double_click) && g.io.MouseReleased[b] && g.io.MouseClickedLastCount[b] == 2;
          const bool repeated = repeats && g.io.MouseDownDurationPrev[b] >= g.io.KeyRepeatDelay;
          if (on_release && !g.drag_drop_active && !second && !repeated && may_use(mouse_key(b), owner)) { pressed = true; }
          clear_active_id();
        }
        if (!(flags & button_flags_no_nav_focus)) { g.nav_cursor_visible = false; }
      }
      else if (g.nav_activate_down_id == id) { held = true; }
      else { clear_active_id(); }
      if (pressed) { g.active_id_has_been_pressed_before = true; }
    }
    if (out_hovered) { *out_hovered = hovered; }
    if (out_held) { *out_held = held; }
    return pressed;
  }

  //------------------------------------------------------- ids

  id_t window_t::get_id(const char* text, const char* end) {
    return hash_str(text, end ? (size_t)(end - text) : 0, id_stack.back());
  }
  id_t window_t::get_id(const void* p) { return hash_data(&p, sizeof(void*), id_stack.back()); }
  id_t window_t::get_id(int n) { return hash_data(&n, sizeof(n), id_stack.back()); }
  id_t window_t::get_id_from_pos(const fan::vec2& p) {
    const int at[2] = {(int)(p.x - pos.x + scroll.x), (int)(p.y - pos.y + scroll.y)};
    return hash_data(at, sizeof(at), id_stack.back());
  }
  void push_id(const char* id) {
    window_t* w = gui_context->current_window;
    w->id_stack.push_back(w->get_id(id));
  }
  void push_id(const char* begin, const char* end) {
    window_t* w = gui_context->current_window;
    w->id_stack.push_back(w->get_id(begin, end));
  }
  void push_id(const void* id) {
    window_t* w = gui_context->current_window;
    w->id_stack.push_back(w->get_id(id));
  }
  void push_id(int id) {
    window_t* w = gui_context->current_window;
    w->id_stack.push_back(w->get_id(id));
  }
  void push_override_id(id_t id) { gui_context->current_window->id_stack.push_back(id); }
  void pop_id() {
    window_t* w = gui_context->current_window;
    if (w->id_stack.size > 1) { w->id_stack.pop_back(); }
  }
  id_t get_id(const char* id) { return gui_context->current_window->get_id(id); }
  id_t get_id(const char* begin, const char* end) { return gui_context->current_window->get_id(begin, end); }
  id_t get_id(const void* id) { return gui_context->current_window->get_id(id); }
  id_t get_id(int id) { return gui_context->current_window->get_id(id); }

  //------------------------------------------------------- where the next item goes

  void item_size(const fan::vec2& size, float baseline) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    if (window->skip_items) { return; }
    window_temp_data_t& dc = window->dc;
    const float down =
      baseline >= 0.0f ? max_of(0.0f, dc.curr_line_text_base_offset - baseline) : 0.0f; // to stand on the line's base line
    const float top = dc.is_same_line ? dc.cursor_pos_prev_line.y : dc.cursor_pos.y;
    const float height = max_of(dc.curr_line_size.y, dc.cursor_pos.y - top + size.y + down);
    dc.cursor_pos_prev_line = fan::vec2(dc.cursor_pos.x + size.x, top);
    dc.cursor_pos.x = trunc_(window->pos.x + dc.indent + dc.columns_offset);
    dc.cursor_pos.y = trunc_(top + height + g.style.ItemSpacing.y);
    dc.cursor_max_pos.x = max_of(dc.cursor_max_pos.x, dc.cursor_pos_prev_line.x);
    dc.cursor_max_pos.y = max_of(dc.cursor_max_pos.y, dc.cursor_pos.y - g.style.ItemSpacing.y);
    dc.prev_line_size.y = height;
    dc.curr_line_size.y = 0.0f;
    dc.prev_line_text_base_offset = max_of(dc.curr_line_text_base_offset, baseline);
    dc.curr_line_text_base_offset = 0.0f;
    dc.is_same_line = dc.is_set_pos = false;
    if (dc.horizontal) { same_line(); }
  }
  void same_line(float offset, float spacing) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    if (window->skip_items) { return; }
    window_temp_data_t& dc = window->dc;
    if (offset != 0.0f) {
      dc.cursor_pos.x = window->pos.x - window->scroll.x + offset + max_of(spacing, 0.0f) + dc.group_offset + dc.columns_offset;
    }
    else { dc.cursor_pos.x = dc.cursor_pos_prev_line.x + (spacing < 0.0f ? g.style.ItemSpacing.x : spacing); }
    dc.cursor_pos.y = dc.cursor_pos_prev_line.y;
    dc.curr_line_size = dc.prev_line_size;
    dc.curr_line_text_base_offset = dc.prev_line_text_base_offset;
    dc.is_same_line = true;
  }
  void new_line() {
    window_t* window = get_current_window();
    if (window->skip_items) { return; }
    const bool horizontal = window->dc.horizontal;
    window->dc.horizontal = window->dc.is_same_line = false;
    item_size(fan::vec2(0, window->dc.curr_line_size.y > 0.0f ? 0.0f : gui_context->font_size));
    window->dc.horizontal = horizontal;
  }
  void spacing() {
    if (!get_current_window()->skip_items) { item_size(fan::vec2(0, 0)); }
  }
  void dummy(const fan::vec2& size) {
    window_t* window = get_current_window();
    if (window->skip_items) { return; }
    const fan::rect_t bb(window->dc.cursor_pos, window->dc.cursor_pos + size);
    item_size(size);
    item_add(bb, 0);
  }
  void indent(float by) {
    window_t* window = get_current_window();
    window->dc.indent += by != 0.0f ? by : gui_context->style.IndentSpacing;
    window->dc.cursor_pos.x = window->pos.x + window->dc.indent + window->dc.columns_offset;
  }
  void unindent(float by) { indent(-(by != 0.0f ? by : gui_context->style.IndentSpacing)); }
  void align_text_to_frame_padding() {
    context_t& g = *gui_context;
    window_t* window = get_current_window();
    if (window->skip_items) { return; }
    window->dc.curr_line_size.y = max_of(window->dc.curr_line_size.y, g.font_size + g.style.FramePadding.y * 2);
    window->dc.curr_line_text_base_offset = max_of(window->dc.curr_line_text_base_offset, g.style.FramePadding.y);
  }

  void begin_group() {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    window_temp_data_t& dc = window->dc;
    context_t::group_data_t d;
    d.window_id = window->id;
    d.cursor_pos = dc.cursor_pos;
    d.cursor_pos_prev_line = dc.cursor_pos_prev_line;
    d.cursor_max_pos = dc.cursor_max_pos;
    d.curr_line_size = dc.curr_line_size;
    d.curr_line_text_base_offset = dc.curr_line_text_base_offset;
    d.indent = dc.indent;
    d.group_offset = dc.group_offset;
    d.is_same_line = dc.is_same_line;
    d.hovered_alive = g.hovered_id != 0;
    d.active_alive = g.active_id_is_alive;
    d.deactivated_alive = g.deactivated_is_alive;
    g.group_stack.push_back(d);
    dc.group_offset = dc.cursor_pos.x - window->pos.x - dc.columns_offset;
    dc.indent = dc.group_offset;
    dc.cursor_max_pos = dc.cursor_pos;
    dc.curr_line_size = fan::vec2(0, 0);
  }
  // the group is one item now: hovered, active or edited when something in it is
  void end_group() {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    window_temp_data_t& dc = window->dc;
    const context_t::group_data_t d = g.group_stack.back();
    g.group_stack.pop_back();
    const fan::rect_t bb(d.cursor_pos, max_of(max_of(dc.cursor_max_pos, g.last_item_data.rect.max), d.cursor_pos));
    dc.cursor_pos = d.cursor_pos;
    dc.cursor_pos_prev_line = d.cursor_pos_prev_line;
    dc.cursor_max_pos = max_of(d.cursor_max_pos, bb.max);
    dc.indent = d.indent;
    dc.group_offset = d.group_offset;
    dc.curr_line_size = d.curr_line_size;
    dc.is_same_line = d.is_same_line;
    dc.curr_line_text_base_offset = max_of(dc.prev_line_text_base_offset, d.curr_line_text_base_offset);
    item_size(bb.get_size());
    item_add(bb, 0, NULL, item_flags_no_tab_stop);
    const bool has_active = g.active_id && d.active_alive != g.active_id && g.active_id_is_alive == g.active_id;
    const bool has_deactivated = !d.deactivated_alive && g.deactivated_is_alive;
    last_item_data_t& last = g.last_item_data;
    if (has_active) { last.id = g.active_id; }
    else if (has_deactivated) { last.id = g.deactivated_id; }
    last.rect = bb;
    if (!d.hovered_alive && g.hovered_id != 0) { last.status_flags |= item_status_flags_hovered_window; }
    if (has_active && g.active_id_has_been_edited_this_frame) { last.status_flags |= item_status_flags_edited; }
    last.status_flags |= item_status_flags_has_deactivated | (has_deactivated ? item_status_flags_deactivated : 0);
  }

  void separator_ex(separator_flags_t flags, float thickness) {
    window_t* window = get_current_window();
    if (window->skip_items) { return; }
    window_temp_data_t& dc = window->dc;
    if (flags & separator_flags_vertical) {
      const fan::rect_t bb(dc.cursor_pos, dc.cursor_pos + fan::vec2(thickness, dc.curr_line_size.y));
      item_size(fan::vec2(thickness, 0.0f));
      if (item_add(bb, 0)) { window->draw_list->add_rect_filled(bb.min, bb.max, get_color_u32(col_separator)); }
      return;
    }
    const bool all_columns = (flags & separator_flags_span_all_columns) && dc.current_columns;
    const float x1 = all_columns ? window->pos.x + dc.indent : dc.cursor_pos.x,
                x2 = all_columns ? window->pos.x + window->size.x : window->work_rect.max.x;
    if (all_columns) { push_columns_background(); }
    const fan::rect_t bb(x1, dc.cursor_pos.y, x2, dc.cursor_pos.y + thickness);
    item_size(fan::vec2(0.0f, thickness == 1.0f ? 0.0f : thickness)); // a thin line takes no room
    if (item_add(bb, 0)) { window->draw_list->add_rect_filled(bb.min, bb.max, get_color_u32(col_separator)); }
    if (all_columns) { pop_columns_background(); }
  }
  void separator() {
    window_t* window = gui_context->current_window;
    if (!window->skip_items) {
      separator_ex(window->dc.horizontal
                     ? separator_flags_vertical
                     : separator_flags_horizontal | (window->dc.current_columns ? separator_flags_span_all_columns : 0));
    }
  }

  fan::vec2 get_content_region_avail() {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    return (window->dc.current_columns || g.current_table ? window->work_rect.max : window->content_region_rect.max) -
           window->dc.cursor_pos;
  }
  fan::vec2 get_content_region_max() { return get_content_region_avail() + get_cursor_screen_pos() - get_window_pos(); }
  fan::vec2 get_window_content_region_min() {
    window_t* w = gui_context->current_window;
    return w->content_region_rect.min - w->pos;
  }
  fan::vec2 get_window_content_region_max() {
    window_t* w = gui_context->current_window;
    return w->content_region_rect.max - w->pos;
  }
  fan::vec2 get_cursor_screen_pos() { return gui_context->current_window->dc.cursor_pos; }
  void set_cursor_screen_pos(const fan::vec2& pos) {
    window_t* w = get_current_window();
    w->dc.cursor_pos = pos;
    w->dc.is_set_pos = true;
  }
  fan::vec2 get_cursor_pos() {
    window_t* w = gui_context->current_window;
    return w->dc.cursor_pos - w->pos + w->scroll;
  }
  float get_cursor_pos_x() { return get_cursor_pos().x; }
  float get_cursor_pos_y() { return get_cursor_pos().y; }
  void set_cursor_pos(const fan::vec2& p) {
    window_t* w = get_current_window();
    set_cursor_screen_pos(w->pos - w->scroll + p);
  }
  void set_cursor_pos_x(float x) { set_cursor_pos(fan::vec2(x, get_cursor_pos_y())); }
  void set_cursor_pos_y(float y) { set_cursor_pos(fan::vec2(get_cursor_pos_x(), y)); }
  fan::vec2 get_cursor_start_pos() {
    window_t* w = gui_context->current_window;
    return w->dc.cursor_start_pos - w->pos;
  }

  void push_item_width(float width) {
    window_t* window = gui_context->current_window;
    window->dc.item_width_stack.push_back(window->dc.item_width);
    window->dc.item_width = width == 0.0f ? window->item_width_default : width;
    gui_context->next_item_data.has_width = false;
  }
  void push_multi_items_widths(int components, float full) {
    context_t& g = *gui_context;
    window_temp_data_t& dc = g.current_window->dc;
    dc.item_width_stack.push_back(dc.item_width);
    const float widths = full - g.style.ItemInnerSpacing.x * (components - 1);
    float end = widths;
    for (int i = components - 1; i > 0; i--) {
      const float begin = trunc_(widths * i / components);
      dc.item_width_stack.push_back(max_of(end - begin, 1.0f));
      end = begin;
    }
    dc.item_width = max_of(end, 1.0f);
    g.next_item_data.has_width = false;
  }
  void pop_item_width() {
    window_temp_data_t& dc = gui_context->current_window->dc;
    if (dc.item_width_stack.size == 0) { return; }
    dc.item_width = dc.item_width_stack.back();
    dc.item_width_stack.pop_back();
  }
  void set_next_item_width(float width) {
    gui_context->next_item_data.has_width = true;
    gui_context->next_item_data.width = width;
  }
  float calc_item_width() {
    context_t& g = *gui_context;
    float w = g.next_item_data.has_width ? g.next_item_data.width : g.current_window->dc.item_width;
    if (w < 0.0f) { w = max_of(1.0f, get_content_region_avail().x + w); }
    return trunc_(w);
  }
  fan::vec2 calc_item_size(fan::vec2 size, float default_w, float default_h) {
    const fan::vec2 room = size.x < 0.0f || size.y < 0.0f ? get_content_region_avail() : fan::vec2(0, 0);
    if (size.x <= 0.0f) { size.x = size.x == 0.0f ? default_w : max_of(4.0f, room.x + size.x); }
    if (size.y <= 0.0f) { size.y = size.y == 0.0f ? default_h : max_of(4.0f, room.y + size.y); }
    return size;
  }
  void push_text_wrap_pos(float x) {
    window_temp_data_t& dc = gui_context->current_window->dc;
    dc.text_wrap_pos_stack.push_back(dc.text_wrap_pos);
    dc.text_wrap_pos = x;
  }
  void pop_text_wrap_pos() {
    window_temp_data_t& dc = gui_context->current_window->dc;
    if (dc.text_wrap_pos_stack.size == 0) { return; }
    dc.text_wrap_pos = dc.text_wrap_pos_stack.back();
    dc.text_wrap_pos_stack.pop_back();
  }
  float calc_wrap_width_for_pos(const fan::vec2& pos, float wrap_x) {
    if (wrap_x < 0.0f) { return 0.0f; }
    window_t* window = gui_context->current_window;
    return max_of((wrap_x == 0.0f ? window->work_rect.max.x : wrap_x + window->pos.x - window->scroll.x) - pos.x, 1.0f);
  }
  float get_text_line_height() { return gui_context->font_size; }
  float get_text_line_height_with_spacing() { return gui_context->font_size + gui_context->style.ItemSpacing.y; }
  float get_frame_height() { return gui_context->font_size + gui_context->style.FramePadding.y * 2.0f; }
  float get_frame_height_with_spacing() { return get_frame_height() + gui_context->style.ItemSpacing.y; }

  void push_clip_rect(const fan::vec2& min, const fan::vec2& max, bool intersect) {
    window_t* window = get_current_window();
    window->draw_list->push_clip_rect(min, max, intersect);
    window->clip_rect = window->draw_list->_ClipRectStack.back();
  }
  void pop_clip_rect() {
    window_t* window = get_current_window();
    window->draw_list->pop_clip_rect();
    window->clip_rect = window->draw_list->_ClipRectStack.back();
  }
  // the channel that is chosen next begins with this
  void set_window_clip_rect_before_set_channel(window_t* window, const fan::rect_t& rect) {
    const fan::vec4 r = rect.to_vec4();
    window->clip_rect = rect;
    window->draw_list->_CmdHeader.clip_rect = r;
    window->draw_list->_ClipRectStack.back() = r;
  }

  //------------------------------------------------------- fonts, colours, style

  font_t* get_font() { return gui_context->font; }
  float get_font_size() { return gui_context->font_size; }
  void push_font(font_t* font) {
    context_t& g = *gui_context;
    font = font ? font : default_font();
    g.font_stack.push_back(font);
    set_font(font);
    g.current_window->draw_list->_SetTextureID(font->container_atlas->tex_id);
  }
  void pop_font() {
    context_t& g = *gui_context;
    if (g.font_stack.size == 0) { return; }
    g.font_stack.pop_back();
    font_t* font = g.font_stack.size ? g.font_stack.back() : default_font();
    set_font(font);
    g.current_window->draw_list->_SetTextureID(font->container_atlas->tex_id);
  }

  std::uint32_t get_color_u32(col_t i, float times) {
    style_t& s = gui_context->style;
    fan::color c = s.Colors[i];
    c.a *= s.Alpha * times;
    return c.get_gui_color();
  }
  std::uint32_t get_color_u32(const fan::color& col) {
    fan::color c = col;
    c.a *= gui_context->style.Alpha;
    return c.get_gui_color();
  }
  std::uint32_t get_color_u32(std::uint32_t col, float times) {
    times *= gui_context->style.Alpha;
    if (times >= 1.0f) { return col; }
    return (col & ~col32_a_mask) | ((std::uint32_t)((col >> col32_a_shift) * times) << col32_a_shift);
  }
  const fan::color& get_style_color(col_t i) { return gui_context->style.Colors[i]; }

  void push_style_color(col_t i, const fan::color& col) {
    context_t& g = *gui_context;
    context_t::color_mod_t mod;
    mod.col = i;
    mod.old = g.style.Colors[i];
    g.color_stack.push_back(mod);
    g.style.Colors[i] = col;
  }
  void push_style_color(col_t i, std::uint32_t col) { push_style_color(i, fan::color::from_abgr(col)); }
  void pop_style_color(int count) {
    context_t& g = *gui_context;
    for (; count > 0 && g.color_stack.size > 0; count--) {
      g.style.Colors[g.color_stack.back().col] = g.color_stack.back().old;
      g.color_stack.pop_back();
    }
  }

#define F(m) {1, (int)offsetof(style_t, m)}
#define V(m) {2, (int)offsetof(style_t, m)}
  static const struct {
    int count, at;
  } style_vars[] = // in the order of style_var_e
    {F(Alpha), F(DisabledAlpha), V(WindowPadding), F(WindowRounding), F(WindowBorderSize), V(WindowMinSize), V(WindowTitleAlign),
      F(ChildRounding), F(ChildBorderSize), F(PopupRounding), F(PopupBorderSize), V(FramePadding), F(FrameRounding),
      F(FrameBorderSize), V(ItemSpacing), V(ItemInnerSpacing), F(IndentSpacing), V(CellPadding), F(ScrollbarSize),
      F(ScrollbarRounding), F(GrabMinSize), F(GrabRounding), F(TabRounding), F(TabBorderSize), F(TabBarBorderSize),
      F(TabBarOverlineSize), F(TableAngledHeadersAngle), V(TableAngledHeadersTextAlign), V(ButtonTextAlign),
      V(SelectableTextAlign), F(SeparatorTextBorderSize), V(SeparatorTextAlign), V(SeparatorTextPadding),
      F(DockingSeparatorSize)};
#undef F
#undef V
  static_assert(arraysize(style_vars) == style_var_count, "one for each style var");
  static float* style_var(int i) { return (float*)((char*)&gui_context->style + style_vars[i].at); }

  void push_style_var(style_var_t i, const fan::vec2& v) {
    float* at = style_var(i);
    context_t::style_mod_t mod;
    mod.var = i;
    mod.old = fan::vec2(at[0], style_vars[i].count == 2 ? at[1] : 0.0f);
    gui_context->style_var_stack.push_back(mod);
    at[0] = v.x;
    if (style_vars[i].count == 2) { at[1] = v.y; }
  }
  void push_style_var(style_var_t i, float v) { push_style_var(i, fan::vec2(v, v)); }
  void pop_style_var(int count) {
    context_t& g = *gui_context;
    for (; count > 0 && g.style_var_stack.size > 0; count--) {
      const context_t::style_mod_t mod = g.style_var_stack.back();
      g.style_var_stack.pop_back();
      float* at = style_var(mod.var);
      at[0] = mod.old.x;
      if (style_vars[mod.var].count == 2) { at[1] = mod.old.y; }
    }
  }

  //------------------------------------------------------- text and frames

  const char* find_rendered_text_end(const char* text, const char* end) // to ##
  {
    const char* p = text;
    while ((end ? p < end : true) && *p && !(p[0] == '#' && p[1] == '#')) { p++; }
    return p;
  }
  fan::vec2 calc_text_size(const char* text, const char* end, bool hide_after_hash, float wrap_width) {
    context_t& g = *gui_context;
    if (hide_after_hash) { end = find_rendered_text_end(text, end); }
    if (text == end) { return fan::vec2(0.0f, g.font_size); }
    fan::vec2 size = g.font->calc_text_size_a(g.font_size, FLT_MAX, wrap_width, text, end, NULL);
    size.x = trunc_(size.x + 0.99999f);
    return size;
  }
  void render_text(fan::vec2 pos, const char* text, const char* end, bool hide_after_hash) {
    context_t& g = *gui_context;
    end = hide_after_hash ? find_rendered_text_end(text, end) : end ? end : text + strlen(text);
    if (text != end) { g.current_window->draw_list->add_text(g.font, g.font_size, pos, get_color_u32(col_text), text, end); }
  }
  void render_text_wrapped(fan::vec2 pos, const char* text, const char* end, float wrap_width) {
    context_t& g = *gui_context;
    end = end ? end : text + strlen(text);
    if (text != end) {
      g.current_window->draw_list->add_text(g.font, g.font_size, pos, get_color_u32(col_text), text, end, wrap_width);
    }
  }
  void render_text_clipped_ex(draw_list_t* list, const fan::vec2& min, const fan::vec2& max, const char* text, const char* end,
    const fan::vec2* known, const fan::vec2& align, const fan::rect_t* clip) {
    fan::vec2 pos = min;
    const fan::vec2 size = known ? *known : calc_text_size(text, end, false, 0.0f);
    const fan::vec2 a = clip ? clip->min : min, b = clip ? clip->max : max;
    const bool cut = pos.x + size.x >= b.x || pos.y + size.y >= b.y || (clip && (pos.x < a.x || pos.y < a.y));
    if (align.x > 0.0f) { pos.x = max_of(pos.x, pos.x + (max.x - pos.x - size.x) * align.x); }
    if (align.y > 0.0f) { pos.y = max_of(pos.y, pos.y + (max.y - pos.y - size.y) * align.y); }
    const fan::vec4 r(a.x, a.y, b.x, b.y);
    list->add_text(NULL, 0.0f, pos, get_color_u32(col_text), text, end, 0.0f, cut ? &r : NULL);
  }
  void render_text_clipped(const fan::vec2& min, const fan::vec2& max, const char* text, const char* end, const fan::vec2* known,
    const fan::vec2& align, const fan::rect_t* clip) {
    end = find_rendered_text_end(text, end);
    if (text != end) { render_text_clipped_ex(gui_context->current_window->draw_list, min, max, text, end, known, align, clip); }
  }
  void render_text_ellipsis(draw_list_t* list, const fan::vec2& min, const fan::vec2& max, float clip_max_x, float ellipsis_max_x,
    const char* text, const char* end, const fan::vec2* known) {
    if (end == NULL) { end = find_rendered_text_end(text); }
    const fan::vec2 size = known ? *known : calc_text_size(text, end, false, 0.0f);
    if (size.x <= max.x - min.x) {
      render_text_clipped_ex(list, min, fan::vec2(clip_max_x, max.y), text, end, &size);
      return;
    }
    font_t* font = list->_Data->font;
    const float font_size = list->_Data->font_size, scale = list->_Data->font_scale, dots = font->ellipsis_width * scale;
    const char* cut = NULL;
    float width =
      font->calc_text_size_a(font_size, max_of(max_of(max.x, ellipsis_max_x) - dots - min.x, 1.0f), 0.0f, text, end, &cut).x;
    if (cut == text && cut < end) // one letter at least
    {
      unsigned int c;
      cut = text + text_char_from_utf8(&c, text, end);
      width = font->calc_text_size_a(font_size, FLT_MAX, 0.0f, text, cut).x;
    }
    while (cut > text && char_is_blank_a(cut[-1])) {
      cut--;
      width -= font->calc_text_size_a(font_size, FLT_MAX, 0.0f, cut, cut + 1).x;
    }
    render_text_clipped_ex(list, min, fan::vec2(clip_max_x, max.y), text, cut, &size);
    fan::vec2 pos = trunc(fan::vec2(min.x + width, min.y));
    if (pos.x + dots <= ellipsis_max_x) {
      for (int i = 0; i < font->ellipsis_char_count; i++, pos.x += font->ellipsis_char_step * scale) {
        font->render_char(list, font_size, pos, get_color_u32(col_text), font->ellipsis_char);
      }
    }
  }
  void render_frame_border(fan::vec2 min, fan::vec2 max, float rounding) {
    context_t& g = *gui_context;
    const float size = g.style.FrameBorderSize;
    if (size <= 0.0f) { return; }
    g.current_window->draw_list->add_rect(
      min + fan::vec2(1, 1), max + fan::vec2(1, 1), get_color_u32(col_border_shadow), rounding, 0, size);
    g.current_window->draw_list->add_rect(min, max, get_color_u32(col_border), rounding, 0, size);
  }
  void render_frame(fan::vec2 min, fan::vec2 max, std::uint32_t fill, bool borders, float rounding) {
    gui_context->current_window->draw_list->add_rect_filled(min, max, fill, rounding);
    if (borders) { render_frame_border(min, max, rounding); }
  }

  //------------------------------------------------------- drag and drop

  void clear_drag_drop() {
    context_t& g = *gui_context;
    g.drag_drop_active = false;
    g.drag_drop_payload.clear();
    g.drag_drop_accept_flags = 0;
    g.drag_drop_accept_id_curr = g.drag_drop_accept_id_prev = 0;
    g.drag_drop_accept_id_curr_rect_surface = FLT_MAX;
    g.drag_drop_accept_frame_count = -1;
    g.drag_drop_payload_buf.clear();
  }
  bool is_drag_drop_active() { return gui_context->drag_drop_active; }

  bool begin_drag_drop_source(drag_drop_flags_t flags) {
    context_t& g = *gui_context;
    window_t* window = g.current_window;
    int button = mouse_button_left;
    id_t source, parent = 0;
    if (flags & drag_drop_flags_source_extern) {
      source = hash_str("#SourceExtern");
      button = g.io.MouseDown[0] ? 0 : -1;
      keep_alive_id(source);
      set_active_id(source, NULL);
    }
    else {
      source = g.last_item_data.id;
      if (source != 0) {
        if (g.active_id != source) { return false; }
        if (g.active_id_mouse_button != -1) { button = g.active_id_mouse_button; }
        if (!g.io.MouseDown[button] || window->skip_items) { return false; }
        g.active_id_allow_overlap = false;
      }
      else // a text or a picture has no id: it gets one from its place
      {
        if (!(flags & drag_drop_flags_source_allow_null_id) || !g.io.MouseDown[button] || window->skip_items) { return false; }
        if (!(g.last_item_data.status_flags & item_status_flags_hovered_rect) &&
            (g.active_id == 0 || g.active_id_window != window)) {
          return false;
        }
        source = g.last_item_data.id = window->get_id_from_pos(g.last_item_data.rect.min);
        keep_alive_id(source);
        const bool hovered = item_hoverable(g.last_item_data.rect, source, g.last_item_data.item_flags);
        if (hovered && g.io.MouseClicked[button]) {
          set_active_id(source, window);
          focus_window(window);
        }
        if (g.active_id == source) { g.active_id_allow_overlap = hovered; }
      }
      if (g.active_id != source || !is_mouse_dragging(button)) { return false; }
      parent = window->id_stack.back();
    }
    if (!g.drag_drop_active) {
      clear_drag_drop();
      g.drag_drop_payload.source_id = source;
      g.drag_drop_payload.source_parent_id = parent;
      g.drag_drop_active = true;
      g.drag_drop_source_flags = flags;
      g.drag_drop_mouse_button = button;
      if (source == g.active_id) { g.active_id_no_clear_on_focus_loss = true; }
    }
    g.drag_drop_source_frame_count = g.frame_count;
    g.drag_drop_within_source = true;
    if (!(flags & drag_drop_flags_source_no_preview_tooltip)) {
      begin_tooltip();
      if (g.drag_drop_accept_id_prev && (g.drag_drop_accept_flags & drag_drop_flags_accept_no_preview_tooltip)) {
        g.current_window->hidden = g.current_window->skip_items = true;
        g.current_window->hidden_frames_can_skip_items = 1;
      }
    }
    if (!(flags & (drag_drop_flags_source_no_disable_hover | drag_drop_flags_source_extern))) {
      g.last_item_data.status_flags &= ~item_status_flags_hovered_rect;
    }
    return true;
  }
  void end_drag_drop_source() {
    context_t& g = *gui_context;
    if (!(g.drag_drop_source_flags & drag_drop_flags_source_no_preview_tooltip)) { end_tooltip(); }
    if (g.drag_drop_payload.data_frame_count == -1) { // nothing was given
      clear_drag_drop();
    }
    g.drag_drop_within_source = false;
  }
  bool set_drag_drop_payload(const char* type, const void* data, size_t size, cond_t cond) {
    context_t& g = *gui_context;
    payload_t& payload = g.drag_drop_payload;
    if (cond == 0 || cond == cond_always || payload.data_frame_count == -1) {
      copy_text(payload.data_type, type, arraysize(payload.data_type));
      g.drag_drop_payload_buf.resize((int)size);
      if (size > 0) { memcpy(g.drag_drop_payload_buf.data, data, size); }
      payload.data = size > 0 ? g.drag_drop_payload_buf.data : NULL;
      payload.data_size = (int)size;
    }
    payload.data_frame_count = g.frame_count;
    return g.drag_drop_accept_frame_count == g.frame_count || g.drag_drop_accept_frame_count == g.frame_count - 1;
  }

  static bool begin_target(const fan::rect_t& bb, id_t id) {
    context_t& g = *gui_context;
    window_t *window = g.current_window, *hovered = g.hovered_window_under_moving_window;
    if (hovered == NULL || window->root_window_dock_tree != hovered->root_window_dock_tree || window->skip_items ||
        id == g.drag_drop_payload.source_id) {
      return false;
    }
    g.drag_drop_target_rect = bb;
    g.drag_drop_target_clip_rect = window->clip_rect;
    g.drag_drop_target_id = id;
    g.drag_drop_within_target = true;
    return true;
  }
  bool begin_drag_drop_target_custom(const fan::rect_t& bb, id_t id) {
    return gui_context->drag_drop_active && is_mouse_hovering_rect(bb.min, bb.max) && begin_target(bb, id);
  }
  bool begin_drag_drop_target() {
    context_t& g = *gui_context;
    if (!g.drag_drop_active || !(g.last_item_data.status_flags & item_status_flags_hovered_rect)) { return false; }
    const fan::rect_t& rect =
      g.last_item_data.status_flags & item_status_flags_has_display_rect ? g.last_item_data.display_rect : g.last_item_data.rect;
    id_t id = g.last_item_data.id;
    if (id == 0) { keep_alive_id(id = g.current_window->get_id_from_pos(rect.min)); }
    return begin_target(rect, id);
  }
  const payload_t* accept_drag_drop_payload(const char* type, drag_drop_flags_t flags) {
    context_t& g = *gui_context;
    payload_t& payload = g.drag_drop_payload;
    if (type && !payload.is_data_type(type)) { return NULL; }
    const bool was = g.drag_drop_accept_id_prev == g.drag_drop_target_id;
    const fan::rect_t& r = g.drag_drop_target_rect;
    if (r.get_area() > g.drag_drop_accept_id_curr_rect_surface) { // a smaller one inside takes it
      return NULL;
    }
    g.drag_drop_accept_flags = flags;
    g.drag_drop_accept_id_curr = g.drag_drop_target_id;
    g.drag_drop_accept_id_curr_rect_surface = r.get_area();
    g.drag_drop_accept_frame_count = g.frame_count;
    payload.preview = was;
    if (was && !((flags | g.drag_drop_source_flags) & drag_drop_flags_accept_no_draw_default_rect)) {
      window_t* window = g.current_window;
      fan::rect_t bb = r;
      bb.clip_with(g.drag_drop_target_clip_rect);
      bb.expand(3.5f);
      const bool outside = !window->clip_rect.contains(bb);
      if (outside) { window->draw_list->push_clip_rect_full_screen(); }
      window->draw_list->add_rect(bb.min, bb.max, get_color_u32(col_drag_drop_target), 0.0f, 0, 2.0f);
      if (outside) { window->draw_list->pop_clip_rect(); }
    }
    if ((g.drag_drop_source_flags & drag_drop_flags_source_extern) && g.drag_drop_mouse_button == -1) {
      payload.delivery = was && g.drag_drop_source_frame_count < g.frame_count;
    }
    else { payload.delivery = was && !is_mouse_down(g.drag_drop_mouse_button); }
    return payload.delivery || (flags & drag_drop_flags_accept_before_delivery) ? &payload : NULL;
  }
  void end_drag_drop_target() {
    gui_context->drag_drop_within_target = false;
    if (gui_context->drag_drop_payload.delivery) { clear_drag_drop(); }
  }
  const payload_t* get_drag_drop_payload() {
    context_t& g = *gui_context;
    return g.drag_drop_active && g.drag_drop_payload.data_frame_count != -1 ? &g.drag_drop_payload : NULL;
  }

  //------------------------------------------------------- the settings file

  void add_settings_part(const settings_part_t& part) { settings_parts.push_back(part); }
  void mark_ini_settings_dirty() {
    context_t& g = *gui_context;
    if (g.settings_dirty_timer <= 0.0f) { g.settings_dirty_timer = g.io.IniSavingRate; }
  }

#ifdef _WIN32
  extern "C"
    __declspec(dllimport) int __stdcall MultiByteToWideChar(unsigned int, unsigned long, const char*, int, wchar_t*, int);
  static FILE* open_file(const char* path, const wchar_t* mode) {
    wchar_t wide[1024];
    if (!MultiByteToWideChar(65001, 0, path, -1, wide, arraysize(wide))) { return NULL; }
    FILE* f = NULL;
    _wfopen_s(&f, wide, mode);
    return f;
  }
#define OPEN(path, mode) open_file(path, L##mode)
#else
#define OPEN(path, mode) fopen(path, mode)
#endif

  // [type][name], then lines for whoever keeps that type
  static void load_settings(const char* path) {
    FILE* f = OPEN(path, "rb");
    if (!f) { return; }
    vector_t<char> text;
    char part[4096];
    for (size_t n; (n = fread(part, 1, sizeof(part), f)) > 0;) {
      text.resize(text.size + (int)n);
      memcpy(text.data + text.size - n, part, n);
    }
    fclose(f);
    text.push_back(0);

    for (auto& p : settings_parts) {
      if (p.clear) { p.clear(); }
    }
    void* entry = NULL;
    void (*take)(void*, const char*) = NULL;
    for (char *line = text.data, *next; *line; line = next) {
      char* end = line + strcspn(line, "\r\n");
      next = end + strspn(end, "\r\n");
      *end = 0;
      if (line[0] == '[' && end > line && end[-1] == ']') {
        end[-1] = 0;
        char* type_end = strchr(line + 1, ']');
        char* name = type_end ? strchr(type_end + 1, '[') : NULL;
        if (!name) { continue; }
        *type_end = 0;
        entry = NULL;
        for (auto& p : settings_parts) {
          if (strcmp(p.type, line + 1) == 0) {
            entry = p.open(name + 1);
            take = p.line;
          }
        }
      }
      else if (entry && *line && *line != ';') { take(entry, line); }
    }
    for (auto& p : settings_parts) {
      if (p.apply) { p.apply(); }
    }
  }
  static void save_settings(const char* path) {
    gui_context->settings_dirty_timer = 0.0f;
    vector_t<char> text;
    for (auto& p : settings_parts) { p.write(&text); }
    if (FILE* f = OPEN(path, "wt")) {
      fwrite(text.data, 1, (size_t)text.size, f);
      fclose(f);
    }
  }

  //------------------------------------------------------- where the system shows what is being composed (Chinese, Japanese)

#if defined(_WIN32)
#ifdef _MSC_VER
#pragma comment(lib, "imm32")
#endif
  static void set_ime_position(context_t*, viewport_t* viewport, platform_ime_data_t* data) {
    HWND window = (HWND)viewport->platform_handle_raw;
    HIMC ime = window ? ::ImmGetContext(window) : NULL;
    if (!ime) { return; }
    const POINT at = {(LONG)(data->input_pos.x - viewport->pos.x), (LONG)(data->input_pos.y - viewport->pos.y)};
    COMPOSITIONFORM text = {};
    text.ptCurrentPos = at;
    text.dwStyle = CFS_FORCE_POSITION;
    ::ImmSetCompositionWindow(ime, &text);
    CANDIDATEFORM list = {};
    list.dwStyle = CFS_CANDIDATEPOS;
    list.ptCurrentPos = at;
    ::ImmSetCandidateWindow(ime, &list);
    ::ImmReleaseContext(window, ime);
  }
#else
  static void set_ime_position(context_t*, viewport_t*, platform_ime_data_t*) {}
#endif
}
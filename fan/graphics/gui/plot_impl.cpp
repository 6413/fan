// fan's own graphs. Only needs the gui's draw list, items and input.
//
// begin_plot, then the setup_* calls, then what is drawn. The first drawing call (or anything that asks for a
// position) ends the setup: finish() places the graph, reads the mouse and draws the grid. An axis without limits
// shows all its points: they are collected while drawing (fit) and used from the next frame on.
// Mouse: wheel zooms, middle button pulls, right button zooms to a box, left double click shows everything again.
// The same on the numbers of an axis changes only that axis. A click in the legend hides a line.
module;

#if defined(FAN_WINDOW) && defined(FAN_GUI)
  #include <float.h>
  #include <stdarg.h>
  #include <stddef.h>
  #include <stdint.h>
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
#if !defined(FAN_WASM)
import fan.graphics.gui.vulkan;
#endif
import fan.graphics.gui.types;
import fan.window.input;
#if defined(FAN_TEST)
import fan.test.mode;
#endif

namespace fan::graphics::gui::plot {

  inline constexpr fan::color automatic = fan::color(0, 0, 0, -1);

  struct plot_style_t {
    f32_t line_weight = 1, marker_size = 4, marker_weight = 1, fill_alpha = 1;
    int marker = marker_none;
    f32_t plot_border_size = 1, minor_alpha = 0.25f;
    fan::vec2 plot_padding = 10, label_padding = 5, legend_padding = 10, legend_inner_padding = 5;
    fan::vec2 legend_spacing = fan::vec2(5, 0), mouse_pos_padding = 10, annotation_padding = 2, fit_padding = 0;
    fan::vec2 plot_default_size = fan::vec2(400, 300), plot_min_size = fan::vec2(200, 150);
    fan::vec2 major_tick_len = 10, minor_tick_len = 5, tick_size = 1, major_grid_size = 1, minor_grid_size = 1;
    std::array<fan::color, col_count> colors = [] { std::array<fan::color, col_count> c; c.fill(automatic); return c; }();
    std::vector<fan::color> lines = {   // the colours of the items, in turn
      fan::color(0.298f, 0.447f, 0.69f), fan::color(0.867f, 0.518f, 0.322f), fan::color(0.333f, 0.659f, 0.408f), fan::color(0.769f, 0.306f, 0.322f),
      fan::color(0.506f, 0.447f, 0.702f), fan::color(0.576f, 0.471f, 0.376f), fan::color(0.855f, 0.545f, 0.765f), fan::color(0.549f, 0.549f, 0.549f)
    };
  };
  static plot_style_t style;

  namespace {
    struct tick_t {
      double at;
      std::string text;
      bool major = true;
    };
    struct axis_state_t {
      // kept between frames
      double min = 0, max = 1;
      bool held = false;
      // set up every frame
      bool used = false, has_limits = false, custom_ticks = false, hovered = false, fits = false;
      int flags = 0;
      std::string label, format;
      formatter_t formatter = nullptr;
      void* formatter_data = nullptr;
      double* link_min = nullptr, * link_max = nullptr;
      std::vector<tick_t> ticks;
      double least = 0, most = 0;                // of the points drawn this frame
      f32_t from = 0, to = 1;                    // where min and max are, in pixels
      ImRect band;                               // its numbers and name

      f64_t pixel(f64_t v) const { return from + (v - min) / (max - min) * (to - from); }
      f64_t value(f64_t p) const { return min + (p - from) / (to - from) * (max - min); }
      bool is(int flag) const { return (flags & flag) == flag; }
      void set(f64_t a, f64_t b) {
        if (!std::isfinite(a) || !std::isfinite(b)) { return; }
        if (a == b) { a -= 0.5; b += 0.5; }
        if (!is(axis_flags_lock_min)) { min = a; }
        if (!is(axis_flags_lock_max)) { max = b; }
        if (!(max > min)) { max = min + 1e-9; }
      }
    };
    struct item_t {
      std::string label;
      fan::color color;
      bool shown = true, seen = false, in_legend = false;
    };
    struct plot_t {
      std::array<axis_state_t, 6> axes;          // x1 to x3, y1 to y3
      std::vector<std::pair<id_t, item_t>> items;
      bool fresh = true, fit_all = false;
      int colors = 0;                            // given out from the list
      fan::vec2 box_start = -1;                  // of the box pulled with the right button
      int last_frame = 0;
      // this frame
      id_t id = 0;
      std::string title;
      int flags = 0, legend_place = location_north_west, legend_flags = 0;
      bool finished = false, hovered = false, held = false;
      int x = 0, y = 3;                          // axes in use
      ImRect frame, area;
      ImRect legend;
      std::vector<std::function<void()>> on_top; // names and tags, drawn after the lines
      fan::color last_color;

      bool is(int flag) const { return (flags & flag) == flag; }
    };
    struct next_t {
      fan::color line = automatic, fill = automatic, marker_fill = automatic, marker_line = automatic;
      f32_t weight = -1, fill_alpha = -1, marker_size = -1, marker_weight = -1;
      int marker = -1;
    };
  }

  static std::unordered_map<id_t, plot_t> plots;
  static plot_t* now = nullptr;
  static next_t next_item;
  static std::vector<std::pair<int, fan::color>> pushed_colors;
  static std::vector<std::pair<int, fan::vec2>> pushed_vars;

  static fan::color gui_color(int index, f32_t alpha = 1.f) {
    ImVec4 c = ImGui::GetStyleColorVec4(index);
    return fan::color(c.x, c.y, c.z, c.w * alpha);
  }
  static fan::color color_of(int index) {
    fan::color c = style.colors[index];
    if (c.a >= 0) { return c; }
    switch (index) {
      case col_frame_bg: return gui_color(ImGuiCol_FrameBg);
      case col_plot_bg: return gui_color(ImGuiCol_WindowBg);
      case col_plot_border: case col_legend_border: case col_crosshairs: return gui_color(ImGuiCol_Border);
      case col_legend_bg: return gui_color(ImGuiCol_PopupBg);
      case col_axis_grid: case col_axis_tick: { fan::color text = index == col_axis_tick ? color_of(col_axis_grid) : color_of(col_axis_text); return index == col_axis_tick ? text : text.set_alpha(text.a * 0.25f); }
      case col_axis_bg: return fan::color(0, 0, 0, 0);
      case col_axis_bg_hovered: return gui_color(ImGuiCol_ButtonHovered);
      case col_axis_bg_active: return gui_color(ImGuiCol_ButtonActive);
      case col_selection: return fan::color(1, 1, 1, 1);
      default: return gui_color(ImGuiCol_Text);
    }
  }
  static u32_t packed(const fan::color& c, f32_t alpha = 1.f) { return ImGui::GetColorU32(ImVec4(c.r, c.g, c.b, c.a * alpha)); }

  static std::string visible_part(std::string_view label) { return std::string(label.substr(0, label.find("##"))); }
  static fan::vec2 size_of(const std::string& text) { return text.empty() ? ImVec2(0, 0) : ImGui::CalcTextSize(text.c_str(), text.c_str() + text.size()); }

  // 1, 2 or 5 times a power of ten, at least v
  static f64_t round_step(f64_t v) {
    f64_t power = std::pow(10.0, std::floor(std::log10(v))), part = v / power;
    return (part <= 1.0000001 ? 1 : part <= 2.0000001 ? 2 : part <= 5.0000001 ? 5 : 10) * power;
  }
  static std::string number(f64_t v, f64_t step) {
    if (std::abs(v) < step * 1e-6) { v = 0; }
    f64_t biggest = std::max(std::abs(v), step);
    if (biggest >= 1e7 || step < 1e-5) { return std::format("{:.3g}", v); }
    return std::format("{:.{}f}", v, std::max(0, (int)std::ceil(-std::log10(step) - 1e-6)));
  }
  static std::string number_of(const axis_state_t& a, f64_t v, f64_t step) {
    char text[64];
    if (a.formatter) { text[0] = 0; a.formatter(v, text, sizeof(text), a.formatter_data); return text; }
    if (!a.format.empty()) { std::snprintf(text, sizeof(text), a.format.c_str(), v); return text; }
    return number(v, step);
  }

  // numbers at round places, as many as have room
  static void find_ticks(axis_state_t& a, f32_t length, bool sideways) {
    std::erase_if(a.ticks, [](const tick_t& t) { return t.text.empty() && !t.major; });
    if (a.custom_ticks || length < 1) { return; }
    f64_t range = a.max - a.min;
    f32_t line = ImGui::GetFontSize(), room = sideways ? line * 2.5f : line * 1.8f;
    f64_t step = round_step(range * room / length);
    if (sideways) {
      f32_t widest = std::max(size_of(number_of(a, a.min, step)).x, size_of(number_of(a, a.max, step)).x) + line;
      if (widest > room) { step = round_step(range * widest / length); }
    }
    // lines without a number only where they would not be crowded
    int parts = step / range * length < line * 7.f ? 1 : std::lround(step / std::pow(10.0, std::floor(std::log10(step) + 1e-9))) == 2 ? 4 : 5;
    f64_t first = std::ceil(a.min / step - 1e-9), last = std::floor(a.max / step + 1e-9);
    if (last - first > 1000) { return; }
    for (f64_t i = first - 1; i <= last; ++i) {
      if (i >= first) { a.ticks.push_back({ i * step, number_of(a, i * step, step) }); }
      for (int k = 1; k < parts; ++k) {
        f64_t at = (i + (f64_t)k / parts) * step;
        if (at >= a.min && at <= a.max) { a.ticks.push_back({ at, "", false }); }
      }
    }
  }

  static bool is_x(int axis) { return axis < 3; }

  // the text from below to above, for the name of a y axis
  static void upright_text(ImDrawList* list, fan::vec2 bottom_left, u32_t color, const std::string& text) {
    // laid out as usual inside the visible part, then turned
    fan::vec2 from = list->GetClipRectMin();
    int first = list->Shapes.Size;
    list->AddText(from, color, text.c_str(), text.c_str() + text.size());
    list->RotateShapes(first, from, 0, -1, bottom_left);
  }

  static void zoom(axis_state_t& a, f64_t around, f64_t times) {
    a.set(around - (around - a.min) * times, around + (a.max - around) * times);
  }

  static void read_mouse(plot_t& p) {
    ImGuiIO& io = ImGui::GetIO();
    ImGui::KeepAliveID(p.id);
    bool over_frame = ImGui::ItemHoverable(p.frame, p.id, ImGuiItemFlags_AllowOverlap);
    fan::vec2 mouse = io.MousePos;
    bool over_legend = p.legend.Contains(io.MousePos);
    p.hovered = over_frame && p.area.Contains(io.MousePos) && !over_legend;
    bool any = p.hovered;
    for (auto& a : p.axes) {
      a.hovered = over_frame && a.used && a.band.Contains(io.MousePos) && !p.area.Contains(io.MousePos);
      any |= a.hovered;
    }
    if (p.is(flags_no_inputs)) { return; }

    auto moves = [&](int i) { return p.axes[i].used && (p.hovered || p.held || p.axes[i].hovered || p.axes[i].held); };
    if (any && io.MouseWheel != 0) {
      ImGui::SetKeyOwner(ImGuiKey_MouseWheelY, p.id);
      f64_t times = std::pow(io.MouseWheel > 0 ? 1 / 1.1 : 1.1, std::abs(io.MouseWheel));
      for (int i = 0; i < 6; ++i) {
        if (moves(i)) { zoom(p.axes[i], p.axes[i].value(is_x(i) ? mouse.x : mouse.y), times); }
      }
    }
    if (any && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
      for (int i = 0; i < 6; ++i) { p.axes[i].fits |= moves(i); }
    }
    if (any && ImGui::IsMouseClicked(ImGuiMouseButton_Middle)) {
      p.held = p.hovered;
      for (auto& a : p.axes) { a.held = a.hovered; }
    }
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
      p.held = false;
      for (auto& a : p.axes) { a.held = false; }
    }
    for (int i = 0; i < 6; ++i) {
      auto& a = p.axes[i];
      if (a.used && (p.held || a.held)) {
        f64_t by = (is_x(i) ? io.MouseDelta.x : io.MouseDelta.y) / (a.to - a.from) * (a.max - a.min);
        a.set(a.min - by, a.max - by);
      }
    }
    if (p.hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !p.is(flags_no_box_select)) { p.box_start = mouse; }
    if (p.box_start.x >= 0 && !ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
      fan::vec2 low = p.area.Min, high = p.area.Max;
      fan::vec2 a = p.box_start.clamp(low, high), b = mouse.clamp(low, high);
      p.box_start = -1;
      for (int i = 0; i < 6; ++i) {
        auto& axis = p.axes[i];
        f64_t from = axis.value(is_x(i) ? a.x : a.y), to = axis.value(is_x(i) ? b.x : b.y);
        if (axis.used && std::abs(is_x(i) ? b.x - a.x : b.y - a.y) > 5) { axis.set(std::min(from, to), std::max(from, to)); }
      }
    }
  }

  static void place_axes(plot_t& p) {
    for (int i = 0; i < 6; ++i) {
      auto& a = p.axes[i];
      a.from = is_x(i) ? p.area.Min.x : p.area.Max.y;
      a.to = is_x(i) ? p.area.Max.x : p.area.Min.y;
      if (a.is(axis_flags_invert)) { std::swap(a.from, a.to); }
    }
  }

  static fan::vec2 legend_size(const plot_t& p) {
    fan::vec2 s = 0;
    int count = 0;
    for (const auto& [id, item] : p.items) {
      if (!item.in_legend) { continue; }
      s.x = std::max(s.x, size_of(item.label).x);
      ++count;
    }
    f32_t line = ImGui::GetFontSize();
    return count ? fan::vec2(s.x + line + style.legend_inner_padding.x * 2, line * count + style.legend_spacing.y * (count - 1) + style.legend_inner_padding.y * 2) : fan::vec2(0);
  }

  // where something of this size goes inside the graph
  static fan::vec2 inside(const plot_t& p, int place, fan::vec2 size, fan::vec2 padding) {
    fan::vec2 low = p.area.Min, high = p.area.Max;
    fan::vec2 at = low + (high - low - size) * 0.5f;
    if (place & location_west) { at.x = low.x + padding.x; }
    if (place & location_east) { at.x = high.x - size.x - padding.x; }
    if (place & location_north) { at.y = low.y + padding.y; }
    if (place & location_south) { at.y = high.y - size.y - padding.y; }
    return fan::vec2(std::round(at.x), std::round(at.y));
  }

  static void finish() {
    if (!now || now->finished) { return; }
    plot_t& p = *now;
    p.finished = true;
    const f32_t line = ImGui::GetFontSize();
    const fan::vec2 gap = style.label_padding;
    auto& list = *ImGui::GetWindowDrawList();
    p.axes[0].used = p.axes[3].used = true;

    for (auto& a : p.axes) {
      if (a.link_min) { a.min = *a.link_min; }
      if (a.link_max) { a.max = *a.link_max; }
      if (!(a.max > a.min)) { a.max = a.min + 1e-9; }
      a.fits |= a.is(axis_flags_auto_fit) || p.fit_all || (p.fresh && !a.has_limits && !a.link_min && !a.is(axis_flags_no_initial_fit));
    }
    p.fit_all = false;

    // the numbers of an axis need room, how many there are depends on the room left: heights first, then widths
    p.area = p.frame;
    p.area.Expand(ImVec2(-style.plot_padding.x, -style.plot_padding.y));
    if (!p.title.empty()) { p.area.Min.y += line + gap.y; }
    for (int i = 0; i < 6; ++i) {
      auto& a = p.axes[i];
      if (!a.used || !is_x(i)) { continue; }
      f32_t high = (a.is(axis_flags_no_tick_labels) ? 0 : line + gap.y) + (a.label.empty() || a.is(axis_flags_no_label) ? 0 : line + gap.y);
      (a.is(axis_flags_opposite) ? p.area.Min.y : p.area.Max.y) += a.is(axis_flags_opposite) ? high : -high;
      a.band.Min.y = high;
    }
    for (int i = 0; i < 6; ++i) {
      auto& a = p.axes[i];
      if (!a.used || is_x(i)) { continue; }
      find_ticks(a, p.area.GetHeight(), false);
      f32_t wide = 0;
      if (!a.is(axis_flags_no_tick_labels)) {
        for (const auto& t : a.ticks) { wide = std::max(wide, size_of(t.text).x); }
        if (wide > 0) { wide += gap.x; }
      }
      if (!a.label.empty() && !a.is(axis_flags_no_label)) { wide += line + gap.x; }
      (a.is(axis_flags_opposite) ? p.area.Max.x : p.area.Min.x) += a.is(axis_flags_opposite) ? -wide : wide;
      a.band.Min.x = wide;
    }
    p.area.Min = ImVec2(std::round(p.area.Min.x), std::round(p.area.Min.y));
    p.area.Max = ImVec2(std::max(std::round(p.area.Max.x), p.area.Min.x + 1), std::max(std::round(p.area.Max.y), p.area.Min.y + 1));
    for (int i = 0; i < 6; ++i) {
      auto& a = p.axes[i];
      if (!a.used) { continue; }
      bool other = a.is(axis_flags_opposite);
      f32_t high = a.band.Min.y, wide = a.band.Min.x;
      if (is_x(i)) {
        f32_t top = other ? p.area.Min.y - high : p.area.Max.y;
        a.band = ImRect(p.area.Min.x, top, p.area.Max.x, top + high);
      }
      else {
        f32_t left = other ? p.area.Max.x : p.area.Min.x - wide;
        a.band = ImRect(left, p.area.Min.y, left + wide, p.area.Max.y);
      }
    }
    place_axes(p);
    fan::vec2 legend = p.is(flags_no_legend) ? fan::vec2(0) : legend_size(p);
    fan::vec2 at = inside(p, p.legend_place, legend, style.legend_padding);
    p.legend = ImRect(at, at + legend);
    read_mouse(p);
    if (p.is(flags_equal)) {
      f64_t x = (p.axes[0].max - p.axes[0].min) / p.area.GetWidth(), y = (p.axes[3].max - p.axes[3].min) / p.area.GetHeight();
      auto& a = p.axes[x < y ? 0 : 3];
      zoom(a, (a.min + a.max) / 2, x < y ? y / x : x / y);
    }
    for (int i = 0; i < 6; ++i) {
      if (p.axes[i].used) { find_ticks(p.axes[i], is_x(i) ? p.area.GetWidth() : p.area.GetHeight(), is_x(i)); }
    }

    // the empty graph
    ImGui::RenderFrame(p.frame.Min, p.frame.Max, packed(color_of(col_frame_bg)), !p.is(flags_no_frame) && color_of(col_frame_bg).a > 0, ImGui::GetStyle().FrameRounding);
    f32_t round = std::min(ImGui::GetStyle().FrameRounding * 0.5f, 6.f);
    list.AddRectFilled(p.area.Min, p.area.Max, packed(color_of(col_plot_bg)), round);
    if (!p.title.empty()) {
      list.AddText(ImVec2(std::round(p.area.GetCenter().x - size_of(p.title).x * 0.5f), p.frame.Min.y + style.plot_padding.y), packed(color_of(col_title_text)), p.title.c_str());
    }
    const u32_t ink = packed(color_of(col_axis_text)), major = packed(color_of(col_axis_grid)), minor = packed(color_of(col_axis_grid), style.minor_alpha);
    for (int i = 0; i < 6; ++i) {
      auto& a = p.axes[i];
      if (!a.used) { continue; }
      bool sideways = is_x(i), other = a.is(axis_flags_opposite);
      if ((a.hovered || a.held) && !a.is(axis_flags_no_highlight)) {
        list.AddRectFilled(a.band.Min, a.band.Max, packed(color_of(a.held ? col_axis_bg_active : col_axis_bg_hovered)), round);
      }
      f32_t before = -1e9f;
      for (const auto& t : a.ticks) {
        if (t.at < a.min - (a.max - a.min) * 1e-6 || t.at > a.max + (a.max - a.min) * 1e-6) { continue; }
        f32_t v = std::round((f32_t)a.pixel(t.at));
        f32_t edge = sideways ? p.area.Max.x : p.area.Max.y;
        v = std::min(v, edge - 1);
        if (!a.is(axis_flags_no_grid_lines) && (i == 0 || i == 3)) {
          f32_t thick = t.major ? (sideways ? style.major_grid_size.x : style.major_grid_size.y) : (sideways ? style.minor_grid_size.x : style.minor_grid_size.y);
          ImVec2 from = sideways ? ImVec2(v, p.area.Min.y) : ImVec2(p.area.Min.x, v);
          list.AddRectFilled(from, sideways ? ImVec2(v + thick, p.area.Max.y) : ImVec2(p.area.Max.x, v + thick), t.major ? major : minor);
        }
        if (t.text.empty() || a.is(axis_flags_no_tick_labels)) { continue; }
        fan::vec2 s = size_of(t.text);
        if (sideways) {
          // the first and last stay within the graph's own width
          f32_t x = std::round(std::clamp(v - s.x * 0.5f, p.frame.Min.x, std::max(p.frame.Min.x, p.frame.Max.x - s.x)));
          if (x < before) { continue; }
          list.AddText(ImVec2(x, other ? p.area.Min.y - gap.y - line : p.area.Max.y + gap.y), ink, t.text.c_str());
          before = x + s.x + line * 0.25f;
        }
        else {
          list.AddText(ImVec2(other ? p.area.Max.x + gap.x : p.area.Min.x - gap.x - s.x, std::round(v - s.y * 0.5f)), ink, t.text.c_str());
        }
      }
      if (!a.label.empty() && !a.is(axis_flags_no_label)) {
        fan::vec2 s = size_of(a.label);
        if (sideways) {
          list.AddText(ImVec2(std::round(p.area.GetCenter().x - s.x * 0.5f), other ? a.band.Min.y : a.band.Max.y - line), ink, a.label.c_str());
        }
        else {
          upright_text(&list, fan::vec2(other ? a.band.Max.x - line : a.band.Min.x, std::round(p.area.GetCenter().y + s.x * 0.5f)), ink, a.label);
        }
      }
    }
    // points drawn now say where the next frame's limits are
    for (auto& a : p.axes) { a.least = std::numeric_limits<f64_t>::infinity(); a.most = -a.least; }
  }

  static bool needs_plot() {
    finish();
    return now != nullptr;
  }

  static void include(plot_t& p, f64_t x, f64_t y) {
    auto& ax = p.axes[p.x], & ay = p.axes[p.y];
    if (!std::isfinite(x) || !std::isfinite(y)) { return; }
    if (ax.fits && (!ax.is(axis_flags_range_fit) || (y >= ay.min && y <= ay.max))) { ax.least = std::min(ax.least, x); ax.most = std::max(ax.most, x); }
    if (ay.fits && (!ay.is(axis_flags_range_fit) || (x >= ax.min && x <= ax.max))) { ay.least = std::min(ay.least, y); ay.most = std::max(ay.most, y); }
  }

  // null: hidden or no graph. The item's colour is used wherever none was asked for
  static item_t* begin_item(std::string_view label, int flags, const fan::color& wanted) {
    if (!needs_plot()) { next_item = {}; return nullptr; }
    id_t id = ImGui::GetID(label.data(), label.data() + label.size());
    auto found = std::ranges::find(now->items, id, &std::pair<id_t, item_t>::first);
    if (found == now->items.end()) {
      now->items.push_back({ id, { visible_part(label), wanted } });
      if (wanted.a < 0) { now->items.back().second.color = style.lines[now->colors++ % style.lines.size()]; }
      found = now->items.end() - 1;
    }
    item_t& item = found->second;
    if (wanted.a >= 0) { item.color = wanted; }
    item.seen = true;
    item.in_legend = !(flags & item_flags_no_legend) && !item.label.empty();
    now->last_color = item.color;
    return item.shown ? &item : (next_item = {}, nullptr);
  }

  static fan::color pick(const fan::color& asked, int index, const fan::color& item) {
    return asked.a >= 0 ? asked : style.colors[index].a >= 0 ? style.colors[index] : item;
  }

  static void draw_marker(ImDrawList& list, fan::vec2 c, int marker, f32_t r, u32_t fill, u32_t line, f32_t weight) {
    static constexpr f32_t d = 0.70710678f, h = 0.8660254f;
    auto shape = [&](std::initializer_list<fan::vec2> corners) {
      ImVec2 at[4];
      int n = 0;
      for (const auto& p : corners) { at[n++] = c + p * r; }
      list.AddConvexPolyFilled(at, n, fill);
      if (weight > 0 && line != fill) { list.AddPolyline(at, n, line, ImDrawFlags_Closed, weight); }
    };
    auto cross = [&](std::initializer_list<fan::vec2> ends) {
      for (const auto& e : ends) { list.AddLine(c - e * r - 0.5f, c + e * r - 0.5f, line, std::max(weight, 1.f)); }
    };
    switch (marker) {
      case marker_circle:
        list.AddCircleFilled(c, r, fill);
        if (weight > 0 && line != fill) { list.AddCircle(c, r, line, 0, weight); }
        break;
      case marker_square: shape({ { d, d }, { d, -d }, { -d, -d }, { -d, d } }); break;
      case marker_diamond: shape({ { 1, 0 }, { 0, -1 }, { -1, 0 }, { 0, 1 } }); break;
      case marker_up: shape({ { h, 0.5f }, { 0, -1 }, { -h, 0.5f } }); break;
      case marker_down: shape({ { h, -0.5f }, { 0, 1 }, { -h, -0.5f } }); break;
      case marker_left: shape({ { -1, 0 }, { 0.5f, h }, { 0.5f, -h } }); break;
      case marker_right: shape({ { 1, 0 }, { -0.5f, h }, { -0.5f, -h } }); break;
      case marker_cross: cross({ { d, d }, { d, -d } }); break;
      case marker_plus: cross({ { 1, 0 }, { 0, 1 } }); break;
      case marker_asterisk: cross({ { h, 0.5f }, { h, -0.5f }, { 0, 1 } }); break;
    }
  }

  static void draw_markers(ImDrawList& list, const f64_t* xs, const f64_t* ys, int count, int marker, const item_t& item) {
    const auto& ax = now->axes[now->x], & ay = now->axes[now->y];
    f32_t r = next_item.marker_size >= 0 ? next_item.marker_size : style.marker_size;
    u32_t fill = packed(pick(next_item.marker_fill, col_marker_fill, item.color)), line = packed(pick(next_item.marker_line, col_marker_outline, item.color));
    f32_t weight = next_item.marker_weight >= 0 ? next_item.marker_weight : style.marker_weight;
    ImRect area = now->area;
    area.Expand(r);
    for (int i = 0; i < count; ++i) {
      ImVec2 at((f32_t)ax.pixel(xs[i]), (f32_t)ay.pixel(ys[i]));
      if (area.Contains(at)) { draw_marker(list, at, marker, r, fill, line, weight); }
    }
  }

  // smooth edges and round corners. Points in the same column of pixels are drawn as one upright line from the
  // lowest to the highest, so a line of a million points is as quick as its width
  static void draw_line(ImDrawList& list, const f64_t* xs, const f64_t* ys, int count, int flags, u32_t color, f32_t weight) {
    const auto& ax = now->axes[now->x], & ay = now->axes[now->y];
    ImRect area = now->area;
    area.Expand(weight);
    bool have = false;
    fan::vec2 last = 0;
    auto to = [&](fan::vec2 p) {
      if (have && area.Overlaps(ImRect(last.min(p), last.max(p)))) {
        list.AddLine(last - 0.5f, p - 0.5f, color, weight);
        if (weight > 1.5f) { list.AddCircleFilled(p, weight * 0.5f, color, 8); }
      }
      last = p;
      have = true;
    };
    auto pixel = [&](int i) { return fan::vec2((f32_t)ax.pixel(xs[i]), (f32_t)ay.pixel(ys[i])); };
    if (flags & line_flags_segments) {
      for (int i = 0; i + 1 < count; i += 2) { have = false; to(pixel(i)); to(pixel(i + 1)); }
      return;
    }
    const bool many = count > now->area.GetWidth() * 2;
    fan::vec2 low, high, end;
    int in_column = 0;
    auto flush = [&] {
      if (in_column > 2) { bool up = std::abs(last.y - low.y) < std::abs(last.y - high.y); to(up ? low : high); to(up ? high : low); }
      if (in_column > 1) { to(end); }
      in_column = 0;
    };
    for (int i = 0; i < count; ++i) {
      if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) {
        flush();
        have = have && (flags & line_flags_skip_nan);
        continue;
      }
      fan::vec2 p = pixel(i);
      if (!many) { to(p); continue; }
      if (in_column && std::floor(p.x) == std::floor(end.x)) {
        if (p.y < low.y) { low = p; }
        if (p.y > high.y) { high = p; }
        ++in_column;
      }
      else {
        flush();
        to(p);
        low = high = p;
        in_column = 1;
      }
      end = p;
    }
    flush();
    if ((flags & line_flags_loop) && count > 2) { to(pixel(0)); }
  }

  static void fill_between(ImDrawList& list, const f64_t* xs, const f64_t* ys, const f64_t* others, f64_t other, int count, u32_t color) {
    const auto& ax = now->axes[now->x], & ay = now->axes[now->y];
    f32_t top = now->area.Min.y - 1, bottom = now->area.Max.y + 1;
    auto y = [&](f64_t v) { return std::clamp((f32_t)ay.pixel(std::isfinite(v) ? v : v > 0 ? ay.max : ay.min), top, bottom); };
    // without smoothing at the edges, the pieces would show seams
    for (int i = 0; i + 1 < count; ++i) {
      f32_t x0 = (f32_t)ax.pixel(xs[i]), x1 = (f32_t)ax.pixel(xs[i + 1]);
      if (x1 < now->area.Min.x || x0 > now->area.Max.x) { continue; }
      f32_t a0 = y(ys[i]), a1 = y(ys[i + 1]), b0 = y(others ? others[i] : other), b1 = y(others ? others[i + 1] : other);
      if ((a0 - b0) * (a1 - b1) < 0) {             // they cross: two triangles
        f32_t t = (a0 - b0) / ((a0 - b0) - (a1 - b1)), x = x0 + (x1 - x0) * t, cross = a0 + (a1 - a0) * t;
        list.AddTriangleFilledMultiColor(ImVec2(x0, a0), ImVec2(x, cross), ImVec2(x0, b0), color, color, color);
        list.AddTriangleFilledMultiColor(ImVec2(x, cross), ImVec2(x1, a1), ImVec2(x1, b1), color, color, color);
      }
      else {
        list.AddTriangleFilledMultiColor(ImVec2(x0, a0), ImVec2(x1, a1), ImVec2(x1, b1), color, color, color);
        list.AddTriangleFilledMultiColor(ImVec2(x0, a0), ImVec2(x1, b1), ImVec2(x0, b0), color, color, color);
      }
    }
  }

  static f32_t fill_alpha() { return next_item.fill_alpha >= 0 ? next_item.fill_alpha : style.fill_alpha; }

  // every drawing call ends here, whatever its number type
  void detail_line(std::string_view label, const f64_t* xs, const f64_t* ys, int count, int flags) {
    item_t* item = begin_item(label, flags, next_item.line);
    if (!item) { return; }
    for (int i = 0; i < count; ++i) { include(*now, xs[i], ys[i]); }
    auto& list = *ImGui::GetWindowDrawList();
    push_plot_clip_rect(0);
    if (flags & line_flags_shaded) { fill_between(list, xs, ys, nullptr, 0, count, packed(pick(next_item.fill, col_fill, item->color), fill_alpha())); }
    draw_line(list, xs, ys, count, flags, packed(pick(next_item.line, col_line, item->color)), next_item.weight >= 0 ? next_item.weight : style.line_weight);
    int marker = next_item.marker >= 0 ? next_item.marker : style.marker;
    if (marker >= 0) { draw_markers(list, xs, ys, count, marker, *item); }
    pop_plot_clip_rect();
    next_item = {};
  }

  void detail_scatter(std::string_view label, const f64_t* xs, const f64_t* ys, int count, int flags) {
    item_t* item = begin_item(label, flags, next_item.marker_fill);
    if (!item) { return; }
    for (int i = 0; i < count; ++i) { include(*now, xs[i], ys[i]); }
    push_plot_clip_rect((flags & scatter_flags_no_clip) ? style.marker_size : 0);
    int marker = next_item.marker >= 0 ? next_item.marker : style.marker;
    draw_markers(*ImGui::GetWindowDrawList(), xs, ys, count, marker >= 0 ? marker : marker_circle, *item);
    pop_plot_clip_rect();
    next_item = {};
  }

  void detail_bars(std::string_view label, const f64_t* xs, const f64_t* ys, int count, f64_t wide, int flags) {
    item_t* item = begin_item(label, flags, next_item.fill);
    if (!item) { return; }
    const bool sideways = flags & bars_flags_horizontal;
    const auto& ax = now->axes[now->x], & ay = now->axes[now->y];
    for (int i = 0; i < count; ++i) {
      if (sideways) { include(*now, 0, ys[i] - wide / 2); include(*now, xs[i], ys[i] + wide / 2); }
      else { include(*now, xs[i] - wide / 2, 0); include(*now, xs[i] + wide / 2, ys[i]); }
    }
    auto& list = *ImGui::GetWindowDrawList();
    push_plot_clip_rect(0);
    u32_t color = packed(pick(next_item.fill, col_fill, item->color), fill_alpha());
    fan::vec2 area = now->area.Max;
    f32_t before = -1e9f;
    for (int i = 0; i < count; ++i) {
      fan::vec2 a, b;
      if (sideways) { a = fan::vec2(ax.pixel(0), ay.pixel(ys[i] - wide / 2)); b = fan::vec2(ax.pixel(xs[i]), ay.pixel(ys[i] + wide / 2)); }
      else { a = fan::vec2(ax.pixel(xs[i] - wide / 2), ay.pixel(0)); b = fan::vec2(ax.pixel(xs[i] + wide / 2), ay.pixel(ys[i])); }
      fan::vec2 low = a.min(b), high = a.max(b);
      if (high.x < now->area.Min.x || low.x > area.x || high.y < now->area.Min.y || low.y > area.y) { continue; }
      if (!sideways && high.x - low.x < 1) { high.x = low.x + 1; }
      // of many thin bars at one place only the highest matters, but skipping needs an order; same place and lower: skip
      if (!sideways && count > area.x * 4 && std::floor(low.x) == before && ys[i] <= ys[i - 1]) { continue; }
      before = std::floor(low.x);
      f32_t round = std::min({ 3.f, (high.x - low.x) * 0.2f, (high.y - low.y) * 0.5f });
      bool up = !sideways && ys[i] >= 0;
      list.AddRectFilled(low, high, color, round, sideways ? (xs[i] >= 0 ? ImDrawFlags_RoundCornersRight : ImDrawFlags_RoundCornersLeft) : up ? ImDrawFlags_RoundCornersTop : ImDrawFlags_RoundCornersBottom);
    }
    pop_plot_clip_rect();
    next_item = {};
  }

  void detail_shaded(std::string_view label, const f64_t* xs, const f64_t* ys, int count, f64_t reference, int flags) {
    item_t* item = begin_item(label, flags, next_item.fill);
    if (!item) { return; }
    for (int i = 0; i < count; ++i) { include(*now, xs[i], ys[i]); }
    if (std::isfinite(reference) && count) { include(*now, xs[0], reference); }
    push_plot_clip_rect(0);
    fill_between(*ImGui::GetWindowDrawList(), xs, ys, nullptr, reference, count, packed(pick(next_item.fill, col_fill, item->color), fill_alpha()));
    pop_plot_clip_rect();
    next_item = {};
  }

  // ---- the calls

  bool begin_plot(str_view_t title, const fan::vec2& wanted, flags_t flags) {
    std::string name = fan::ct_string(title).c_str();
    if (ImGui::GetCurrentWindow()->SkipItems) { return false; }
    id_t id = ImGui::GetID(name.c_str());
    fan::vec2 room = ImGui::GetContentRegionAvail(), size = wanted;
    size.x = size.x == 0 ? style.plot_default_size.x : size.x < 0 ? std::max(room.x + size.x + 1, style.plot_min_size.x) : size.x;
    size.y = size.y == 0 ? style.plot_default_size.y : size.y < 0 ? std::max(room.y + size.y + 1, style.plot_min_size.y) : size.y;
    fan::vec2 at = ImGui::GetCursorScreenPos();
    ImRect frame(at, at + size);
    ImGui::ItemSize(frame);
    if (!ImGui::ItemAdd(frame, id, &frame)) { return false; }
    plot_t& p = plots[id];
    now = &p;
    p.id = id;
    p.title = (flags & flags_no_title) ? "" : visible_part(name);
    p.flags = flags;
    p.frame = frame;
    p.finished = p.hovered = false;
    p.x = 0, p.y = 3;
    p.legend_place = location_north_west;
    p.last_frame = ImGui::GetFrameCount();
    for (auto& a : p.axes) {
      f64_t min = a.min, max = a.max;
      bool held = a.held;
      a = {};
      a.min = min, a.max = max, a.held = held;
    }
    for (auto& [item_id, item] : p.items) { item.seen = false; }
    ImGui::PushOverrideID(id);
    return true;
  }

  void end_plot() {
    if (!needs_plot()) { return; }
    plot_t& p = *now;
    auto& list = *ImGui::GetWindowDrawList();
    for (auto& draw : p.on_top) { draw(); }
    p.on_top.clear();

    fan::vec2 mouse = ImGui::GetIO().MousePos;
    if (p.box_start.x >= 0) {
      fan::vec2 low = p.area.Min, high = p.area.Max, a = p.box_start.clamp(low, high), b = mouse.clamp(low, high);
      list.AddRectFilled(a.min(b), a.max(b), packed(color_of(col_selection), 0.15f));
      list.AddRect(a.min(b), a.max(b), packed(color_of(col_selection), 0.6f));
    }
    if (p.is(flags_crosshairs) && p.hovered) {
      u32_t c = packed(color_of(col_crosshairs));
      list.AddLine(ImVec2(mouse.x, p.area.Min.y), ImVec2(mouse.x, p.area.Max.y), c);
      list.AddLine(ImVec2(p.area.Min.x, mouse.y), ImVec2(p.area.Max.x, mouse.y), c);
    }
    if (p.hovered && !p.is(flags_no_mouse_text)) {
      const auto& ax = p.axes[0], & ay = p.axes[3];
      std::string text = number_of(ax, ax.value(mouse.x), std::pow(10.0, std::floor(std::log10((ax.max - ax.min) / p.area.GetWidth())))) + ", " +
        number_of(ay, ay.value(mouse.y), std::pow(10.0, std::floor(std::log10((ay.max - ay.min) / p.area.GetHeight()))));
      list.AddText(inside(p, location_south_east, size_of(text), style.mouse_pos_padding), packed(color_of(col_inlay_text)), text.c_str());
    }
    std::erase_if(p.items, [&](const auto& i) { return !i.second.seen && p.fresh; });
    if (fan::vec2 size = p.is(flags_no_legend) ? fan::vec2(0) : legend_size(p); size.x > 0) {
      fan::vec2 at = inside(p, p.legend_place, size, style.legend_padding);
      f32_t line = ImGui::GetFontSize();
      list.AddRectFilled(at, at + size, packed(color_of(col_legend_bg)), 6.f);
      list.AddRect(at, at + size, packed(color_of(col_legend_border)), 6.f);
      fan::vec2 pen = at + style.legend_inner_padding;
      for (auto& [id, item] : p.items) {
        if (!item.in_legend) { continue; }
        ImRect box(pen, pen + fan::vec2(size.x - style.legend_inner_padding.x * 2, line));
        bool over = p.legend.Contains(mouse) && ImGui::IsMouseHoveringRect(box.Min, box.Max) && ImGui::IsWindowHovered();
        if (over && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) { item.shown = !item.shown; }
        f32_t alpha = item.shown ? 1.f : 0.35f;
        list.AddRectFilled(pen + line * 0.22f, pen + line * 0.78f, packed(item.color, alpha), 3.f);
        list.AddText(pen + fan::vec2(line, 0), packed(color_of(col_legend_text), over ? 1.f : alpha * 0.9f), item.label.c_str());
        pen.y += line + style.legend_spacing.y;
      }
    }
    if (style.plot_border_size > 0) { list.AddRect(p.area.Min, p.area.Max, packed(color_of(col_plot_border)), 0, 0, style.plot_border_size); }

    bool any = false;
    for (int i = 0; i < 6; ++i) {
      auto& a = p.axes[i];
      if (a.used && a.fits && a.most >= a.least) {
        f64_t more = (a.most - a.least) * (is_x(i) ? style.fit_padding.x : style.fit_padding.y);
        a.set(a.least - more, a.most + more);
        any = true;
      }
      if (a.link_min) { *a.link_min = a.min; }
      if (a.link_max) { *a.link_max = a.max; }
    }
    p.fresh = p.fresh && !any && p.items.empty();
    now = nullptr;
    ImGui::PopID();
    // graphs not drawn for a minute are forgotten
    if (plots.size() > 64) { std::erase_if(plots, [](const auto& i) { return i.second.last_frame + 3600 < ImGui::GetFrameCount(); }); }
  }

  void setup_axis(axis_t axis, str_view_t label, axis_flags_t flags) {
    if (!now) { return; }
    auto& a = now->axes[axis];
    a.used = true;
    a.label = visible_part(fan::ct_string(label).c_str());
    a.flags = flags;
  }
  void setup_axes(str_view_t x_label, str_view_t y_label, axis_flags_t x_flags, axis_flags_t y_flags) {
    setup_axis(axis_x1, x_label, x_flags);
    setup_axis(axis_y1, y_label, y_flags);
  }
  void setup_axis_limits(axis_t axis, double v_min, double v_max, cond_t cond) {
    if (!now) { return; }
    auto& a = now->axes[axis];
    a.used = a.has_limits = true;
    if ((now->fresh || cond == cond_always) && v_max != v_min) { a.min = std::min(v_min, v_max); a.max = std::max(v_min, v_max); }
  }
  void setup_axes_limits(double x_min, double x_max, double y_min, double y_max, cond_t cond) {
    setup_axis_limits(axis_x1, x_min, x_max, cond);
    setup_axis_limits(axis_y1, y_min, y_max, cond);
  }
  void setup_axis_format(axis_t axis, std::string_view format) { if (now) { now->axes[axis].used = true; now->axes[axis].format = format; } }
  void setup_axis_format(axis_t axis, formatter_t formatter, void* data) {
    if (now) { now->axes[axis].used = true; now->axes[axis].formatter = formatter; now->axes[axis].formatter_data = data; }
  }
  void setup_axis_links(axis_t axis, double* least, double* most) {
    if (now) { now->axes[axis].used = true; now->axes[axis].link_min = least; now->axes[axis].link_max = most; }
  }
  void setup_axis_ticks(axis_t axis, const double* values, int n_ticks, const char* const labels[], bool keep_default) {
    if (!now) { return; }
    auto& a = now->axes[axis];
    a.used = true;
    a.custom_ticks = !keep_default;
    a.ticks.clear();
    f64_t step = n_ticks > 1 ? std::abs(values[1] - values[0]) : 1;
    // round enough to show the difference: 0.33, not 0.333333
    step = step > 0 ? std::pow(10.0, std::floor(std::log10(step))) * (std::abs(step / std::pow(10.0, std::floor(std::log10(step))) - std::round(step / std::pow(10.0, std::floor(std::log10(step))))) > 1e-6 ? 0.1 : 1) : 1;
    for (int i = 0; i < n_ticks; ++i) { a.ticks.push_back({ values[i], labels ? labels[i] : number_of(a, values[i], step) }); }
  }
  void setup_axis_ticks(axis_t axis, double v_min, double v_max, int n_ticks, const char* const labels[], bool keep_default) {
    n_ticks = std::max(n_ticks, 2);
    std::vector<f64_t> values;
    for (int i = 0; i < n_ticks; ++i) { values.push_back(v_min + (v_max - v_min) * i / (n_ticks - 1)); }
    setup_axis_ticks(axis, values.data(), n_ticks, labels, keep_default);
  }
  void setup_legend(location_t location, int flags) { if (now) { now->legend_place = location; now->legend_flags = flags; } }
  void setup_finish() { finish(); }

  static const f64_t* doubles(const f32_t* v, int count, int slot) {
    static std::vector<f64_t> kept[2];
    kept[slot].assign(v, v + count);
    return kept[slot].data();
  }
  static const f64_t* counted(int count, f64_t scale, f64_t start) {
    static std::vector<f64_t> kept;
    kept.resize(count);
    for (int i = 0; i < count; ++i) { kept[i] = start + scale * i; }
    return kept.data();
  }
  void plot_line(str_view_t label, const std::vector<f32_t>& values, double x_scale, double x_start, line_flags_t flags) {
    int n = (int)values.size();
    detail_line(fan::ct_string(label).c_str(), counted(n, x_scale, x_start), doubles(values.data(), n, 1), n, flags);
  }
  void plot_line(str_view_t label, const f32_t* xs, const f32_t* ys, int count, line_flags_t flags) {
    detail_line(fan::ct_string(label).c_str(), doubles(xs, count, 0), doubles(ys, count, 1), count, flags);
  }
  void plot_line(str_view_t label, const std::vector<f32_t>& xs, const std::vector<f32_t>& ys, line_flags_t flags) {
    plot_line(label, xs.data(), ys.data(), (int)std::min(xs.size(), ys.size()), flags);
  }
  void plot_scatter(str_view_t label, const std::vector<f32_t>& values, double x_scale, double x_start, scatter_flags_t flags) {
    int n = (int)values.size();
    detail_scatter(fan::ct_string(label).c_str(), counted(n, x_scale, x_start), doubles(values.data(), n, 1), n, flags);
  }
  void plot_scatter(str_view_t label, const f32_t* xs, const f32_t* ys, int count, scatter_flags_t flags) {
    detail_scatter(fan::ct_string(label).c_str(), doubles(xs, count, 0), doubles(ys, count, 1), count, flags);
  }
  void plot_scatter(str_view_t label, const std::vector<f32_t>& xs, const std::vector<f32_t>& ys, scatter_flags_t flags) {
    plot_scatter(label, xs.data(), ys.data(), (int)std::min(xs.size(), ys.size()), flags);
  }
  void plot_bars(str_view_t label, const std::vector<f32_t>& values, double bar_size, double shift, bars_flags_t flags) {
    int n = (int)values.size();
    const f64_t* places = counted(n, 1, shift), * v = doubles(values.data(), n, 1);
    bool sideways = flags & bars_flags_horizontal;
    detail_bars(fan::ct_string(label).c_str(), sideways ? v : places, sideways ? places : v, n, bar_size, flags);
  }
  void plot_bars(str_view_t label, const std::vector<f32_t>& xs, const std::vector<f32_t>& ys, double bar_size, bars_flags_t flags) {
    int n = (int)std::min(xs.size(), ys.size());
    detail_bars(fan::ct_string(label).c_str(), doubles(xs.data(), n, 0), doubles(ys.data(), n, 1), n, bar_size, flags);
  }
  void plot_shaded(str_view_t label, const std::vector<f32_t>& xs, const std::vector<f32_t>& ys, double y_ref, int flags) {
    int n = (int)std::min(xs.size(), ys.size());
    detail_shaded(fan::ct_string(label).c_str(), doubles(xs.data(), n, 0), doubles(ys.data(), n, 1), n, y_ref, flags);
  }

  void push_style_color(col_t idx, const fan::color& color) {
    pushed_colors.push_back({ idx, style.colors[idx] });
    style.colors[idx] = color;
  }
  void pop_style_color(int count) {
    for (; count > 0 && !pushed_colors.empty(); --count, pushed_colors.pop_back()) { style.colors[pushed_colors.back().first] = pushed_colors.back().second; }
  }
  // the value as two numbers, a single one uses the first
  static fan::vec2 change_var(int idx, const fan::vec2& v) {
    auto one = [&](f32_t& x) { return fan::vec2(std::exchange(x, v.x)); };
    auto two = [&](fan::vec2& x) { return std::exchange(x, v); };
    switch (idx) {
      case style_var_line_weight: return one(style.line_weight);
      case style_var_marker: return fan::vec2((f32_t)std::exchange(style.marker, (int)v.x));
      case style_var_marker_size: return one(style.marker_size);
      case style_var_marker_weight: return one(style.marker_weight);
      case style_var_fill_alpha: return one(style.fill_alpha);
      case style_var_plot_border_size: return one(style.plot_border_size);
      case style_var_minor_alpha: return one(style.minor_alpha);
      case style_var_major_tick_len: return two(style.major_tick_len);
      case style_var_minor_tick_len: return two(style.minor_tick_len);
      case style_var_major_tick_size: case style_var_minor_tick_size: return two(style.tick_size);
      case style_var_major_grid_size: return two(style.major_grid_size);
      case style_var_minor_grid_size: return two(style.minor_grid_size);
      case style_var_plot_padding: return two(style.plot_padding);
      case style_var_label_padding: return two(style.label_padding);
      case style_var_legend_padding: return two(style.legend_padding);
      case style_var_legend_inner_padding: return two(style.legend_inner_padding);
      case style_var_legend_spacing: return two(style.legend_spacing);
      case style_var_mouse_pos_padding: return two(style.mouse_pos_padding);
      case style_var_annotation_padding: return two(style.annotation_padding);
      case style_var_fit_padding: return two(style.fit_padding);
      case style_var_plot_default_size: return two(style.plot_default_size);
      case style_var_plot_min_size: return two(style.plot_min_size);
      default: return 0;
    }
  }
  void push_style_var(int idx, const fan::vec2& val) { pushed_vars.push_back({ idx, change_var(idx, val) }); }
  void push_style_var(int idx, f32_t val) { push_style_var(idx, fan::vec2(val)); }
  void pop_style_var(int count) {
    for (; count > 0 && !pushed_vars.empty(); --count, pushed_vars.pop_back()) { change_var(pushed_vars.back().first, pushed_vars.back().second); }
  }

  void set_next_line_style(const fan::color& col, f32_t weight) { next_item.line = col; next_item.weight = weight; }
  void set_next_fill_style(const fan::color& col, f32_t alpha_mod) { next_item.fill = col; next_item.fill_alpha = alpha_mod; }
  void set_next_marker_style(marker_t marker, f32_t size, const fan::color& fill, f32_t weight, const fan::color& outline) {
    next_item.marker = marker, next_item.marker_size = size, next_item.marker_fill = fill, next_item.marker_weight = weight, next_item.marker_line = outline;
  }

  fan::vec2 get_plot_pos() { return needs_plot() ? fan::vec2(now->area.Min) : fan::vec2(0); }
  fan::vec2 get_plot_size() { return needs_plot() ? fan::vec2(now->area.GetSize()) : fan::vec2(0); }
  bool is_plot_hovered() { return needs_plot() && now->hovered; }
  bool is_axis_hovered(axis_t axis) { return needs_plot() && now->axes[axis].hovered; }
  static int axis_or(axis_t axis, int used) { return axis < 0 ? used : axis; }
  fan::vec2 pixels_to_plot(const fan::vec2& pix, axis_t x_axis, axis_t y_axis) {
    if (!needs_plot()) { return 0; }
    return fan::vec2(now->axes[axis_or(x_axis, now->x)].value(pix.x), now->axes[axis_or(y_axis, now->y)].value(pix.y));
  }
  fan::vec2 plot_to_pixels(double x, double y, axis_t x_axis, axis_t y_axis) {
    if (!needs_plot()) { return 0; }
    return fan::vec2(now->axes[axis_or(x_axis, now->x)].pixel(x), now->axes[axis_or(y_axis, now->y)].pixel(y));
  }
  fan::vec2 get_plot_mouse_pos(axis_t x_axis, axis_t y_axis) { return pixels_to_plot(ImGui::GetIO().MousePos, x_axis, y_axis); }

  static u32_t readable_on(const fan::color& c) { return c.r * 0.3f + c.g * 0.59f + c.b * 0.11f > 0.35f ? IM_COL32(0, 0, 0, 255) : IM_COL32_WHITE; }

  void annotation(double x, double y, const fan::color& col, const fan::vec2& pix_offset, bool clamp, std::string_view text) {
    if (!needs_plot()) { return; }
    now->on_top.push_back([=, str = std::string(text)] {
      auto& list = *ImGui::GetWindowDrawList();
      fan::vec2 low = now->area.Min, high = now->area.Max, point = plot_to_pixels(x, y, axis_x1, axis_y1), size = size_of(str) + style.annotation_padding * 2;
      if (!clamp && !now->area.Contains(point)) { return; }
      // beside the point, on the side the offset points to
      fan::vec2 at = point + pix_offset - fan::vec2(pix_offset.x < 0 ? size.x : pix_offset.x > 0 ? 0 : size.x / 2, pix_offset.y < 0 ? size.y : pix_offset.y > 0 ? 0 : size.y / 2);
      if (clamp) { at = at.max(low).min((high - size).max(low)); }
      at = fan::vec2(std::round(at.x), std::round(at.y));
      fan::color back = col.a > 0 ? col : color_of(col_plot_bg);
      push_plot_clip_rect(0);
      if (pix_offset != fan::vec2(0)) { list.AddLine(point, at + size / 2, packed(col.a > 0 ? col : color_of(col_inlay_text))); }
      if (col.a > 0) { list.AddRectFilled(at, at + size, packed(back), 3.f); }
      list.AddText(at + style.annotation_padding, col.a > 0 ? readable_on(back) : packed(color_of(col_inlay_text)), str.c_str());
      pop_plot_clip_rect();
    });
  }

  static void tag(double v, bool sideways, const fan::color& col, std::string_view text) {
    if (!needs_plot()) { return; }
    const auto& a = now->axes[sideways ? 0 : 3];
    std::string str = text.empty() ? number_of(a, v, (a.max - a.min) * 0.001) : std::string(text);
    now->on_top.push_back([=] {
      const auto& axis = now->axes[sideways ? 0 : 3];
      if (v < axis.min || v > axis.max) { return; }
      auto& list = *ImGui::GetWindowDrawList();
      fan::vec2 size = size_of(str) + style.annotation_padding * 2;
      f32_t at = std::round((f32_t)axis.pixel(v)), point = style.label_padding.x;
      fan::vec2 low = sideways ? fan::vec2(at - size.x / 2, now->area.Max.y + point) : fan::vec2(now->area.Min.x - point - size.x, at - size.y / 2);
      fan::vec2 tip = sideways ? fan::vec2(at, now->area.Max.y) : fan::vec2(now->area.Min.x, at);
      fan::vec2 side = sideways ? fan::vec2(point, 0) : fan::vec2(0, point), base = sideways ? fan::vec2(at, low.y + 1) : fan::vec2(low.x + size.x - 1, at);
      list.AddTriangleFilled(tip, base + side, base - side, packed(col));
      list.AddRectFilled(low, low + size, packed(col), 3.f);
      list.AddText(low + style.annotation_padding, readable_on(col), str.c_str());
    });
  }
  void tag_x(double x, const fan::color& col, std::string_view text) { tag(x, true, col, text); }
  void tag_y(double y, const fan::color& col, std::string_view text) { tag(y, false, col, text); }

  void plot_text(std::string_view text, double x, double y, const fan::vec2& pix_offset, int flags) {
    if (!needs_plot()) { return; }
    std::string str(text);
    include(*now, x, y);
    fan::vec2 at = plot_to_pixels(x, y, axis_x1, axis_y1) + pix_offset - size_of(str) / 2;
    push_plot_clip_rect(0);
    ImGui::GetWindowDrawList()->AddText(ImVec2(std::round(at.x), std::round(at.y)), packed(color_of(col_inlay_text)), str.c_str());
    pop_plot_clip_rect();
  }
  void plot_dummy(str_view_t label_id, int flags) { begin_item(fan::ct_string(label_id).c_str(), flags, next_item.line); next_item = {}; }

  fan::color next_colormap_color() { return style.lines[(now ? now->colors++ : 0) % style.lines.size()]; }
  fan::color get_last_item_color() { return now ? now->last_color : fan::color(1, 1, 1, 1); }

  void push_plot_clip_rect(f32_t expand) {
    if (!needs_plot()) { return; }
    ImRect r = now->area;
    r.Expand(expand);
    ImGui::PushClipRect(r.Min, r.Max, true);
  }
  void pop_plot_clip_rect() { if (now) { ImGui::PopClipRect(); } }

  void set_default_plot_style(std::vector<fan::color> lines, const fan::color& back, const fan::color& legend, const fan::color& text, const fan::color& grid) {
    style.line_weight = 2.f;
    style.plot_border_size = 0.f;
    style.minor_alpha = 0.3f;
    style.plot_padding = 6.f;
    style.colors[col_frame_bg] = fan::color(0, 0, 0, 0);
    style.colors[col_plot_bg] = back;
    style.colors[col_legend_bg] = legend;
    style.colors[col_legend_border] = fan::color(0, 0, 0, 0);
    style.colors[col_axis_text] = text;
    style.colors[col_axis_grid] = grid;
    style.lines = std::move(lines);
  }
}

namespace fan::graphics::gui {
  void scale_plot_lines(f32_t times) { plot::style.line_weight *= times; }
}

#endif
#endif

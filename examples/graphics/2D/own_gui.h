#pragma once

// A small gui of fan's own, to try out how it is to write and use. Nothing in it is ImGui.
// Include own_gui_font.h before import std and this after import fan.
//   ui.frame({ .pos = pos, .width = width, .text_size = 18, .pointer = p, .dt = dt }, [&] {
//     ui.window("Learning", [&] {
//       ui.toggle("Keep learning", learning);
//       if (ui.button("Forget everything")) forget();
//     });
//   });
// The calls only describe the tree. It is measured, placed and drawn when the frame ends, so everything knows how much
// room there is. Widgets are kept between frames by id (parent + label), clicks are tested against the last frame.
// All sizes are in text sizes. Drawing and measuring text is in own_gui_draw.h.

#include "own_gui_draw.h"

namespace own_gui {
  inline fan::color look(std::uint32_t rgb) { return fan::color::to_linear(fan::color::from_rgb(rgb)); }
  // 0 to 1 as it looks on screen
  inline fan::color grey(float v, float a = 1.f) { v = std::pow(v, 2.2f); return fan::color(v, v, v, a); }

  // the colours and sizes of fan's ImGui look (gui::set_default_style)
  struct theme_t {
    fan::color window = grey(0.115f), border = fan::color(1, 1, 1, 0.05f), text = grey(0.93f), value = grey(1.f), dim = grey(0.64f);
    fan::color button = grey(0.23f), button_hot = grey(0.31f), button_held = grey(0.39f), track = grey(0.19f), track_hot = grey(0.24f);
    fan::color accent = fan::color(std::pow(0.36f, 2.2f), std::pow(0.62f, 2.2f), 1.f);
    fan::color knob_off = fan::color(0.45f, 0.45f, 0.47f), knob_on = fan::color(1, 1, 1);
    // in pixels at a text size of 24, they grow with the text
    fan::vec2 window_padding = fan::vec2(16, 14), widget_padding = fan::vec2(14, 7);
    float gap = 8, window_radius = 12;
  };

  // the mouse or one finger. tap: went down and up since the last frame (down is false then), can_hover: false for a
  // finger, blocked: something else is on top here
  struct pointer_t {
    fan::vec2 pos;
    bool down = false, tap = false, can_hover = true, blocked = false;
  };

  // all true only in the frame the key went down. next and previous move the focus, less and more turn a slider
  struct keys_t {
    bool next = false, previous = false, press = false, less = false, more = false;
  };

  struct frame_t {
    fan::vec2 pos;
    float width = 0, text_size = 18.f;
    pointer_t pointer;
    float dt = 0;
    fan::vec2 drag_inside = 0;                   // size of the area it can be dragged around in by any empty spot, 0: fixed
    float wheel = 0;                             // scrolls when it is higher than that area
    float gap = 1.f;                             // between the windows
    keys_t keys;
  };

  struct box_t {
    float gap = 1.f / 3.f, padding = 0;
    bool equal = false;                          // a row's children are equally wide
    bool window = false;                         // with a title, a border and a background
  };

  enum class kind_e { column, row, space, text, button, toggle, slider };

  struct node_t {
    kind_e kind;
    box_t box;
    std::string text, value;
    fan::color color;
    float least = 0, value_width = 0;            // least: width of a text's column, value_width: room for a slider's number
    float target = 0;                            // where the knob goes, 0 to 1
    std::vector<node_t*> children;
    std::size_t id = 0;
    std::uint64_t seen = 0;                      // last frame it was described in
    bool stacked = false, fresh = true, held = false, hovered = false;
    float wanted = 0;                            // width it would like
    fan::vec2 size, at, shown_pos, shown_size;   // at: from the parent's corner
    float hot = 0, knob = 0, alpha = 0;          // eased
  };

  struct ui_t {
    theme_t theme;

    template <typename body_t>
    void frame(const frame_t& f, body_t&& body) {
      snap = f.width != now.width || f.text_size != now.text_size;   // a resized window should not swim
      pressed = f.pointer.down && !now.pointer.down && !f.pointer.blocked;
      released = !f.pointer.down && now.pointer.down;
      fan::vec2 pointer_step = f.pointer.pos - now.pointer.pos;
      now = f;
      em = f.text_size;
      painter.begin();
      ++frame_nr;
      parent = nullptr;
      order.clear();
      if (pressed || f.pointer.tap) focus = 0;
      node_t& root = container(kind_e::column, { .gap = f.gap }, body);
      if (f.keys.next || f.keys.previous) move_focus(f.keys.next ? 1 : -1);
      if (f.drag_inside.x > 0) {
        clicked(root);                           // after the widgets, but it must not take a press from them
        if (root.held && !pressed && !f.pointer.tap) moved += pointer_step;
      }
      if (!f.pointer.down) active = 0;
      want_width(root);
      set_width(root, f.width);
      set_height(root);
      if (f.drag_inside.x > 0) {                 // stays where it can be reached
        if (!f.pointer.blocked) moved.y += f.wheel * 3.f * em;
        fan::vec2 room = f.drag_inside - root.size, corner = f.pos + moved;
        corner.x = std::clamp(corner.x, 0.f, std::max(room.x, 0.f));
        // too high for the area: its ends can be scrolled to, with the same distance to the edge
        corner.y = room.y < 0 ? std::clamp(corner.y, room.y - f.pos.y, f.pos.y) : std::clamp(corner.y, 0.f, room.y);
        moved = corner - f.pos;
      }
      place(root, f.pos + moved, false);
      window_size = fan::window::get_size();
      draw(root, 1.f);
      painter.end();
      size = fan::vec2(0, root.shown_size.y);
      for (node_t* c : root.children) size.x = std::max(size.x, c->shown_size.x);
      std::erase_if(nodes, [&](const auto& n) { return n.second.seen != frame_nr; });
    }

    // ---- what a program calls

    template <typename body_t> void column(const box_t& box, body_t&& body) { container(kind_e::column, box, body); }
    template <typename body_t> void row(const box_t& box, body_t&& body) { container(kind_e::row, box, body); }
    void space() { add(kind_e::space, {}); }     // takes the room that is left in a row

    // as wide as what is in it
    template <typename body_t>
    void window(std::string_view title, body_t&& body) {
      container(kind_e::column, { .window = true }, body).text = title;
    }

    void text(std::string_view str, const fan::color& color, float least_width = 0) {
      node_t& n = add(kind_e::text, {});         // by place, not by text: a changing number stays the same widget
      n.text = str;
      n.color = color;
      n.least = least_width;
    }
    void text(std::string_view str) { text(str, theme.text); }
    void hint(std::string_view str) { text(str, theme.dim); }

    // the values of a window are lined up in a column
    void value(std::string_view name, std::string_view str) {
      row({ .gap = 0 }, [&] { text(name, theme.dim, 9.f * em - px(theme.window_padding.x)); text(str, theme.value); });
    }

    bool button(std::string_view label) {
      return used(add(kind_e::button, label));
    }

    bool toggle(std::string_view label, bool& on) {
      node_t& n = add(kind_e::toggle, label);
      bool changed = used(n);
      if (changed) on = !on;
      n.target = on;
      return changed;
    }

    template <typename T>
    bool slider(std::string_view label, T& v, std::type_identity_t<T> from, std::type_identity_t<T> to, std::string_view format = "{}") {
      node_t& n = add(kind_e::slider, label);
      n.value_width = 0;
      for (T end : { from, to }) n.value_width = std::max(n.value_width, painter.measure(std::vformat(format, std::make_format_args(end)), em).x);
      used(n);
      T before = v;
      if (n.held) {
        float along = (now.pointer.pos.x - n.shown_pos.x - knob_radius()) / std::max(bar_width(n) - 2.f * knob_radius(), 1.f);
        float exact = fan::math::lerp(float(from), float(to), std::clamp(along, 0.f, 1.f));
        v = std::is_integral_v<T> ? T(std::round(exact)) : T(exact);
      }
      if (focus == n.id && (now.keys.less || now.keys.more)) {
        T step = std::max(T((to - from) / 20), std::is_integral_v<T> ? T(1) : T(0));
        v = now.keys.more ? std::min(T(v + step), to) : std::max(T(v - step), from);
      }
      n.target = std::clamp(float(v - from) / float(to - from), 0.f, 1.f);
      n.value = std::vformat(format, std::make_format_args(v));
      return v != before;
    }

    fan::vec2 size;                              // of everything, last frame
    fan::vec2 moved = 0;                         // how far it was dragged

    // where a widget is on screen, for tests. along: 0 its left edge, 1 its right
    fan::vec2 find(std::string_view label, float along = 0.5f) const {
      for (const auto& [id, n] : nodes) {
        if (n.text != label) continue;
        if (n.kind != kind_e::slider) return n.shown_pos + n.shown_size * fan::vec2(along, 0.5f);
        return n.shown_pos + fan::vec2(knob_radius() + along * (bar_width(n) - 2.f * knob_radius()), n.shown_size.y * 0.5f);
      }
      return -1.f;
    }

    // the rectangles drawn and how many of them had changed
    std::pair<int, int> drawn() const { return { painter.drawn, painter.touched }; }

  private:

    std::unordered_map<std::size_t, node_t> nodes;
    node_t* parent = nullptr;
    frame_t now;
    float em = 18.f;
    std::uint64_t frame_nr = 0;
    std::size_t active = 0, focus = 0;           // the widget being held, the one the keyboard is at
    std::vector<std::size_t> order;              // what the keyboard can go to
    fan::vec2 window_size;
    bool snap = true, pressed = false, released = false;

    static std::size_t mix(std::size_t seed, std::size_t h) { return seed ^ (h + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2)); }

    node_t& add(kind_e kind, std::string_view label) {
      std::size_t id = mix(parent ? parent->id : 1, std::size_t(kind));
      // without a label: the how manieth of its kind, so a slider that goes away doesn't make the row below it a new one
      std::size_t nth = parent ? std::ranges::count_if(parent->children, [&](node_t* c) { return c->kind == kind; }) : 0;
      id = mix(id, label.empty() ? nth : std::hash<std::string_view>{}(label));
      while (nodes.contains(id) && nodes[id].seen == frame_nr) ++id;   // the same label twice
      node_t& n = nodes[id];
      n.fresh = n.seen == 0;
      n.id = id;
      n.seen = frame_nr;
      n.kind = kind;
      n.text = label;
      n.children.clear();
      if (parent) parent->children.push_back(&n);
      return n;
    }

    template <typename body_t>
    node_t& container(kind_e kind, const box_t& box, body_t&& body) {
      node_t& n = add(kind, {});
      n.box = box;
      node_t* outer = std::exchange(parent, &n);
      body();
      parent = outer;
      return n;
    }

    bool clicked(node_t& n) {
      fan::vec2 p = now.pointer.pos - n.shown_pos;
      float width = n.kind == kind_e::slider ? bar_width(n) : n.shown_size.x;
      bool inside = !n.fresh && p.x >= 0 && p.y >= 0 && p.x < width && p.y < n.shown_size.y;
      if (now.pointer.tap && !now.pointer.blocked) {
        n.held = inside;                         // a slider goes to where it was tapped
        return inside;
      }
      if (pressed && inside && active == 0) active = n.id;
      n.held = active == n.id && now.pointer.down;
      n.hovered = inside && now.pointer.can_hover && !now.pointer.blocked && (active == 0 || active == n.id);
      return released && active == n.id && inside;
    }

    bool used(node_t& n) {
      order.push_back(n.id);
      bool by_pointer = clicked(n);
      return by_pointer || (focus == n.id && now.keys.press);
    }

    void move_focus(int by) {
      if (order.empty()) return;
      int count = int(order.size()), at = int(std::ranges::find(order, focus) - order.begin());
      focus = at == count ? order[by > 0 ? 0 : count - 1] : order[(at + by + count) % count];
    }

    // ---- layout: widths from the leaves up, then from the top down, then heights, then places

    static bool is_box(const node_t& n) { return n.kind == kind_e::column || n.kind == kind_e::row; }
    float px(float v) const { return v * em / 24.f; }
    float line() const { return em + 2.f * px(theme.widget_padding.y); }        // height of a widget and of a title
    fan::vec2 track() const { return fan::vec2(line() * 0.72f * 1.8f, line() * 0.72f); }
    float knob_radius() const { return line() * 0.3f; }
    // the part of a slider that is dragged, its number and name come after it
    float bar_width(const node_t& n) const {
      float after = n.value_width + 2.f * px(theme.gap), name = painter_width(n.text) + px(theme.gap);
      return std::max(std::min(11.f * em, n.size.x - name) - after, 2.f * em);
    }
    float painter_width(const std::string& str) const { return const_cast<painter_t&>(painter).measure(str, em).x; }
    fan::vec2 padding(const node_t& n) const {
      return n.box.window ? fan::vec2(px(theme.window_padding.x), px(theme.window_padding.y)) : fan::vec2(n.box.padding * em);
    }
    float title(const node_t& n) const { return n.box.window ? line() : 0.f; }

    static bool across(const node_t& n) { return n.kind == kind_e::row && !n.stacked; }

    float gaps(const node_t& n) const {
      auto count = std::ranges::count_if(n.children, [](node_t* c) { return c->kind != kind_e::space; });
      return std::max<float>(float(count) - 1.f, 0.f) * n.box.gap * em;
    }

    void want_width(node_t& n) {
      for (node_t* c : n.children) want_width(*c);
      float text = n.text.empty() ? 0.f : painter.measure(n.text, em).x;
      switch (n.kind) {
        case kind_e::text: n.wanted = std::max(text, n.least); break;
        case kind_e::button: n.wanted = text + 2.f * px(theme.widget_padding.x); break;
        case kind_e::toggle: n.wanted = track().x + px(theme.gap) + text; break;
        case kind_e::slider: n.wanted = 11.f * em + px(theme.gap) + text; break;
        case kind_e::space: n.wanted = 0.8f * em; break;
        default: {
          float sum = 0, widest = 0;
          for (node_t* c : n.children) { sum += c->wanted; widest = std::max(widest, c->wanted); }
          if (n.box.equal) sum = widest * n.children.size();
          n.wanted = (n.kind == kind_e::row ? sum + gaps(n) : widest) + 2.f * padding(n).x;
          if (n.box.window) n.wanted = std::max(n.wanted, text + 2.f * px(theme.widget_padding.x));
        }
      }
    }

    void set_width(node_t& n, float width) {
      n.size.x = width;
      if (!is_box(n)) return;
      n.stacked = n.kind == kind_e::row && n.wanted > width + 0.5f;    // too narrow for a row: one below the other
      float inner = width - 2.f * padding(n).x, used = gaps(n);
      int spaces = 0;
      for (node_t* c : n.children) { used += c->wanted; spaces += c->kind == kind_e::space; }
      for (node_t* c : n.children) {
        if (!across(n)) set_width(*c, is_box(*c) && !c->box.window ? inner : std::min(c->wanted, inner));
        else if (n.box.equal) set_width(*c, (inner - gaps(n)) / n.children.size());
        else set_width(*c, c->kind == kind_e::space ? c->wanted + std::max(inner - used, 0.f) / spaces : c->wanted);
      }
    }

    void set_height(node_t& n) {
      float sum = 0, highest = 0;
      for (node_t* c : n.children) { set_height(*c); sum += c->size.y; highest = std::max(highest, c->size.y); }
      switch (n.kind) {
        case kind_e::text: n.size.y = painter.measure(n.text, em, wrap(n)).y; break;
        case kind_e::button: case kind_e::toggle: n.size.y = painter.measure(n.text, em, wrap(n)).y + 2.f * px(theme.widget_padding.y); break;
        case kind_e::slider: n.size.y = line(); break;
        case kind_e::space: n.size.y = 0; break;
        default: n.size.y = title(n) + (across(n) ? highest : sum + gaps(n)) + 2.f * padding(n).y;
      }
    }

    // only moves up and down are eased: sideways a changing number would wobble
    void place(node_t& n, const fan::vec2& corner, bool eased) {
      bool jump = snap || n.fresh;
      n.shown_pos = corner + n.at;
      n.shown_size = fan::vec2(n.size.x, jump || !eased ? n.size.y : ease(n.shown_size.y, n.size.y));
      n.hot = ease(n.hot, n.held ? 1.f : n.hovered ? 0.5f : 0.f);
      n.knob = n.fresh || n.held && n.kind == kind_e::slider ? n.target : ease(n.knob, n.target);
      n.alpha = ease(n.alpha, 1.f);
      fan::vec2 pen = padding(n) + fan::vec2(0, title(n));
      for (node_t* c : n.children) {
        fan::vec2 at = across(n) ? fan::vec2(pen.x, (n.size.y - c->size.y) * 0.5f) : pen;
        c->at = fan::vec2(at.x, snap || c->fresh || across(n) ? at.y : ease(c->at.y, at.y));
        place(*c, n.shown_pos, true);
        float gap = c->kind == kind_e::space ? 0.f : n.box.gap * em;
        if (across(n)) pen.x += c->size.x + gap;
        else pen.y += c->size.y + gap;
      }
    }

    float ease(float from, float to) const {
      return std::abs(to - from) < 0.002f ? to : fan::math::lerp(from, to, 1.f - std::exp(-now.dt * 16.f));
    }

    // the width its text has to stay within, 0: it fits
    float wrap(const node_t& n) const {
      float beside = n.kind == kind_e::toggle ? track().x + px(theme.gap) : n.kind == kind_e::button ? 2.f * px(theme.widget_padding.x) : 0.f;
      return n.wanted > n.size.x + 0.5f ? std::max(n.size.x - beside, em) : 0.f;
    }

    void draw(const node_t& n, float alpha) {
      alpha *= n.alpha;
      fan::vec2 p = n.shown_pos, s = n.shown_size;
      if (p.y > window_size.y || p.y + s.y < 0 || p.x > window_size.x || p.x + s.x < 0) return;
      auto faded = [&](const fan::color& c) { return c.set_alpha(c.a * alpha); };
      auto circle = [&](fan::vec2 middle, float r, const fan::color& c) { painter.fill(middle - r, fan::vec2(r * 2.f), faded(c), r, layer_e::knob); };
      const fan::color text = faded(theme.text);
      const float border = std::max(px(1.f), 1.f), text_y = p.y + px(theme.widget_padding.y);
      if (focus == n.id && focus) {
        painter.outline(p - px(4.f), s + px(8.f), faded(theme.accent), px(n.kind == kind_e::button ? 4.f : 0.f) + (n.kind == kind_e::button ? s.y * 0.5f : px(9.f)),
          2.f * border, layer_e::filled);
      }
      switch (n.kind) {
        case kind_e::text: painter.write(n.text, p, em, faded(n.color), wrap(n)); break;
        case kind_e::button: {
          float radius = std::min(s.y, line()) * 0.5f;
          painter.fill(p, s, faded(n.held ? theme.button_held : theme.button.lerp(theme.button_hot, std::min(n.hot * 2.f, 1.f))), radius, layer_e::box);
          painter.outline(p, s, faded(theme.border), radius, border, layer_e::filled);
          painter.write(n.text, fan::vec2(p.x + (s.x - painter.measure(n.text, em, wrap(n)).x) * 0.5f, text_y), em, text, wrap(n));
          break;
        }
        case kind_e::toggle: {
          fan::vec2 t = track(), at(p.x, p.y + (s.y - t.y) * 0.5f);
          painter.fill(at, t, faded(theme.track.lerp(theme.track_hot, std::min(n.hot * 2.f, 1.f)).lerp(theme.accent, n.knob)), t.y * 0.5f, layer_e::box);
          circle(at + fan::vec2(t.y * 0.5f + (t.x - t.y) * n.knob, t.y * 0.5f), t.y * 0.5f - px(2.f), theme.knob_off.lerp(theme.knob_on, n.knob));
          painter.write(n.text, fan::vec2(p.x + t.x + px(theme.gap), text_y), em, text, wrap(n));
          break;
        }
        case kind_e::slider: {
          float r = knob_radius(), thick = line() * 0.14f, bar = bar_width(n), x = r + n.knob * (bar - 2.f * r);
          fan::vec2 at(p.x, p.y + (s.y - thick) * 0.5f);
          painter.fill(at, fan::vec2(bar, thick), faded(theme.track), thick * 0.5f, layer_e::box);
          painter.fill(at, fan::vec2(x, thick), faded(theme.accent), thick * 0.5f, layer_e::filled);
          circle(fan::vec2(p.x + x, p.y + s.y * 0.5f), r * (1.f + 0.12f * std::min(n.hot * 2.f, 1.f)), theme.text);
          float end = p.x + bar + 2.f * px(theme.gap) + n.value_width;
          painter.write(n.value, fan::vec2(end - painter.measure(n.value, em).x, text_y), em, text);
          painter.write(n.text, fan::vec2(end + px(theme.gap), text_y), em, text);
          break;
        }
        default:
          if (!n.box.window) break;
          painter.fill(p, s, faded(theme.window), px(theme.window_radius), layer_e::panel);
          painter.outline(p, s, faded(theme.border), px(theme.window_radius), border, layer_e::focus);
          painter.fill(p + fan::vec2(border, line() - border), fan::vec2(s.x - 2.f * border, border), faded(theme.border), 0, layer_e::focus);
          painter.write(n.text, p + fan::vec2(px(theme.widget_padding.x), px(theme.widget_padding.y)), em, text);
      }
      for (node_t* c : n.children) draw(*c, alpha);
    }

    painter_t painter;
  };
}

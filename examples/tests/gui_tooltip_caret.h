// A tooltip's box when its text changes, and where typing goes on in a field focused by the program. Included by fan_tests.cpp.

struct tooltip_change_t {
  struct frame_t {
    fan::vec2 room, drawn; // for the text inside the box, and what the text took
    bool hidden;
  };
  std::string text;            // empty: not drawn
  std::vector<frame_t> frames; // since the text was changed

  void draw() {
    if (text.empty()) { return; }
    gui::set_next_window_pos(fan::vec2(40, 40));
    gui::begin("Tooltips", nullptr, gui::window_flags_always_auto_resize);
    gui::text("under the tooltip");
    gui::set_tooltip(text);
    gui::end();
    if (auto* w = gui::core::find_window_by_name("##Tooltip_00")) {
      frames.push_back({w->size - w->WindowPadding * 2.f, w->dc.cursor_max_pos - w->dc.cursor_start_pos, w->hidden});
    }
  }
} tooltip_change;

struct caret_fields_t {
  struct field_t {
    const char* label;
    bool multiline;
    int flags;
    const char* expected; // "h" with "ello" typed
    std::string text = "h";
    bool active = false;
  };
  field_t fields[4] = {
    {"##lines at end", true, gui::input_text_flags_caret_at_end, "hello"},
    {"##lines", true, 0, "elloh"},                                        // the caret is at the start
    {"##line at end", false, gui::input_text_flags_caret_at_end, "hello"},
    {"##line", false, 0, "ello"},                                         // all of it is selected, typing replaces it
  };
  bool shown = false;
  int focus = -1; // this one gets the keyboard in the next frame

  void draw() {
    if (!shown) { return; }
    gui::set_next_window_pos(fan::vec2(40, 40));
    gui::begin("Caret", nullptr, gui::window_flags_always_auto_resize);
    for (int i = 0; i < 4; ++i) {
      auto& f = fields[i];
      if (focus == i) {
        gui::set_keyboard_focus_here();
        focus = -1;
      }
      if (f.multiline) { gui::input_text_multiline(f.label, &f.text, fan::vec2(300, 80), f.flags); }
      else {
        gui::set_next_item_width(300);
        gui::input_text(f.label, &f.text, f.flags);
      }
      f.active = gui::is_item_active();
    }
    gui::end();
  }
} caret_fields;

FAN_TEST_CASE("gui: a tooltip has the size of its own text from its first frame") {
  auto& tip = tooltip_change;
  const std::string narrow = "Short", wide = "A tooltip that is a good deal longer than the short one";
  std::string wrapped = "Long enough to wrap";
  for (int i = 0; i < 40; ++i) { wrapped += " and some more words"; }

  auto close = [](const fan::vec2& a, const fan::vec2& b) { return std::abs(a.x - b.x) <= 1.f && std::abs(a.y - b.y) <= 1.f; };
  const std::string names[] = { "narrow", "wide", "wrapped" };
  const std::string texts[] = { narrow, wide, wrapped };
  fan::vec2 sizes[3];
  // each to each other: narrow, wide, narrow, wrapped, wide, wrapped, narrow
  const int order[] = { 0, 1, 0, 2, 1, 2, 0 };

  t.mouse_move(fan::vec2(0.1f, 0.1f));
  co_await t.frames(3);
  tip.text = texts[order[0]];
  co_await t.frames(10);
  for (int i = 1; i < 7; ++i) {
    const int to = order[i];
    const std::string what = names[order[i - 1]] + " to " + names[to] + ": ";
    tip.frames.clear();
    tip.text = texts[to];
    co_await t.frames(10);
    t.require(tip.frames.size() > 5, what + "no tooltip window");
    const auto first = tip.frames.front(), last = tip.frames.back();
    t.check(!first.hidden, what + "hidden in its first frame");
    t.check(close(first.room, last.room), what + "first " + first.room.to_string() + ", later " + last.room.to_string());
    // the size is given from outside now, so it could stay wrong: it has to be the drawn text's
    t.check(close(first.room, first.drawn), what + "room " + first.room.to_string() + ", text " + first.drawn.to_string());
    sizes[to] = last.room;
  }
  t.check(sizes[1].x > sizes[0].x * 2 && close(fan::vec2(0, sizes[0].y), fan::vec2(0, sizes[1].y)), "the wide one is one longer line");
  t.check(sizes[2].x > 500 && sizes[2].x <= 701, "wraps at 700, is " + std::to_string(sizes[2].x));
  t.check(sizes[2].y > sizes[0].y * 2.5f, "the wrapped one has several lines");

  tip.text = wrapped;
  co_await t.frames(5);
  co_await t.screenshot("tooltip_wrapped");
  tip.text.clear();
}

FAN_TEST_CASE("gui: typing goes on after the text with caret_at_end") {
  auto& c = caret_fields;
  c.shown = true;
  t.mouse_move(fan::vec2(0.95f, 0.95f));
  co_await t.frames(5);
  for (int i = 0; i < 4; ++i) {
    c.focus = i;
    co_await t.until([&c, i] { return c.fields[i].active; }, 60);
    co_await t.text("ello");
    co_await t.frames(2);
    t.check(c.fields[i].text == c.fields[i].expected, std::string(c.fields[i].label) + ": " + c.fields[i].text);
  }
  co_await t.screenshot("caret_at_end");

  // the same text again: the caret does not stay where it was left
  c.focus = 0;
  co_await t.until([&c] { return c.fields[0].active; }, 60);
  co_await t.press(fan::key_home);
  co_await t.click(fan::vec2(0.95f, 0.95f));
  co_await t.until([&c] { return !c.fields[0].active; }, 60);
  c.focus = 0;
  co_await t.until([&c] { return c.fields[0].active; }, 60);
  co_await t.text("!");
  co_await t.frames(2);
  t.check(c.fields[0].text == "hello!", "focused again: " + c.fields[0].text);
  c.shown = false;
}

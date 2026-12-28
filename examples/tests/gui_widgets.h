// Every kind of gui widget on two pages, used like a person would. Included by fan_tests.cpp.

struct widgets_t {
  int page = 0;                                  // 0: not drawn
  std::map<std::string, std::pair<fan::vec2, fan::vec2>> where;   // of what is not found by its text
  std::vector<std::string> events;

  // page 1
  int presses = 0, choice = 1, listed = 0, whole = 5, dragged = 10, tab = 0, radio = 0;
  bool checked = false, picked[3] = {}, opened = false, header = false, menu_checked = false, disabled_pressed = false;
  f32_t part = 0.5f, typed_number = 1.5f;
  std::string text = "hello world", secret = "abc", lines = "one\ntwo";
  int edits = 0, finished_edits = 0, entered = 0;
  fan::color color = fan::color(0.2f, 0.4f, 0.8f, 1);
  fan::vec2 list_scroll = 0;
  f32_t list_scroll_max = 0;
  bool text_active = false, tooltip = false, popup = false, dialog = false, inner_popup = false;
  int dialog_answer = 0, context_choice = 0;
  // page 2
  fan::vec2 window_pos = 0, window_size = 0, other_pos = 0;
  bool window_open = true, focused = false, other_focused = false, collapsed = false;
  int dropped = -1, over_presses = 0, clipped = 0;
  f32_t column = 0;
  fan::vec2 cell[3][4];

  void note(const char* name) { where[name] = { gui::get_item_rect_min(), gui::get_item_rect_max() }; }

  void draw() {
    if (page == 1) { page_1(); }
    if (page == 2) { page_2(); }
    if (page == 3) { page_3(); }
  }

  void page_1() {
    fan::vec2 window = fan::window::get_size();
    gui::set_next_window_pos(0.f);
    gui::set_next_window_size(window);
    gui::begin("Widgets", nullptr, gui::window_flags_no_resize | gui::window_flags_no_move | gui::window_flags_menu_bar | gui::window_flags_no_collapse);
    if (gui::begin_menu_bar()) {
      if (gui::begin_menu("File")) {
        if (gui::menu_item("New", "Ctrl+N")) { events.push_back("new"); }
        if (gui::begin_menu("Recent")) {
          if (gui::menu_item("first.txt")) { events.push_back("first"); }
          gui::menu_item("second.txt", "", false, false);
          gui::end_menu();
        }
        gui::separator();
        if (gui::menu_item("Checked", "", menu_checked)) { menu_checked = !menu_checked; }
        gui::end_menu();
      }
      if (gui::begin_menu("Edit")) {
        if (gui::menu_item("Undo")) { events.push_back("undo"); }
        gui::end_menu();
      }
      gui::end_menu_bar();
    }
    gui::begin_child("left", fan::vec2(500, 0), gui::child_flags_borders);
    gui::text("Plain text");
    gui::text_disabled("Quiet text");
    gui::text("Red text", fan::colors::red);
    gui::text_wrapped("A long text that does not fit on one line of this narrow part and so goes on below it.");
    gui::separator();
    if (gui::button("Press")) { ++presses; }
    tooltip = gui::is_item_hovered();
    if (tooltip) { gui::set_tooltip("What it does"); }
    gui::same_line();
    if (gui::button("Wide", fan::vec2(150, 50))) { events.push_back("wide"); }
    gui::same_line();
    gui::begin_disabled();
    if (gui::button("Off")) { disabled_pressed = true; }
    gui::end_disabled();
    gui::same_line();
    gui::arrow_button("arrow", gui::dir_right);
    gui::checkbox("Check", &checked);
    gui::set_next_item_width(200);
    if (gui::input_text("text", &text)) { ++edits; }
    note("text");
    text_active = gui::is_item_active();
    if (gui::is_item_deactivated_after_edit()) { ++finished_edits; }
    gui::set_next_item_width(200);
    if (gui::input_text("enter", &secret, gui::input_text_flags_enter_returns_true)) { ++entered; }
    note("enter");
    gui::set_next_item_width(200);
    gui::input_text_multiline("lines", &lines, fan::vec2(200, 80));
    note("lines");
    gui::set_next_item_width(200);
    gui::input_float("number", &typed_number, 0.5f);
    note("number");
    gui::set_next_item_width(200);
    gui::slider("part", &part, 0.f, 1.f);
    note("part");
    gui::set_next_item_width(200);
    gui::slider("whole", &whole, 0, 10);
    note("whole");
    gui::set_next_item_width(200);
    gui::drag("dragged", &dragged, 1.f, 0, 100);
    note("dragged");
    gui::set_next_item_width(200);
    gui::color_edit4("color", &color);
    gui::end_child();

    gui::same_line();
    gui::begin_child("middle", fan::vec2(450, 0), gui::child_flags_borders);
    const char* names[] = { "Apple", "Banana", "Cherry" };
    gui::set_next_item_width(200);
    gui::combo("fruit", &choice, names, 3);
    note("fruit");
    gui::set_next_item_width(200);
    gui::list_box("list", &listed, names, 3);
    for (int i = 0; i < 3; ++i) { gui::selectable(std::format("Row {}", i), &picked[i]); }
    if (gui::tree_node("Tree")) {
      opened = true;
      if (gui::button("In the tree")) { events.push_back("tree"); }
      gui::tree_pop();
    }
    else { opened = false; }
    header = gui::collapsing_header("Header");
    if (header) { gui::text("Under the header"); }
    if (gui::begin_tab_bar("tabs")) {
      for (int i = 0; i < 3; ++i) {
        if (gui::begin_tab_item(std::format("Tab {}", i))) {
          tab = i;
          gui::text(std::format("Page {}", i));
          gui::end_tab_item();
        }
      }
      gui::end_tab_bar();
    }
    if (gui::button("Open popup")) { gui::open_popup("popup"); }
    popup = false;
    inner_popup = false;
    if (gui::begin_popup("popup")) {
      popup = true;
      if (gui::selectable("Popup choice")) { context_choice = 1; }
      if (gui::button("Open inner")) { gui::open_popup("inner"); }
      if (gui::begin_popup("inner")) {
        inner_popup = true;
        gui::text("Inner");
        gui::end_popup();
      }
      gui::end_popup();
    }
    gui::same_line();
    if (gui::button("Open dialog")) { gui::open_dialog("dialog"); }
    dialog = gui::begin_popup_modal("dialog", gui::window_flags_always_auto_resize | gui::window_flags_no_title_bar);
    if (dialog) {
      gui::text("Really?");
      if (gui::button("Yes")) { dialog_answer = 1; gui::close_current_popup(); }
      gui::same_line();
      if (gui::button("No")) { dialog_answer = 2; gui::close_current_popup(); }
      gui::end_popup();
    }
    gui::begin_child("list of many", fan::vec2(300, 150), gui::child_flags_borders);
    for (int i = 0; i < 40; ++i) { gui::text(std::format("Line {}", i)); }
    list_scroll = fan::vec2(gui::get_scroll_x(), gui::get_scroll_y());
    list_scroll_max = gui::get_scroll_max_y();
    gui::end_child();
    note("many");
    gui::end_child();

    gui::same_line();
    gui::begin_child("right", fan::vec2(0, 0), gui::child_flags_borders);
    if (gui::begin_table("table", 3, gui::table_flags_borders | gui::table_flags_row_bg | gui::table_flags_resizable)) {
      gui::table_setup_column("Name");
      gui::table_setup_column("Size", gui::table_column_flags_width_fixed, 100);
      gui::table_setup_column("Kind");
      gui::table_headers_row();
      for (int row = 0; row < 4; ++row) {
        gui::table_next_row();
        for (int column = 0; column < 3; ++column) {
          gui::table_set_column_index(column);
          cell[column][row] = gui::get_cursor_screen_pos();
          gui::text(std::format("{}:{}", row, column));
        }
      }
      gui::end_table();
    }
    gui::columns(2, "columns");
    gui::text("left column");
    gui::next_column();
    column = gui::get_cursor_pos_x();
    gui::text("right column");
    gui::columns(1);
    gui::separator();
    gui::begin_group();
    gui::text("Group a");
    gui::text("Group b, longer");
    gui::end_group();
    note("group");
    gui::same_line();
    gui::text("beside it");
    gui::indent();
    gui::text("Indented");
    gui::unindent();
    gui::text("bullet");
    gui::dummy(fan::vec2(20, 20));
    fan::vec2 at = gui::get_cursor_screen_pos();
    auto* list = gui::get_window_draw_list();
    list->add_rect_filled(at, at + fan::vec2(60, 40), 0xff3060ff, 10.f);
    list->add_rect(at + fan::vec2(70, 0), at + fan::vec2(130, 40), 0xffffffff, 10.f, 0, 2.f);
    list->add_circle_filled(at + fan::vec2(160, 20), 20, 0xff60ff60);
    list->add_circle(at + fan::vec2(210, 20), 20, 0xffffffff, 0, 3.f);
    list->add_line(at + fan::vec2(240, 0), at + fan::vec2(290, 40), 0xff00ffff, 4.f);
    list->add_triangle_filled(at + fan::vec2(300, 40), at + fan::vec2(320, 0), at + fan::vec2(340, 40), 0xffff8040);
    list->add_bezier_quadratic(at + fan::vec2(0, 60), at + fan::vec2(100, 120), at + fan::vec2(200, 60), 0xffff60ff, 3.f);
    list->path_arc_to(at + fan::vec2(270, 80), 25, 0, 4.f);
    list->path_stroke(0xff80ffff, 0, 4.f);
    list->add_text(at + fan::vec2(0, 110), 0xffffffff, "drawn \xc3\xa4\xc3\xb6 \xe2\x82\xac");
    gui::end_child();
    gui::end();
  }

  void page_2() {
    gui::set_next_window_pos(fan::vec2(100, 100), gui::cond_once);
    gui::set_next_window_size(fan::vec2(400, 300), gui::cond_once);
    if (window_open) {
      collapsed = !gui::begin("Moves", &window_open);
      window_pos = gui::get_window_pos();
      window_size = gui::get_window_size();
      focused = gui::is_window_focused();
      gui::text("Pull the title");
      for (int i = 0; i < 3; ++i) {
        gui::push_id(i);
        gui::button(std::format("Item {}", i));
        if (gui::begin_drag_drop_source()) {
          gui::set_drag_drop_payload("ITEM", &i, sizeof(i));
          gui::text(std::format("carrying {}", i));
          gui::end_drag_drop_source();
        }
        gui::pop_id();
      }
      gui::end();
    }
    gui::set_next_window_pos(fan::vec2(350, 250), gui::cond_once);
    gui::set_next_window_size(fan::vec2(400, 300), gui::cond_once);
    gui::begin("Other", nullptr, gui::window_flags_no_collapse);
    other_pos = gui::get_window_pos();
    other_focused = gui::is_window_focused();
    if (gui::button("Over")) { ++over_presses; }
    gui::button("Drop here", fan::vec2(200, 60));
    if (gui::begin_drag_drop_target()) {
      if (auto* got = gui::accept_drag_drop_payload("ITEM")) { dropped = *(const int*)got->data; }
      gui::end_drag_drop_target();
    }
    gui::end();
  }

  // the docking the editors use
  fan::vec2 dock_a = 0, dock_b = 0, size_a = 0, size_b = 0;
  bool shown_a = false, shown_b = false;
  void page_3() {
    gui::set_next_window_pos(fan::vec2(100, 100), gui::cond_once);
    gui::set_next_window_size(fan::vec2(400, 300), gui::cond_once);
    shown_a = gui::begin("Dock A");
    dock_a = gui::get_window_pos();
    size_a = gui::get_window_size();
    gui::text("a");
    gui::end();
    gui::set_next_window_pos(fan::vec2(700, 200), gui::cond_once);
    gui::set_next_window_size(fan::vec2(500, 400), gui::cond_once);
    shown_b = gui::begin("Dock B");
    dock_b = gui::get_window_pos();
    size_b = gui::get_window_size();
    gui::text("b");
    gui::end();
  }
  fan::vec2 middle(const char* name, f32_t along = 0.5f) {
    auto [min, max] = where[name];
    return (min + (max - min) * fan::vec2(along, 0.5f)) / fan::window::get_size();
  }
} widgets;

static fan::vec2 part(fan::vec2 pixels) { return pixels / fan::window::get_size(); }

FAN_TEST_CASE("widgets: buttons, menus, popups") {
  auto& w = widgets;
  w.page = 1;
  co_await t.frames(10);
  t.mouse_move(fan::vec2(0.99f, 0.99f));
  co_await t.frames(5);
  co_await t.screenshot("widgets");

  co_await t.click("Press");
  co_await t.frames(2);
  t.check(w.presses == 1, "button");
  t.check(w.tooltip, "hovered");
  co_await t.frames(40);
  co_await t.screenshot("widgets_tooltip");
  co_await t.click("Off");
  t.check(!w.disabled_pressed, "a disabled button does nothing");
  // pressed outside, let go on it: nothing
  t.mouse_move(fan::vec2(0.9f, 0.9f));
  co_await t.frames(2);
  co_await t.click("Check");
  co_await t.frames(2);
  t.check(w.checked, "checkbox");

  co_await t.click("File");
  co_await t.frames(10);
  co_await t.click("Checked");
  co_await t.frames(5);
  t.check(w.menu_checked && !t.sees("Checked"), "a menu item closes the menu");
  co_await t.click("File");
  co_await t.frames(10);
  co_await t.click("Recent");
  co_await t.frames(20);
  co_await t.screenshot("widgets_menu");
  co_await t.click("first.txt");
  co_await t.frames(5);
  t.check(!w.events.empty() && w.events.back() == "first", "menu in a menu");
  t.check(!t.sees("Recent"), "all menus closed");

  co_await t.click("Open popup");
  co_await t.frames(10);
  t.check(w.popup, "popup opens");
  co_await t.click("Open inner");
  co_await t.frames(10);
  t.check(w.popup && w.inner_popup, "popup in a popup");
  co_await t.press(fan::key_escape);
  co_await t.frames(5);
  t.check(!w.inner_popup, "escape closes the inner one");
  co_await t.press(fan::key_escape);
  co_await t.frames(5);
  t.check(!w.popup, "and then the outer one");
  co_await t.click("Open popup");
  co_await t.frames(10);
  int presses = w.presses;
  co_await t.click(fan::vec2(0.9f, 0.9f));
  co_await t.frames(5);
  t.check(!w.popup && w.presses == presses, "a click beside it closes it");
  co_await t.click("Open popup");
  co_await t.frames(10);
  co_await t.click("Popup choice");
  co_await t.frames(5);
  t.check(!w.popup && w.context_choice == 1, "a choice closes it");

  co_await t.click("Open dialog");
  co_await t.frames(20);
  t.check(w.dialog, "dialog opens");
  co_await t.screenshot("widgets_dialog");
  co_await t.click("Press");
  co_await t.frames(5);
  t.check(w.dialog && w.presses == presses, "the rest is blocked by the dialog");
  co_await t.click("Yes");
  co_await t.frames(5);
  t.check(!w.dialog && w.dialog_answer == 1, "dialog answered");
}

FAN_TEST_CASE("widgets: text fields") {
  auto& w = widgets;
  w.page = 1;
  co_await t.frames(10);
  co_await t.click(w.middle("text", 0.5f));
  co_await t.frames(3);
  t.check(w.text_active, "active after a click");
  co_await t.press(fan::key_end);
  co_await t.text("!");
  co_await t.frames(2);
  t.check(w.text == "hello world!", w.text);
  co_await t.press(fan::key_home);
  co_await t.text("A");
  co_await t.press(fan::key_right);
  co_await t.press(fan::key_delete);
  co_await t.frames(2);
  t.check(w.text == "Ahllo world!", w.text);
  co_await t.press(fan::key_backspace);
  co_await t.frames(2);
  t.check(w.text == "Allo world!", w.text);
  co_await t.screenshot("widgets_typing");
  // by words, and selected with shift
  t.key_down(fan::key_left_control);
  co_await t.press(fan::key_right);
  t.key_down(fan::key_left_shift);
  co_await t.press(fan::key_right);
  t.key_up(fan::key_left_shift);
  t.key_up(fan::key_left_control);
  co_await t.frames(2);
  co_await t.screenshot("widgets_selected");
  co_await t.text("x");
  co_await t.frames(2);
  t.check(w.text == "Allo x!", w.text);
  t.key_down(fan::key_left_control);
  for (int i = 0; i < 3 && w.text != "Allo world!"; ++i) {
    co_await t.press(fan::key_z);
    co_await t.frames(2);
  }
  t.check(w.text == "Allo world!", "undo: " + w.text);
  for (int i = 0; i < 3 && w.text != "Allo x!"; ++i) {
    co_await t.press(fan::key_y);
    co_await t.frames(2);
  }
  t.check(w.text == "Allo x!", "redo: " + w.text);
  co_await t.press(fan::key_a);
  t.key_up(fan::key_left_control);
  co_await t.text("n\xc3\xa4\xc3\xa4");
  co_await t.press(fan::key_backspace);
  co_await t.frames(2);
  t.check(w.text == "n\xc3\xa4", w.text);
  t.check(w.finished_edits == 0, "still editing");
  co_await t.press(fan::key_enter);
  co_await t.frames(3);
  t.check(!w.text_active && w.finished_edits == 1, "enter ends the edit");
  // a double click takes a word
  w.text = "hello world";
  co_await t.frames(3);
  co_await t.click(w.middle("text", 0.12f));
  co_await t.click(w.middle("text", 0.12f));
  co_await t.text("bye");
  co_await t.frames(2);
  t.check(w.text == "bye world", w.text);
  // escape brings the old text back
  co_await t.press(fan::key_escape);
  co_await t.frames(3);
  t.check(w.text == "hello world" && !w.text_active, "escape: " + w.text);
  // it opened the engine's settings too
  co_await t.frames(20);
  co_await t.screenshot("settings");
  co_await t.press(fan::key_escape);
  co_await t.frames(20);
  // selected with the mouse
  t.mouse_move(w.middle("text", 0.02f));
  co_await t.frames(20);
  t.key_down(fan::mouse_left);
  co_await t.frames(2);
  t.mouse_move(w.middle("text", 0.75f));
  co_await t.frames(2);
  t.key_up(fan::mouse_left);
  co_await t.text("all");
  co_await t.frames(2);
  t.check(w.text == "all", w.text);

  co_await t.click(w.middle("enter", 0.5f));
  co_await t.press(fan::key_end);
  co_await t.text("d");
  co_await t.frames(2);
  t.check(w.entered == 0, "not before enter");
  co_await t.press(fan::key_enter);
  co_await t.frames(2);
  t.check(w.entered == 1 && w.secret == "abcd", "enter is told");

  co_await t.click(w.middle("lines", 0.3f));
  t.key_down(fan::key_left_control);
  co_await t.press(fan::key_end);
  t.key_up(fan::key_left_control);
  co_await t.press(fan::key_enter);
  co_await t.text("three");
  co_await t.press(fan::key_up);
  co_await t.press(fan::key_end);
  co_await t.text("!");
  co_await t.frames(2);
  t.check(w.lines == "one\ntwo!\nthree", w.lines);
  co_await t.screenshot("widgets_lines");

  co_await t.click(w.middle("number", 0.2f));
  t.key_down(fan::key_left_control);
  co_await t.press(fan::key_a);
  t.key_up(fan::key_left_control);
  co_await t.text("2.25");
  co_await t.press(fan::key_enter);
  co_await t.frames(2);
  t.check(w.typed_number == 2.25f, std::to_string(w.typed_number));
}

FAN_TEST_CASE("widgets: values and lists") {
  auto& w = widgets;
  w.page = 1;
  co_await t.frames(10);
  co_await t.click(w.middle("part", 0.05f));
  co_await t.frames(20);
  t.check(w.part < 0.2f, "slider to the left " + std::to_string(w.part));
  co_await t.hold_mouse(w.middle("whole", 0.02f), 3);
  co_await t.frames(5);
  t.check(w.whole == 0, "whole numbers " + std::to_string(w.whole));
  co_await t.press(fan::key_right);
  t.mouse_move(w.middle("dragged"));
  co_await t.frames(2);
  t.key_down(fan::mouse_left);
  co_await t.frames(2);
  t.mouse_move_by(fan::vec2(30, 0));
  co_await t.frames(3);
  t.key_up(fan::mouse_left);
  co_await t.frames(2);
  t.check(w.dragged > 25 && w.dragged < 45, "drag " + std::to_string(w.dragged));

  co_await t.click(w.middle("fruit", 0.3f));
  co_await t.frames(15);
  co_await t.screenshot("widgets_combo");
  co_await t.click("Cherry");
  co_await t.frames(5);
  t.check(w.choice == 2, "dropdown " + std::to_string(w.choice));
  co_await t.click("Banana");
  co_await t.frames(2);
  t.check(w.listed == 1, "list " + std::to_string(w.listed));
  co_await t.click("Row 1");
  co_await t.frames(2);
  t.check(!w.picked[0] && w.picked[1], "row");
  co_await t.click("Tab 2");
  co_await t.frames(5);
  t.check(w.tab == 2, "tab");

  t.mouse_move(w.middle("many"));
  co_await t.frames(2);
  co_await t.scroll(-3);
  co_await t.frames(20);
  t.check(w.list_scroll.y > 50, "the wheel scrolls " + std::to_string(w.list_scroll.y));
  f32_t before = w.list_scroll.y;
  // the bar at its right side
  auto [min, max] = w.where["many"];
  t.mouse_move(part(fan::vec2(max.x - 7, min.y + (max.y - min.y) * (0.15f + 0.7f * before / w.list_scroll_max))));
  co_await t.frames(2);
  t.key_down(fan::mouse_left);
  co_await t.frames(2);
  t.mouse_move(part(fan::vec2(max.x - 7, max.y + 50)));
  co_await t.frames(5);
  t.key_up(fan::mouse_left);
  co_await t.frames(5);
  t.check(std::abs(w.list_scroll.y - w.list_scroll_max) < 2, "the bar scrolls to the end " + std::to_string(w.list_scroll.y));

  co_await t.click("Tree");
  co_await t.frames(5);
  t.check(w.opened, "tree opens");
  co_await t.click("In the tree");
  co_await t.frames(2);
  t.check(!w.events.empty() && w.events.back() == "tree", "inside the tree");
  co_await t.click("Header");
  co_await t.frames(5);
  t.check(w.header, "header opens");
  co_await t.screenshot("widgets_opened");
  t.check(w.cell[1][0].x > w.cell[0][0].x + 50 && w.cell[0][1].y > w.cell[0][0].y + 15 && w.cell[2][3].x > w.cell[1][3].x + 90, "table cells in rows and columns");
  // a column pulled wider
  f32_t edge = w.cell[1][0].x;
  t.mouse_move(part(fan::vec2(edge - 8, w.cell[0][1].y)));
  co_await t.frames(3);
  t.key_down(fan::mouse_left);
  co_await t.frames(3);
  t.mouse_move_by(fan::vec2(20, 0));
  co_await t.frames(5);
  t.key_up(fan::mouse_left);
  co_await t.frames(5);
  t.check(std::abs(w.cell[1][0].x - edge - 20) < 6, "column pulled " + std::to_string(w.cell[1][0].x - edge));
  t.check(w.column > 150, "second column");
}

FAN_TEST_CASE("widgets: windows") {
  auto& w = widgets;
  w.page = 2;
  co_await t.frames(10);
  t.check(w.window_pos == fan::vec2(100, 100) && w.window_size == fan::vec2(400, 300), "placed as asked");
  co_await t.screenshot("windows");
  t.check(w.other_focused, "the last one opened has the focus");
  // pulled by its title
  t.mouse_move(part(fan::vec2(300, 115)));
  co_await t.frames(2);
  t.key_down(fan::mouse_left);
  co_await t.frames(2);
  t.mouse_move_by(fan::vec2(50, 40));
  co_await t.frames(3);
  t.key_up(fan::mouse_left);
  co_await t.frames(3);
  t.check((w.window_pos - fan::vec2(150, 140)).length() < 2, "moved");
  t.check(w.focused && !w.other_focused, "a click brings it to the front");
  co_await t.screenshot("windows_moved");
  // it covers the other's button now, the button under it is not pressed
  co_await t.click(part(w.other_pos + fan::vec2(50, 55)));
  co_await t.frames(3);
  t.check(w.over_presses == 0, "a covered button is not pressed");
  // its corner
  t.mouse_move(part(w.window_pos + w.window_size - 5));
  co_await t.frames(2);
  t.key_down(fan::mouse_left);
  co_await t.frames(2);
  t.mouse_move_by(fan::vec2(-60, -100));
  co_await t.frames(3);
  t.key_up(fan::mouse_left);
  co_await t.frames(3);
  t.check((w.window_size - fan::vec2(340, 200)).length() < 3, "made smaller by its corner");
  // carried from one window to the other
  t.mouse_move(part(w.window_pos + fan::vec2(50, 145)));
  co_await t.frames(2);
  t.key_down(fan::mouse_left);
  co_await t.frames(2);
  t.mouse_move_by(fan::vec2(100, 100));
  co_await t.frames(3);
  co_await t.screenshot("windows_carrying");
  t.mouse_move(part(w.other_pos + fan::vec2(190, 130)));
  co_await t.frames(3);
  t.key_up(fan::mouse_left);
  co_await t.frames(3);
  t.check(w.dropped >= 0, "dropped");
  // its cross
  co_await t.click(part(w.window_pos + fan::vec2(w.window_size.x - 26, 19)));
  co_await t.frames(3);
  t.check(!w.window_open, "closed");
}

FAN_TEST_CASE("widgets: docked windows") {
  auto& w = widgets;
  w.page = 3;
  co_await t.frames(5);
  t.check(w.shown_a && w.shown_b, "both shown");
  // pulled by the title onto the middle of the other one: both in one place, with tabs
  auto pull = [&](fan::vec2 from, fan::vec2 to) -> fan::event::task_t {
    t.mouse_move(part(from));
    co_await t.frames(3);
    t.key_down(fan::mouse_left);
    co_await t.frames(2);
    t.mouse_move_by(fan::vec2(0, 10));
    co_await t.frames(2);
    t.mouse_move(part(to));
    co_await t.frames(5);
    co_await t.screenshot("dock_pulling");
    t.key_up(fan::mouse_left);
    co_await t.frames(5);
  };
  co_await pull(w.dock_a + fan::vec2(30, 15), w.dock_b + w.size_b / 2);
  co_await t.screenshot("dock_tabs");
  t.check(w.dock_a == w.dock_b && w.size_a == w.size_b && w.shown_a != w.shown_b, "in one place, one is shown");
}

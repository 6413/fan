// How to make a good window with fan's gui: a small task list. Read it from the bottom up, main() is last.
// The rules it follows are in fan_guide.md under "Good gui practices", each is marked here where it is used.
#include <fan/utils/utility.h>

import std;
import fan;

namespace gui = fan::graphics::gui;

// ---- the data. It knows nothing about the gui ----------------------------------------------------------------------

struct task_t {
  int id;                                        // stays the same when the list changes, names may repeat
  std::string name;
  int area = 0;
  int minutes = 30;
  bool done = false;
  std::string notes;
};

constexpr const char* AREAS[] = { "Home", "Work", "Hobby" };

struct tasks_t {
  std::vector<task_t> list;
  int next_id = 1;

  int add(const std::string& name, int area, int minutes, bool done = false) {
    list.push_back({ .id = next_id, .name = name, .area = area, .minutes = minutes, .done = done });
    return next_id++;
  }
  task_t* find(int id) {
    auto it = std::ranges::find(list, id, &task_t::id);
    return it == list.end() ? nullptr : &*it;
  }
  int finished() const { return int(std::ranges::count(list, true, &task_t::done)); }
  int minutes_left() const {
    int sum = 0;
    for (auto& t : list) sum += t.done ? 0 : t.minutes;
    return sum;
  }
};

std::string time_text(int minutes) {
  return minutes < 60 ? std::format("{} min", minutes) : std::format("{} h {:02} min", minutes / 60, minutes % 60);
}

bool contains(const std::string& text, const std::string& part) {
  auto same = [](char a, char b) { return std::tolower((unsigned char)a) == std::tolower((unsigned char)b); };
  return !std::ranges::search(text, part, same).empty();
}

// ---- the window ----------------------------------------------------------------------------------------------------

struct task_window_t {
  tasks_t tasks;
  int selected = 0;                              // a task's id, 0: none
  std::string search;
  std::string new_name;
  int new_area = 0;
  // A dialog has to be opened and drawn in the same window. The buttons that open these are in child windows, so they
  // only leave a wish here
  bool want_new = false, want_delete = false, want_clear = false;

  task_window_t() {
    tasks.add("Water the plants", 0, 10, true);
    tasks.add("Answer the emails", 1, 25);
    tasks.add("Write the monthly report", 1, 120);
    tasks.add("Fix the bicycle", 2, 45);
    selected = 2;
  }

  // numbers in a column are easier to compare when they end at the same place
  static void text_right(const std::string& text) {
    float room = gui::get_content_region_avail().x - gui::calc_text_size(text).x;
    gui::set_cursor_pos_x(gui::get_cursor_pos_x() + std::max(room, 0.f));
    gui::text_disabled(text);
  }

  void header() {
    gui::title("Tasks", 1.5f);
    // the one thing to know at a glance, in words
    gui::text_disabled(tasks.list.empty() ? std::string("Nothing planned")
      : std::format("{} of {} done, {} left", tasks.finished(), tasks.list.size(), time_text(tasks.minutes_left())));
    gui::spacing();
  }

  void search_and_new() {
    // the button is as wide as its words, the search takes what is left
    float button = gui::calc_button_width("New task");
    float room = gui::get_content_region_avail().x - button - gui::get_style().ItemSpacing.x;
    gui::set_next_item_width(std::max(room, gui::get_font_size() * 5.f));
    gui::search_field("##search", &search, "Search");
    gui::same_line();
    // one filled button: what people come here to do. All others are plain
    if (gui::primary_button("New task", fan::vec2(button, 0))) want_new = true;
  }

  void rows() {
    std::vector<task_t*> shown;
    for (auto& t : tasks.list) {
      if (contains(t.name, search)) shown.push_back(&t);
    }
    // an empty list says why it is empty and what to do about it
    if (tasks.list.empty()) {
      if (gui::empty_state(gui::icon_e::edit, "No tasks yet", "Add the first thing you want to get done", "Add a task")) want_new = true;
      return;
    }
    if (shown.empty()) {
      if (gui::empty_state(gui::icon_e::eye, "Nothing found", "No task has these words in its name", "Clear search")) search.clear();
      return;
    }
    const float font = gui::get_font_size();
    if (!gui::begin_table("##rows", 3, gui::table_flags_scroll_y | gui::table_flags_borders_inner_h)) return;
    // the name takes the room that is left. Widths in font sizes: they grow with the text (Ctrl + and -)
    gui::table_setup_column("Task", gui::table_column_flags_width_stretch);
    gui::table_setup_column("Area", gui::table_column_flags_width_fixed, font * 4.f);
    gui::table_setup_column("Time", gui::table_column_flags_width_fixed, font * 7.f);
    for (task_t* t : shown) {
      gui::push_id(t->id);                       // two tasks may have the same name
      gui::table_next_row();
      gui::table_next_column();
      // finished ones step back, they are not hidden
      if (t->done) gui::push_style_color(gui::col_text, gui::screen_color(0x8a8f98));
      // the whole row can be clicked, not only the words
      std::string name = gui::fit_title(t->name, gui::get_content_region_avail().x);
      if (gui::selectable(name, t->id == selected, gui::selectable_flags_span_all_columns)) selected = t->id;
      if (t->done) gui::pop_style_color();
      // cut off names can still be read
      if (name != t->name && gui::is_item_hovered()) gui::set_tooltip(t->name);
      gui::table_next_column();
      gui::text_disabled(AREAS[t->area]);
      gui::table_next_column();
      text_right(t->done ? std::string("done") : time_text(t->minutes));
      gui::pop_id();
    }
    gui::end_table();
  }

  void list_panel(fan::vec2 size) {
    if (gui::begin_child("##list", size)) {
      search_and_new();
      float below = gui::get_frame_height() + gui::get_style().ItemSpacing.y;
      if (gui::begin_child("##scroll", fan::vec2(0, std::max(gui::get_content_region_avail().y - below, gui::get_font_size() * 4.f)))) rows();
      gui::end_child();                          // always, also when begin_child was false
      // what can't be used now stays in its place, dim, and says why. Hiding it would move everything else
      bool nothing = tasks.finished() == 0;
      gui::begin_disabled(nothing);
      if (gui::button("Remove finished")) want_clear = true;
      gui::end_disabled();
      if (nothing && gui::is_item_hovered(gui::hovered_flags_allow_when_disabled)) gui::set_tooltip("No task is finished yet");
      gui::same_line();
      gui::key_caps("Ctrl + N");
      gui::same_line();
      gui::text_disabled("new task");
    }
    gui::end_child();
  }

  void detail_panel(fan::vec2 size) {
    if (gui::begin_child("##details", size, gui::child_flags_borders)) {
      if (task_t* t = tasks.find(selected)) {
        gui::push_id(t->id);                     // a half typed name must not jump to the next task
        // names at the left, what sets them in one column at the right. "##": an id that isn't shown
        gui::settings_heading("Task", true);
        gui::settings_line("Name", [&] { gui::input_text("##name", &t->name); });
        gui::settings_line("Area", [&] { gui::combo("##area", &t->area, AREAS, int(std::size(AREAS))); });
        // the value with its unit: a bare 45 could be anything
        const int least = 5, most = 240;
        gui::settings_line("Time", [&] { gui::slider_scalar("##time", gui::get_imgui_data_type<int>(), &t->minutes, &least, &most, "%d min"); });
        gui::settings_line("Finished", [&] { gui::checkbox("##done", &t->done); });
        gui::settings_heading("Notes");
        gui::input_text_multiline("##notes", &t->notes, fan::vec2(gui::get_content_region_avail().x, gui::get_font_size() * 7.f));
        gui::spacing();
        // plain here: the red one is in the question that follows
        if (gui::button("Delete task")) want_delete = true;
        gui::pop_id();
      }
      else {
        gui::empty_state(gui::icon_e::eye, "No task chosen", "Click one in the list to see it here");
      }
    }
    gui::end_child();
  }

  void dialogs() {
    bool just_opened = std::exchange(want_new, false);
    if (just_opened) {
      new_name.clear();
      gui::open_dialog("new");
    }
    if (gui::begin_dialog("new", gui::icon_e::plus, "New task")) {
      if (just_opened) gui::set_keyboard_focus_here();   // ready to type
      gui::settings_line("Name", [&] { gui::input_text("##name", &new_name); });
      gui::settings_line("Area", [&] { gui::combo("##area", &new_area, AREAS, int(std::size(AREAS))); });
      // the buttons say what they do. Enter and Esc work too
      auto answer = gui::dialog_buttons("Add task", "Cancel", !new_name.empty());
      if (answer == gui::dialog_answer_e::yes) {
        selected = tasks.add(new_name, new_area, 30);
        search.clear();                          // else the new one could be hidden by it
        gui::notify("Task added", gui::notice_e::done);
      }
      if (answer != gui::dialog_answer_e::none) gui::close_current_popup();
      gui::end_dialog();
    }

    // what can't be taken back is asked first, and the question names what will be lost
    if (std::exchange(want_delete, false)) gui::open_dialog("delete");
    task_t* t = tasks.find(selected);
    if (gui::begin_dialog("delete", gui::icon_e::trash, "Delete this task?",
      t ? std::format("\"{}\" and its notes will be gone.", t->name) : std::string(), true)) {
      auto answer = gui::dialog_buttons("Delete", "Keep", t != nullptr, true);
      if (answer == gui::dialog_answer_e::yes) {
        std::erase_if(tasks.list, [&](const task_t& e) { return e.id == selected; });
        selected = 0;
        gui::notify("Task deleted", gui::notice_e::done);
      }
      if (answer != gui::dialog_answer_e::none) gui::close_current_popup();
      gui::end_dialog();
    }

    if (std::exchange(want_clear, false)) gui::open_dialog("clear");
    if (gui::begin_dialog("clear", gui::icon_e::trash, "Remove finished tasks?",
      std::format("Finished tasks that will be gone: {}", tasks.finished()), true)) {
      auto answer = gui::dialog_buttons("Remove", "Keep", true, true);
      if (answer == gui::dialog_answer_e::yes) {
        std::erase_if(tasks.list, [](const task_t& e) { return e.done; });
        gui::notify("Finished tasks removed", gui::notice_e::done);
      }
      if (answer != gui::dialog_answer_e::none) gui::close_current_popup();
      gui::end_dialog();
    }
  }

  void frame() {
    if (!gui::is_any_popup_open() && fan::window::is_key_down(fan::key_left_control) && fan::window::is_key_clicked(fan::key_n)) want_new = true;

    if (auto window = gui::fullscreen_window("##tasks")) {
      header();
      const fan::vec2 room = gui::get_content_region_avail();
      const fan::vec2 gap = fan::vec2(gui::get_style().ItemSpacing.x, gui::get_style().ItemSpacing.y);
      // side by side, or under each other in a narrow window or with large text
      if (room.x > gui::get_font_size() * 46.f) {
        float left = std::round(room.x * 0.5f);
        list_panel(fan::vec2(left, room.y));
        gui::same_line();
        detail_panel(fan::vec2(room.x - left - gap.x, room.y));
      }
      else {
        float top = std::round(room.y * 0.5f);
        list_panel(fan::vec2(room.x, top));
        detail_panel(fan::vec2(room.x, room.y - top - gap.y));
      }
      dialogs();
    }
  }
};

int main() {
  fan::graphics::engine_t engine;                // already has fan's look, no colours or fonts to set
  engine.set_window_name("Tasks");
  task_window_t window;
  engine.loop([&] { window.frame(); });
}

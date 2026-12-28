import std;
import fan;
using namespace fan::graphics;

struct calculator_t {
  void dispatch(char c) {
    if (c >= '0' && c <= '9') { display += c; } 
    else if (c == '.') { on_dot(); }
    else if (fan::is_any_of(c, "+-*/")) { on_op(c); }
    else if (c == '=') { on_equal(); } 
    else if (c == 'C') { on_clear(); }
  }
  void handle_input() {
    if (char c = fan::window::get_char_pressed()) {
      if (state == state_t::result && fan::is_any_of(c, "0123456789.+-*/")) { soft_reset(); }
      dispatch(c);
    }
    if (fan::window::is_key_clicked(fan::key_enter)) { on_equal(); }
    if (fan::window::is_key_clicked(fan::key_backspace)) { on_clear(); }
  }
  void draw() {
    if (auto w = gui::window("Calculator", nullptr, gui::window_flags_always_auto_resize)) {
      gui::text(formula, {.font_size = 28}); gui::text(display.empty() ? "0" : display, {.font_size = 48});
      gui::separator();
      // by the text's height, so it fits with every text size
      fan::vec2 key = gui::get_font_size() * 3.f;
      if (auto cl = gui::button_grid({"7","8","9","/","4","5","6","*","1","2","3","-","C","0",".","+"}, 4, key, 32)) { dispatch((*cl)[0]); }
      if (gui::primary_button("=", {key.x * 4 + gui::get_style().ItemSpacing.x * 3, key.y})) { on_equal(); }
    }
  }
  void soft_reset() { display = formula = ""; state = state_t::entering; }
  void on_dot() { if (!display.contains('.')) { display += display.empty() ? "0." : "."; } }
  void on_op(char o) {
    if (!display.empty()) { pending_lhs = display; formula = display + " " + o; display = ""; }
    else if (!formula.empty()) { formula.back() = o; }
    pending = o; state = state_t::entering;
  }
  void on_equal() {
    if (!pending || display.empty()) { return; }
    auto r = fan::math::compute_from_strings(pending_lhs, pending, display);
    if (!r) { display = "ERR"; formula = ""; pending = 0; state = state_t::result; return; }
    formula += " " + display + " ="; display = fan::format_number(*r); pending = 0; state = state_t::result;
  }
  void on_clear() { display = formula = pending_lhs = ""; pending = 0; state = state_t::entering; }

  enum class state_t { entering, result } state = state_t::entering;
  char pending = 0;
  std::string display, formula, pending_lhs;
  engine_t e{[this]() { handle_input(); draw(); }};
};

int main() {
  calculator_t{};
}
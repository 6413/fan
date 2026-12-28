module;

#if defined (FAN_WINDOW)

#if defined(FAN_GUI)
  #include <fan/imgui/imgui.h>
  #include <fan/imgui/imgui_impl_glfw.h>
  #include <fan/imgui/implot.h>
  #include <fan/imgui/imgui_internal.h>
  #include <fan/imgui/ImGuizmo.h>
  #include <fan/graphics/gui/imgui_themes.h>
  #include <fan/graphics/gui/hangul_common.h>
  #if defined(IMGUI_ENABLE_FREETYPE)
    #include <fan/imgui/misc/freetype/imgui_freetype.h>
  #else
    enum { ImGuiFreeTypeBuilderFlags_LoadColor = 0, ImGuiFreeTypeBuilderFlags_LightHinting = 0, ImGuiFreeTypeBuilderFlags_SubpixelLcd = 0, ImGuiFreeTypeBuilderFlags_SubpixelBgr = 0 };
  #endif
  #if defined(FAN_WASM)
    #include <fan/imgui/imgui_impl_wgpu.h>
  #else
    #include <vulkan/vulkan.h>
    #include <fan/imgui/imgui_impl_vulkan.h>
  #endif
  #ifndef GLFW_INCLUDE_NONE
    #define GLFW_INCLUDE_NONE
  #endif
  #include <GLFW/glfw3.h>
#endif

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
import fan.graphics.gui.types;
import fan.window.input;
#if defined(FAN_TEST)
import fan.test.mode;
#endif

namespace fan::graphics::gui {
  namespace detail {

    struct input_text_callback_user_data_t {
      std::string* str;
      input_text_callback_t chain_callback;
      void* chain_callback_user_data;
    };

    inline int input_text_callback(ImGuiInputTextCallbackData* data) {
      auto* user_data = static_cast<input_text_callback_user_data_t*>(data->UserData);
      if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        std::string* str = user_data->str;
        IM_ASSERT(data->Buf == str->c_str());
        str->resize(data->BufTextLen);
        data->Buf = const_cast<char*>(str->c_str());
      }
      else if (user_data->chain_callback) {
        data->UserData = user_data->chain_callback_user_data;
        return user_data->chain_callback(data);
      }
      return 0;
    }

    inline auto& want_io_ignore_list() {
      static std::unordered_map<std::string_view, bool> list;
      return list;
    }

    inline std::vector<std::string> split_drag_drop_payload(std::string_view payload, char separator) {
      std::vector<std::string> values;
      std::string current;
      for (char c : payload) {
        if (c == separator) {
          if (!current.empty()) {
            values.push_back(std::move(current));
            current.clear();
          }
        }
        else {
          current += c;
        }
      }
      if (!current.empty()) {
        values.push_back(std::move(current));
      }
      return values;
    }

    inline void receive_drag_drop_target_impl(const char* id, std::function<void(std::string)> receive_func) {
      if (ImGui::BeginDragDropTarget()) {
        if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(id)) {
          std::string utf8(static_cast<const char*>(payload->Data), payload->DataSize - 1);
          receive_func(std::move(utf8));
        }
        ImGui::EndDragDropTarget();
      }
    }

    inline bool image_button_img_impl(const char* str_id,
      fan::graphics::image_t img,
      const fan::vec2& size,
      const fan::vec2& uv0,
      const fan::vec2& uv1,
      int frame_padding,
      const fan::color& bg_col,
      const fan::color& tint_col) {
      texture_id_t tex = static_cast<texture_id_t>(fan::graphics::ctx()->image_get_handle(fan::graphics::ctx(), img));
      ImVec4 bg(bg_col.r, bg_col.g, bg_col.b, bg_col.a);
      ImVec4 tint(tint_col.r, tint_col.g, tint_col.b, tint_col.a);
      return ImGui::ImageButton(str_id, tex, ImVec2(size.x, size.y),
        ImVec2(uv0.x, uv0.y), ImVec2(uv1.x, uv1.y),
        bg, tint);
    }

    inline bool image_text_button_impl(fan::graphics::image_t img,
      const char* text,
      const fan::color& color,
      const fan::vec2& size,
      const fan::vec2& uv0,
      const fan::vec2& uv1,
      int frame_padding,
      const fan::color& bg_col,
      const fan::color& tint_col
    ) {
      texture_id_t tex = (texture_id_t)(std::uintptr_t)
        fan::graphics::ctx()->image_get_handle(fan::graphics::ctx(), img);

      char id_buf[64];
      std::snprintf(id_buf, sizeof(id_buf), "imgbtn_%p", reinterpret_cast<void*>(tex));

      ImVec4 bg(bg_col.r, bg_col.g, bg_col.b, bg_col.a);
      ImVec4 tint(tint_col.r, tint_col.g, tint_col.b, tint_col.a);

      bool pressed = ImGui::ImageButton(
        id_buf,
        tex,
        ImVec2(size.x, size.y),
        ImVec2(uv0.x, uv0.y),
        ImVec2(uv1.x, uv1.y),
        bg,
        tint
      );

      if (text && *text) {
        ImGui::SameLine();
        ImVec4 col(color.r, color.g, color.b, color.a);
        ImGui::TextColored(col, "%s", text);
      }

      return pressed;
    }

    bool toggle_button_impl(const char* str, bool* v) {
      ImGui::Text("%s", str);
      ImGui::SameLine();

      ImVec2 p = ImGui::GetCursorScreenPos();
      ImDrawList* draw_list = ImGui::GetWindowDrawList();

      f32_t height = ImGui::GetFrameHeight();
      f32_t width = height * 1.55f;
      f32_t radius = height * 0.50f;

      char id_buf[256];
      std::snprintf(id_buf, sizeof(id_buf), "##%s", str);
      bool changed = ImGui::InvisibleButton(id_buf, ImVec2(width, height));
      if (changed)
        *v = !*v;
      ImU32 col_bg;
      if (ImGui::IsItemHovered())
        col_bg = *v ? IM_COL32(145 + 20, 211, 68 + 20, 255) : IM_COL32(218 - 20, 218 - 20, 218 - 20, 255);
      else
        col_bg = *v ? IM_COL32(145, 211, 68, 255) : IM_COL32(218, 218, 218, 255);

      draw_list->AddRectFilled(p, ImVec2(p.x + width, p.y + height), col_bg, height * 0.5f);
      draw_list->AddCircleFilled(ImVec2(*v ? (p.x + width - radius) : (p.x + radius), p.y + radius), radius - 1.5f, IM_COL32(255, 255, 255, 255));

      return changed;
    }

    #if defined(FAN_AUDIO)
    bool audio_button_impl(const char* label, fan::audio::piece_t piece_hover, fan::audio::piece_t piece_click, const fan::vec2& size) {
      ImGui::PushID(label);
      ImGuiStorage* storage = ImGui::GetStateStorage();
      ImGuiID id = ImGui::GetID("audio_button_prev_hovered");
      bool previously_hovered = storage->GetBool(id);

      bool pressed = ImGui::Button(label, ImVec2(size.x, size.y));
      bool currently_hovered = ImGui::IsItemHovered();

      if (currently_hovered && !previously_hovered) {
        fan::audio::piece_t& piece = fan::audio::is_piece_valid(piece_hover) ? piece_hover : fan::audio::piece_hover;
        fan::audio::play(piece);
      }
      if (pressed) {
        fan::audio::piece_t& piece = fan::audio::is_piece_valid(piece_click) ? piece_click : fan::audio::piece_click;
        fan::audio::play(piece);
      }
      storage->SetBool(id, currently_hovered);

      ImGui::PopID();
      return pressed;
    }
    #endif

    void text_outlined_at_impl(const char* text, const char* text_end, const fan::vec2& screen_pos, const fan::color& color, const fan::color& outline_color) {
      constexpr f32_t outline_thickness = 1.5f;
      constexpr fan::vec2 outline_offsets[] = {
        {0, -outline_thickness},
        {-outline_thickness, 0},
        {outline_thickness, 0},
        {0, outline_thickness}
      };

      ImDrawList* dl = ImGui::GetWindowDrawList();
      ImU32 outline_u32 = ImGui::ColorConvertFloat4ToU32(ImVec4(outline_color.r, outline_color.g, outline_color.b, outline_color.a));
      ImU32 color_u32 = ImGui::ColorConvertFloat4ToU32(ImVec4(color.r, color.g, color.b, color.a));

      for (const auto& off : outline_offsets) {
        dl->AddText(ImVec2(screen_pos.x + off.x, screen_pos.y + off.y), outline_u32, text, text_end);
      }
      dl->AddText(ImVec2(screen_pos.x, screen_pos.y), color_u32, text, text_end);
    }

    void tooltip_impl(const char* text, const char* text_end, bool show) {
      if (!show) return;
      gui::begin_tooltip();
      ImGui::TextUnformatted(text, text_end);
      gui::end_tooltip();
    }

    template <auto EditFunc, typename L, typename T>
    bool color_edit_impl(L label, T* color, gui::color_edit_flags_t flags) {
      bool ret = EditFunc(label, color->data(), (ImGuiColorEditFlags)(flags & ~gui::color_edit_flags_init_once));
      if (flags & gui::color_edit_flags_init_once) {
        ImGuiID id = ImGui::GetID(label);
        if (!ImGui::GetStateStorage()->GetBool(id)) {
          ImGui::GetStateStorage()->SetBool(id, true);
          ret = true;
        }
      }
      return ret;
    }

    template <auto EditFunc, typename T>
    bool color_edit_impl(T* color, gui::color_edit_flags_t flags) {
      push_id(color);
      bool ret = color_edit_impl<EditFunc>("##", color, flags);
      pop_id();
      return ret;
    }

  } // namespace detail

  topmost_window_data_t& topmost_data() {
    static topmost_window_data_t d;
    return d;
  }
  void enforce_topmost() {
    ImGuiContext* g = ImGui::GetCurrentContext();
    if (!g) return;

    auto& data = topmost_data();

    for (const auto& name : data.windows) {
      ImGuiWindow* w = ImGui::FindWindowByName(name.c_str());
      if (!w || !w->WasActive) continue;

      ImGui::BringWindowToDisplayFront(w);
      ImGui::BringWindowToFocusFront(w);
    }

    // an open popup (a prompt, a menu) stays above the topmost windows too, else it ends up behind them
    for (const ImGuiPopupData& popup : g->OpenPopupStack) {
      if (popup.Window && popup.Window->WasActive) {
        ImGui::BringWindowToDisplayFront(popup.Window);
      }
    }
  }

  // the corner radius set_default_style gave windows, -1 while it wasn't used
  static f32_t default_window_rounding = -1.f;

  bool begin(str_view_t window_name, bool* p_open, window_flags_t flags) {
    // bars, overlays and full-window menus have no title bar and reach the edges of the screen: square, unless the
    // program picked a rounding itself
    f32_t& rounding = ImGui::GetStyle().WindowRounding;
    struct restore_t {
      f32_t& value;
      f32_t before;
      ~restore_t() { value = before; }
    } restore{rounding, rounding};
    if ((flags & ImGuiWindowFlags_NoTitleBar) && rounding == default_window_rounding) {
      rounding = 0.f;
    }
    bool is_topmost = flags & window_flags_topmost;
    flags &= ~window_flags_topmost;

    if (is_topmost) {
      topmost_data().register_window(window_name);

      flags |= ImGuiWindowFlags_NoBringToFrontOnFocus;
      flags |= ImGuiWindowFlags_NoFocusOnAppearing;
    }
    else {
      topmost_data().unregister_window(window_name);
    }

    if (flags & window_flags_no_title_bar) {
      ImGuiWindowClass window_class;
      window_class.DockNodeFlagsOverrideSet = ImGuiDockNodeFlags_NoTabBar;
      ImGui::SetNextWindowClass(&window_class);
    }
    if (flags & window_flags_override_input) {
      detail::want_io_ignore_list()[window_name] = true;
    }
    bool result = ImGui::Begin(fan::ct_string(window_name), p_open, flags);
    return result;
  }


  void end() {
    ImGui::End();
  }

  bool begin_child(str_view_t window_name, const fan::vec2& size, child_window_flags_t child_window_flags, window_flags_t window_flags) {
    return ImGui::BeginChild(fan::ct_string(window_name),
      ImVec2(size.x, size.y),
      child_window_flags,
      window_flags);
  }

  void end_child() {
    ImGui::EndChild();
  }

  bool begin_tab_item(str_view_t label, bool* p_open, window_flags_t window_flags) {
    return ImGui::BeginTabItem(label, p_open, window_flags);
  }

  void end_tab_item() {
    ImGui::EndTabItem();
  }

  bool begin_tab_bar(str_view_t tab_bar_name, window_flags_t window_flags) {
    return ImGui::BeginTabBar(fan::ct_string(tab_bar_name), window_flags);
  }

  void end_tab_bar() {
    ImGui::EndTabBar();
  }

  bool begin_main_menu_bar() {
    return ImGui::BeginMainMenuBar();
  }

  void end_main_menu_bar() {
    ImGui::EndMainMenuBar();
  }

  bool begin_menu_bar() {
    return ImGui::BeginMenuBar();
  }

  void end_menu_bar() {
    ImGui::EndMenuBar();
  }

  bool begin_menu(str_view_t label, bool enabled) {
    return ImGui::BeginMenu(label, enabled);
  }

  void end_menu() {
    ImGui::EndMenu();
  }

  void begin_group() {
    ImGui::BeginGroup();
  }

  void end_group() {
    ImGui::EndGroup();
  }

  void table_setup_column(str_view_t label, table_column_flags_t flags, f32_t init_width_or_weight, id_t user_id) {
    ImGui::TableSetupColumn(label, flags, init_width_or_weight, user_id);
  }

  void table_headers_row() {
    ImGui::TableHeadersRow();
  }

  bool table_set_column_index(int column_n) {
    return ImGui::TableSetColumnIndex(column_n);
  }

  f32_t table_get_column_offset(int column_n) {
    int current_col = ImGui::TableGetColumnIndex();
    ImGui::TableSetColumnIndex(column_n);
    f32_t x_pos = ImGui::GetCursorScreenPos().x;
    ImGui::TableSetColumnIndex(current_col);
    return x_pos;
  }

  f32_t table_get_cell_width(f32_t init_width) {
    return init_width + get_style().CellPadding.x * 2.f + get_style().FramePadding.x;
  }

  bool collapsing_header(str_view_t label, bool* p_open, tree_node_flags_t flags) {
    return ImGui::CollapsingHeader(label, p_open, flags);
  }

  void push_clip_rect(const fan::vec2& min, const fan::vec2& max, bool intersect_with_current_clip_rect) {
    ImGui::PushClipRect(ImVec2(min.x, min.y), ImVec2(max.x, max.y), intersect_with_current_clip_rect);
  }

  void pop_clip_rect() {
    ImGui::PopClipRect();
  }

  bool button_behavior(const gui::rect_t& bb, gui::id_t id, bool* out_hovered, bool* out_held, int flags) {
    return ImGui::ButtonBehavior(bb, id, out_hovered, out_held, flags);
  }

  void rect_with_border(
    const fan::vec2& size,
    const fan::color border_color,
    f32_t border_thickness,
    f32_t rounding
  )
  {
    auto dl = get_window_draw_list();
    fan::vec2 p0 = get_cursor_screen_pos();
    fan::vec2 p1(p0.x + size.x, p0.y + size.y);
    dl->AddRectFilled(p0, p1, border_thickness, rounding);
    dl->AddRect(p0, p1, border_color == fan::color(-1.f) ? get_color(col_border) : border_color, rounding, 0, border_thickness);
    dummy(size);
  }


  gui::table_data_t* get_current_table() {
    return ImGui::GetCurrentTable();
  }

  void show_debug_log_window(bool* p_open) {
    ImGui::ShowDebugLogWindow(p_open);
  }

  bool menu_item(str_view_t label, std::string_view shortcut, bool selected, bool enabled) {
    const char* sc = shortcut.empty() ? nullptr : shortcut.data();
    return ImGui::MenuItem(label, sc, selected, enabled);
  }

  bool begin_combo(str_view_t label, std::string_view preview_value, int flags) {
    return ImGui::BeginCombo(label, fan::ct_string(preview_value), flags);
  }

  void end_combo() {
    ImGui::EndCombo();
  }

  window_t::window_t(str_view_t window_name, bool* p_open, window_flags_t window_flags)
    : is_open(begin(window_name, p_open, window_flags)) {}

  window_t::~window_t() {
    end();
  }

  window_t::operator bool() const {
    return is_open;
  }

  child_window_t::child_window_t(str_view_t window_name, const fan::vec2& size, child_window_flags_t window_flags)
    : is_open(begin_child(window_name, size, window_flags)) {}

  child_window_t::~child_window_t() {
    end_child();
  }

  child_window_t::operator bool() const {
    return is_open;
  }

  table_t::table_t(str_view_t str_id, int columns, table_flags_t flags, const fan::vec2& outer_size, f32_t inner_width)
    : is_open(begin_table(str_id, columns, flags, outer_size, inner_width)) {}

  table_t::~table_t() {
    end_table();
  }

  table_t::operator bool() const {
    return is_open;
  }

  void set_item_default_focus() {
    ImGui::SetItemDefaultFocus();
  }

  void same_line(f32_t offset_from_start_x, f32_t spacing_w) {
    ImGui::SameLine(offset_from_start_x, spacing_w);
  }

  void new_line() {
    ImGui::NewLine();
  }

  void align_text_to_frame_padding() {
    ImGui::AlignTextToFramePadding();
  }

  viewport_rect_t get_viewport_rect() {
    viewport_rect_t vr;
    ImGuiViewport* vp = ImGui::GetMainViewport();
    vr.position = fan::vec2(vp->Pos.x, vp->Pos.y);
    vr.size = fan::vec2(vp->Size.x, vp->Size.y);
    return vr;
  }

  viewport_t* get_main_viewport() {
    return ImGui::GetMainViewport();
  }

  
  void set_viewport(fan::graphics::viewport_t viewport) {
    viewport_rect_t main_viewport = get_viewport_rect();
    fan::vec2 wnd_pos = get_window_pos();
    fan::vec2 wnd_size = get_window_size();

    fan::vec2 windowPosRelativeToMainViewport;
    windowPosRelativeToMainViewport.x = wnd_pos.x - main_viewport.position.x;
    windowPosRelativeToMainViewport.y = wnd_pos.y - main_viewport.position.y;

    fan::vec2 viewport_size = fan::vec2(wnd_size.x, wnd_size.y);
    fan::vec2 viewport_pos = windowPosRelativeToMainViewport;

    fan::vec2 window_size = fan::graphics::get_window().get_size();
    fan::graphics::viewport_set(
      viewport,
      viewport_pos,
      viewport_size
    );
  }
  void set_viewport_full(fan::graphics::viewport_t viewport) {
    auto* current = get_current_window();
    viewport_rect_t main_viewport = get_viewport_rect();
    fan::vec2 wnd_pos = main_viewport.position;
    fan::vec2 wnd_size = main_viewport.size;
    if (current->ParentWindow) {
      wnd_pos = get_window_pos();
      wnd_size = get_window_size();
    }

    fan::vec2 windowPosRelativeToMainViewport;
    windowPosRelativeToMainViewport.x = wnd_pos.x - main_viewport.position.x;
    windowPosRelativeToMainViewport.y = wnd_pos.y - main_viewport.position.y;

    fan::vec2 viewport_size = fan::vec2(wnd_size.x, wnd_size.y);
    fan::vec2 viewport_pos = windowPosRelativeToMainViewport;

    fan::vec2 window_size = fan::graphics::get_window().get_size();
    fan::graphics::viewport_set(
      viewport,
      viewport_pos,
      viewport_size
    );
  }

  void set_viewport_impl(const fan::graphics::render_view_t& render_view, f32_t sx, f32_t sy) {
    set_viewport(render_view.viewport);
    auto& cam = fan::graphics::camera_get(render_view.camera);
    if (!cam.original_coordinates[0] && !cam.original_coordinates[1] && !cam.original_coordinates[2] && !cam.original_coordinates[3]) {
      cam.original_coordinates = cam.coordinates.v;
    }
    fan::graphics::camera_set_ortho(
      render_view.camera,
      fan::vec2(cam.original_coordinates.x * sx, cam.original_coordinates.y * sx),
      fan::vec2(cam.original_coordinates.z * sy, cam.original_coordinates.w * sy)
    );
  }

  void set_viewport(const fan::graphics::render_view_t& render_view) {
    fan::vec2 win = get_window_size();
    auto& cam = fan::graphics::camera_get(render_view.camera);
    if (!cam.original_coordinates[0] && !cam.original_coordinates[1] && !cam.original_coordinates[2] && !cam.original_coordinates[3]) {
      cam.original_coordinates = cam.coordinates.v;
    }
    f32_t orig_w = cam.original_coordinates.y - cam.original_coordinates.x;
    f32_t orig_h = cam.original_coordinates.w - cam.original_coordinates.z;
    set_viewport_impl(render_view, win.x / orig_w, win.y / orig_h);
  }

  void set_viewport_fit(const fan::graphics::render_view_t& render_view) {
    fan::vec2 win = get_window_size();
    auto& cam = fan::graphics::camera_get(render_view.camera);
    if (!cam.original_coordinates[0] && !cam.original_coordinates[1] && !cam.original_coordinates[2] && !cam.original_coordinates[3]) {
      cam.original_coordinates = cam.coordinates.v;
    }
    f32_t orig_w = cam.original_coordinates.y - cam.original_coordinates.x;
    f32_t orig_h = cam.original_coordinates.w - cam.original_coordinates.z;
    f32_t scale = std::min(win.x / orig_w, win.y / orig_h);
    set_viewport_impl(render_view, scale, scale);
  }

  f32_t get_frame_height() {
    return ImGui::GetFrameHeight();
  }

  f32_t get_text_line_height_with_spacing() {
    return ImGui::GetTextLineHeightWithSpacing();
  }

  fan::vec2 get_mouse_pos() {
    ImVec2 p = ImGui::GetMousePos();
    return fan::vec2(p.x, p.y);
  }

  bool selectable(str_view_t label, bool selected, selectable_flag_t flags, const fan::vec2& size) {
    return ImGui::Selectable(label, selected, flags, ImVec2(size.x, size.y));
  }

  bool selectable(str_view_t label, bool* p_selected, selectable_flag_t flags, const fan::vec2& size) {
    return ImGui::Selectable(label, p_selected, flags, ImVec2(size.x, size.y));
  }

  bool is_mouse_double_clicked(int button) {
    return ImGui::IsMouseDoubleClicked(button);
  }

  fan::vec2 get_content_region_avail() {
    ImVec2 v = ImGui::GetContentRegionAvail();
    return fan::vec2(v.x, v.y);
  }

  fan::vec2 get_content_region_max() {
    ImVec2 v = ImGui::GetContentRegionMax();
    return fan::vec2(v.x, v.y);
  }

  fan::vec2 get_item_rect_min() {
    ImVec2 v = ImGui::GetItemRectMin();
    return fan::vec2(v.x, v.y);
  }

  fan::vec2 get_item_rect_max() {
    ImVec2 v = ImGui::GetItemRectMax();
    return fan::vec2(v.x, v.y);
  }

  void item_size(const fan::vec2& s) {
    ImGui::ItemSize(ImVec2(s.x, s.y));
  }

  void item_size(const rect_t& bb, f32_t text_baseline_y) {
    ImGui::ItemSize(bb.GetSize(), text_baseline_y);
  }

  void push_item_width(f32_t item_width) {
    ImGui::PushItemWidth(item_width);
  }

  void pop_item_width() {
    ImGui::PopItemWidth();
  }

  void set_cursor_screen_pos(const fan::vec2& pos) {
    ImGui::SetCursorScreenPos(pos);
  }

  void push_id(str_view_t str_id) {
    ImGui::PushID(fan::ct_string(str_id));
  }

  void push_id(int int_id) {
    ImGui::PushID(int_id);
  }

  void push_id(const void* ptr_id) {
    ImGui::PushID(ptr_id);
  }

  void pop_id() {
    ImGui::PopID();
  }

  void set_next_item_width(f32_t width) {
    ImGui::SetNextItemWidth(width);
  }

  void push_text_wrap_pos(f32_t local_pos) {
    ImGui::PushTextWrapPos(local_pos);
  }

  void pop_text_wrap_pos() {
    ImGui::PopTextWrapPos();
  }

  bool is_item_hovered(hovered_flag_t flags) {
    return ImGui::IsItemHovered(flags);
  }

  bool is_any_item_hovered() {
    return ImGui::IsAnyItemHovered();
  }

  bool is_any_item_active() {
    return ImGui::IsAnyItemActive();
  }

  bool is_item_clicked(int mouse_button) {
    return ImGui::IsItemClicked(mouse_button);
  }

  bool is_item_held(int mouse_button) {
    if (ImGui::IsDragDropActive()) {
      return false;
    }
    return ImGui::IsMouseDown(mouse_button) && is_item_hovered(hovered_flags_rect_only);
  }

  void begin_tooltip() {
    ImGui::BeginTooltip();
  }

  void end_tooltip() {
    ImGui::EndTooltip();
  }

  void set_tooltip(std::string_view tooltip) {
    // one long line (the phone upload hint, an update notice) ran off the screen: wrap it before it gets there
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 700.f);
    ImGui::TextUnformatted(tooltip.data(), tooltip.data() + tooltip.size());
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
  }

  void tooltip_on_hover(std::string_view text, const fan::color& color) {
    if (!gui::is_item_hovered()) return;
    gui::begin_tooltip();
    gui::text(color, text);
    gui::end_tooltip();
  }


  bool begin_table(str_view_t str_id, int columns, table_flags_t flags, const fan::vec2& outer_size, f32_t inner_width) {
    return ImGui::BeginTable(fan::ct_string(str_id), columns, flags,
      outer_size, inner_width);
  }

  void end_table() {
    ImGui::EndTable();
  }

  void table_next_row(table_row_flags_t row_flags, f32_t min_row_height) {
    ImGui::TableNextRow(row_flags, min_row_height);
  }

  bool table_next_column() {
    return ImGui::TableNextColumn();
  }

  void columns(int count, const char* id, bool borders) {
    ImGui::Columns(count, id, borders);
  }

  void next_column() {
    ImGui::NextColumn();
  }

  void clear_active_id() {
    ImGui::ClearActiveID();
  }

  void build_fonts() {
    auto& io = get_io();
    io.Fonts->Build();
  }

  void rebuild_fonts() {
    auto& io = get_io();
    io.Fonts->Clear();
    build_fonts();
  }

  void load_fonts(font_t* (&fonts)[std::size(fan::graphics::gui::font_sizes)], std::string_view name, font_config_t* cfg) {
    ImGuiIO& io = ImGui::GetIO();

    font_config_t internal_cfg;
    internal_cfg.FontBuilderFlags |= ImGuiFreeTypeBuilderFlags_LoadColor;
    if (cfg) {
      internal_cfg = *cfg;
    }

    for (std::size_t i = 0; i < std::size(fonts); ++i) {
      fonts[i] = io.Fonts->AddFontFromFileTTF(
        fan::ct_string(name),
        fan::graphics::gui::font_sizes[i] * 2,
        &internal_cfg
      );

      if (fonts[i] == nullptr) {
        fan::throw_error("failed to load font:"_str + std::string(name));
      }
    }
  }

  void load_fonts(font_t* (&fonts)[std::size(fan::graphics::gui::font_sizes)], const char* name, font_config_t* cfg) {
    ImGuiIO& io = ImGui::GetIO();

    font_config_t internal_cfg;
    internal_cfg.FontBuilderFlags |= ImGuiFreeTypeBuilderFlags_LoadColor;
    if (cfg) {
      internal_cfg = *cfg;
    }

    for (std::size_t i = 0; i < std::size(fonts); ++i) {
      fonts[i] = io.Fonts->AddFontFromFileTTF(
        name,
        fan::graphics::gui::font_sizes[i] * 2,
        &internal_cfg
      );

      if (fonts[i] == nullptr) {
        fan::throw_error_impl((std::string("failed to load font:") + name).c_str());
      }
    }
  }

  void push_font(font_t* font) {
    ImGui::PushFont(font);
  }

  void pop_font() {
    ImGui::PopFont();
  }

  void set_font(f32_t size) {
    push_font(get_font(size));
  }

  font_t* get_font() {
    return ImGui::GetFont();
  }

  f32_t get_font_size() {
    return ImGui::GetFontSize();
  }

  f32_t get_text_line_height() {
    return ImGui::GetTextLineHeight();
  }

  void indent(f32_t indent_w) {
    ImGui::Indent(indent_w);
  }

  void unindent(f32_t indent_w) {
    ImGui::Unindent(indent_w);
  }

  fan::vec2 calc_text_size(std::string_view text, const char* text_end, bool hide_text_after_double_hash, f32_t wrap_width) {
    ImVec2 s = ImGui::CalcTextSize(text.data(),
      text_end ? text_end : text.data() + text.size(),
      hide_text_after_double_hash,
      wrap_width);
    return fan::vec2(s.x, s.y);
  }

  fan::vec2 get_text_size(std::string_view text, const char* text_end, bool hide_text_after_double_hash, f32_t wrap_width) {
    return calc_text_size(text, text_end, hide_text_after_double_hash, wrap_width);
  }

  fan::vec2 text_size(std::string_view text, const char* text_end, bool hide_text_after_double_hash, f32_t wrap_width) {
    return calc_text_size(text, text_end, hide_text_after_double_hash, wrap_width);
  }

  fan::vec2 calc_input_size(std::string_view text) {
    return gui::calc_text_size(text.data(), text.data() + text.size()) + gui::get_frame_padding() * 2.f + 2.f;
  }

  void set_cursor_pos_x(f32_t pos) {
    ImGui::SetCursorPosX(pos);
  }

  void set_cursor_pos_y(f32_t pos) {
    ImGui::SetCursorPosY(pos);
  }

  void set_cursor_pos(const fan::vec2& pos) {
    ImGui::SetCursorPos(ImVec2(pos.x, pos.y));
  }

  fan::vec2 get_cursor_pos() {
    ImVec2 p = ImGui::GetCursorPos();
    return fan::vec2(p.x, p.y);
  }

  f32_t get_cursor_pos_x() {
    return ImGui::GetCursorPosX();
  }

  f32_t get_cursor_pos_y() {
    return ImGui::GetCursorPosY();
  }

  fan::vec2 get_cursor_screen_pos() {
    ImVec2 p = ImGui::GetCursorScreenPos();
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 get_cursor_start_pos() {
    ImVec2 p = ImGui::GetCursorStartPos();
    return fan::vec2(p.x, p.y);
  }

  bool is_window_hovered(hovered_flag_t hovered_flags) {
    return ImGui::IsWindowHovered(hovered_flags);
  }

  bool is_window_focused() {
    return ImGui::IsWindowFocused();
  }

  void set_next_window_focus() {
    ImGui::SetNextWindowFocus();
  }

  void set_window_focus(str_view_t name) {
    ImGui::SetWindowFocus(fan::ct_string(name));
  }

  int render_window_flags() {
    return window_flags_no_title_bar | window_flags_no_background | window_flags_override_input;
  }

  fan::vec2 get_window_content_region_min() {
    ImVec2 v = ImGui::GetWindowContentRegionMin();
    return fan::vec2(v.x, v.y);
  }

  fan::vec2 get_window_content_region_max() {
    ImVec2 v = ImGui::GetWindowContentRegionMax();
    return fan::vec2(v.x, v.y);
  }

  f32_t get_column_width(int index) {
    return ImGui::GetColumnWidth(index);
  }

  void set_column_width(int index, f32_t width) {
    ImGui::SetColumnWidth(index, width);
  }

  bool is_item_active() {
    return ImGui::IsItemActive();
  }

  bool is_item_edited() {
    return ImGui::IsItemEdited();
  }

  static bool g_want_io = false;

  bool want_io() {
    if (force_want_io_for_frame()) return true;
    if (g_want_io) return true;

    ImGuiContext* g = ImGui::GetCurrentContext();
    if (!g) return false;

    bool is_hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AnyWindow) || ImGui::IsAnyItemHovered() || ImGui::IsAnyItemActive();
    if (!is_hovered) return false;

    if (g->HoveredWindow) {
      std::string name = g->HoveredWindow->Name;
      if (name.rfind("WindowOverViewport_", 0) == 0 || detail::want_io_ignore_list().count(name)) {
        return false;
      }
    }

    return true;
  }

  bool& force_want_io_for_frame() {
    static bool g_force_io = false;
    return g_force_io;
  }

  void set_want_io(bool flag, bool op_or) {
    if (force_want_io_for_frame()) {
      g_want_io = true;
      return;
    }

    ImGuiContext* g = ImGui::GetCurrentContext();

    if (g->NavWindow) {
      std::string nav_window_name = g->NavWindow->Name;
      if (nav_window_name.rfind("WindowOverViewport_", 0) == 0) {
        g_want_io = false;
        return;
      }
    }

    if (g->NavWindow && detail::want_io_ignore_list().find(g->NavWindow->Name) != detail::want_io_ignore_list().end()) {
      g_want_io = false;
      return;
    }
    if (g->HoveredWindow) {
      std::string nav_window_name = g->HoveredWindow->Name;
      if (nav_window_name.rfind("WindowOverViewport_", 0) == 0) {
        g_want_io = false;
        return;
      }
    }

    if (g->HoveredWindow && detail::want_io_ignore_list().find(g->HoveredWindow->Name) != detail::want_io_ignore_list().end()) {
      g_want_io = false;
      return;
    }
    g_want_io = op_or ? (g_want_io | flag) : flag;
  }

  void set_keyboard_focus_here(int offset) {
    ImGui::SetKeyboardFocusHere(offset);
  }

  fan::vec2 get_mouse_drag_delta(int button, f32_t lock_threshold) {
    ImVec2 d = ImGui::GetMouseDragDelta(button, lock_threshold);
    return fan::vec2(d.x, d.y);
  }

  void reset_mouse_drag_delta(int button) {
    ImGui::ResetMouseDragDelta(button);
  }

  void set_scroll_x(f32_t scroll_x) {
    ImGui::SetScrollX(scroll_x);
  }

  void set_scroll_y(f32_t scroll_y) {
    ImGui::SetScrollY(scroll_y);
  }

  void set_scroll_here_y() {
    ImGui::SetScrollHereY();
  }

  f32_t get_scroll_x() {
    return ImGui::GetScrollX();
  }

  f32_t get_scroll_y() {
    return ImGui::GetScrollY();
  }

  f32_t get_scroll_max_y() {
    return ImGui::GetScrollMaxY();
  }

  void push_style_color(col_t index, const fan::color& col) {
    ImGui::PushStyleColor(index, ImVec4(col.r, col.g, col.b, col.a));
  }

  void pop_style_color(int n) {
    ImGui::PopStyleColor(n);
  }

  void push_style_var(style_var_t index, f32_t val) {
    ImGui::PushStyleVar(index, val);
  }

  void push_style_var(style_var_t index, const fan::vec2& val) {
    ImGui::PushStyleVar(index, ImVec2(val.x, val.y));
  }

  void pop_style_var(int n) {
    ImGui::PopStyleVar(n);
  }

  bool button(str_view_t label, const fan::vec2& size) {
    return ImGui::Button(label, ImVec2(size.x, size.y));
  }

  bool button(str_view_t label, const fan::vec2& size, f32_t font_size, font::type_t font_type) {
    font_scope_t _(font_size, font_type);
    return button(label, size);
  }

  bool button_centered(fan::str_view_t label, const fan::graphics::gui::button_centered_args_t& args) {
    ImVec2 s = args.size.x == 0
      ? ImGui::CalcTextSize(label.data(), label.data() + label.size()) + get_frame_padding() * 2.0f
      : ImVec2(args.size.x, args.size.y);

    ImVec2 pos = ImGui::GetCursorPos();
    if (args.affects_axis.x) pos.x = (ImGui::GetWindowSize().x - s.x) * 0.5f;
    if (args.affects_axis.y) pos.y = ImGui::GetWindowSize().y * 0.5f - s.y * 0.5f;

    ImGui::SetCursorPos(pos + args.offset);
    return ImGui::Button(label.data(), ImVec2(s.x, s.y));
  }

  bool button_fill(str_view_t label) {
    return button(label, {-1.f, 0.f});
  }

  f32_t calc_button_width(str_view_t label) {
    return calc_text_size(label).x + get_style().FramePadding.x * 2;
  }

  bool invisible_button(str_view_t label, const fan::vec2& size) {
    return ImGui::InvisibleButton(label, ImVec2(size.x, size.y));
  }

  bool arrow_button(str_view_t label, dir_t dir) {
    return ImGui::ArrowButton(label, dir);
  }

  void text_disabled(std::string_view text) {
    ImGui::TextDisabled("%.*s", (int)text.size(), text.data());
  }

  void text(std::string_view str, const text_style_t& style) {
    bool use_draw_list = style.pos.x != std::numeric_limits<f32_t>::max() || style.overlay;
    bool is_window_relative = style.window_offset.x != std::numeric_limits<f32_t>::max();

    std::optional<font_scope_t> fs;
    if (style.font_size > 0.f) fs.emplace(style.font_size);

    fan::vec2 text_size = calc_text_size(str);
    fan::vec2 draw_pos;

    if (use_draw_list) {
      draw_pos = style.pos;
      if (style.align == align_e::center) {
        draw_pos -= text_size * 0.5f;
      }
    } else if (is_window_relative) {
      fan::vec2 ws = get_window_size();
      draw_pos = (ws * 0.5f) + (ws * 0.5f * style.window_offset) - (text_size * style.text_offset);
      
      if (style.align == align_e::center) {
        draw_pos.x -= text_size.x * 0.5f; 
      } else if (style.align == align_e::bottom_right) {
        draw_pos -= text_size;
      }

      use_draw_list = true;
    } else {
      draw_pos = style.align == align_e::bottom_right ?
        get_window_size() - text_size - fan::vec2(get_style().WindowPadding) : get_cursor_pos();
      if (style.align == align_e::center) {
        draw_pos.x = (get_window_size().x - text_size.x) * 0.5f;
      }
    }

    draw_pos += style.offset;

    if (style.outlined) {
      detail::text_outlined_at_impl(str.data(), str.data() + str.size(), draw_pos, style.color, style.outline_color);
      if (!use_draw_list) {
        ImGui::SetCursorPos(ImVec2(draw_pos.x, draw_pos.y));
        ImGui::Dummy(ImVec2(text_size.x, text_size.y));
      }
    } else if (use_draw_list) {
      ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(style.color.r, style.color.g, style.color.b, style.color.a));
      ImDrawList* dl = style.overlay
        ? ImGui::GetForegroundDrawList()
        : ImGui::GetWindowDrawList();
      dl->AddText(ImVec2(draw_pos.x, draw_pos.y), col, str.data(), str.data() + str.size());
    } else {
      set_cursor_pos(draw_pos);
      if (style.wrapped) { ImGui::PushTextWrapPos(0.0f); }
      ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(style.color.r, style.color.g, style.color.b, style.color.a));
      ImGui::TextUnformatted(str.data(), str.data() + str.size());
      ImGui::PopStyleColor();
      if (style.wrapped) { ImGui::PopTextWrapPos(); }
    }
  }

  void text_outlined(std::string_view str, text_style_t style) {
    style.outlined = true;
    text(str, style);
  }

  void set_text_outline_shadow(bool shadow) {
    ImGui::SetTextOutlineShadow(shadow);
  }
  void push_text_outline_off() {
    ImGui::PushTextOutlineOff();
  }
  void pop_text_outline_off() {
    ImGui::PopTextOutlineOff();
  }
  void set_text_outline(f32_t thickness, const fan::color& color) {
    ImGui::SetTextOutline(thickness, ImGui::ColorConvertFloat4ToU32(ImVec4(color.r, color.g, color.b, color.a)));
  }

  void text_wrapped(std::string_view str, text_style_t style) {
    style.wrapped = true;
    text(str, style);
  }

  void text_box(std::string_view text,
    const fan::vec2& size,
    const fan::color& text_color,
    const fan::color& bg_color) {
    text_box_at(text, get_cursor_screen_pos(), size, text_color, bg_color);
  }

  void text_box_at(std::string_view text,
    const fan::vec2& pos,
    const fan::vec2& size,
    const fan::color& text_color,
    const fan::color& bg_color) {
    ImVec2 text_size_v = ImGui::CalcTextSize(text.data(), text.data() + text.size());
    ImVec2 padding = ImGui::GetStyle().FramePadding;
    ImVec2 box_size(size.x, size.y);
    if (box_size.x <= 0) {
      box_size.x = text_size_v.x + padding.x * 2;
    }
    if (box_size.y <= 0) {
      box_size.y = text_size_v.y + padding.y * 2;
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    fan::color actual_bg = bg_color;
    if (bg_color.r == 0 && bg_color.g == 0 && bg_color.b == 0 && bg_color.a == 0) {
      ImVec4 def_bg = ImGui::GetStyleColorVec4(ImGuiCol_Button);
      actual_bg = fan::color(def_bg.x, def_bg.y, def_bg.z, def_bg.w);
    }

    ImU32 bg_u32 = ImGui::ColorConvertFloat4ToU32(ImVec4(actual_bg.r, actual_bg.g, actual_bg.b, actual_bg.a));
    ImU32 border_u32 = ImGui::GetColorU32(ImGuiCol_Border);
    f32_t rounding = ImGui::GetStyle().FrameRounding;

    ImVec2 p0(pos.x, pos.y);
    ImVec2 p1(pos.x + box_size.x, pos.y + box_size.y);
    dl->AddRectFilled(p0, p1, bg_u32, rounding);
    dl->AddRect(p0, p1, border_u32, rounding);

    ImVec2 text_pos(
      pos.x + (box_size.x - text_size_v.x) * 0.5f,
      pos.y + (box_size.y - text_size_v.y) * 0.5f
    );

    ImU32 text_u32 = ImGui::ColorConvertFloat4ToU32(ImVec4(text_color.r, text_color.g, text_color.b, text_color.a));
    dl->AddText(text_pos, text_u32, text.data(), text.data() + text.size());
    ImGui::Dummy(box_size);
  }

  f32_t calc_item_width() {
    return ImGui::CalcItemWidth();
  }

  f32_t get_item_width() {
    return calc_item_width();
  }

  bool input_text(
    str_view_t label,
    std::string* buf,
    input_text_flags_t flags,
    input_text_callback_t callback,
    void* user_data) {
    IM_ASSERT((flags & ImGuiInputTextFlags_CallbackResize) == 0);
    flags |= ImGuiInputTextFlags_CallbackResize;
    detail::input_text_callback_user_data_t cb_user_data;
    cb_user_data.str = buf;
    cb_user_data.chain_callback = callback;
    cb_user_data.chain_callback_user_data = user_data;
    return ImGui::InputText(label,
        (char*)buf->c_str(),
        buf->capacity() + 1,
        flags,
        detail::input_text_callback,
        &cb_user_data);
}
  bool input_text(
    std::string* buf,
    input_text_flags_t flags,
    input_text_callback_t callback,
    void* user_data)
  {
    return input_text("##", buf, flags, callback, user_data);
  }

  bool input_text_multiline(str_view_t label, std::string* buf, const fan::vec2& size, input_text_flags_t flags, input_text_callback_t callback, void* user_data) {
    IM_ASSERT((flags & ImGuiInputTextFlags_CallbackResize) == 0);
    flags |= ImGuiInputTextFlags_CallbackResize;
    detail::input_text_callback_user_data_t cb_user_data;
    cb_user_data.str = buf;
    cb_user_data.chain_callback = callback;
    cb_user_data.chain_callback_user_data = user_data;
    return ImGui::InputTextMultiline(label,
      buf->data(),
      buf->capacity() + 1,
      size,
      flags,
      detail::input_text_callback,
      &cb_user_data);
  }

  bool input_float(str_view_t label, f32_t* v, f32_t step, f32_t step_fast, const char* format, input_text_flags_t flags) {
    return ImGui::InputFloat(label, v, step, step_fast, format, flags);
  }

  bool input_float(str_view_t label, fan::vec2* v, const char* format, input_text_flags_t flags) {
    return ImGui::InputFloat2(label, v->data(), format, flags);
  }

  bool input_float(str_view_t label, fan::vec3* v, const char* format, input_text_flags_t flags) {
    return ImGui::InputFloat3(label, v->data(), format, flags);
  }

  bool input_float(str_view_t label, fan::vec4* v, const char* format, input_text_flags_t flags) {
    return ImGui::InputFloat4(label, v->data(), format, flags);
  }

  bool input_int(str_view_t label, int* v, int step, int step_fast, input_text_flags_t flags) {
    return ImGui::InputInt(label, v, step, step_fast, flags);
  }

  bool input_int(str_view_t label, fan::vec2i* v, input_text_flags_t flags) {
    return ImGui::InputInt2(label, v->data(), flags);
  }

  bool input_int(str_view_t label, fan::vec3i* v, input_text_flags_t flags) {
    return ImGui::InputInt3(label, v->data(), flags);
  }

  bool input_int(str_view_t label, fan::vec4i* v, input_text_flags_t flags) {
    return ImGui::InputInt4(label, v->data(), flags);
  }

  bool color_edit3(str_view_t label, fan::color* color, gui::color_edit_flags_t flags) { return detail::color_edit_impl<ImGui::ColorEdit3>(label, color, flags); }
  bool color_edit3(str_view_t label, fan::vec3* color, gui::color_edit_flags_t flags)  { return detail::color_edit_impl<ImGui::ColorEdit3>(label, color, flags); }
  bool color_edit3(fan::color* color, gui::color_edit_flags_t flags)                    { return detail::color_edit_impl<ImGui::ColorEdit3>(color, flags); }
  bool color_edit3(fan::vec3* color, gui::color_edit_flags_t flags)                    { return detail::color_edit_impl<ImGui::ColorEdit3>(color, flags); }

  bool color_edit4(str_view_t label, fan::color* color, gui::color_edit_flags_t flags) { return detail::color_edit_impl<ImGui::ColorEdit4>(label, color, flags); }
  bool color_edit4(fan::color* color, gui::color_edit_flags_t flags)                   { return detail::color_edit_impl<ImGui::ColorEdit4>(color, flags); }

  fan::vec2 get_window_pos() {
    ImVec2 p = ImGui::GetWindowPos();
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 get_window_size() {
    ImVec2 s = ImGui::GetWindowSize();
    return fan::vec2(s.x, s.y);
  }

  void set_next_window_pos(const fan::vec2& position, cond_t cond, const fan::vec2& pivot) {
    ImGui::SetNextWindowPos(ImVec2(position.x, position.y), cond, pivot);
  }

  void set_next_window_scroll(fan::vec2 scroll) {
    ImGui::SetNextWindowScroll(ImVec2(scroll.x, scroll.y));
  }
  void set_next_window_size(const fan::vec2& size, cond_t cond) {
    ImGui::SetNextWindowSize(ImVec2(size.x, size.y), cond);
  }

  void set_next_window_bg_alpha(f32_t a) {
    ImGui::SetNextWindowBgAlpha(a);
  }

  void set_window_font_scale(f32_t scale) {
    ImGui::SetWindowFontScale(scale);
  }

  bool is_mouse_dragging(int button, f32_t threshold) {
    return ImGui::IsMouseDragging(button, threshold);
  }

  bool is_item_deactivated_after_edit() {
    return ImGui::IsItemDeactivatedAfterEdit();
  }

  void set_mouse_cursor(cursor_t type) {
    ImGui::SetMouseCursor(type);
  }

  style_t& get_style() {
    return ImGui::GetStyle();
  }

  fan::vec2 get_frame_padding() {
    return get_style().FramePadding;
  }

  fan::color get_color(col_t idx) {
    ImVec4 c = ImGui::GetStyle().Colors[idx];
    return fan::color(c.x, c.y, c.z, c.w);
  }

  std::uint32_t get_color_u32(col_t idx) {
    return ImGui::GetColorU32(idx);
  }

  void separator() {
    ImGui::Separator();
  }

  void spacing() {
    ImGui::Spacing();
  }

  io_t& get_io() {
    return ImGui::GetIO();
  }

  bool tree_node_ex(str_view_t label, tree_node_flags_t flags) {
    return ImGui::TreeNodeEx(label, flags);
  }

  void tree_pop() {
    ImGui::TreePop();
  }

  bool tree_node(str_view_t label) {
    return ImGui::TreeNode(label);
  }

  bool is_item_toggled_open() {
    return ImGui::IsItemToggledOpen();
  }

  void dummy(const fan::vec2& size) {
    ImGui::Dummy(ImVec2(size.x, size.y));
  }

  void fill_width() { set_next_item_width(-1); }
  void fill_width_except(str_view_t next_label) {
    auto& style = get_style();
    float bw = calc_text_size(next_label).x + style.FramePadding.x * 2;
    float avail = get_content_region_avail().x;
    set_next_item_width(avail - bw - style.ItemSpacing.x);
  }
  f32_t fill_width_between(f32_t left_w, f32_t right_w) {
    auto& s = get_style();
    return get_content_region_avail().x - left_w - right_w - s.ItemSpacing.x * 2;
  }
  f32_t calc_item_spacing_x() { return get_style().ItemSpacing.x; }
  void spacing(f32_t px) { dummy({0, px}); }

  draw_list_t* get_window_draw_list() {
    return ImGui::GetWindowDrawList();
  }

  draw_list_t* get_foreground_draw_list() {
    return ImGui::GetForegroundDrawList();
  }

  draw_list_t* get_background_draw_list() {
    return ImGui::GetBackgroundDrawList();
  }

  window_data_t* get_current_window() {
    return ImGui::GetCurrentWindow();
  }

  window_data_t* find_window(const fan::str_view_t name) {
    return ImGui::FindWindowByName(name);
  }

  bool combo(str_view_t label, int* current_item, const char* const items[], int items_count, int popup_max_height_in_items) {
    return ImGui::Combo(label, current_item, items, items_count, popup_max_height_in_items);
  }

  bool combo(str_view_t label, int* current_item, const char* items_separated_by_zeros, int popup_max_height_in_items) {
    return ImGui::Combo(label, current_item, items_separated_by_zeros, popup_max_height_in_items);
  }

  bool combo(str_view_t label, int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data, int items_count, int popup_max_height_in_items) {
    return ImGui::Combo(label, current_item, getter, user_data, items_count, popup_max_height_in_items);
  }

  // checkboxes drawn as on/off switches (set_switch_checkboxes)
  static bool switch_checkboxes = false;
  void set_switch_checkboxes(bool switches) { switch_checkboxes = switches; }
  static ImVec4 switch_color(0.f, 0.f, 0.f, 0.f);
  void set_switch_color(const fan::color& color) { switch_color = ImVec4(color.r, color.g, color.b, color.a); }
  void set_soft_widgets(bool soft) { ImGui::SetSoftWidgets(soft); }
  int get_frame_count() { return ImGui::GetFrameCount(); }
  bool get_soft_widgets() { return ImGui::GetSoftWidgets(); }
  void fade_in_window(bool with_background) { ImGui::FadeInWindow(with_background); }
  void set_animation_speed(f32_t times) { ImGui::SetAnimationSpeed(times); }
  f32_t get_animation_speed() { return ImGui::GetAnimationSpeed(); }
  ImGuiID tab_line_id() {
    auto* bar = ImGui::GetCurrentContext()->CurrentTabBar;
    return bar ? bar->ID ^ 0x7ab11e5u : ImGui::GetID("##tab_line");
  }

  static bool scaling_style = false;
  // the text size the spacing in the style is made for now
  static f32_t style_made_for = 1.f;
  void set_scaling_style(bool scaling) {
    scaling_style = scaling;
    style_made_for = get_font_scale();
  }
  bool get_scaling_style() { return scaling_style; }

  // between frames, when nothing is pushed: a program's own changes to the style are kept and scaled too
  static void scale_style_with_font() {
    f32_t scale = get_font_scale();
    if (!scaling_style || scale == style_made_for) {
      return;
    }
    f32_t times = scale / style_made_for;
    style_made_for = scale;
    auto& s = ImGui::GetStyle();
    bool same_rounding = s.WindowRounding == default_window_rounding;
    f32_t* values[] = {
      &s.WindowPadding.x, &s.WindowPadding.y, &s.FramePadding.x, &s.FramePadding.y, &s.ItemSpacing.x, &s.ItemSpacing.y,
      &s.ItemInnerSpacing.x, &s.ItemInnerSpacing.y, &s.CellPadding.x, &s.CellPadding.y,
      &s.IndentSpacing, &s.ScrollbarSize, &s.GrabMinSize, &s.WindowRounding, &s.ChildRounding, &s.PopupRounding,
      &s.FrameRounding, &s.GrabRounding, &s.TabRounding, &s.ScrollbarRounding
    };
    // whole pixels: with a fraction the title bar and the window under it left a gap between them. The exact value is
    // kept, else going up and down again and again would drift
    static f32_t exact[std::size(values)], shown[std::size(values)];
    for (std::size_t i = 0; i < std::size(values); ++i) {
      if (*values[i] != shown[i]) {
        exact[i] = *values[i];
      }
      exact[i] *= times;
      *values[i] = shown[i] = std::round(exact[i]);
    }
    if (same_rounding) {
      default_window_rounding = s.WindowRounding;
    }
    ImPlot::GetStyle().LineWeight *= times;
  }

  void set_default_style() {
    // numbers as they look on screen, taken into the linear space the gui is drawn in
    auto linear = [](f32_t v) { return std::pow(v, 2.2f); };
    auto shade = [&](f32_t v, f32_t a = 1.f) { return ImVec4(linear(v), linear(v), linear(v), a); };
    auto white = [](f32_t a) { return ImVec4(1.f, 1.f, 1.f, a); };
    auto rgb = [&](f32_t r, f32_t g, f32_t b, f32_t a = 1.f) { return ImVec4(linear(r), linear(g), linear(b), a); };
    const ImVec4 accent = rgb(0.36f, 0.62f, 1.f);

    auto& s = ImGui::GetStyle();
    s.Alpha = 1.f;
    s.DisabledAlpha = 0.5f;
    s.WindowPadding = ImVec2(16.f, 14.f);
    s.WindowBorderSize = 1.f;
    s.WindowMinSize = ImVec2(32.f, 32.f);
    s.WindowTitleAlign = ImVec2(0.f, 0.5f);
    s.WindowMenuButtonPosition = ImGuiDir_Right;
    s.ChildBorderSize = 1.f;
    s.PopupBorderSize = 1.f;
    s.FrameBorderSize = 1.f;
    s.FramePadding = ImVec2(14.f, 7.f);
    s.ItemSpacing = ImVec2(8.f, 8.f);
    s.ItemInnerSpacing = ImVec2(8.f, 8.f);
    s.CellPadding = ImVec2(8.f, 6.f);
    s.IndentSpacing = 18.f;
    s.ScrollbarSize = 12.f;
    s.GrabMinSize = 18.f;
    s.TabBorderSize = 0.f;
    s.ColorButtonPosition = ImGuiDir_Right;
    s.ButtonTextAlign = ImVec2(0.5f, 0.5f);
    s.SelectableTextAlign = ImVec2(0.f, 0.f);
    s.AntiAliasedLinesUseTex = false;   // the textured way looks jagged
    s.WindowRounding = default_window_rounding = 12.f;
    s.ChildRounding = 10.f;
    s.PopupRounding = 12.f;
    s.FrameRounding = 9.f;
    s.GrabRounding = 9.f;
    s.TabRounding = 8.f;
    s.ScrollbarRounding = 9.f;
    if (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
      s.WindowRounding = default_window_rounding = 0.f;
    }

    auto& c = s.Colors;
    c[ImGuiCol_Text] = shade(0.93f);
    c[ImGuiCol_TextDisabled] = shade(0.64f);
    c[ImGuiCol_TextLink] = accent;
    c[ImGuiCol_TextSelectedBg] = ImVec4(accent.x, accent.y, accent.z, 0.35f);
    c[ImGuiCol_WindowBg] = shade(0.115f);
    c[ImGuiCol_ChildBg] = ImVec4(0.f, 0.f, 0.f, 0.f);
    c[ImGuiCol_PopupBg] = shade(0.14f, 0.99f);
    c[ImGuiCol_Border] = white(0.05f);
    c[ImGuiCol_BorderShadow] = ImVec4(0.f, 0.f, 0.f, 0.f);
    c[ImGuiCol_FrameBg] = shade(0.19f);
    c[ImGuiCol_FrameBgHovered] = shade(0.24f);
    c[ImGuiCol_FrameBgActive] = shade(0.27f);
    c[ImGuiCol_TitleBg] = shade(0.115f);
    c[ImGuiCol_TitleBgActive] = shade(0.15f);
    c[ImGuiCol_TitleBgCollapsed] = shade(0.115f);
    c[ImGuiCol_MenuBarBg] = shade(0.13f);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0.f, 0.f, 0.f, 0.f);
    c[ImGuiCol_ScrollbarGrab] = shade(0.32f);
    c[ImGuiCol_ScrollbarGrabHovered] = shade(0.42f);
    c[ImGuiCol_ScrollbarGrabActive] = shade(0.52f);
    c[ImGuiCol_CheckMark] = accent;
    c[ImGuiCol_SliderGrab] = shade(0.85f);
    c[ImGuiCol_SliderGrabActive] = accent;
    c[ImGuiCol_Button] = shade(0.23f);
    c[ImGuiCol_ButtonHovered] = shade(0.31f);
    c[ImGuiCol_ButtonActive] = shade(0.39f);
    c[ImGuiCol_Header] = shade(0.24f);
    c[ImGuiCol_HeaderHovered] = shade(0.29f);
    c[ImGuiCol_HeaderActive] = shade(0.36f);
    c[ImGuiCol_Separator] = white(0.05f);
    c[ImGuiCol_SeparatorHovered] = shade(0.5f);
    c[ImGuiCol_SeparatorActive] = accent;
    c[ImGuiCol_ResizeGrip] = ImVec4(0.f, 0.f, 0.f, 0.f);
    c[ImGuiCol_ResizeGripHovered] = shade(0.4f);
    c[ImGuiCol_ResizeGripActive] = accent;
    c[ImGuiCol_Tab] = shade(0.13f);
    c[ImGuiCol_TabHovered] = shade(0.27f);
    c[ImGuiCol_TabSelected] = shade(0.23f);
    c[ImGuiCol_TabSelectedOverline] = accent;
    c[ImGuiCol_TabDimmed] = shade(0.12f);
    c[ImGuiCol_TabDimmedSelected] = shade(0.18f);
    c[ImGuiCol_TabDimmedSelectedOverline] = shade(0.4f);
    c[ImGuiCol_DockingPreview] = ImVec4(accent.x, accent.y, accent.z, 0.5f);
    c[ImGuiCol_PlotLines] = accent;
    c[ImGuiCol_PlotLinesHovered] = shade(1.f);
    c[ImGuiCol_PlotHistogram] = accent;
    c[ImGuiCol_PlotHistogramHovered] = shade(1.f);
    c[ImGuiCol_TableHeaderBg] = shade(0.17f);
    c[ImGuiCol_TableBorderStrong] = white(0.06f);
    c[ImGuiCol_TableBorderLight] = white(0.03f);
    c[ImGuiCol_TableRowBg] = ImVec4(0.f, 0.f, 0.f, 0.f);
    c[ImGuiCol_TableRowBgAlt] = white(0.01f);
    c[ImGuiCol_DragDropTarget] = accent;
    c[ImGuiCol_NavCursor] = accent;
    c[ImGuiCol_NavWindowingHighlight] = white(0.7f);
    c[ImGuiCol_NavWindowingDimBg] = ImVec4(0.f, 0.f, 0.f, 0.4f);
    c[ImGuiCol_ModalWindowDimBg] = ImVec4(0.f, 0.f, 0.f, 0.55f);

    // the numbers above are for a text size of 1, the first frame scales them
    scaling_style = true;
    style_made_for = 1.f;
    set_soft_widgets(true);
    set_switch_checkboxes(true);
    switch_color = accent;
    set_slider_value_beside(true);

    // graphs: no boxes in boxes, a quiet grid, lines thick enough to see
    auto& p = ImPlot::GetStyle();
    p.LineWeight = 2.f;
    p.PlotBorderSize = 0.f;
    p.MinorAlpha = 0.3f;
    p.PlotPadding = ImVec2(6.f, 6.f);
    p.Colors[ImPlotCol_FrameBg] = ImVec4(0.f, 0.f, 0.f, 0.f);
    p.Colors[ImPlotCol_PlotBg] = shade(0.085f);
    p.Colors[ImPlotCol_LegendBg] = shade(0.15f, 0.85f);
    p.Colors[ImPlotCol_LegendBorder] = ImVec4(0.f, 0.f, 0.f, 0.f);
    p.Colors[ImPlotCol_AxisText] = shade(0.68f);
    p.Colors[ImPlotCol_AxisGrid] = white(0.06f);
    ImPlotColormap map = ImPlot::GetColormapIndex("fan");
    if (map == -1) {
      const ImVec4 lines[] = {
        accent, rgb(1.f, 0.62f, 0.28f), rgb(0.35f, 0.82f, 0.53f), rgb(0.95f, 0.42f, 0.48f),
        rgb(0.72f, 0.54f, 1.f), rgb(0.95f, 0.82f, 0.36f), rgb(0.33f, 0.82f, 0.86f), rgb(0.95f, 0.55f, 0.8f)
      };
      map = ImPlot::AddColormap("fan", lines, (int)std::size(lines));
    }
    p.Colormap = map;
  }

  bool checkbox(str_view_t label, bool* v) {
    if (!switch_checkboxes) {
      return ImGui::Checkbox(label, v);
    }
    // a pill with a round knob, the label after it: the Lantern launcher's switches. Same id and the same answers
    // as ImGui's checkbox (clicked, edited)
    const char* label_c = label;
    const char* label_end = ImGui::FindRenderedTextEnd(label_c);
    const ImGuiStyle& style = ImGui::GetStyle();
    f32_t h = ImGui::GetFrameHeight();
    f32_t track_h = h * 0.72f, track_w = track_h * 1.8f;
    f32_t label_w = label_end != label_c ? style.ItemInnerSpacing.x + ImGui::CalcTextSize(label_c, label_end).x : 0.f;
    ImVec2 at = ImGui::GetCursorScreenPos();
    bool pressed = ImGui::InvisibleButton(label_c, ImVec2(track_w + label_w, h));
    if (pressed) {
      *v = !*v;
      ImGui::MarkItemEdited(ImGui::GetItemID());
    }
    bool hot = ImGui::IsItemHovered() || ImGui::IsItemActive();
    auto* list = ImGui::GetWindowDrawList();
    ImVec2 t0(at.x, at.y + (h - track_h) * 0.5f), t1(at.x + track_w, t0.y + track_h);
    // the knob slides and the colour fades over a moment instead of jumping
    f32_t k = ImGui::SoftAnimate(ImGui::GetItemID(), *v ? 1.f : 0.f, 16.f);
    ImVec4 off_c = ImGui::GetStyleColorVec4(hot ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg);
    // on: a light grey made from the text colour, quiet in a grey theme but clearly lit next to the dark track of an
    // off switch, whose knob is dimmer too
    ImVec4 on_c = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    on_c.w *= 0.62f;
    if (switch_color.w > 0.f) {
      on_c = switch_color;
    }
    list->AddRectFilled(t0, t1, ImGui::GetColorU32(ImLerp(off_c, on_c, k)), track_h * 0.5f);
    f32_t r = track_h * 0.5f - 2.f;
    ImVec2 knob(t0.x + track_h * 0.5f + (track_w - track_h) * k, (t0.y + t1.y) * 0.5f);
    ImU32 knob_col = ImGui::GetColorU32(ImLerp(ImVec4(0.45f, 0.45f, 0.47f, 1.f), ImVec4(1.f, 1.f, 1.f, 1.f), k));
    list->AddCircleFilled(knob, r, knob_col, 20);
    if (label_end != label_c) {
      list->AddText(ImVec2(t1.x + style.ItemInnerSpacing.x, at.y + (h - ImGui::GetFontSize()) * 0.5f), ImGui::GetColorU32(ImGuiCol_Text), label_c, label_end);
    }
    return pressed;
  }

  bool checkbox(bool* v) {
    push_id(v);
    bool ret = checkbox("##", v);
    pop_id();
    return ret;
  }

  bool list_box(str_view_t label, int* current_item, bool (*old_callback)(void* user_data, int idx, const char** out_text), void* user_data, int items_count, int height_in_items) {
    return ImGui::ListBox(label, current_item, old_callback, user_data, items_count, height_in_items);
  }

  bool list_box(str_view_t label, int* current_item, const char* const items[], int items_count, int height_in_items) {
    return ImGui::ListBox(label, current_item, items, items_count, height_in_items);
  }

  bool list_box(str_view_t label, int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data, int items_count, int height_in_items) {
    return ImGui::ListBox(label, current_item, getter, user_data, items_count, height_in_items);
  }

  bool toggle_button(str_view_t str, bool* v) {
    return detail::toggle_button_impl(fan::ct_string(str), v);
  }

  fan::vec2 get_position_bottom_corner(std::string_view text, std::uint32_t reverse_yoffset) {
    fan::vec2 text_size_v = calc_text_size(text);
    fan::vec2 window_pos = get_window_pos();
    fan::vec2 window_size = get_window_size();
    fan::vec2 pos;
    pos.x = window_pos.x + window_size.x - text_size_v.x - get_style().WindowPadding.x;
    pos.y = window_pos.y + window_size.y - text_size_v.y - get_style().WindowPadding.y - reverse_yoffset;
    return pos;
  }

  void send_drag_drop_item(str_view_t id, const std::wstring& path, str_view_t popup) {
    if (ImGui::BeginDragDropSource()) {
      std::string utf8 = fan::wstring_to_utf8(path);
      ImGui::SetDragDropPayload(fan::ct_string(id), utf8.c_str(), utf8.size() + 1);
      if (!popup.empty()) {
        ImGui::TextUnformatted(popup.data(), popup.data() + popup.size());
      }
      ImGui::EndDragDropSource();
    }
  }

  void receive_drag_drop_target(str_view_t id, std::function<void(std::string)> receive_func) {
    detail::receive_drag_drop_target_impl(fan::ct_string(id), std::move(receive_func));
  }

  void receive_drag_drop_target(str_view_t id, std::function<void(const std::vector<std::string>&)> receive_func, char separator) {
    detail::receive_drag_drop_target_impl(fan::ct_string(id), [receive_func = std::move(receive_func), separator](std::string payload) {
      auto values = detail::split_drag_drop_payload(payload, separator);
      receive_func(values);
    });
  }

  // the value beside the slider instead of on it (set_slider_value_beside)
  static bool slider_value_beside = false;
  void set_slider_value_beside(bool beside) { slider_value_beside = beside; }
  bool get_slider_value_beside() { return slider_value_beside; }

  // the default format shows two decimals; the value itself keeps its precision (not rounded to what is shown)
  static slider_flags_t default_format_flags(const char* format, slider_flags_t flags) {
    if (format && std::strcmp(format, "%.2f") == 0) {
      flags |= ImGuiSliderFlags_NoRoundToFormat;
    }
    return flags;
  }

  static std::span<const f32_t> next_slider_stops;
  void set_next_slider_stops(std::span<const f32_t> stops) {
    next_slider_stops = stops;
    ImGui::SetNextSliderStops(stops.data(), (int)stops.size());
  }

  // a small mark for each value the mouse stops at, from x0 (lo) to x1 (hi)
  static void draw_slider_stops(std::span<const f32_t> stops, double lo, double hi, f32_t x0, f32_t x1, f32_t top, f32_t bottom) {
    f32_t half = std::max(1.f, std::round(ImGui::GetFontSize() / 16.f)) * 0.5f;
    for (f32_t stop : stops) {
      if (hi > lo && stop >= lo && stop <= hi) {
        f32_t x = x0 + (x1 - x0) * (f32_t)((stop - lo) / (hi - lo));
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(x - half, top), ImVec2(x + half, bottom), ImGui::GetColorU32(ImGuiCol_Text, 0.45f));
      }
    }
  }

  bool slider_scalar(str_view_t label, data_type_t data_type, void* p_data, const void* p_min, const void* p_max, const char* format, slider_flags_t flags) {
    flags = default_format_flags(format, flags);
    auto stops = std::exchange(next_slider_stops, {});
    const char* label_c = label;
    if (!slider_value_beside || !p_min || !p_max) {
      f32_t width = ImGui::CalcItemWidth();
      bool changed = ImGui::SliderScalar(label, data_type, p_data, p_min, p_max, format, flags);
      bool whole = data_type == ImGuiDataType_S32;
      if (!stops.empty() && (whole || data_type == ImGuiDataType_Float) && ImGui::IsItemVisible() && !ImGui::TempInputIsActive(ImGui::GetItemID())) {
        double lo = whole ? *(const ImS32*)p_min : *(const float*)p_min, hi = whole ? *(const ImS32*)p_max : *(const float*)p_max;
        // where the middle of ImGui's handle goes
        f32_t room = width - 4.f, handle = ImGui::GetStyle().GrabMinSize;
        if (whole) {
          handle = std::max(handle, room / (f32_t)(hi - lo + 1));
        }
        f32_t edge = 2.f + std::min(handle, room) * 0.5f, left = ImGui::GetItemRectMin().x, bottom = ImGui::GetItemRectMin().y + ImGui::GetFrameHeight();
        draw_slider_stops(stops, lo, hi, left + edge, left + width - edge, bottom - std::max(3.f, ImGui::GetFrameHeight() * 0.16f), bottom - 1.f);
      }
      return changed;
    }
    // typing a value (Ctrl+click): the ordinary field, so what is typed shows
    if (ImGui::TempInputIsActive(ImGui::GetCurrentWindow()->GetID(label_c))) {
      return ImGui::SliderScalar(label, data_type, p_data, p_min, p_max, format, flags);
    }
    if (!format) {
      format = ImGui::DataTypeGetInfo(data_type)->PrintFmt;
    }
    const char* label_end = ImGui::FindRenderedTextEnd(label_c);
    bool has_label = label_end != label_c;
    // the value's column as wide as the widest value it can show, so the slider does not jump while dragging
    char buf[64];
    auto width_of = [&](const void* value) {
      ImGui::DataTypeFormatString(buf, IM_ARRAYSIZE(buf), data_type, value, format);
      return ImGui::CalcTextSize(buf).x;
    };
    f32_t value_width = std::max(width_of(p_min), width_of(p_max));
    const ImGuiStyle& style = ImGui::GetStyle();
    f32_t spacing = style.ItemInnerSpacing.x * 2.f;
    f32_t width = ImGui::CalcItemWidth();
    f32_t frame_width = std::max(width - value_width - spacing, width * 0.4f);
    if (scaling_style) {
      // a narrow item with large text left no track to drag along
      frame_width = std::max(frame_width, ImGui::GetFontSize() * 6.f);
    }
    ImGui::SetNextItemWidth(frame_width);
    // Lantern's look: no box, a thin rounded track filled up to a round handle, the value beside it and then the
    // label. ImGui's slider still does the work (dragging, keys, Ctrl+click), drawn see-through under ours
    ImU32 fill = ImGui::GetColorU32(ImGuiCol_SliderGrabActive);
    ImU32 track = ImGui::GetColorU32(ImGuiCol_FrameBg);
    ImU32 ink = ImGui::GetColorU32(ImGuiCol_Text);
    const ImGuiCol hidden[] = { ImGuiCol_Text, ImGuiCol_FrameBg, ImGuiCol_FrameBgHovered, ImGuiCol_FrameBgActive, ImGuiCol_SliderGrab, ImGuiCol_SliderGrabActive, ImGuiCol_Border };
    for (ImGuiCol c : hidden) {
      ImGui::PushStyleColor(c, IM_COL32(0, 0, 0, 0));
    }
    bool changed = ImGui::SliderScalar(label, data_type, p_data, p_min, p_max, format, flags);
    ImGui::PopStyleColor(IM_ARRAYSIZE(hidden));
    // drawn, not items: the caller's is_item_* still ask about the slider
    bool hot = ImGui::IsItemActive() || ImGui::IsItemHovered();
    ImVec2 min = ImGui::GetItemRectMin();
    ImVec2 max(min.x + frame_width, min.y + ImGui::GetFrameHeight());
    auto* list = ImGui::GetWindowDrawList();
    {
      auto as_double = [&](const void* v) -> double {
        switch (data_type) {
          case ImGuiDataType_S8: return *(const ImS8*)v;
          case ImGuiDataType_U8: return *(const ImU8*)v;
          case ImGuiDataType_S16: return *(const ImS16*)v;
          case ImGuiDataType_U16: return *(const ImU16*)v;
          case ImGuiDataType_S32: return *(const ImS32*)v;
          case ImGuiDataType_U32: return *(const ImU32*)v;
          case ImGuiDataType_S64: return (double)*(const ImS64*)v;
          case ImGuiDataType_U64: return (double)*(const ImU64*)v;
          case ImGuiDataType_Float: return *(const float*)v;
          case ImGuiDataType_Double: return *(const double*)v;
          default: return 0.0;
        }
      };
      double lo = as_double(p_min), hi = as_double(p_max);
      f32_t t = hi != lo ? (f32_t)std::clamp((as_double(p_data) - lo) / (hi - lo), 0.0, 1.0) : 0.f;
      // a jump (a click on the track, a key, a value set elsewhere) glides there; while dragging it follows the mouse
      {
        ImGuiID anim_id = ImGui::GetItemID();
        if (ImGui::IsItemActive() && ImGui::GetIO().MouseDown[0] && ImGui::IsMouseDragging(0, 2.f)) {
          ImGui::GetCurrentWindow()->StateStorage.SetFloat(ImHashStr("##soft_anim", 0, anim_id), t);
        }
        t = ImGui::SoftAnimate(anim_id, t, 18.f);
      }
      f32_t h = max.y - min.y;
      f32_t radius = std::max(4.f, h * 0.3f);
      f32_t thickness = std::max(3.f, h * 0.14f);
      f32_t cy = (min.y + max.y) * 0.5f;
      f32_t x0 = min.x + radius, x1 = max.x - radius;
      f32_t x = x0 + (x1 - x0) * t;
      // with the default look the track starts where the text above it does, not half a handle further in
      f32_t t0 = scaling_style ? min.x : x0, t1 = scaling_style ? max.x : x1;
      list->AddRectFilled(ImVec2(t0, cy - thickness * 0.5f), ImVec2(t1, cy + thickness * 0.5f), track, thickness * 0.5f);
      list->AddRectFilled(ImVec2(t0, cy - thickness * 0.5f), ImVec2(x, cy + thickness * 0.5f), fill, thickness * 0.5f);
      draw_slider_stops(stops, lo, hi, x0, x1, cy + thickness * 0.5f + 1.f, cy + thickness * 0.5f + 1.f + std::max(2.f, h * 0.12f));
      list->AddCircleFilled(ImVec2(x, cy), radius * (1.f + 0.12f * ImGui::SoftAnimate(ImGui::GetItemID() + 1, hot ? 1.f : 0.f)), ink, 24);
    }
    ImGui::DataTypeFormatString(buf, IM_ARRAYSIZE(buf), data_type, p_data, format);
    ImVec2 text_size = ImGui::CalcTextSize(buf);
    f32_t text_y = min.y + (max.y - min.y - text_size.y) * 0.5f;
    list->AddText(ImVec2(max.x + spacing + value_width - text_size.x, text_y), ink, buf);
    if (has_label) {
      // ImGui laid the label out right of the bar (drawn see-through): here it goes after the value
      f32_t label_x = max.x + spacing + value_width + style.ItemInnerSpacing.x;
      list->AddText(ImVec2(label_x, text_y), ink, label_c, label_end);
    }
    // the value's column counted as the line's content: a window that sizes itself to what is in it (a popup) left
    // it outside, cut off, and what comes after it on the same line would overlap it
    ImGui::SameLine(0.f, 0.f);
    ImGui::ItemSize(ImVec2(value_width + spacing, ImGui::GetFrameHeight()));
    return changed;
  }

  bool slider_scalar_n(str_view_t label, data_type_t data_type, void* p_data, int components, const void* p_min, const void* p_max, const char* format, slider_flags_t flags) {
    return ImGui::SliderScalarN(label, data_type, p_data, components, p_min, p_max, format, flags);
  }

  bool drag_scalar(str_view_t label, data_type_t data_type, void* p_data, f32_t v_speed, const void* p_min, const void* p_max, const char* format, slider_flags_t flags) {
    return ImGui::DragScalar(label, data_type, p_data, v_speed, p_min, p_max, format, default_format_flags(format, flags));
  }

  bool drag_scalar_n(str_view_t label, data_type_t data_type, void* p_data, int components, f32_t v_speed, const void* p_min, const void* p_max, const char* format, slider_flags_t flags) {
    return ImGui::DragScalarN(label, data_type, p_data, components, v_speed, p_min, p_max, format, flags);
  }

  font_scope_t::font_scope_t(f32_t size, font::type_t type) {
    active = size > 0.f;
    if (active) gui::push_font(gui::get_font(size, type));
  }

  font_scope_t& font_scope_t::operator=(font_scope_t&& o) noexcept {
    if (active) gui::pop_font();
    active = o.active;
    o.active = false;
    return *this;
  }

  font_scope_t::~font_scope_t() {
    if (active) gui::pop_font();
  }

  crisp_font_scope_t::crisp_font_scope_t(f32_t base_size, f32_t ideal_scale, font::type_t type) {
    f32_t target_pixel_size = base_size * ideal_scale;
    font_t* crisp_font = get_font(target_pixel_size, type);
    
    actual_scale = crisp_font->FontSize / base_size;

    push_font(crisp_font);
    set_window_font_scale(1.0f); 
  }

  crisp_font_scope_t::~crisp_font_scope_t() {
    pop_font();
  }

  zoom_scope_t::zoom_scope_t(f32_t& zoom_factor, f32_t base_font_size, f32_t auto_scale, f32_t speed, f32_t user_max) {
      if (gui::is_window_hovered(gui::hovered_flags_child_windows)) {
        f32_t wheel = gui::get_io().MouseWheel;
        if (wheel != 0.f && fan::window::is_key_down(fan::key_left_control)) {
          f32_t min_pixel = font_sizes[0] * 2.f;
          f32_t max_pixel = font_sizes[std::size(font_sizes) - 1] * 2.f;
          f32_t current_base = base_font_size * auto_scale;

          f32_t abs_min = min_pixel / current_base;
          f32_t abs_max = max_pixel / current_base;

          zoom_factor = fan::math::clamp(
            zoom_factor * (1.0f + (wheel * speed)),
            fan::math::max(0.1f, abs_min),
            fan::math::min(user_max, abs_max)
          );
        }
      }
    }

  void image(texture_id_t texture,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    const fan::color& tint_col,
    const fan::color& border_col) {
    ImGui::Image(texture,
      ImVec2(size.x, size.y),
      ImVec2(uv0.x, uv0.y),
      ImVec2(uv1.x, uv1.y),
      ImVec4(tint_col.r, tint_col.g, tint_col.b, tint_col.a),
      ImVec4(border_col.r, border_col.g, border_col.b, border_col.a));
  }

  void image(
    fan::graphics::image_t img,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    const fan::color& tint_col,
    const fan::color& border_col) 
  {
    texture_id_t tex = static_cast<texture_id_t>(fan::graphics::ctx()->image_get_handle(fan::graphics::ctx(), img));
    image(tex, size, uv0, uv1, tint_col, border_col);
  }

  bool image_button(
    str_view_t str_id,
    fan::graphics::image_t img,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    int frame_padding,
    const fan::color& bg_col,
    const fan::color& tint_col) 
  {
    return detail::image_button_img_impl(fan::ct_string(str_id), img, size, uv0, uv1, frame_padding, bg_col, tint_col);
  }
    bool image_button(
    fan::graphics::image_t img,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    int frame_padding,
    const fan::color& bg_col,
    const fan::color& tint_col) 
    {
    return detail::image_button_img_impl(fan::ct_string("##" + std::to_string(img.NRI)), img, size, uv0, uv1, frame_padding, bg_col, tint_col);
  }

  bool image_text_button(fan::graphics::image_t img,
    std::string_view text,
    const fan::color& color,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    int frame_padding,
    const fan::color& bg_col,
    const fan::color& tint_col) {
    return detail::image_text_button_impl(img, fan::ct_string(text), color, size, uv0, uv1, frame_padding, bg_col, tint_col);
  }

  bool image_button(str_view_t str_id,
    texture_id_t texture,
    const fan::vec2& size,
    const fan::vec2& uv0,
    const fan::vec2& uv1,
    const fan::color& bg_col,
    const fan::color& tint_col) {
    ImVec4 bg(bg_col.r, bg_col.g, bg_col.b, bg_col.a);
    ImVec4 tint(tint_col.r, tint_col.g, tint_col.b, tint_col.a);
    return ImGui::ImageButton(fan::ct_string(str_id),
      texture,
      ImVec2(size.x, size.y),
      ImVec2(uv0.x, uv0.y),
      ImVec2(uv1.x, uv1.y),
      bg,
      tint);
  }

  bool item_add(const rect_t& bb, id_t id, const rect_t* nav_bb, item_flags_t extra_flags) {
    return ImGui::ItemAdd(bb, id, nav_bb, extra_flags);
  }

  int is_key_clicked(key_t key, bool repeat) {
    return ImGui::IsKeyPressed(key, repeat) ? 1 : 0;
  }

  int get_pressed_key() {
    for (int k = ImGuiKey_NamedKey_BEGIN; k < ImGuiKey_NamedKey_END; ++k) {
      if (ImGui::IsKeyPressed(static_cast<ImGuiKey>(k))) {
        return k;
      }
    }
    return -1;
  }
  wcharacter_t get_char_pressed() {
    auto& io = ImGui::GetIO();
    if (io.InputQueueCharacters.Size > 0)
      return io.InputQueueCharacters[0];
    return 0;
  }
  void set_next_window_class(const class_t* c) {
    ImGui::SetNextWindowClass(static_cast<const ImGuiWindowClass*>(c));
  }

  bool begin_drag_drop_source() {
    return ImGui::BeginDragDropSource();
  }

  bool set_drag_drop_payload(str_view_t type, const void* data, std::size_t sz, cond_t cond) {
    return ImGui::SetDragDropPayload(fan::ct_string(type), data, sz, cond);
  }

  void end_drag_drop_source() {
    ImGui::EndDragDropSource();
  }

  bool begin_drag_drop_target() {
    return ImGui::BeginDragDropTarget();
  }

  const payload_t* accept_drag_drop_payload(str_view_t type) {
    return ImGui::AcceptDragDropPayload(fan::ct_string(type));
  }

  void end_drag_drop_target() {
    ImGui::EndDragDropTarget();
  }

  const payload_t* get_drag_drop_payload() {
    return ImGui::GetDragDropPayload();
  }

  bool begin_popup(str_view_t id, window_flags_t flags) {
    return ImGui::BeginPopup(fan::ct_string(id), flags);
  }

  bool begin_popup_modal(str_view_t id, window_flags_t flags) {
    return ImGui::BeginPopupModal(fan::ct_string(id), nullptr, flags);
  }

  void end_popup() {
    ImGui::EndPopup();
  }

  void open_popup(str_view_t id) {
    ImGui::OpenPopup(fan::ct_string(id));
  }

  void close_current_popup() {
    ImGui::CloseCurrentPopup();
  }

  bool is_popup_open(str_view_t id) {
    return ImGui::IsPopupOpen(fan::ct_string(id));
  }
  bool is_any_popup_open() {
    return ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
  }

  // how far a dialog that is open has come up, by its id
  static std::unordered_map<ImGuiID, f32_t> dialogs_shown;

  void open_dialog(str_view_t id) {
    open_popup(id);
  }

  void draw_icon_patch(gui::draw_list_t* list, icon_e icon, fan::vec2 middle, f32_t size, std::uint32_t ink) {
    middle = icon_center(middle, size * 0.5f);
    list->AddCircleFilled(middle, size * 0.5f, with_style_alpha(faded(ink, 0.15f)), 0);
    draw_icon(list, icon, middle, size * 0.5f, with_style_alpha(ink));
  }

  void draw_soft_shade(gui::draw_list_t* list, fan::vec2 middle, fan::vec2 half, f32_t strength) {
    constexpr int around = 48, rings = 10;
    ImVec2 white = ImGui::GetFontTexUvWhitePixel();
    // full to a third of the way, then less and less: no edge to see
    auto shade = [&](int ring) {
      f32_t t = std::clamp(((f32_t)ring / rings - 0.33f) / 0.67f, 0.f, 1.f);
      f32_t left = 1.f - t * t * (3.f - 2.f * t);
      return with_style_alpha((std::uint32_t)(std::clamp(strength * left, 0.f, 1.f) * 255.f + 0.5f) << 24);
    };
    list->PrimReserve(around * 3 + around * (rings - 1) * 6, 1 + around * rings);
    ImDrawIdx first = (ImDrawIdx)list->_VtxCurrentIdx;
    auto at = [&](int ring, int i) { return (ImDrawIdx)(first + 1 + (ring - 1) * around + i % around); };
    for (int i = 0; i < around; ++i) {
      list->PrimWriteIdx(first);
      list->PrimWriteIdx(at(1, i));
      list->PrimWriteIdx(at(1, i + 1));
      for (int ring = 1; ring < rings; ++ring) {
        for (ImDrawIdx index : {at(ring, i), at(ring + 1, i), at(ring + 1, i + 1), at(ring, i), at(ring + 1, i + 1), at(ring, i + 1)}) {
          list->PrimWriteIdx(index);
        }
      }
    }
    list->PrimWriteVtx(middle, white, shade(0));
    for (int ring = 1; ring <= rings; ++ring) {
      for (int i = 0; i < around; ++i) {
        f32_t angle = 6.2831853f * i / around;
        list->PrimWriteVtx(middle + fan::vec2(std::cos(angle), std::sin(angle)) * half * ((f32_t)ring / rings), white, shade(ring));
      }
    }
  }

  // the icon in a round patch, the title beside its middle
  static void card_header(icon_e icon, const std::string& title, std::uint32_t ink, f32_t times) {
    f32_t font = get_font_size();
    f32_t disc = std::round(font * 2.2f);
    fan::vec2 at = get_cursor_screen_pos();
    auto* list = get_window_draw_list();
    draw_icon_patch(list, icon, at + fan::vec2(disc * 0.5f), disc, ink);
    text_scale_t big(times, font::bold);
    auto lines = wrap_to_width(title, get_content_region_avail().x - disc - font * 0.8f);
    f32_t line_height = get_text_line_height() * 1.15f;
    f32_t height = std::max(disc, line_height * (f32_t)lines.size());
    f32_t y = at.y + (height - line_height * (f32_t)lines.size()) * 0.5f;
    for (const auto& line : lines) {
      list->AddText(fan::vec2(at.x + disc + font * 0.8f, std::round(y)), get_color_u32(col_text), line.c_str());
      y += line_height;
    }
    dummy(fan::vec2(disc, height));
  }

  bool begin_dialog(str_view_t id, icon_e icon, const std::string& title, const std::string& text, bool danger, f32_t width) {
    ImGuiID key = get_id(id);
    if (!is_popup_open(id)) {
      dialogs_shown.erase(key);
      return false;
    }
    ImGuiStyle& style = ImGui::GetStyle();
    // read when the frame is drawn, a pushed colour is gone by then
    style.Colors[ImGuiCol_ModalWindowDimBg] = ImVec4(0.f, 0.f, 0.f, 0.55f);
    f32_t font = get_font_size();
    fan::vec2 display = get_io().DisplaySize;
    width = std::min(width > 0.f ? width : std::max(380.f, font * 23.f), display.x - font * 2.f);
    f32_t shown = approach(dialogs_shown[key], 1.f, 16.f);
    set_next_window_pos(fan::vec2(display.x * 0.5f, display.y * 0.46f + (1.f - shown) * font * 0.9f), cond_always, fan::vec2(0.5f, 0.5f));
    set_next_window_size(fan::vec2(width, 0.f));
    ImVec4 back = style.Colors[ImGuiCol_PopupBg];
    back.w = std::max(back.w, 0.98f);
    ImGui::PushStyleColor(ImGuiCol_PopupBg, back);
    push_style_var(style_var_window_padding, fan::vec2(font * 1.25f, font * 1.15f));
    push_style_var(style_var_window_rounding, std::round(font * 0.75f)); // a modal popup has a window's corners
    bool open = begin_popup_modal(id, window_flags_no_title_bar | window_flags_no_resize | window_flags_no_move | window_flags_no_saved_settings);
    pop_style_var(2);
    ImGui::PopStyleColor();
    if (!open) {
      return false;
    }
    push_style_var(style_var_item_spacing, fan::vec2(font * 0.6f, font * 0.5f));
    push_style_var(style_var_frame_padding, fan::vec2(font * 0.7f, font * 0.42f));
    card_header(icon, title, danger ? pack_color(screen_color(0xff7a7a)) : widget_palette.accent_text, 1.2f);
    if (!text.empty()) {
      text_wrapped_disabled(text);
    }
    dummy(fan::vec2(0.f, font * 0.1f));
    return true;
  }

  void end_dialog() {
    pop_style_var(2);
    end_popup();
  }

  dialog_answer_e dialog_buttons(const char* yes, const char* no, bool can_yes, bool danger) {
    auto answer = dialog_answer_e::none;
    f32_t font = get_font_size();
    f32_t gap = get_style().ItemSpacing.x;
    f32_t room = get_content_region_avail().x;
    auto wide = [&](const char* label) {
      return label ? std::max(calc_text_size(label, nullptr, true).x + get_style().FramePadding.x * 2.f + font * 0.6f, font * 6.f) : 0.f;
    };
    f32_t yes_width = wide(yes), no_width = wide(no);
    dummy(fan::vec2(0.f, font * 0.15f));
    // long words in a narrow window: under each other
    bool stacked = no && yes_width + no_width + gap > room;
    auto no_button = [&] {
      if (no && button(no, fan::vec2(stacked ? room : no_width, 0.f))) {
        answer = dialog_answer_e::no;
      }
    };
    if (!stacked) {
      set_cursor_pos_x(get_cursor_pos_x() + std::max(0.f, room - yes_width - (no ? no_width + gap : 0.f)));
      no_button();
      if (no) {
        same_line();
      }
    }
    begin_disabled(!can_yes);
    if (danger ? danger_button(yes, fan::vec2(stacked ? room : yes_width, 0.f)) : primary_button(yes, fan::vec2(stacked ? room : yes_width, 0.f))) {
      answer = dialog_answer_e::yes;
    }
    end_disabled();
    if (stacked) {
      no_button();
    }
    // not the press that opened it, and not one that works the button the keyboard is on
    ImGuiContext& g = *GImGui;
    if (!ImGui::IsWindowAppearing() && ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows | ImGuiFocusedFlags_NoPopupHierarchy)) {
      bool enter = ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
      if (enter && can_yes && !danger && (!g.NavCursorVisible || g.IO.WantTextInput)) {
        answer = dialog_answer_e::yes;
      }
      if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        answer = dialog_answer_e::no;
      }
    }
    return answer;
  }

  static std::optional<text_scale_t> corner_card_font; // from begin to end
  bool begin_corner_card(str_view_t id, icon_e icon, const std::string& title, const std::string& text, f32_t left,
    const std::vector<std::string>& buttons) {
    fan::vec2 display = get_io().DisplaySize;
    f32_t margin = get_font_size();
    corner_card_font.emplace(0.88f);
    f32_t font = get_font_size();
    f32_t& shown = dialogs_shown[ImHashStr(id)];
    f32_t k = approach(shown, 1.f, 12.f);
    fan::vec2 padding(std::round(font * 0.6f), std::round(font * 0.35f)), button_padding(font * 0.55f, font * 0.2f);
    f32_t gap = std::round(font * 0.35f), sign = std::round(font * 1.1f), height = font + button_padding.y * 2.f;
    f32_t title_width;
    {
      text_scale_t bold(1.f, font::bold);
      title_width = calc_text_size(title).x;
    }
    // in whole steps: a countdown's digits don't move the buttons every second
    f32_t text_width = text.empty() ? 0.f : std::ceil(calc_text_size(text).x / font * 2.f) * font * 0.5f + gap;
    f32_t buttons_width = gap;
    for (const auto& label : buttons) {
      buttons_width += calc_text_size(label, nullptr, true).x + button_padding.x * 2.f + gap;
    }
    f32_t width = padding.x * 2.f + sign + gap + title_width + buttons_width;
    // a very small window: the title and the buttons are enough
    bool with_text = text_width > 0.f && width + text_width <= display.x - margin * 2.f;
    if (with_text) {
      width += text_width;
    }
    fan::vec2 size(std::ceil(width), height + padding.y * 2.f);
    set_next_window_pos(fan::vec2(display.x - margin + (1.f - k) * font * 2.f, display.y - margin), cond_always, fan::vec2(1.f, 1.f));
    set_next_window_size(size);
    ImVec4 back = ImGui::GetStyle().Colors[ImGuiCol_PopupBg];
    back.w = std::max(back.w, 0.98f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, back);
    push_style_var(style_var_window_padding, padding);
    push_style_var(style_var_window_min_size, fan::vec2(1.f, 1.f));
    push_style_var(style_var_window_rounding, std::round(font * 0.6f));
    // above the panels and what they show, and it takes the keyboard from nothing
    bool open = begin(id, nullptr, window_flags_no_title_bar | window_flags_no_resize | window_flags_no_move |
      window_flags_no_saved_settings | window_flags_no_docking | window_flags_no_focus_on_appearing |
      window_flags_no_collapse | window_flags_topmost | window_flags_no_scrollbar);
    pop_style_var(3);
    ImGui::PopStyleColor();
    if (!open) {
      end();
      corner_card_font.reset();
      return false;
    }
    if (ImGui::IsWindowAppearing()) {
      shown = 0.f;
    }
    auto* list = get_window_draw_list();
    if (left >= 0.f) {
      // inside the round corners
      f32_t round = std::round(font * 0.6f);
      fan::vec2 at = get_window_pos();
      f32_t from = at.x + round, room = size.x - round * 2.f, y = at.y + size.y - 3.f;
      list->AddRectFilled(fan::vec2(from, y), fan::vec2(from + room * std::clamp(left, 0.f, 1.f), y + 2.f),
        with_style_alpha(widget_palette.accent_hover), 1.f);
    }
    push_style_var(style_var_item_spacing, fan::vec2(gap, 0.f));
    push_style_var(style_var_frame_padding, button_padding);
    fan::vec2 at = get_cursor_screen_pos();
    f32_t x = at.x + sign + gap, y = std::round(at.y + button_padding.y);
    draw_icon(list, icon, icon_center(at + fan::vec2(sign * 0.5f, height * 0.5f), sign * 0.5f), sign * 0.5f, with_style_alpha(widget_palette.accent_text));
    {
      text_scale_t bold(1.f, font::bold);
      list->AddText(fan::vec2(x, y), get_color_u32(col_text), title.c_str());
    }
    x += title_width;
    if (with_text) {
      list->AddText(fan::vec2(x + gap, y), get_color_u32(col_text_disabled), text.c_str());
      x += text_width;
    }
    set_cursor_screen_pos(fan::vec2(std::round(x + gap * 2.f), at.y));
    return true;
  }

  void end_corner_card() {
    pop_style_var(2);
    end();
    corner_card_font.reset();
  }

  bool empty_state(icon_e icon, const std::string& title, const std::string& text, const char* label) {
    f32_t font = get_font_size();
    f32_t patch = std::round(font * 3.2f), gap = font * 0.6f;
    f32_t line = get_text_line_height_with_spacing();
    fan::vec2 room = get_content_region_avail();
    f32_t height = (f32_t)(wrap_to_window(title).size() + 1) * line + (text.empty() ? 0.f : (f32_t)wrap_to_window(text).size() * line) +
      (label ? get_frame_height() + gap : 0.f);
    // no room for the picture: the words matter more
    bool picture = height + patch + gap <= room.y;
    if (picture) {
      height += patch + gap;
    }
    set_cursor_pos_y(get_cursor_pos_y() + std::max(0.f, (room.y - height) * 0.45f));
    if (picture) {
      draw_icon_patch(get_window_draw_list(), icon, fan::vec2(get_window_pos().x + get_window_size().x * 0.5f, get_cursor_screen_pos().y + patch * 0.5f),
        patch, widget_palette.accent_text);
      dummy(fan::vec2(1.f, patch + gap - get_style().ItemSpacing.y));
    }
    {
      text_scale_t big(1.1f, font::bold);
      text_centered_wrapped(title);
    }
    if (!text.empty()) {
      text_centered_disabled(text);
    }
    if (!label) {
      return false;
    }
    dummy(fan::vec2(1.f, std::max(0.f, gap - get_style().ItemSpacing.y)));
    f32_t width = calc_text_size(label, nullptr, true).x + get_style().FramePadding.x * 2.f + font;
    set_cursor_pos_x(std::max(get_cursor_pos_x(), (get_window_size().x - width) * 0.5f));
    return primary_button(label, fan::vec2(width, 0.f));
  }

  static std::vector<std::string> split_keys(const std::string& keys) {
    std::vector<std::string> out;
    for (std::size_t at = 0; at <= keys.size();) {
      std::size_t end = std::min(keys.find(" + ", at), keys.size());
      out.push_back(keys.substr(at, end - at));
      at = end + 3;
    }
    return out;
  }
  static f32_t key_cap_width(const std::string& key) {
    f32_t font = get_font_size();
    return std::round(std::max(calc_text_size(key).x + font * 0.9f, font * 1.5f));
  }
  f32_t key_caps_width(const std::string& keys) {
    f32_t width = 0.f;
    for (const auto& key : split_keys(keys)) {
      width += (width > 0.f ? std::round(get_font_size() * 0.3f) : 0.f) + key_cap_width(key);
    }
    return width;
  }
  void key_caps(const std::string& keys) {
    f32_t font = get_font_size();
    fan::vec2 at = get_cursor_screen_pos(), size(key_caps_width(keys), std::round(font * 1.5f));
    auto* list = get_window_draw_list();
    f32_t x = at.x, round = font * 0.3f;
    for (const auto& key : split_keys(keys)) {
      f32_t width = key_cap_width(key);
      // the lower edge thicker, like a key seen from the front
      list->AddRectFilled(fan::vec2(x, at.y), fan::vec2(x + width, at.y + size.y), with_style_alpha(0x1affffffu), round);
      list->AddRectFilled(fan::vec2(x + 1.f, at.y + 1.f), fan::vec2(x + width - 1.f, at.y + size.y - 3.f), with_style_alpha(pack_color(screen_color(0x2c303a))), round);
      fan::vec2 text = calc_text_size(key);
      list->AddText(fan::vec2(std::round(x + (width - text.x) * 0.5f), std::round(at.y + (size.y - 2.f - text.y) * 0.5f)), get_color_u32(col_text), key.c_str());
      x += width + std::round(font * 0.3f);
    }
    dummy(size);
  }

  void draw_live_dot(gui::draw_list_t* list, fan::vec2 middle, f32_t radius, std::uint32_t color) {
    if (get_animation_speed() > 0.f) {
      f32_t k = std::min(1.f, (f32_t)std::fmod(ImGui::GetTime(), 2.0) / 1.3f);
      f32_t out = 1.f - (1.f - k) * (1.f - k);
      list->AddCircleFilled(middle, radius * (1.f + out * 1.4f), with_style_alpha(faded(color, (1.f - k) * 0.5f)), 0);
    }
    list->AddCircleFilled(middle, radius, with_style_alpha(color), 0);
  }

  bool jump_down_button(const char* id, const std::string& text, fan::vec2 bottom, bool accent) {
    f32_t font = get_font_size();
    fan::vec2 words = calc_text_size(text);
    f32_t arrow = font * 0.7f, pad = font * 0.9f, height = std::round(font * 2.f);
    fan::vec2 size(std::ceil(words.x + arrow + font * 0.5f + pad * 2.f), height);
    fan::vec2 at(std::round(bottom.x - size.x * 0.5f), std::round(bottom.y - size.y));
    set_cursor_screen_pos(at);
    bool clicked = invisible_button(id, size);
    bool hovered = is_item_hovered();
    f32_t hot = slide_to(id, hovered ? 1.f : 0.f);
    if (hovered) {
      set_mouse_cursor(mouse_cursor_hand);
    }
    auto* list = get_window_draw_list();
    f32_t round = height * 0.5f;
    for (int i = 3; i > 0; --i) {
      list->AddRectFilled(at - (f32_t)i + fan::vec2(0.f, 2.f), at + size + (f32_t)i + fan::vec2(0.f, 2.f), with_style_alpha(0x30000000u), round + i);
    }
    std::uint32_t fill = accent ? pack_color(accent_fill()) : pack_color(screen_color(0x2a2d36));
    list->AddRectFilled(at, at + size, with_style_alpha(mix_color(fill, 0xffffffffu, hot * 0.05f)), round);
    list->AddRect(at, at + size, with_style_alpha(0x26ffffffu), round, 0, 1.f);
    std::uint32_t ink = get_color_u32(col_text);
    fan::vec2 c(at.x + pad + arrow * 0.5f, at.y + height * 0.5f + hot * font * 0.08f);
    f32_t h = arrow * 0.5f, thick = std::max(1.5f, font * 0.1f);
    ImVec2 head[] = {c + fan::vec2(-h * 0.8f, h * 0.1f), c + fan::vec2(0.f, h * 0.9f), c + fan::vec2(h * 0.8f, h * 0.1f)};
    list->AddLine(c + fan::vec2(0.f, -h * 0.9f), c + fan::vec2(0.f, h * 0.8f), ink, thick);
    ((ImDrawList*)list)->AddPolyline(head, 3, ink, 0, thick);
    list->AddText(fan::vec2(at.x + pad + arrow + font * 0.5f, std::round(at.y + (height - words.y) * 0.5f)), ink, text.c_str());
    return clicked;
  }

  struct notice_t {
    std::string text;
    std::string detail;
    notice_e kind;
    f64_t left;        // seconds it still stays
    f32_t shown = 0.f; // 0 to 1, comes and goes
    f32_t y = -1.f;    // where it is, it moves up when one above it goes
  };
  static std::mutex notices_mutex;
  static std::vector<notice_t> notices;

  void notify(const std::string& text, notice_e kind, const std::string& detail) {
    if (text.empty()) {
      return;
    }
    // a problem and longer words take longer to read
    f64_t stay = (kind == notice_e::problem ? 5.0 : 2.4) + (f64_t)(text.size() + detail.size()) * 0.02;
    std::lock_guard<std::mutex> lock(notices_mutex);
    for (auto& n : notices) {
      if (n.text == text && n.kind == kind) {
        n.detail = detail;
        n.left = stay;
        return;
      }
    }
    // the oldest makes room
    if (notices.size() >= 4) {
      notices.erase(notices.begin());
    }
    notices.push_back({text, detail, kind, stay});
  }

  static void draw_notices() {
    std::lock_guard<std::mutex> lock(notices_mutex);
    if (notices.empty()) {
      return;
    }
    fan::vec2 display = get_io().DisplaySize;
    f32_t font = get_font_size();
    if (display.x < font * 8.f || display.y < font * 6.f) {
      return; // minimized, or a tiny window
    }
    f64_t passed = std::min((f64_t)get_io().DeltaTime, 0.1);
    auto* list = get_foreground_draw_list();
    f32_t y = std::round(font * 3.4f);
    f32_t pad = std::round(font * 0.7f), mark = std::round(font * 1.35f), gap = std::round(font * 0.65f);
    f32_t line_height = std::round(get_text_line_height() * 1.2f);
    for (auto& n : notices) {
      n.left -= passed;
      f32_t k = approach(n.shown, n.left > 0.0 ? 1.f : 0.f, 12.f, 0.01f);
      f32_t room = std::min(display.x - font * 2.f, font * 34.f) - pad * 2.f - mark - gap;
      auto lines = wrap_to_width(fan::tr(n.text), room);
      auto more = n.detail.empty() ? std::vector<std::string>{} : wrap_to_width(fan::tr(n.detail), room);
      f32_t widest = 0.f;
      for (const auto& all : {lines, more}) {
        for (const auto& line : all) {
          widest = std::max(widest, calc_text_size(line).x);
        }
      }
      fan::vec2 size(std::ceil(std::min(widest, room)) + pad * 2.f + mark + gap,
        std::max(mark, line_height * (f32_t)(lines.size() + more.size())) + pad * 1.3f);
      if (n.y < 0.f) {
        n.y = y - font * 1.2f;
      }
      fan::vec2 at(std::round((display.x - size.x) * 0.5f), std::round(approach(n.y, y, 14.f, 0.5f)));
      f32_t round = std::min(font * 0.8f, size.y * 0.5f);
      std::uint32_t ink = n.kind == notice_e::done ? pack_color(screen_color(0x5fdc8c)) :
        n.kind == notice_e::problem ? pack_color(screen_color(0xff7a7a)) : widget_palette.accent_text;
      // a soft shadow, the card, its edge
      for (int i = 3; i > 0; --i) {
        list->AddRectFilled(at - (f32_t)i + fan::vec2(0.f, 2.f), at + size + (f32_t)i + fan::vec2(0.f, 2.f), faded(0x30000000u, k), round + i);
      }
      list->AddRectFilled(at, at + size, faded(pack_color(screen_color(0x1d1f25, 0.97f)), k), round);
      list->AddRect(at, at + size, faded(0x26ffffffu, k), round, 0, 1.f);
      fan::vec2 c(std::round(at.x + pad + mark * 0.5f), std::round(at.y + size.y * 0.5f));
      f32_t r = mark * 0.5f, thick = std::max(1.6f, font * 0.11f);
      list->AddCircleFilled(c, r, faded(ink, 0.18f * k), 0);
      if (n.kind == notice_e::done) {
        ImVec2 tick[] = {c + fan::vec2(-r * 0.42f, r * 0.02f), c + fan::vec2(-r * 0.1f, r * 0.34f), c + fan::vec2(r * 0.44f, -r * 0.32f)};
        ((ImDrawList*)list)->AddPolyline(tick, 3, faded(ink, k), 0, thick);
      }
      else {
        // ! for a problem, i for the rest
        f32_t up = n.kind == notice_e::problem ? -1.f : 1.f;
        list->AddLine(c + fan::vec2(0.f, r * 0.5f * up), c + fan::vec2(0.f, -r * 0.08f * up), faded(ink, k), thick);
        list->AddCircleFilled(c + fan::vec2(0.f, -r * 0.44f * up), thick * 0.65f, faded(ink, k), 8);
      }
      fan::vec2 text_at(at.x + pad + mark + gap, std::round(at.y + (size.y - line_height * (f32_t)(lines.size() + more.size())) * 0.5f + (line_height - get_text_line_height()) * 0.5f));
      for (const auto& line : lines) {
        list->AddText(text_at, faded(0xffffffffu, k), line.c_str());
        text_at.y += line_height;
      }
      for (const auto& line : more) {
        list->AddText(text_at, faded(pack_color(screen_color(0xa9adb8)), k), line.c_str());
        text_at.y += line_height;
      }
      y += (size.y + font * 0.45f) * (n.left > 0.0 ? 1.f : k);
    }
    std::erase_if(notices, [](const notice_t& n) { return n.left <= 0.0 && n.shown <= 0.f; });
  }

  void begin_disabled(bool disabled) { ImGui::BeginDisabled(disabled); }
  void end_disabled() { ImGui::EndDisabled(); }

  id_t get_id(str_view_t str_id) {
    return ImGui::GetID(fan::ct_string(str_id));
  }

  id_t get_id(int id) {
    return ImGui::GetID(id);
  }

  storage_t* get_state_storage() {
    return ImGui::GetStateStorage();
  }

  f32_t get_line_height_with_spacing() {
    return ImGui::GetTextLineHeightWithSpacing();
  }

  void dock_space_over_viewport(id_t dockspace_id, const gui::viewport_t* viewport, int flags, const void* window_class) {
    ImGui::DockSpaceOverViewport(dockspace_id, viewport, flags, static_cast<const ImGuiWindowClass*>(window_class));
  }

  bool is_mouse_hovering_rect(const fan::vec2& min, const fan::vec2& max, bool clip) {
    return ImGui::IsMouseHoveringRect(min, max, clip);
  }

  context_t* get_context() {
    return ImGui::GetCurrentContext();
  }

  static void init_context() {
    ImGui::CreateContext();
    ImPlot::CreateContext();
    auto& input_map = ImPlot::GetInputMap();
    input_map.Pan = ImGuiMouseButton_Middle;

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    //io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    ///    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;

    ImGuiStyle& style = ImGui::GetStyle();
    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
      style.WindowRounding = 0.;
    }
    style.FrameRounding = 5.f;
    style.FramePadding = ImVec2(12.f, 5.f);
    style.Colors[ImGuiCol_WindowBg].w = 1.0f;
  }

#if defined(FAN_WASM)
  void init(GLFWwindow* window, WGPUDevice device, WGPUTextureFormat render_target_format) {
    ImGui_ImplWGPU_CheckSubpixelText(device);
    init_context();
    ImGui_ImplGlfw_InitForOther(window, true);
    ImGui_ImplWGPU_InitInfo init_info;
    init_info.Device = device;
    init_info.RenderTargetFormat = render_target_format;
    ImGui_ImplWGPU_Init(&init_info);
    imgui_themes::dark();
    is_gui_initialized() = true;
  }
#else
  void init(
    GLFWwindow* window,
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    std::uint32_t queue_family,
    VkQueue graphics_queue,
    VkDescriptorPool descriptor_pool,
    VkRenderPass render_pass,
    std::uint32_t image_count,
    std::uint32_t min_image_count,
    VkSampleCountFlagBits msaa_samples,
    void (*check_vk_result)(int)
  ) {
    init_context();

    init_graphics_context(
      window,
      instance,
      physical_device,
      device,
      queue_family,
      graphics_queue,
      descriptor_pool,
      render_pass,
      image_count,
      min_image_count,
      msaa_samples,
      check_vk_result
    );

    imgui_themes::dark();

    is_gui_initialized() = true;
  }

  void init_graphics_context(
    GLFWwindow* window,
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    std::uint32_t queue_family,
    VkQueue graphics_queue,
    VkDescriptorPool descriptor_pool,
    VkRenderPass render_pass,
    std::uint32_t image_count,
    std::uint32_t min_image_count,
    VkSampleCountFlagBits msaa_samples,
    void (*check_vk_result)(int)
  ) {
    ImGui_ImplGlfw_InitForVulkan(window, true);

    ImGui_ImplVulkan_InitInfo init_info = {};
    init_info.Instance = instance;
    init_info.PhysicalDevice = physical_device;
    init_info.Device = device;
    init_info.QueueFamily = queue_family;
    init_info.Queue = graphics_queue;
    init_info.DescriptorPool = descriptor_pool;
    init_info.RenderPass = render_pass;
    init_info.Subpass = 0;
    init_info.MinImageCount = min_image_count;
    init_info.ImageCount = image_count;
    init_info.MSAASamples = msaa_samples;
    init_info.CheckVkResultFn = reinterpret_cast<decltype(init_info.CheckVkResultFn)>(reinterpret_cast<void(*)(int)>(check_vk_result));

    ImGui_ImplVulkan_Init(&init_info);
  }
#endif

  struct font_load_info_t {
    font_t** dest;
    const char* path;
  };

  auto& get_font_array() {
    static font_t* fonts[font::count][std::size(font_sizes)]{};
    return fonts;
  }

  // Which sizes of each font are built: only the ones asked for (get_font), not all 21 sizes of all three. imgui 1.91
  // draws every glyph of every size up front, all of them took a second and a 50 MB atlas. A size not built yet is
  // asked for: the nearest built one this frame, the atlas is made again with it before the next. The set is kept
  // in the font cache's folder, so the next start builds (and caches) the same sizes at once
  inline constexpr const char* fonts_wanted_path = ".font_cache/used.txt";
  auto& fonts_wanted() {
    static std::array<std::array<bool, std::size(font_sizes)>, font::count> wanted{};
    return wanted;
  }
  static bool& fonts_reload_pending();
  static void load_fonts_wanted() {
    static bool loaded = false;
    if (loaded) {
      return;
    }
    loaded = true;
    std::ifstream file(fonts_wanted_path);
    int t = 0, i = 0;
    while (file >> t >> i) {
      if (t >= 0 && t < font::count && i >= 0 && i < (int)std::size(font_sizes)) {
        fonts_wanted()[t][i] = true;
      }
    }
  }
  static void save_fonts_wanted() {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(fonts_wanted_path).parent_path(), ec);
    std::ofstream file(fonts_wanted_path, std::ios::trunc);
    for (int t = 0; t < font::count; ++t) {
      for (std::size_t i = 0; i < std::size(font_sizes); ++i) {
        if (fonts_wanted()[t][i]) {
          file << t << ' ' << i << '\n';
        }
      }
    }
  }
  // a size of the font: built, else asked for (built before the next frame) and the nearest built one meanwhile
  static font_t* wanted_font(font::type_t type, std::size_t index) {
    auto& fonts = get_font_array();
    if (fonts[type][index]) {
      return fonts[type][index];
    }
    if (!fonts_wanted()[type][index]) {
      fonts_wanted()[type][index] = true;
      fonts_reload_pending() = true;
    }
    for (int t : {(int)type, (int)font::regular}) {
      for (std::size_t step = 1; step < std::size(font_sizes); ++step) {
        if (index + step < std::size(font_sizes) && fonts[t][index + step]) {
          return fonts[t][index + step];
        }
        if (index >= step && fonts[t][index - step]) {
          return fonts[t][index - step];
        }
      }
    }
    return get_io().FontDefault;
  }

  static f32_t font_scale = 1.f;
  // how dark the letters' edges are: their coverage times this (ImGui's RasterizerMultiply). 1 is the font as it is
  static f32_t font_weight = 1.f;
  f32_t get_font_weight() { return font_weight; }
  // subpixel (ClearType-like) text: letters drawn per colour stripe, the coloured edges Windows' own text has
  static bool font_subpixel = true;
  bool get_font_subpixel() { return font_subpixel; }
  bool subpixel_supported() {
  #if defined(FAN_WASM)
    return ImGui_ImplWGPU_HasSubpixelText();
  #elif !defined(IMGUI_ENABLE_FREETYPE)
    return false;
  #else
    return ImGui_ImplVulkan_HasSubpixelText();
  #endif
  }
  // the screen's stripes go blue, green, red (some monitors): the coloured edges the other way round
  static bool font_subpixel_bgr = false;
  bool get_font_subpixel_bgr() { return font_subpixel_bgr; }
  void set_font_subpixel_bgr(bool bgr) {
    if (bgr != font_subpixel_bgr) {
      font_subpixel_bgr = bgr;
      if (font_subpixel) {
        reload_fonts();
      }
    }
  }
  void set_font_subpixel(bool enabled) {
    if (enabled != font_subpixel) {
      font_subpixel = enabled;
      reload_fonts();
    }
  }
  void set_font_weight(f32_t weight) {
    weight = std::clamp(weight, 0.5f, 4.f);
    if (weight != font_weight) {
      font_weight = weight;
      reload_fonts();
    }
  }

  f32_t get_font_scale() { return font_scale; }
  void set_font_scale(f32_t scale) {
    font_scale = std::clamp(scale, 0.5f, 3.f);
    // the app sets the saved scale before the engine makes the ImGui context
    if (!is_gui_initialized() || !get_context()) {
      return;
    }
    if (get_io().FontDefault) {
      std::size_t index = 0;
      f32_t wanted = font_sizes[default_font_size_index] * font_scale;
      for (std::size_t i = 0; i < std::size(font_sizes); ++i) {
        if (font_sizes[i] < wanted) index = i;
      }
      get_io().FontGlobalScale = 1.f;
      get_io().FontDefault = wanted_font(font::regular, index);
    }
    else {
      // no font files were found: keep text scaling usable with ImGui's built-in font instead of silently doing
      // nothing when the slider or Ctrl +/- changes the scale
      get_io().FontGlobalScale = font_scale;
    }
  }
  void set_font_path(font::type_t type, const std::string& path) {
    // empty: back to the font the engine ships (the paths' first values)
    static const auto defaults = get_font_paths();
    if (type >= 0 && type < font::count) {
      get_font_paths()[type] = path.empty() ? defaults[type] : path;
    }
  }

  font_t* get_font(f32_t font_size, font::type_t type) {
    font_size = font_size / 2.f * font_scale;
    std::size_t best_index = 0;
    f32_t best_diff = std::numeric_limits<f32_t>::max();
    for (std::size_t i = 0; i < std::size(font_sizes); ++i) {
      f32_t diff = fan::math::abs(font_sizes[i] - font_size);
      if (diff < best_diff) {
        best_diff = diff;
        best_index = i;
      }
    }
    return wanted_font(type, best_index);
  }

  floating_toolbar::floating_toolbar(str_view_t name, const fan::vec2& size, f32_t bottom_offset)
    : style_scope(gui::style_var_window_padding, fan::vec2(0, 0)) 
  {
    fan::vec2 vp_pos = gui::get_viewport_rect().position;
    fan::vec2 vp_size = gui::get_viewport_rect().size;
    
    gui::set_next_window_pos(fan::vec2(
      vp_pos.x + vp_size.x / 2.f - size.x / 2.f, 
      vp_pos.y + vp_size.y - size.y - bottom_offset
    ));
    gui::set_next_window_size(size);

    wnd.emplace(
      name, 
      gui::window_flags_no_title_bar | 
      gui::window_flags_no_background | 
      gui::window_flags_no_resize | 
      gui::window_flags_no_move | 
      gui::window_flags_no_scrollbar
    );
  }

  std::optional<fan::str_view_t> button_grid(
    std::initializer_list<fan::str_view_t> labels,
    int columns,
    fan::vec2 size,
    f32_t font_size,
    font::type_t font_type
  ) {
    font_scope_t fs(font_size, font_type);
    int i = 0;
    for (fan::str_view_t label : labels) {
      if (button(label, size)) {
        return label;
      }
      if (i != (int)labels.size() - 1 && (i + 1) % columns != 0)
        same_line();

      ++i;
    }
    return std::nullopt;
  }

  fan::vec2 calc_grid_bounds(int total_items, int columns, f32_t base_cell_size, fan::vec2 item_spacing, f32_t zoom) {
    if (columns <= 0 || total_items <= 0) return 0.f;
    int rows = (total_items + columns - 1) / columns;
    f32_t cell = std::max(base_cell_size * zoom, 1.f);
    fan::vec2 space = item_spacing * zoom;
    return fan::vec2(columns * cell + (columns - 1) * space.x, rows * cell + (rows - 1) * space.y);
  }

  // how many real pixels one unit of the gui is: letters are drawn into the atlas that much finer
#if defined(FAN_WEB_ENGINE)
  extern "C" float fan_web_content_scale();
  extern "C" void fan_web_use_ctrl_wheel(int used);
  extern "C" void fan_web_use_typing(int used);
  static f32_t wanted_font_density() { return std::clamp(std::ceil(fan_web_content_scale() * 4.f) / 4.f, 1.f, 6.f); }
#else
  static f32_t wanted_font_density() { return 1.f; }
#endif
  static f32_t font_density = 1.f;
  static bool ctrl_wheel_used = false;
  void use_ctrl_wheel() { ctrl_wheel_used = true; }

  // set by load_emojis(); load_font_family() then merges the emoji font into every font
  static bool emojis_enabled = false;

  // full: every emoji. imgui 1.91 rasterizes every glyph of every size up front, and all of them at every size
  // overflow the atlas (about 120 MB): the full set goes to the sizes the text is drawn at (load_font_family), the
  // rest get the small set
  static constexpr ImWchar emoji_full_ranges[] = {
    0x200D, 0x200D,
    0x203C, 0x2049,
    0x2122, 0x2139,
    0x2194, 0x21AA,
    0x231A, 0x23FF,
    0x24C2, 0x24C2,
    0x25AA, 0x25FE,
    0x2600, 0x27BF,
    0x2934, 0x2935,
    0x2B05, 0x2B55,
    0x3030, 0x303D,
    0x3297, 0x3299,
    0xFE0F, 0xFE0F,
    0x1F000, 0x1F2FF, // mahjong, cards, enclosed letters, flags' letters
    0x1F300, 0x1F64F, // symbols and pictographs, emoticons
    0x1F680, 0x1F6FF, // transport and map
    0x1F900, 0x1F9FF, // supplemental symbols and pictographs
    0x1FA70, 0x1FAFF, // symbols and pictographs extended
    0,
  };
  // what the program's own fonts are asked for: imgui's default is only Western Europe, without the euro sign
  static constexpr ImWchar text_ranges[] = {
    0x0020, 0x00FF,
    0x0100, 0x017F, // Central Europe, the Baltics, Turkey
    0x0218, 0x021B, // Romania
    0x2010, 0x203A, // dashes, quotation marks, the ellipsis
    0x20AC, 0x20AC, // euro
    0x2122, 0x2122, // trade mark
    0,
  };
  // letters most of them lack: they come from another font
  static constexpr ImWchar letter_ranges[] = {
    0x0370, 0x03FF, // Greek
    0x0400, 0x04FF, // Cyrillic
    0x1EA0, 0x1EF9, // Vietnamese
    0x20A0, 0x20BF, // currencies
    0,
  };
  static const char* letter_font_path(bool bold) {
    return bold ? "fonts/Inter/Inter_18pt-Bold.ttf" : "fonts/Inter/Inter_18pt-Regular.ttf";
  }
  // Twemoji (Mozilla twemoji-colr v0.7.0, CC-BY 4.0, see fonts/twemoji/LICENSE.md), cut to the ranges above
  static constexpr const char* emoji_font_path = "fonts/twemoji/twemoji.ttf";

#if defined(FAN_WEB_ENGINE)
  extern "C" void fan_web_draw_emojis(const unsigned char* font, unsigned int* characters, int count, int columns, int cell,
    unsigned int* to, int pitch);
  extern "C" void fan_web_draw_letters(const unsigned int* characters, int count, int columns, int width, int height, int em,
    unsigned int* to, int pitch, float* advances);
  // a page has no FreeType to draw them with every font: they are drawn once, in one block of the atlas (add before the
  // atlas is built, draw after), and every font uses the same pictures
  namespace web_emojis {
    static constexpr int columns = 48;
    static int cell = 0, block = -1;
    static std::vector<unsigned char> font;
    static std::vector<unsigned int> characters;

    static void add(f32_t text_size) {
      if (font.empty()) {
        std::ifstream file(fan::io::file::find_relative_path(emoji_font_path), std::ios::binary);
        font.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        if (font.empty()) {
          return;
        }
      }
      characters.clear();
      for (const ImWchar* range = emoji_full_ranges; *range; range += 2) {
        for (ImWchar c = range[0]; c <= range[1]; ++c) {
          characters.push_back(c);
        }
      }
      cell = std::clamp((int)std::ceil(text_size * font_density) + 2, 24, 74);
      auto* atlas = get_io().Fonts;
      atlas->TexDesiredWidth = 4096;
      block = atlas->AddCustomRectRegular(columns * cell, ((int)characters.size() + columns - 1) / columns * cell);
    }
    static void draw() {
      auto* atlas = get_io().Fonts;
      ImFontAtlasCustomRect* rect = block < 0 ? nullptr : atlas->GetCustomRectByIndex(block);
      if (!rect || !rect->IsPacked()) {
        return;
      }
      unsigned char* pixels;
      int width, height;
      atlas->GetTexDataAsRGBA32(&pixels, &width, &height);
      fan_web_draw_emojis(font.data(), characters.data(), (int)characters.size(), columns, cell,
        (unsigned int*)pixels + rect->Y * width + rect->X, width);
      atlas->TexPixelsUseColors = true;
      for (ImFont* f : atlas->Fonts) {
        f32_t size = f->FontSize, pixel = size / (cell - 2);
        f32_t top = std::round(f->Ascent - size * 0.84f); // the pictures reach from 0.84 above the line to 0.16 under it
        for (std::size_t i = 0; i < characters.size(); ++i) {
          if (!characters[i] || f->FindGlyphNoFallback((ImWchar)characters[i])) {
            continue;
          }
          f32_t x = rect->X + (int)i % columns * cell, y = rect->Y + (int)i / columns * cell;
          f->AddGlyph(nullptr, (ImWchar)characters[i], -pixel, top - pixel, size + pixel, top + size + pixel,
            x / width, y / height, (x + cell) / width, (y + cell) / height, size);
          f->Glyphs.back().Colored = 1;
        }
        // the joiner and the variation selector: drawn as nothing, not as ?
        for (ImWchar c : {(ImWchar)0x200D, (ImWchar)0xFE0F}) {
          if (!f->FindGlyphNoFallback(c)) {
            f->AddGlyph(nullptr, c, 0, 0, 0, 0, 0, 0, 0, 0, 0);
          }
        }
        f->BuildLookupTable();
      }
    }
  }

  // letters the program's fonts do not have, drawn the same way by the browser with the fonts of the computer it runs on:
  // a page can not read those, and one with the Chinese characters is too big to download
  namespace web_letters {
    static constexpr f32_t em_part = 0.78f; // of the height of a line
    static int em = 0, width = 0, height = 0, columns = 0, block = -1;
    static std::vector<unsigned int> characters;

    static void add(f32_t text_size, const ImVector<ImWchar>& more) {
      characters.clear();
      auto add_ranges = [&](const ImWchar* range) {
        for (; range && *range; range += 2) {
          for (unsigned int c = std::max<unsigned int>(range[0], 0x100); c <= range[1]; ++c) {
            characters.push_back(c);
          }
        }
      };
      add_ranges(letter_ranges);
      add_ranges(more.Data);
      // several scripts at once at a high density: drawn smaller, a texture has at most 8192 rows
      for (em = std::clamp((int)std::ceil(text_size * em_part * font_density), 16, 60);; --em) {
        width = em + em / 5 + 2;
        height = em + em * 2 / 5 + 2;
        columns = 4000 / width;
        if (em <= 16 || ((int)characters.size() + columns - 1) / columns * height <= 5500) {
          break;
        }
      }
      auto* atlas = get_io().Fonts;
      atlas->TexDesiredWidth = 4096;
      block = atlas->AddCustomRectRegular(columns * width, ((int)characters.size() + columns - 1) / columns * height);
    }
    static void draw() {
      auto* atlas = get_io().Fonts;
      ImFontAtlasCustomRect* rect = atlas->GetCustomRectByIndex(block);
      if (!rect->IsPacked()) {
        return;
      }
      unsigned char* pixels;
      int atlas_width, atlas_height;
      atlas->GetTexDataAsRGBA32(&pixels, &atlas_width, &atlas_height);
      std::vector<float> advances(characters.size());
      fan_web_draw_letters(characters.data(), (int)characters.size(), columns, width, height, em,
        (unsigned int*)pixels + rect->Y * atlas_width + rect->X, atlas_width, advances.data());
      for (ImFont* f : atlas->Fonts) {
        f32_t pixel = f->FontSize * em_part / em;
        // the cell's line is 1 + em pixels under its top
        f32_t top = std::round(f->Ascent) - (1 + em) * pixel;
        for (std::size_t i = 0; i < characters.size(); ++i) {
          if (advances[i] == 0.f || f->FindGlyphNoFallback((ImWchar)characters[i])) {
            continue;
          }
          // below 0: a mark that goes on the letter before it, its picture begins that far back
          f32_t back = std::min(advances[i], 0.f) * pixel, advance = std::max(advances[i], 0.f) * pixel;
          f32_t x = rect->X + (int)i % columns * width, y = rect->Y + (int)i / columns * height;
          f->AddGlyph(nullptr, (ImWchar)characters[i], back - pixel, top, back + (width - 1) * pixel, top + height * pixel,
            x / atlas_width, y / atlas_height, (x + width) / atlas_width, (y + height) / atlas_height, advance);
        }
        f->BuildLookupTable();
      }
    }
  }
#endif

  static void merge_letter_font(f32_t font_size, bool bold) {
    std::filesystem::path path = fan::io::file::find_relative_path(letter_font_path(bold));
    if (path.empty()) {
      return;
    }
    ImFontConfig cfg;
    cfg.MergeMode = true;
    cfg.OversampleH = 1;
    cfg.OversampleV = 1;
    cfg.PixelSnapH = true;
    cfg.RasterizerDensity = font_density;
    get_io().Fonts->AddFontFromFileTTF(path.string().c_str(), font_size, &cfg, letter_ranges);
  }

  static void merge_emoji_font(f32_t font_size, bool full) {
    static constexpr ImWchar small_ranges[] = {
      0x200D, 0x200D,   // zero width joiner and the emoji variation selector: drawn as nothing, not as ?
      0xFE0F, 0xFE0F,
      0x2600, 0x27BF,   // misc symbols, dingbats
      0x2B00, 0x2BFF,   // arrows, stars
      0x1F44D, 0x1F44E, // thumbs
      0x1F525, 0x1F525, // fire
      0x1F600, 0x1F64F, // emoticons
      0,
    };
    const ImWchar* emoji_ranges = full ? emoji_full_ranges : small_ranges;
    std::filesystem::path resolved_emoji_path = fan::io::file::find_relative_path(emoji_font_path);
    if (resolved_emoji_path.empty()) {
      return;
    }
    ImFontConfig cfg;
    cfg.MergeMode = true;
    cfg.FontBuilderFlags |= ImGuiFreeTypeBuilderFlags_LoadColor;
    cfg.GlyphMinAdvanceX = font_size;
    cfg.RasterizerDensity = font_density;
    get_io().Fonts->AddFontFromFileTTF(resolved_emoji_path.string().c_str(), font_size, &cfg, emoji_ranges);
  }

  // The built font atlas saved to disk, loaded on the next start instead of building it again: imgui 1.91 draws every
  // glyph of every size up front, about a second at the start (the first frame waited for it). Keyed by the font
  // files (path, size, time) and every setting that changes what is drawn; anything different builds it again.
  // The texture is mostly empty: runs of zero bytes are stored as a count
  namespace font_atlas_cache {
    inline constexpr const char* path = ".font_cache/atlas.bin";
    inline constexpr std::uint32_t magic = 0x31434146; // "FAC1"

    inline void stamp(std::string& key, const std::filesystem::path& file) {
      std::error_code ec;
      key += file.string();
      key += '|';
      if (!file.empty()) {
        key += std::to_string(std::filesystem::file_size(file, ec));
        key += '|';
        key += std::to_string((long long)std::filesystem::last_write_time(file, ec).time_since_epoch().count());
      }
      key += ';';
    }

    template <typename T> void put(std::string& out, const T& value) {
      out.append((const char*)&value, sizeof(T));
    }
    inline void put_bytes(std::string& out, const void* data, std::size_t size) {
      put(out, (std::uint64_t)size);
      out.append((const char*)data, size);
    }
    struct reader_t {
      const std::string& in;
      std::size_t at = 0;
      bool ok = true;
      template <typename T> T get() {
        T value{};
        if (at + sizeof(T) > in.size()) { ok = false; return value; }
        std::memcpy(&value, in.data() + at, sizeof(T));
        at += sizeof(T);
        return value;
      }
      const char* bytes(std::size_t& size) {
        size = (std::size_t)get<std::uint64_t>();
        if (!ok || size > in.size() - at) { ok = false; return nullptr; }
        const char* p = in.data() + at;
        at += size;
        return p;
      }
    };

    // zero runs: [u32 zeros][u32 literal count][literal bytes] ...
    inline void put_pixels(std::string& out, const unsigned char* data, std::size_t size) {
      put(out, (std::uint64_t)size);
      std::size_t i = 0;
      while (i < size) {
        std::size_t zeros = 0;
        while (i + zeros < size && data[i + zeros] == 0 && zeros < 0xFFFFFFFFu) { ++zeros; }
        i += zeros;
        std::size_t lit = 0;
        // a literal run ends at 16 zeros in a row (shorter zero runs cost more as their own run than inline)
        while (i + lit < size && lit < 0xFFFFFFF0u) {
          if (data[i + lit] == 0) {
            std::size_t z = 0;
            while (i + lit + z < size && data[i + lit + z] == 0 && z < 16) { ++z; }
            if (z >= 16 || i + lit + z >= size) { break; }
            lit += z;
            continue;
          }
          ++lit;
        }
        put(out, (std::uint32_t)zeros);
        put(out, (std::uint32_t)lit);
        out.append((const char*)data + i, lit);
        i += lit;
      }
    }
    inline bool get_pixels(reader_t& r, unsigned char* data, std::size_t size) {
      if (r.get<std::uint64_t>() != size || !r.ok) { return false; }
      std::size_t i = 0;
      while (i < size) {
        std::uint32_t zeros = r.get<std::uint32_t>(), lit = r.get<std::uint32_t>();
        if (!r.ok || zeros > size - i || lit > size - i - zeros || r.at + lit > r.in.size()) { return false; }
        std::memset(data + i, 0, zeros);
        i += zeros;
        std::memcpy(data + i, r.in.data() + r.at, lit);
        r.at += lit;
        i += lit;
      }
      return true;
    }

    // after a build: the atlas and its fonts' glyphs, under the key
    inline void save(const std::string& key) {
      ImFontAtlas* atlas = get_io().Fonts;
      if (!atlas->TexReady || (!atlas->TexPixelsAlpha8 && !atlas->TexPixelsRGBA32)) { return; }
      for (const auto& rect : atlas->CustomRects) {
        if (rect.Font) { return; } // glyphs drawn by the program itself: not kept
      }
      std::string out;
      put(out, magic);
      put_bytes(out, key.data(), key.size());
      put(out, atlas->TexWidth);
      put(out, atlas->TexHeight);
      put(out, atlas->TexUvScale);
      put(out, atlas->TexUvWhitePixel);
      put_bytes(out, atlas->TexUvLines, sizeof(atlas->TexUvLines));
      put(out, (std::uint8_t)atlas->TexPixelsUseColors);
      put(out, atlas->PackIdMouseCursors);
      put(out, atlas->PackIdLines);
      put_bytes(out, atlas->CustomRects.Data, (std::size_t)atlas->CustomRects.Size * sizeof(ImFontAtlasCustomRect));
      std::size_t texels = (std::size_t)atlas->TexWidth * atlas->TexHeight;
      put(out, (std::uint8_t)(atlas->TexPixelsAlpha8 != nullptr));
      if (atlas->TexPixelsAlpha8) { put_pixels(out, atlas->TexPixelsAlpha8, texels); }
      put(out, (std::uint8_t)(atlas->TexPixelsRGBA32 != nullptr));
      if (atlas->TexPixelsRGBA32) { put_pixels(out, (const unsigned char*)atlas->TexPixelsRGBA32, texels * 4); }
      put(out, (std::uint32_t)atlas->Fonts.Size);
      for (ImFont* font : atlas->Fonts) {
        put(out, font->FontSize);
        put(out, font->Ascent);
        put(out, font->Descent);
        put(out, font->MetricsTotalSurface);
        put_bytes(out, font->Glyphs.Data, (std::size_t)font->Glyphs.Size * sizeof(ImFontGlyph));
      }
      std::error_code ec;
      std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
      std::string temp = std::string(path) + ".tmp";
      {
        std::ofstream file(temp, std::ios::binary | std::ios::trunc);
        file.write(out.data(), (std::streamsize)out.size());
        if (!file) { file.close(); std::filesystem::remove(temp, ec); return; }
      }
      std::filesystem::rename(temp, path, ec);
    }

    // instead of a build, with the fonts added as for one: true when the saved atlas has the same key and fits them
    inline bool load(const std::string& key) {
      std::ifstream file(path, std::ios::binary);
      if (!file) { return false; }
      std::string in((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
      reader_t r{in};
      if (r.get<std::uint32_t>() != magic) { return false; }
      std::size_t key_size = 0;
      const char* saved_key = r.bytes(key_size);
      if (!r.ok || std::string_view(saved_key, key_size) != key) { return false; }
      ImFontAtlas* atlas = get_io().Fonts;
      int width = r.get<int>(), height = r.get<int>();
      ImVec2 uv_scale = r.get<ImVec2>(), uv_white = r.get<ImVec2>();
      std::size_t lines_size = 0;
      const char* lines = r.bytes(lines_size);
      bool use_colors = r.get<std::uint8_t>() != 0;
      int pack_cursors = r.get<int>(), pack_lines = r.get<int>();
      std::size_t rects_size = 0;
      const char* rects = r.bytes(rects_size);
      if (!r.ok || width <= 0 || height <= 0 || width > 32768 || height > 32768 || lines_size != sizeof(atlas->TexUvLines) ||
        rects_size % sizeof(ImFontAtlasCustomRect) != 0) {
        return false;
      }
      std::size_t texels = (std::size_t)width * height;
      unsigned char* alpha = nullptr;
      unsigned int* rgba = nullptr;
      auto fail = [&] { IM_FREE(alpha); IM_FREE(rgba); return false; };
      if (r.get<std::uint8_t>()) {
        alpha = (unsigned char*)IM_ALLOC(texels);
        if (!get_pixels(r, alpha, texels)) { return fail(); }
      }
      if (r.get<std::uint8_t>()) {
        rgba = (unsigned int*)IM_ALLOC(texels * 4);
        if (!get_pixels(r, (unsigned char*)rgba, texels * 4)) { return fail(); }
      }
      if (!r.ok || (!alpha && !rgba) || r.get<std::uint32_t>() != (std::uint32_t)atlas->Fonts.Size || !r.ok) { return fail(); }
      struct font_data_t { float size, ascent, descent; int surface; const char* glyphs; std::size_t glyphs_size; };
      std::vector<font_data_t> fonts_data(atlas->Fonts.Size);
      for (auto& f : fonts_data) {
        f.size = r.get<float>();
        f.ascent = r.get<float>();
        f.descent = r.get<float>();
        f.surface = r.get<int>();
        f.glyphs = r.bytes(f.glyphs_size);
        if (!r.ok || f.glyphs_size == 0 || f.glyphs_size % sizeof(ImFontGlyph) != 0) { return fail(); }
      }
      if (r.at != in.size()) { return fail(); }
      // what ImFontAtlas::Build() leaves, from the saved one
      atlas->ClearTexData();
      atlas->TexWidth = width;
      atlas->TexHeight = height;
      atlas->TexUvScale = uv_scale;
      atlas->TexUvWhitePixel = uv_white;
      std::memcpy(atlas->TexUvLines, lines, lines_size);
      atlas->TexPixelsUseColors = use_colors;
      atlas->TexPixelsAlpha8 = alpha;
      atlas->TexPixelsRGBA32 = rgba;
      atlas->PackIdMouseCursors = pack_cursors;
      atlas->PackIdLines = pack_lines;
      atlas->CustomRects.resize((int)(rects_size / sizeof(ImFontAtlasCustomRect)));
      std::memcpy(atlas->CustomRects.Data, rects, rects_size);
      for (int i = 0; i < atlas->Fonts.Size; ++i) {
        ImFont* font = atlas->Fonts[i];
        const auto& f = fonts_data[i];
        font->ClearOutputData();
        font->FontSize = f.size;
        font->ContainerAtlas = atlas;
        font->Ascent = f.ascent;
        font->Descent = f.descent;
        font->MetricsTotalSurface = f.surface;
        font->Glyphs.resize((int)(f.glyphs_size / sizeof(ImFontGlyph)));
        std::memcpy(font->Glyphs.Data, f.glyphs, f.glyphs_size);
        font->BuildLookupTable();
      }
      atlas->TexReady = true;
      return true;
    }
  }

  // Chinese text: a CJK font from the system merged into the regular and bold fonts while the language needs it.
  // imgui 1.91 rasterizes every glyph at every size up front, so not the whole CJK block: every size up to 36 gets
  // only the characters the language's strings use, and the size the text is drawn at also gets the common
  // characters (ImGui's 2500 most used simplified ones) so chat and names show
  struct cjk_font_t {
    std::string path;
    int index = 0;
  };

  static bool is_cjk(std::uint32_t c) {
    return (c >= 0x2E80 && c <= 0x9FFF) || (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFAFF) ||
      (c >= 0xFE30 && c <= 0xFE4F) || (c >= 0xFF00 && c <= 0xFFEF);
  }

  static bool text_needs_cjk(const std::string& text) {
    const char* p = text.c_str();
    const char* end = p + text.size();
    while (p < end) {
      unsigned int c = 0;
      int n = ImTextCharFromUtf8(&c, p, end);
      if (n <= 0) {
        break;
      }
      if (is_cjk(c)) {
        return true;
      }
      p += n;
    }
    return false;
  }

#if !defined(_WIN32)
  // a font file of the system by how its name starts, the regular one of a family. The folders are looked through once,
  // when a text first needs it
  static std::string find_system_font(std::string_view name) {
    static const std::vector<std::filesystem::path> all = [] {
      std::vector<std::filesystem::path> found;
      std::vector<std::string> folders = {"/usr/share/fonts", "/usr/local/share/fonts", "/run/current-system/sw/share/X11/fonts"};
      if (const char* home = std::getenv("HOME")) {
        folders.push_back(std::string(home) + "/.local/share/fonts");
        folders.push_back(std::string(home) + "/.fonts");
        folders.push_back(std::string(home) + "/.nix-profile/share/fonts");
      }
      for (const auto& folder : folders) {
        std::error_code ec;
        std::filesystem::recursive_directory_iterator it(folder, std::filesystem::directory_options::skip_permission_denied, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
          auto type = it->path().extension();
          if (type == ".ttf" || type == ".otf" || type == ".ttc") {
            found.push_back(it->path());
          }
        }
      }
      return found;
    }();
    const std::filesystem::path* best = nullptr;
    int best_score = 0;
    for (const auto& path : all) {
      std::string file = path.stem().string();
      if (!file.starts_with(name)) {
        continue;
      }
      // Regular, else the whole family in one file, else whatever there is. The shortest name of those: not a condensed one
      int score = 1000 - (int)std::min<std::size_t>(file.size(), 200);
      score += file.contains("Regular") ? 2000 : file.contains("Bold") || file.contains("Italic") || file.contains("Oblique") ||
        file.contains("Light") || file.contains("Thin") || file.contains("Black") ? 0 : 1500;
      if (score > best_score) {
        best_score = score;
        best = &path;
      }
    }
    return best ? best->string() : std::string();
  }
#endif

  static cjk_font_t find_cjk_font() {
    // a font put next to the program wins: fonts/cjk.ttf, .otf or .ttc
    for (const char* own : {"fonts/cjk.ttf", "fonts/cjk.otf", "fonts/cjk.ttc"}) {
      std::filesystem::path p = fan::io::file::find_relative_path(own);
      if (!p.empty()) {
        return {p.string(), 0};
      }
    }
    static const cjk_font_t system_fonts[] = {
#if defined(_WIN32)
      {"C:/Windows/Fonts/msyh.ttc", 0},     // Microsoft YaHei, in every Windows since 7
      {"C:/Windows/Fonts/Deng.ttf", 0},
      {"C:/Windows/Fonts/simhei.ttf", 0},
      {"C:/Windows/Fonts/simsun.ttc", 0},
      {"C:/Windows/Fonts/YuGothR.ttc", 0},
      {"C:/Windows/Fonts/msgothic.ttc", 0},
#elif defined(__APPLE__)
      {"/System/Library/Fonts/PingFang.ttc", 0},
      {"/System/Library/Fonts/STHeiti Medium.ttc", 0},
#else
      // the Noto Sans CJK collections hold JP, KR, SC, TC, HK in that order: 2 is simplified Chinese
      {"/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 2},
      {"/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2},
      {"/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc", 2},
      {"/usr/share/fonts/noto/NotoSansCJK-Regular.ttc", 2},
      {"/run/current-system/sw/share/X11/fonts/NotoSansCJK-Regular.ttc", 2},
      {"/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Regular.otf", 0},
      {"/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc", 0},
      {"/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0},
      {"/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttc", 0},
      {"/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0},
#endif
    };
    for (const auto& f : system_fonts) {
      std::error_code ec;
      if (std::filesystem::is_regular_file(f.path, ec)) {
        return f;
      }
    }
  #if !defined(_WIN32) && !defined(__APPLE__)
    for (const char* name : {"NotoSansCJK", "NotoSansSC", "SourceHanSans", "wqy", "DroidSansFallback"}) {
      if (std::string path = find_system_font(name); !path.empty()) {
        return {path, path.ends_with(".ttc") && path.contains("NotoSansCJK") ? 2 : 0};
      }
    }
  #endif
    return {};
  }

  // Text in any other script: a chat message, a translation, a name. No font of the program has those letters and one with
  // all of them would be huge, so they come from the computer's own fonts once such a text is drawn. imgui says when it
  // has no glyph for a character (missing_character): what its script needs is added to the font the text is drawn with
  // and the atlas is made again before the next frame. The other fonts use the same pictures (share_glyphs). Which
  // characters came is kept beside the font cache, so the next start has them at once
  namespace script_fonts {
    struct script_t {
      const char* name;
      std::array<ImWchar, 9> ranges;             // all of them are loaded with the first
      std::array<const char*, 3> windows, linux_; // a file, how the name of one starts
    };
    static constexpr script_t scripts[] = {
      {"Hangul", {}, {"malgun.ttf"}, {}}, // too many for all of them: see add_ranges
      {"Greek, Cyrillic", {0x0370, 0x052F, 0x1F00, 0x1FFF}, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSans-", "DejaVuSans"}},
      {"Armenian", {0x0530, 0x058F}, {"segoeui.ttf", "sylfaen.ttf"}, {"NotoSansArmenian", "DejaVuSans"}},
      {"Hebrew", {0x0590, 0x05FF, 0xFB1D, 0xFB4F}, {"segoeui.ttf", "tahoma.ttf"}, {"NotoSansHebrew", "DejaVuSans"}},
      {"Arabic", {0x0600, 0x06FF, 0x0750, 0x077F, 0xFB50, 0xFDFF, 0xFE70, 0xFEFC}, {"segoeui.ttf", "tahoma.ttf"},
        {"NotoSansArabic", "NotoNaskhArabic", "DejaVuSans"}},
      {"Devanagari", {0x0900, 0x097F}, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansDevanagari", "Lohit-Devanagari"}},
      {"Bengali", {0x0980, 0x09FF}, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansBengali", "Lohit-Bengali"}},
      {"Gurmukhi", {0x0A00, 0x0A7F}, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansGurmukhi"}},
      {"Gujarati", {0x0A80, 0x0AFF}, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansGujarati"}},
      {"Tamil", {0x0B80, 0x0BFF}, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansTamil", "Lohit-Tamil"}},
      {"Telugu", {0x0C00, 0x0C7F}, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansTelugu"}},
      {"Kannada", {0x0C80, 0x0CFF}, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansKannada"}},
      {"Malayalam", {0x0D00, 0x0D7F}, {"Nirmala.ttc", "Nirmala.ttf"}, {"NotoSansMalayalam"}},
      {"Thai", {0x0E00, 0x0E7F}, {"LeelawUI.ttf", "tahoma.ttf"}, {"NotoSansThai", "NotoSerifThai", "Loma"}},
      {"Georgian", {0x10A0, 0x10FF}, {"segoeui.ttf", "sylfaen.ttf"}, {"NotoSansGeorgian", "DejaVuSans"}},
      // the rest one by one: symbols, arrows, rare Latin letters
      {"other", {}, {"segoeui.ttf"}, {"DejaVuSans", "NotoSans-"}},
      {"symbols", {}, {"seguisym.ttf"}, {"NotoSansSymbols2", "NotoSansSymbols", "FreeSans"}},
    };
    inline constexpr std::size_t hangul = 0, other = std::size(scripts) - 2, symbols = std::size(scripts) - 1;
    inline constexpr const char* path = ".font_cache/characters.txt";
    inline constexpr std::size_t most = 3000; // characters kept

    static std::set<std::uint32_t> seen; // drawn while no font had them, all since the first start
    static std::vector<bool> asked;
    static bool pending = false;
    static double loaded_at = -100;
    // kept while the atlas has them
    static std::map<std::string, std::vector<unsigned char>> files;
    static ImVector<ImWchar> ranges[std::size(scripts)];

    static bool is_hangul(std::uint32_t c) {
      return (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0x1100 && c <= 0x11FF) || (c >= 0x3130 && c <= 0x318F);
    }
    static bool is_kana(std::uint32_t c) {
      return (c >= 0x3041 && c <= 0x30FF) || (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9F);
    }
    static bool is_han(std::uint32_t c) { return is_cjk(c) && !is_hangul(c) && !is_kana(c); }
    static bool any(auto is) { return std::ranges::any_of(seen, is); }

    static std::size_t script_of(std::uint32_t c) {
      if (is_hangul(c)) {
        return hangul;
      }
      for (std::size_t i = 0; i < std::size(scripts); ++i) {
        for (std::size_t r = 0; scripts[i].ranges[r]; r += 2) {
          if (c >= scripts[i].ranges[r] && c <= scripts[i].ranges[r + 1]) {
            return i;
          }
        }
      }
      return other;
    }

    // from imgui while it draws, each character once
    static void missing_character(ImWchar c) {
      // controls, private ones, the sign for broken text. Emojis have their own font
      if (c < 0xA0 || c >= 0x20000 || (c >= 0xD800 && c <= 0xF8FF) || (c >= 0xFFF0 && c <= 0xFFFF) || (c >= 0xFE00 && c <= 0xFE0F) ||
        (c >= 0x1F000 && c <= 0x1FAFF)) {
        return;
      }
      if (asked.empty()) {
        asked.resize(0x20000);
      }
      if (asked[c] || seen.size() >= most) {
        return;
      }
      asked[c] = true;
      if (seen.insert(c).second) {
        pending = true;
      }
    }

    static void load() {
      static bool loaded = false;
      if (std::exchange(loaded, true)) {
        return;
      }
      std::ifstream file(path);
      for (std::uint32_t c; seen.size() < most && file >> std::hex >> c;) {
        if (c >= 0xA0 && c < 0x20000) {
          seen.insert(c);
        }
      }
      GImFontMissingGlyph = missing_character;
    }
    static void save() {
      static std::size_t saved = 0;
      if (seen.size() == saved) {
        return;
      }
      saved = seen.size();
      std::error_code ec;
      std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
      std::ofstream file(path, std::ios::trunc);
      for (std::uint32_t c : seen) {
        file << std::hex << c << '\n';
      }
    }

    static void add_hangul(ImFontGlyphRangesBuilder& builder) {
      ImWchar c = 0xAC00;
      for (unsigned char step : hangul_common_steps) {
        builder.AddChar(c += step);
      }
      for (c = 0x3131; c <= 0x3163; ++c) {
        builder.AddChar(c);
      }
    }
    // the ones of the Chinese font: the common characters of what was seen
    static void add_cjk(ImFontGlyphRangesBuilder& builder) {
      auto* atlas = get_io().Fonts;
      if (any(is_han)) {
        builder.AddRanges(atlas->GetGlyphRangesChineseSimplifiedCommon());
      }
      if (any(is_kana)) {
        builder.AddRanges(atlas->GetGlyphRangesJapanese());
      }
      if (any(is_hangul)) {
        add_hangul(builder); // those it has, the others come from the Korean font
      }
      for (std::uint32_t c : seen) {
        if (is_cjk(c)) {
          builder.AddChar((ImWchar)c);
        }
      }
    }
    // what each script's font is asked for, nothing for one that was not seen
    static void make_ranges() {
      std::array<bool, std::size(scripts)> used {};
      std::array<ImFontGlyphRangesBuilder, std::size(scripts)> builders;
      for (std::uint32_t c : seen) {
        if (is_cjk(c) && !is_hangul(c)) {
          continue;
        }
        std::size_t s = script_of(c);
        used[s] = true;
        builders[s].AddChar((ImWchar)c);
        if (s == other) {
          used[symbols] = true;
          builders[symbols].AddChar((ImWchar)c);
        }
      }
      for (std::size_t s = 0; s < std::size(scripts); ++s) {
        ranges[s].clear();
        if (!used[s]) {
          continue;
        }
        if (s == hangul) {
          add_hangul(builders[s]);
        }
        if (scripts[s].ranges[0]) {
          builders[s].AddRanges(scripts[s].ranges.data());
        }
        builders[s].BuildRanges(&ranges[s]);
      }
    }

  #if !defined(FAN_WEB_ENGINE)
    static std::string find(const script_t& script) {
    #if defined(_WIN32)
      for (const char* name : script.windows) {
        std::string file = name ? std::string("C:/Windows/Fonts/") + name : std::string();
        std::error_code ec;
        if (name && std::filesystem::is_regular_file(file, ec)) {
          return file;
        }
      }
    #else
      for (const char* name : script.linux_) {
        if (std::string file = name ? find_system_font(name) : std::string(); !file.empty()) {
          return file;
        }
      }
    #endif
      return {};
    }
    // into the font added last. The atlas was cleared before: nothing points at the files of the last time
    static void merge(f32_t font_size, std::string& cache_stamp) {
      std::map<std::string, std::vector<unsigned char>> before = std::exchange(files, {});
      for (std::size_t s = 0; s < std::size(scripts); ++s) {
        if (ranges[s].empty()) {
          continue;
        }
        std::string file = find(scripts[s]);
        if (file.empty()) {
          if (s != symbols && s != hangul) {
            fan::print(std::string("no font found on this computer for: ") + scripts[s].name);
          }
          continue;
        }
        auto& data = files[file];
        if (data.empty()) {
          if (auto had = before.find(file); had != before.end()) {
            data = std::move(had->second);
          }
          else {
            std::ifstream in(file, std::ios::binary);
            data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
          }
        }
        if (data.empty()) {
          continue;
        }
        ImFontConfig cfg;
        cfg.MergeMode = true;
        cfg.OversampleH = 1;
        cfg.OversampleV = 1;
        cfg.PixelSnapH = true;
        cfg.RasterizerDensity = font_density;
        cfg.FontDataOwnedByAtlas = false;
        get_io().Fonts->AddFontFromMemoryTTF(data.data(), (int)data.size(), font_size, &cfg, ranges[s].Data);
        cache_stamp += file + "|" + std::to_string(data.size()) + ";";
      }
    }
  #endif

    // after a build: characters only the text's font has, for the others from the same pictures, larger or smaller
    static void share_glyphs(ImFont* from) {
      // what says where a text goes or may break: drawn as nothing, not as ?
      static constexpr ImWchar unseen[] = {0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
        0x2060, 0x2066, 0x2067, 0x2068, 0x2069, 0xFE0E, 0xFE0F, 0xFEFF};
      for (ImFont* f : get_io().Fonts->Fonts) {
        for (ImWchar c : unseen) {
          if (!f->FindGlyphNoFallback(c)) {
            f->AddGlyph(nullptr, c, 0, 0, 0, 0, 0, 0, 0, 0, 0);
          }
        }
        if (from && f != from) {
          f32_t scale = f->FontSize / from->FontSize, line = std::round(f->Ascent), from_line = std::round(from->Ascent);
          for (const ImFontGlyph& glyph : from->Glyphs) {
            if (glyph.Codepoint < 0xA0 || f->FindGlyphNoFallback((ImWchar)glyph.Codepoint)) {
              continue;
            }
            ImFontGlyph copy = glyph;
            copy.X0 *= scale;
            copy.X1 *= scale;
            copy.Y0 = line + (glyph.Y0 - from_line) * scale;
            copy.Y1 = line + (glyph.Y1 - from_line) * scale;
            copy.AdvanceX *= scale;
            f->Glyphs.push_back(copy);
          }
        }
        f->BuildLookupTable();
      }
    }
  }

  // what the fonts were last built for: a language change that needs other glyphs builds them again
  static std::string& fonts_glyph_text() {
    static std::string text;
    return text;
  }

  static std::string wanted_glyph_text() {
    std::string text = fan::i18n::all_text();
    return text_needs_cjk(text) ? text : std::string();
  }

  void load_font_family(void (*custom_font_cb)(f32_t) = nullptr) {
    auto& io = get_io();
    io.Fonts->Clear();
#if defined(IMGUI_ENABLE_FREETYPE)
    io.Fonts->FontBuilderIO = ImGuiFreeType::GetBuilderForFreeType();
#endif
    io.Fonts->FontBuilderFlags |= ImGuiFreeTypeBuilderFlags_LoadColor | ImGuiFreeTypeBuilderFlags_LightHinting;
    // subpixel text: no baked line texture, its see-through texels are white with alpha 0, which the subpixel shader
    // reads as fully covered glyph texels. Anti-aliased lines are then made of triangles, the same look
    if (font_subpixel && subpixel_supported()) {
      io.Fonts->Flags |= ImFontAtlasFlags_NoBakedLines;
    }
    else {
      io.Fonts->Flags &= ~ImFontAtlasFlags_NoBakedLines;
    }
  #if !defined(FAN_WASM) && defined(IMGUI_ENABLE_FREETYPE)
    // the backend draws the atlas the subpixel way only while it has subpixel glyphs: leaving the subpixel text
    // turned the ordinary atlas' see-through texels into white boxes around every letter
    ImGui_ImplVulkan_SetSubpixelAtlas(font_subpixel && subpixel_supported());
  #elif defined(FAN_WASM)
    ImGui_ImplWGPU_SetSubpixelAtlas(font_subpixel && subpixel_supported(), font_subpixel_bgr);
  #endif

    auto& paths = get_font_paths();
    auto& fonts = get_font_array();

    // resolve once: the app may be started from a folder other than the one holding fonts/ (a dev build run from
    // the repository root, for example). find_relative_path also checks the executable's folder and its parents
    std::array<std::filesystem::path, font::count> resolved_paths;
    for (int t = 0; t < font::count; ++t) {
      if (!paths[t].empty()) {
        resolved_paths[t] = fan::io::file::find_relative_path(paths[t]);
      }
    }

    // the size the text is drawn at (the default one with the text size setting), and two steps either way so the
    // Ctrl +/- steps keep every emoji: those sizes get the full emoji set
    std::size_t text_index = default_font_size_index;
    {
      f32_t wanted_size = font_sizes[default_font_size_index] * font_scale;
      for (std::size_t i = 0; i < std::size(font_sizes); ++i) {
        if (font_sizes[i] < wanted_size) {
          text_index = i;
        }
      }
    }

    font_density = wanted_font_density();
    fonts_glyph_text() = wanted_glyph_text();
    // Chinese: its strings' characters, the language names and, at the text size, the common set
    std::string glyph_text = fonts_glyph_text();
    for (const auto& language : fan::i18n::languages) {
      glyph_text += language.name;
    }
    script_fonts::load();
    script_fonts::save();
    script_fonts::make_ranges();
    // the letters of other scripts go into the font of the text, the largest of up to 36 when that is larger
    std::size_t script_index = text_index;
    while (script_index > 0 && font_sizes[script_index] > 36) {
      --script_index;
    }
    bool full_set = !fonts_glyph_text().empty();
  #if defined(_WIN32)
    bool cjk_seen = script_fonts::any([](std::uint32_t c) { return is_cjk(c) && !script_fonts::is_hangul(c); }); // those have a font of their own
  #else
    bool cjk_seen = script_fonts::any(is_cjk);
  #endif
    // kept until the next load: the atlas reads the ranges when it builds, and the font file is shared by every size
    // (AddFontFromFileTTF would keep its own copy of a 20 MB file for each one)
    static ImVector<ImWchar> cjk_ranges_small, cjk_ranges_full;
    static std::string cjk_data_path;
    static std::vector<unsigned char> cjk_data;
    cjk_ranges_small.clear();
    cjk_ranges_full.clear();
    cjk_font_t cjk;
  #if defined(FAN_WEB_ENGINE)
    bool cjk_letters = full_set || cjk_seen; // web_letters draws them
  #else
    if (full_set || cjk_seen) {
      cjk = find_cjk_font();
      if (cjk.path.empty()) {
        fan::print("no font with Chinese characters found, put one at fonts/cjk.ttf");
      }
      else if (cjk.path != cjk_data_path) {
        std::ifstream file(cjk.path, std::ios::binary);
        cjk_data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        cjk_data_path = cjk_data.empty() ? std::string() : cjk.path;
        if (cjk_data.empty()) {
          cjk.path.clear();
        }
      }
    }
    else {
      // the atlas was cleared above: nothing points at the file any more
      cjk_data = {};
      cjk_data_path.clear();
    }
    bool cjk_letters = !cjk.path.empty();
  #endif
    if (cjk_letters) {
      ImFontGlyphRangesBuilder builder;
      if (full_set) {
        builder.AddText(glyph_text.c_str());
      }
      builder.AddText("\xe3\x80\x81\xe3\x80\x82\xef\xbc\x8c\xef\xbc\x9a\xef\xbc\x9f\xef\xbc\x81\xef\xbc\x88\xef\xbc\x89\xe2\x80\x9c\xe2\x80\x9d\xe3\x80\x8a\xe3\x80\x8b");   // 、。，：？！（）“”《》
      builder.BuildRanges(&cjk_ranges_small);
      if (full_set) {
        builder.AddRanges(io.Fonts->GetGlyphRangesChineseSimplifiedCommon());
      }
      script_fonts::add_cjk(builder);
      builder.BuildRanges(&cjk_ranges_full);
    }
    auto merge_cjk = [&](f32_t font_size, bool full) {
      if (cjk.path.empty() || (!full && !full_set)) {
        return; // the others get theirs from the text's font (share_glyphs)
      }
      ImFontConfig cjk_cfg;
      cjk_cfg.MergeMode = true;
      cjk_cfg.FontNo = cjk.index;
      cjk_cfg.OversampleH = 1;
      cjk_cfg.OversampleV = 1;
      cjk_cfg.PixelSnapH = true;
      cjk_cfg.RasterizerDensity = font_density;
      cjk_cfg.FontDataOwnedByAtlas = false;
      io.Fonts->AddFontFromMemoryTTF(cjk_data.data(), (int)cjk_data.size(), font_size, &cjk_cfg,
        full ? cjk_ranges_full.Data : cjk_ranges_small.Data);
    };

    // only the sizes asked for (fonts_wanted), and always the text's own
    load_fonts_wanted();
    auto& wanted_sizes = fonts_wanted();
    wanted_sizes[font::regular][text_index] = true;
    wanted_sizes[font::regular][script_index] = true;
    std::string script_stamp;
    save_fonts_wanted();
    for (std::size_t i = 0; i < std::size(font_sizes); ++i) {
      f32_t font_size = font_sizes[i] * 2.f;

      ImFontConfig cfg;
      // big letters are fine enough as they are: at most about 160 real pixels high, the atlas has to fit a texture
      f32_t density = std::clamp(160.f / font_size, 1.f, font_density);
      cfg.OversampleH = density >= 2.f ? 1 : 3;
    #if defined(FAN_WASM)
      // subpixel text takes each colour from its own third of a pixel. Big letters go without, the atlas has to fit
      if (font_subpixel && subpixel_supported() && font_size * density <= 64.f) {
        cfg.OversampleH = 3;
      }
    #endif
      cfg.OversampleV = 1;
      cfg.PixelSnapH = true;
      cfg.RasterizerMultiply = font_weight;
      cfg.RasterizerDensity = density;
      if (font_subpixel && subpixel_supported()) {
        cfg.FontBuilderFlags |= ImGuiFreeTypeBuilderFlags_SubpixelLcd;
        if (font_subpixel_bgr) {
          cfg.FontBuilderFlags |= ImGuiFreeTypeBuilderFlags_SubpixelBgr;
        }
      }

      for (int t = 0; t < font::count; ++t) {
        if (!wanted_sizes[t][i]) {
          continue;
        }
        std::error_code font_ec;
        if (!resolved_paths[t].empty() && std::filesystem::is_regular_file(resolved_paths[t], font_ec)) {
          fonts[t][i] = io.Fonts->AddFontFromFileTTF(resolved_paths[t].string().c_str(), font_size, &cfg, text_ranges);
          // merge mode targets the most recently added font; regular text only, and only up
          // to size 36 to keep the atlas small
        #if !defined(FAN_WEB_ENGINE)
          if (emojis_enabled && t == font::regular && font_sizes[i] <= 36) {
            bool full = i + 2 >= text_index && i <= text_index + 2;
            merge_emoji_font(font_size, full);
          }
          if ((t == font::regular || t == font::bold) && i + 2 >= text_index && i <= text_index + 2) {
            merge_letter_font(font_size, t == font::bold);
          }
        #endif
          if ((t == font::regular || t == font::bold) && font_sizes[i] <= 36) {
            merge_cjk(font_size, t == font::regular && i == script_index);
          }
        #if !defined(FAN_WEB_ENGINE)
          if (t == font::regular && i == script_index) {
            script_fonts::merge(font_size, script_stamp);
          }
        #endif
        }
      }
      if (custom_font_cb) {
        custom_font_cb(font_size);
      }
    }

    // the saved atlas when nothing that changes it changed (font_atlas_cache), else built and saved. Not with
    // fonts added by the program's own callback: what it adds is not in the key
    std::string cache_key;
    if (!custom_font_cb) {
      cache_key = "v4|" IMGUI_VERSION "|" + std::to_string(sizeof(ImFontGlyph)) + "|" + std::to_string(sizeof(ImFontAtlasCustomRect)) + "|";
      for (int t = 0; t < font::count; ++t) {
        font_atlas_cache::stamp(cache_key, resolved_paths[t]);
      }
      font_atlas_cache::stamp(cache_key, emojis_enabled ? fan::io::file::find_relative_path("fonts/twemoji/twemoji.ttf") : std::filesystem::path());
      font_atlas_cache::stamp(cache_key, cjk.path);
      font_atlas_cache::stamp(cache_key, fan::io::file::find_relative_path(letter_font_path(false)));
      font_atlas_cache::stamp(cache_key, fan::io::file::find_relative_path(letter_font_path(true)));
      cache_key += std::to_string(cjk.index) + "|" + std::to_string(font_weight) + "|" + std::to_string(font_density) + "|" + std::to_string(font_subpixel && subpixel_supported()) +
        std::to_string(font_subpixel_bgr) + std::to_string(emojis_enabled) + "|" + std::to_string(text_index) + "|" +
        std::to_string(io.Fonts->Flags) + "|" + std::to_string(io.Fonts->FontBuilderFlags) + "|" + std::to_string(io.Fonts->TexGlyphPadding) + "|" +
        std::to_string(std::size(font_sizes)) + "|" + glyph_text + "|" + std::to_string(io.Fonts->ConfigData.Size) + "|";
      cache_key += script_stamp;
      for (std::uint32_t c : script_fonts::seen) {
        cache_key += std::to_string(c) + ",";
      }
      for (const auto& type : wanted_sizes) {
        for (bool on : type) {
          cache_key += on ? '1' : '0';
        }
      }
    }
  #if defined(FAN_WEB_ENGINE)
    // nothing is saved: the files of a page are kept in the browser's storage, slower than drawing it all again
    cache_key.clear();
    if (emojis_enabled) {
      web_emojis::add(font_sizes[text_index] * 2.f);
    }
    ImFontGlyphRangesBuilder web_builder;
    for (const auto& ranges : script_fonts::ranges) {
      if (!ranges.empty()) {
        web_builder.AddRanges(ranges.Data);
      }
    }
    if (!cjk_ranges_full.empty()) {
      web_builder.AddRanges(cjk_ranges_full.Data);
    }
    // web_letters has these by itself
    for (const ImWchar* range = letter_ranges; *range; range += 2) {
      for (ImWchar c = range[0]; c <= range[1]; ++c) {
        web_builder.UsedChars[c >> 5] &= ~(1u << (c & 31));
      }
    }
    static ImVector<ImWchar> web_ranges;
    web_ranges.clear();
    web_builder.BuildRanges(&web_ranges);
    web_letters::add(font_sizes[text_index] * 2.f, web_ranges);
  #endif
    if (cache_key.empty() || !font_atlas_cache::load(cache_key)) {
      build_fonts();
    #if defined(FAN_WEB_ENGINE)
      if (emojis_enabled) {
        web_emojis::draw();
      }
      web_letters::draw();
    #endif
      script_fonts::share_glyphs(fonts[font::regular][script_index]);
      if (!cache_key.empty()) {
        font_atlas_cache::save(cache_key);
      }
    }
    std::size_t default_index = default_font_size_index;
    f32_t wanted = font_sizes[default_font_size_index] * font_scale;
    for (std::size_t i = 0; i < std::size(font_sizes); ++i) {
      if (font_sizes[i] < wanted) {
        default_index = i;
      }
    }
    io.FontDefault = fonts[font::regular][default_index];
    if (!io.FontDefault) {
      // the font files could not be found; ImGui's built-in font still lets the text size setting work
      io.FontGlobalScale = font_scale;
    }
  }

  void init_fonts() {
    load_font_family();
  }

  static bool& fonts_reload_pending() {
    static bool pending = false;
    return pending;
  }

  void reload_fonts() {
    fonts_reload_pending() = true;
  }

  static std::uint32_t& fonts_made() {
    static std::uint32_t made = 0;
    return made;
  }
  std::uint32_t fonts_generation() {
    return fonts_made();
  }

  std::vector<std::pair<std::string, std::uint32_t>> drawn_letters_by_window() {
    std::vector<std::pair<std::string, std::uint32_t>> windows;
    const ImDrawData* data = ImGui::GetDrawData();
    if (!data || !data->Valid) {
      return windows;
    }
    const ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    ImVec2 white = atlas->TexUvWhitePixel; // plain shapes use this one spot of it
    for (const ImDrawList* list : data->CmdLists) {
      std::size_t corners = 0;
      for (const ImDrawCmd& cmd : list->CmdBuffer) {
        if (cmd.UserCallback || cmd.GetTexID() != atlas->TexID) {
          continue;
        }
        for (unsigned int i = 0; i < cmd.ElemCount; ++i) {
          const ImVec2& uv = list->VtxBuffer[(int)(cmd.VtxOffset + list->IdxBuffer[(int)(cmd.IdxOffset + i)])].uv;
          corners += uv.x != white.x || uv.y != white.y;
        }
      }
      windows.push_back({list->_OwnerName ? list->_OwnerName : "", (std::uint32_t)(corners / 6)});
    }
    return windows;
  }
  std::uint32_t drawn_letters() {
    std::uint32_t letters = 0;
    for (const auto& window : drawn_letters_by_window()) {
      letters += window.second;
    }
    return letters;
  }

  bool has_glyph(std::uint32_t codepoint) {
    ImFont* font = ImGui::GetFont();
    return font && font->FindGlyphNoFallback((ImWchar)codepoint) != nullptr;
  }

  void load_emojis() {
    // fonts are built once when the engine starts its gui (see init_fonts); swapping the
    // atlas later would also need the vulkan font texture recreated, so only take effect
    // for the next font load
    emojis_enabled = true;
  }

#if defined(FAN_WASM)
  void shutdown_graphics_context() {
    ImGui_ImplWGPU_Shutdown();
    ImGui_ImplGlfw_Shutdown();
  }
#else
  void shutdown_graphics_context(VkDevice device) {
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
  }
#endif

  void shutdown_window_context() {
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
  }

  void destroy() {
    is_gui_initialized() = false;
  }

  static bool popup_was_open = false;
  bool escape_used_by_popup() { return popup_was_open; }

  void new_frame() {
    scale_style_with_font();
    // a font picked in the settings: the atlas is made again between frames (it can't change during one), and the
    // Vulkan texture with it (that waits for the GPU to finish the frames still using the old one)
    // a language change: the fonts get the glyphs the new language's text needs (or drop them)
    static std::uint64_t seen_language = ~0ull;   // the first frame checks too: the language may be set before the fonts are built
    if (seen_language != fan::i18n::generation()) {
      seen_language = fan::i18n::generation();
      if (wanted_glyph_text() != fonts_glyph_text()) {
        fonts_reload_pending() = true;
      }
    }
#if defined(FAN_WEB_ENGINE)
    fan_web_use_ctrl_wheel(ctrl_wheel_used);
    fan_web_use_typing(ImGui::GetIO().WantTextInput);
#endif
    ctrl_wheel_used = false;
    if (font_density != wanted_font_density()) {
      fonts_reload_pending() = true;
    }
    // a text came with characters no font had. The first at once, more of them at most every 5 s: making the atlas takes
    // a moment
    if (script_fonts::pending && ImGui::GetTime() - script_fonts::loaded_at > 5.0) {
      fonts_reload_pending() = true;
    }
    if (fonts_reload_pending()) {
      fonts_reload_pending() = false;
      if (std::exchange(script_fonts::pending, false)) {
        script_fonts::loaded_at = ImGui::GetTime();
      }
      ++fonts_made();
      auto& fonts = get_font_array();
      for (auto& type : fonts) {
        for (auto*& font : type) {
          font = nullptr;   // the old ones go with the atlas; a font that fails to load must not point at them
        }
      }
      load_font_family();
#if defined(FAN_WASM)
      ImGui_ImplWGPU_InvalidateDeviceObjects();
#else
      ImGui_ImplVulkan_CreateFontsTexture();
#endif
    }
    ImGui_ImplGlfw_NewFrame();
#if defined(FAN_TEST)
    if (fan::test::active()) {
      auto& io = ImGui::GetIO();
      io.DeltaTime = (float)fan::test::frame_seconds;
      io.IniFilename = nullptr;
      // the real mouse is never over the hidden window
      io.BackendFlags &= ~ImGuiBackendFlags_HasMouseHoveredViewport;
    #if defined(IMGUI_ENABLE_TEST_ENGINE)
      ImGui::GetCurrentContext()->TestEngineHookItems = true;
    #endif
    }
#endif
#if defined(FAN_WASM)
    ImGui_ImplWGPU_NewFrame();
#else
    ImGui_ImplVulkan_NewFrame();
#endif
    {
      auto& g = *ImGui::GetCurrentContext();
      popup_was_open = g.OpenPopupStack.Size > 0;
      // a menu belongs to where its button was: closed when the window changes size, a dialog stays
      static ImVec2 last_size = g.IO.DisplaySize;
      if (last_size.x != g.IO.DisplaySize.x || last_size.y != g.IO.DisplaySize.y) {
        last_size = g.IO.DisplaySize;
        for (int i = 0; i < g.OpenPopupStack.Size; ++i) {
          ImGuiWindow* w = g.OpenPopupStack[i].Window;
          if (w && !(w->Flags & ImGuiWindowFlags_Modal)) {
            ImGui::ClosePopupToLevel(i, true);
            break;
          }
        }
      }
    }
    ImGui::NewFrame();
    {
      // a dialog whose window or panel is not drawn anymore: nobody sees it, and it kept the mouse from everything else
      auto& g = *ImGui::GetCurrentContext();
      for (int i = 0; i < g.OpenPopupStack.Size; ++i) {
        ImGuiWindow* w = g.OpenPopupStack[i].Window;
        if (w && (w->Flags & ImGuiWindowFlags_Modal) && w->LastFrameActive + 3 < g.FrameCount && g.OpenPopupStack[i].OpenFrameCount + 3 < g.FrameCount) {
          ImGui::ClosePopupToLevel(i, false);
          break;
        }
      }
    }
    force_want_io_for_frame() = false;
    detail::want_io_ignore_list().clear();
  }

  void end_frame() {
    draw_notices();
    ImGui::EndFrame();
    // two items with the same id (the red "conflicting ID" box): the window they are in goes to the log once per id,
    // so a report says where to fix it
    ImGuiContext& g = *GImGui;
    if (g.FanConflictId != 0) {
      static std::vector<ImGuiID> reported;
      if (std::find(reported.begin(), reported.end(), g.FanConflictId) == reported.end()) {
        reported.push_back(g.FanConflictId);
        // to stdout: the app's log takes it from there
        std::string line = std::string("gui: items with the same id ") + std::to_string(g.FanConflictId) + " in window \"" +
          g.FanConflictWindow + "\"\n";
        std::fputs(line.c_str(), stdout);
        std::fflush(stdout);
      }
      g.FanConflictId = 0;
    }
  }

#if defined(FAN_WASM)
  void render(WGPURenderPassEncoder pass) {
    if (GImGui->FrameCountEnded != GImGui->FrameCount) {
      end_frame(); // ImGui::Render ends it too, without the notices
    }
    ImGui::Render();
    ImGui_ImplWGPU_RenderDrawData(ImGui::GetDrawData(), pass);
  }
#else
  void render(
    bool render_shapes_top,
    void* context,
    const fan::color& clear_color,
    VkResult& image_error,
    VkCommandBuffer& cmd_buffer,
    ImGuiFrameRenderFunc render_func
  ) {
    ImGui::Render();

    render_func(context, image_error, clear_color);

    if (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
      ImGui::UpdatePlatformWindows();
      ImGui::RenderPlatformWindowsDefault();
    }
  }
#endif

  void profile_heap(void* (*dynamic_malloc)(std::size_t, void*), void (*dynamic_free)(void*, void*)) {
    ImGui::SetAllocatorFunctions(dynamic_malloc, dynamic_free);
  }

  window::window(str_view_t title, window_flags_t flags)
    : wnd(title, nullptr, flags) {}

  window::window(str_view_t title, bool* p_open, window_flags_t flags)
    : wnd(title, p_open, flags) {}

  window::window(str_view_t title, f32_t alpha)
    : wnd(title, nullptr, [alpha]{gui::set_next_window_bg_alpha(alpha); return 0;}()) { }

  window::operator bool() const {
    return static_cast<bool>(wnd);
  }

  child_window::child_window(str_view_t id, const fan::vec2& size, bool border, window_flags_t flags)
    : visible(ImGui::BeginChild(id, size, border, flags)) {}
  child_window::operator bool() const { return visible; }
  child_window::~child_window() { ImGui::EndChild(); }

  hud::hud(str_view_t name, bool* p_open)
    : wnd(
      (
        gui::set_next_window_pos(gui::get_viewport_rect().position),
        gui::set_next_window_size(gui::get_viewport_rect().size),
        name
      ),
      p_open,
      gui::window_flags_no_background |
      gui::window_flags_no_nav |
      gui::window_flags_no_inputs |
      gui::window_flags_no_title_bar |
      gui::window_flags_no_resize |
      gui::window_flags_no_move |
      gui::window_flags_no_saved_settings |
      gui::window_flags_override_input
    ) {}

  hud::operator bool() const {
    return static_cast<bool>(wnd);
  }

  hud_interactive::hud_interactive(str_view_t name, f32_t transparency, bool* p_open)
    : wnd(
      (
        gui::set_next_window_pos(gui::get_viewport_rect().position),
        gui::set_next_window_size(gui::get_viewport_rect().size),
        gui::set_next_window_bg_alpha(transparency),
        name
      ),
      p_open,
      (transparency ? 0ULL : gui::window_flags_no_background) |
      gui::window_flags_no_title_bar |
      gui::window_flags_no_resize |
      gui::window_flags_no_move |
      gui::window_flags_no_scrollbar |
      gui::window_flags_no_saved_settings |
      gui::window_flags_override_input
    ) {
  }

  hud_interactive::operator bool() const {
    return static_cast<bool>(wnd);
  }

  hud_interactive_custom::hud_interactive_custom(str_view_t name, f32_t transparency, bool* p_open)
    : wnd(
      (
        gui::set_next_window_bg_alpha(transparency),
        name
      ),
      p_open,
      (transparency ? 0ULL : gui::window_flags_no_background) |
      gui::window_flags_no_title_bar |
      gui::window_flags_no_resize |
      gui::window_flags_no_move |
      gui::window_flags_no_scrollbar |
      gui::window_flags_no_saved_settings |
      gui::window_flags_override_input
    ) {
  }

  hud_interactive_custom::operator bool() const {
    return static_cast<bool>(wnd);
  }

  table::table(str_view_t str_id,
    int columns,
    table_flags_t flags,
    const fan::vec2& outer_size,
    f32_t inner_width)
    : tbl(str_id, columns, flags, outer_size, inner_width) {}

  table::operator bool() const {
    return static_cast<bool>(tbl);
  }

  gui::window fullscreen_window(str_view_t id, window_flags_t extra_flags) {
    auto* vp = gui::get_main_viewport();

    gui::set_next_window_pos(vp->Pos);
    gui::set_next_window_size(vp->Size);

    static constexpr int base_flags =
      gui::window_flags_no_move |
      gui::window_flags_no_collapse |
      gui::window_flags_no_resize |
      gui::window_flags_no_title_bar;

    return gui::window(id, base_flags | extra_flags);
  }

  gui::window centered_window(
    str_view_t id,
    fan::vec2 size,
    bool* open,
    window_flags_t extra_flags
  ) {
    auto* vp = gui::get_main_viewport();

    fan::vec2 pos = {
      vp->Pos.x + (vp->Size.x - size.x) * 0.5f,
      vp->Pos.y + (vp->Size.y - size.y) * 0.5f
    };

    gui::set_next_window_pos(pos, gui::cond_appearing);
    gui::set_next_window_size(size, gui::cond_appearing);

    return gui::window(id, open, extra_flags);
  }

  gui::window overlay_window(fan::str_view_t id, fan::vec2 size, f32_t alpha) {
    set_next_window_size(size);
    set_next_window_bg_alpha(alpha);
    return gui::window(id, nullptr, window_flags_overlay);
  }

  scale_window_t::scale_window_t(str_view_t title, window_flags_t flags)
    : wnd(title, nullptr, flags) {
    if (wnd) {
      scale_context_t sc;
      auto& s = get_style();

      style_scope.var(style_var_window_padding, sc.scale(s.WindowPadding));
      style_scope.var(style_var_frame_padding, sc.scale(s.FramePadding));
      style_scope.var(style_var_item_spacing, sc.scale(s.ItemSpacing));
      style_scope.var(style_var_cell_padding, sc.scale(s.CellPadding));

      gui::set_window_font_scale(sc.factor);
    }
  }

  scale_window_t::~scale_window_t() {
    if (wnd) {
      gui::set_window_font_scale(1.f);
    }
  }

  scale_window_t::operator bool() const {
    return (bool)wnd;
  }

  scale_context_t::scale_context_t(const fan::vec2& current_size, const fan::vec2& design_size) {
    factor = std::min(current_size.x / design_size.x, current_size.y / design_size.y);
    factor = std::max(factor, 0.01f);
  }

  f32_t scale_context_t::scale(f32_t val) const {
    return val * factor;
  }

  fan::vec2 scale_context_t::scale(const fan::vec2& val) const {
    return val * factor;
  }

  style_scope_t::style_scope_t(gui::col_t idx, const fan::color& col)      { color(idx, col); }
  style_scope_t::style_scope_t(gui::style_var_t idx, f32_t val)             { var(idx, val); }
  style_scope_t::style_scope_t(gui::style_var_t idx, const fan::vec2& val)  { var(idx, val); }

  style_scope_t::style_scope_t(style_scope_t&& o) noexcept
    : color_count(o.color_count), var_count(o.var_count) {
    o.color_count = 0;
    o.var_count = 0;
  }
  style_scope_t& style_scope_t::operator=(style_scope_t&& o) noexcept {
    if (color_count) pop_style_color(color_count);
    if (var_count) pop_style_var(var_count);
    color_count = o.color_count;
    var_count = o.var_count;
    o.color_count = 0;
    o.var_count = 0;
    return *this;
  }

  style_scope_t& style_scope_t::color(gui::col_t idx, const fan::color& col) {
    push_style_color(idx, col);
    ++color_count; return *this;
  }
  style_scope_t& style_scope_t::var(gui::style_var_t idx, f32_t val) {
    push_style_var(idx, val); ++var_count; return *this;
  }
  style_scope_t& style_scope_t::var(gui::style_var_t idx, const fan::vec2& val) {
    push_style_var(idx, val); ++var_count; return *this;
  }

  style_scope_t::~style_scope_t() {
    if (color_count) pop_style_color(color_count);
    if (var_count)   pop_style_var(var_count);
  }

  style_scope_t make_invisible_input_style() {
    style_scope_t s;
    s.color(col_frame_bg,        fan::color(0.f, 0.f, 0.f, 0.f))
     .color(col_frame_bg_hovered,fan::color(0.f, 0.f, 0.f, 0.f))
     .color(col_frame_bg_active, fan::color(0.f, 0.f, 0.f, 0.f))
     .color(col_text_selected_bg,fan::color(0.f, 0.f, 0.f, 0.f));
    return s;
  }

  fit_window_t::fit_window_t(str_view_t title, const fan::vec2& design_size, window_flags_t flags)
    : wnd(title, nullptr, flags) {
    if (wnd) {
      fan::vec2 current_size = gui::get_window_size();
      scale_context_t sc(current_size, design_size);

      auto& s = get_style();

      style_scope.var(style_var_window_padding, sc.scale(s.WindowPadding));
      style_scope.var(style_var_frame_padding, sc.scale(s.FramePadding));
      style_scope.var(style_var_item_spacing, sc.scale(s.ItemSpacing));
      style_scope.var(style_var_cell_padding, sc.scale(s.CellPadding));

      gui::set_window_font_scale(sc.factor);
    }
  }

  fit_window_t::~fit_window_t() {
    if (wnd) {
      gui::set_window_font_scale(1.f);
    }
  }

  fit_window_t::operator bool() const {
    return (bool)wnd;
  }

  void button_layout(
    std::initializer_list<std::initializer_list<const char*>> rows,
    const fan::vec2& size,
    f32_t font_size,
    std::function<void(const char*)> on_click) {
    for (auto& row : rows) {
      bool first = true;
      for (const char* l : row) {
        if (!first) same_line();
        if (button(l, size, font_size)) on_click(l);
        first = false;
      }
    }
  }
  void healthbar(int value, int max, fan::vec2 size, const fan::color& fill, const fan::color& bg) {
    fan::vec2 pos = get_cursor_screen_pos();
    draw_list_t* dl = get_window_draw_list();
    f32_t frac = max > 0 ? fan::math::clamp((f32_t)value / (f32_t)max, 0.f, 1.f) : 0.f;
    ImU32 bg_u32 = ImGui::ColorConvertFloat4ToU32(ImVec4(bg.r, bg.g, bg.b, bg.a));
    ImU32 fill_u32 = ImGui::ColorConvertFloat4ToU32(ImVec4(fill.r, fill.g, fill.b, fill.a));
    dl->AddRectFilled(ImVec2(pos.x, pos.y), ImVec2(pos.x + size.x, pos.y + size.y), bg_u32, 3.f);
    dl->AddRectFilled(ImVec2(pos.x, pos.y), ImVec2(pos.x + size.x * frac, pos.y + size.y), fill_u32, 3.f);
    dummy(size);
  }
  void healthbar_labeled(
    fan::str_view_t label,
    int value, int max,
    fan::vec2 size,
    const fan::color& label_color,
    const fan::color& fill,
    const fan::color& bg
  ) {
    f32_t text_h = get_text_line_height();
    f32_t pad = (text_h - size.y) / 2.f;
    if (pad > 0) { dummy({0, pad}); same_line(); }
    text(label_color, label);
    same_line();
    if (pad > 0) {
      fan::vec2 pos = get_cursor_screen_pos();
      pos.y += pad;
      set_cursor_screen_pos(pos);
    }
    healthbar(value, max, size, fill, bg);
  }

  void disabled_button_row(const std::string* labels, const bool* enabled, int count, fan::vec2 size, std::function<void(int)> on_click) {
    for (int i = 0; i < count; ++i) {
      if (!enabled[i]) begin_disabled();
      if (button(labels[i], size)) { if (on_click) on_click(i); }
      if (!enabled[i]) end_disabled();
      if (i < count - 1) same_line();
    }
  }
  void disabled_button_row(std::span<const fan::str_view_t> labels, std::span<const bool> enabled, fan::vec2 size, std::function<void(int)> on_click) {
    int count = (int)labels.size();
    for (int i = 0; i < count; ++i) {
      if (!enabled[i]) begin_disabled();
      if (button(labels[i], size)) { if (on_click) on_click(i); }
      if (!enabled[i]) end_disabled();
      if (i < count - 1) same_line();
    }
  }
  void window_anchor_top_left(const fan::vec2& offset) {
    set_next_window_pos(offset);
  }
  void window_anchor_top_center(const fan::vec2& offset) {
    set_next_window_pos({get_window_size().x * 0.5f + offset.x, offset.y});
  }
  void window_anchor_top_right(const fan::vec2& offset) {
    set_next_window_pos({get_window_size().x + offset.x, offset.y});
  }
  void window_anchor_center_left(const fan::vec2& offset) {
    set_next_window_pos({offset.x, get_window_size().y * 0.5f + offset.y});
  }
  void window_anchor_center(const fan::vec2& offset) {
    set_next_window_pos(get_window_size() * 0.5f + offset);
  }
  void window_anchor_center_right(const fan::vec2& offset) {
    fan::vec2 vs = get_window_size();
    set_next_window_pos({vs.x + offset.x, vs.y * 0.5f + offset.y});
  }
  void window_anchor_bottom_left(const fan::vec2& offset) {
    set_next_window_pos({offset.x, get_window_size().y + offset.y});
  }
  void window_anchor_bottom_center(const fan::vec2& offset) {
    fan::vec2 vs = get_window_size();
    set_next_window_pos({vs.x * 0.5f + offset.x, vs.y + offset.y});
  }
  void window_anchor_bottom_right(const fan::vec2& offset) {
    set_next_window_pos(get_window_size() + offset);
  }

  void anchor_top_left(const fan::vec2& offset) {
    set_cursor_pos(offset);
  }
  void anchor_top_center(const fan::vec2& offset) {
    set_cursor_pos({get_window_size().x * 0.5f + offset.x, offset.y});
  }
  void anchor_top_right(const fan::vec2& offset) {
    set_cursor_pos({get_window_size().x + offset.x, offset.y});
  }
  void anchor_center_left(const fan::vec2& offset) {
    set_cursor_pos({offset.x, get_window_size().y * 0.5f + offset.y});
  }
  void anchor_screen_center(const fan::vec2& offset) {
    set_cursor_pos(get_window_size() * 0.5f + offset);
  }
  void anchor_center_right(const fan::vec2& offset) {
    fan::vec2 vs = get_window_size();
    set_cursor_pos({vs.x + offset.x, vs.y * 0.5f + offset.y});
  }
  void anchor_bottom_left(const fan::vec2& offset) {
    set_cursor_pos({offset.x, get_window_size().y + offset.y});
  }
  void anchor_bottom_center(const fan::vec2& offset) {
    fan::vec2 vs = get_window_size();
    set_cursor_pos({vs.x * 0.5f + offset.x, vs.y + offset.y});
  }
  void anchor_bottom_right(const fan::vec2& offset) {
    set_cursor_pos(get_window_size() + offset);
  }
  void anchor_center(const fan::vec2& window_size, const fan::vec2& item_size, int item_count) {
    f32_t width = item_count * item_size.x;
    fan::vec2 pos = {
      window_size.x * 0.5f - width * 0.5f,
      window_size.y * 0.5f - item_size.y * 0.5f
    };
    set_cursor_pos(pos);
  }
  fan::vec2 get_display_size() {
    return get_io().DisplaySize;
  }
  void align_center_x(f32_t item_width) {
    f32_t avail = fan::graphics::gui::get_content_region_avail().x;
    fan::graphics::gui::set_cursor_pos_x((avail - item_width) * 0.5f);
  }

  void window_move_title_bar_only() {
    ImGuiContext& g = *GImGui;
    if (!g.MovingWindow || g.MovingWindow != ImGui::GetCurrentWindow()) return;
    if (g.ActiveIdClickOffset.y > g.MovingWindow->TitleBarHeight) {
      g.MovingWindow->Pos -= g.IO.MouseDelta;
      g.MovingWindow = nullptr;
      g.ActiveId = 0;
    }
  }
  fan::vec2 image_fit(fan::graphics::image_t img, fan::vec2 avail) {
    return img.get_size().fit(avail);
  }
  void image_centered_fit(fan::graphics::image_t img, f32_t reserved_height) {
    fan::vec2 ws = get_window_size();
    fan::vec2 render_size = img.get_size().fit(fan::vec2(ws.x, ws.y - reserved_height));
    set_cursor_pos((ws - fan::vec2(render_size.x, render_size.y + reserved_height)) / 2.f);
    image(img, render_size);
  }

  void add_image(draw_list_t* draw_list, texture_id_t tex, const fan::vec2& min, const fan::vec2& max) {
    draw_list->AddImage(tex, ImVec2(min.x, min.y), ImVec2(max.x, max.y));
  }

  void add_rect(draw_list_t* draw_list, const fan::vec2& min, const fan::vec2& max, u32_t col, f32_t rounding, int flags, f32_t thickness) {
    draw_list->AddRect(ImVec2(min.x, min.y), ImVec2(max.x, max.y), col, rounding, flags, thickness);
  }

  f32_t get_mouse_wheel() {
    return ImGui::GetIO().MouseWheel;
  }
} // namespace fan::graphics::gui

namespace fan::graphics::gui::plot {

  bool begin_plot(str_view_t title, const fan::vec2& size, flags_t flags) {
    // no box around it in the default look, it is in a window already. ImPlot draws the frame later, at the first line
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, scaling_style ? 0.f : ImGui::GetStyle().FrameBorderSize);
    bool open = ImPlot::BeginPlot(fan::ct_string(title), ImVec2(size.x, size.y), flags);
    if (!open) {
      ImGui::PopStyleVar();
    }
    return open;
  }

  void end_plot() {
    ImPlot::EndPlot();
    ImGui::PopStyleVar();
  }

  void setup_axes(str_view_t x_label, str_view_t y_label, axis_flags_t x_flags, axis_flags_t y_flags) {
    ImPlot::SetupAxes(fan::ct_string(x_label), fan::ct_string(y_label), x_flags, y_flags);
  }

  void setup_axis(axis_t axis, str_view_t label, axis_flags_t flags) {
    ImPlot::SetupAxis(axis, label, flags);
  }

  void setup_axis_limits(axis_t axis, double v_min, double v_max, cond_t cond) {
    ImPlot::SetupAxisLimits(axis, v_min, v_max, cond);
  }

  void setup_axes_limits(double x_min, double x_max, double y_min, double y_max, cond_t cond) {
    ImPlot::SetupAxesLimits(x_min, x_max, y_min, y_max, cond);
  }

  void setup_axis_format(axis_t idx, std::string_view format) {
    ImPlot::SetupAxisFormat(idx, fan::ct_string(format));
  }

  void setup_axis_links(axis_t idx, double* min_lnk, double* max_lnk) {
    ImPlot::SetupAxisLinks(idx, min_lnk, max_lnk);
  }

  void setup_axis_format(axis_t idx, formatter_t formatter, void* data) {
    ImPlot::SetupAxisFormat(idx, formatter, data);
  }

  void setup_legend(location_t location, int flags) {
    ImPlot::SetupLegend(location, flags);
  }

  void setup_finish() {
    ImPlot::SetupFinish();
  }

  void plot_line(str_view_t label, const std::vector<f32_t>& values, double x_scale, double x_start, line_flags_t flags) {
    ImPlot::PlotLine(label, values.data(), (int)values.size(), x_scale, x_start, flags);
  }

  void plot_line(str_view_t label, const std::vector<f32_t>& xs, const std::vector<f32_t>& ys, line_flags_t flags) {
    ImPlot::PlotLine(label, xs.data(), ys.data(), (int)xs.size(), flags);
  }

  void plot_line(str_view_t label, const f32_t* xs, const f32_t* ys, int count, line_flags_t flags) {
    ImPlot::PlotLine(label, xs, ys, count, flags);
  }

  void plot_scatter(str_view_t label, const std::vector<f32_t>& values, double x_scale, double x_start, scatter_flags_t flags) {
    ImPlot::PlotScatter(label, values.data(), (int)values.size(), x_scale, x_start, flags);
  }

  void plot_scatter(str_view_t label, const std::vector<f32_t>& xs, const std::vector<f32_t>& ys, scatter_flags_t flags) {
    ImPlot::PlotScatter(label, xs.data(), ys.data(), (int)xs.size(), flags);
  }

  void plot_scatter(str_view_t label, const f32_t* xs, const f32_t* ys, int count, scatter_flags_t flags) {
    ImPlot::PlotScatter(label, xs, ys, count, flags);
  }

  void plot_bars(str_view_t label, const std::vector<f32_t>& values, double bar_size, double shift, bars_flags_t flags) {
    ImPlot::PlotBars(label, values.data(), (int)values.size(), bar_size, shift, flags);
  }

  void plot_bars(str_view_t label, const std::vector<f32_t>& xs, const std::vector<f32_t>& ys, double bar_size, bars_flags_t flags) {
    ImPlot::PlotBars(label, xs.data(), ys.data(), (int)xs.size(), bar_size, flags);
  }

  void plot_shaded(str_view_t label, const std::vector<f32_t>& xs, const std::vector<f32_t>& ys, double y_ref, int flags) {
    ImPlot::PlotShaded(label, xs.data(), ys.data(), (int)xs.size(), y_ref, flags);
  }

  void push_style_color(col_t idx, const fan::color& color) {
    ImPlot::PushStyleColor(idx, ImVec4(color.r, color.g, color.b, color.a));
  }

  void pop_style_color(int count) {
    ImPlot::PopStyleColor(count);
  }

  void push_style_var(int idx, f32_t val) {
    ImPlot::PushStyleVar(idx, val);
  }

  void push_style_var(int idx, const fan::vec2& val) {
    ImPlot::PushStyleVar(idx, ImVec2(val.x, val.y));
  }

  void pop_style_var(int count) {
    ImPlot::PopStyleVar(count);
  }

  void set_next_line_style(const fan::color& col, f32_t weight) {
    ImPlot::SetNextLineStyle(ImVec4(col.r, col.g, col.b, col.a), weight);
  }

  void set_next_fill_style(const fan::color& col, f32_t alpha_mod) {
    ImPlot::SetNextFillStyle(ImVec4(col.r, col.g, col.b, col.a), alpha_mod);
  }

  void set_next_marker_style(marker_t marker, f32_t size, const fan::color& fill, f32_t weight, const fan::color& outline) {
    ImPlot::SetNextMarkerStyle(marker,
      size,
      ImVec4(fill.r, fill.g, fill.b, fill.a),
      weight,
      ImVec4(outline.r, outline.g, outline.b, outline.a));
  }

  fan::vec2 get_plot_pos() {
    ImVec2 p = ImPlot::GetPlotPos();
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 get_plot_size() {
    ImVec2 s = ImPlot::GetPlotSize();
    return fan::vec2(s.x, s.y);
  }

  bool is_plot_hovered() {
    return ImPlot::IsPlotHovered();
  }

  bool is_axis_hovered(axis_t axis) {
    return ImPlot::IsAxisHovered(axis);
  }

  fan::vec2 pixels_to_plot(const fan::vec2& pix, axis_t x_axis, axis_t y_axis) {
    ImPlotPoint p = ImPlot::PixelsToPlot(ImVec2(pix.x, pix.y), x_axis, y_axis);
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 plot_to_pixels(double x, double y, axis_t x_axis, axis_t y_axis) {
    ImVec2 p = ImPlot::PlotToPixels(x, y, x_axis, y_axis);
    return fan::vec2(p.x, p.y);
  }

  fan::vec2 get_plot_mouse_pos(axis_t x_axis, axis_t y_axis) {
    ImPlotPoint p = ImPlot::GetPlotMousePos(x_axis, y_axis);
    return fan::vec2(p.x, p.y);
  }

  void annotation(double x, double y, const fan::color& col, const fan::vec2& pix_offset, bool clamp, std::string_view text) {
    ImPlot::Annotation(x, y, ImVec4(col.r, col.g, col.b, col.a),
      ImVec2(pix_offset.x, pix_offset.y),
      clamp,
      "%.*s",
      (int)text.size(),
      text.data());
  }

  void tag_x(double x, const fan::color& col, std::string_view text) {
    ImPlot::TagX(x, ImVec4(col.r, col.g, col.b, col.a), "%.*s", (int)text.size(), text.data());
  }

  void tag_y(double y, const fan::color& col, std::string_view text) {
    ImPlot::TagY(y, ImVec4(col.r, col.g, col.b, col.a), "%.*s", (int)text.size(), text.data());
  }

  void plot_text(std::string_view text, double x, double y, const fan::vec2& pix_offset, int flags) {
    ImPlot::PlotText(fan::ct_string(text), x, y, ImVec2(pix_offset.x, pix_offset.y), flags);
  }

  void plot_dummy(str_view_t label_id, int flags) {
    ImPlot::PlotDummy(fan::ct_string(label_id), flags);
  }

  fan::color next_colormap_color() {
    ImVec4 c = ImPlot::NextColormapColor();
    return fan::color(c.x, c.y, c.z, c.w);
  }

  fan::color get_last_item_color() {
    ImVec4 c = ImPlot::GetLastItemColor();
    return fan::color(c.x, c.y, c.z, c.w);
  }

  void setup_axis_ticks(axis_t axis, const double* values, int n_ticks, const char* const labels[], bool keep_default) {
    ImPlot::SetupAxisTicks(axis, values, n_ticks, labels, keep_default);
  }

  void setup_axis_ticks(axis_t axis, double v_min, double v_max, int n_ticks, const char* const labels[], bool keep_default) {
    ImPlot::SetupAxisTicks(axis, v_min, v_max, n_ticks, labels, keep_default);
  }

  void push_plot_clip_rect(f32_t expand) {
    ImPlot::PushPlotClipRect(expand);
  }

  void pop_plot_clip_rect() {
    ImPlot::PopPlotClipRect();
  }

} // namespace fan::graphics::gui::plot

#if defined(FAN_AUDIO)
namespace fan::graphics::gui {
  bool audio_button(str_view_t label, fan::audio::piece_t piece_hover, fan::audio::piece_t piece_click, const fan::vec2& size) {
    return detail::audio_button_impl(label, piece_hover, piece_click, size);
  }
}
#endif

namespace fan::graphics::gui::gizmo {

  void begin_frame() {
    ImGuizmo::BeginFrame();
  }

  void set_orthographic(bool ortho) {
    ImGuizmo::SetOrthographic(ortho);
  }

  void set_drawlist() {
    ImGuizmo::SetDrawlist();
  }

  void set_drawlist(gui::draw_list_t* draw_list) {
    ImGuizmo::SetDrawlist(draw_list);
  }

  void set_rect(const fan::vec2& pos, const fan::vec2& size) {
    ImGuizmo::SetRect(pos.x, pos.y, size.x, size.y);
  }

  bool manipulate(const fan::mat4& view,
    const fan::mat4& projection,
    int op,
    int m,
    fan::mat4& transform,
    fan::mat4* delta,
    const fan::mat4* snap,
    const fan::mat4* bounds,
    const fan::mat4* bounds_snap) {
    return ImGuizmo::Manipulate(
      view.data(),
      projection.data(),
      static_cast<ImGuizmo::OPERATION>(op),
      static_cast<ImGuizmo::MODE>(m),
      transform.data(),
      delta ? delta->data() : nullptr,
      snap ? snap->data() : nullptr,
      bounds ? bounds->data() : nullptr,
      bounds_snap ? bounds_snap->data() : nullptr
    );
  }

  bool is_using() {
    return ImGuizmo::IsUsing();
  }

  bool is_over() {
    return ImGuizmo::IsOver();
  }

  bool is_using_any() {
    return ImGuizmo::IsUsingAny();
  }

  void draw_grid(const fan::mat4& view,
    const fan::mat4& projection,
    const fan::mat4& matrix,
    float size) {
    ImGuizmo::DrawGrid(view.data(), projection.data(), matrix.data(), size);
  }

} // namespace fan::graphics::gui::gizmo

namespace fan::graphics::gui::slot {

  void background(gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t rounding) {
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(color.r, color.g, color.b, color.a));
    dl->AddRectFilled(ImVec2(p_min.x, p_min.y), ImVec2(p_max.x, p_max.y), col, rounding);
  }

  void border(gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t rounding,
    f32_t thickness) {
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(color.r, color.g, color.b, color.a));
    dl->AddRect(ImVec2(p_min.x, p_min.y), ImVec2(p_max.x, p_max.y), col, rounding, 0, thickness);
  }

  void selected_border(gui::draw_list_t* dl,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::color& color,
    f32_t thickness,
    f32_t expand) {
    fan::vec2 min = p_min - fan::vec2(expand, expand);
    fan::vec2 max = p_max + fan::vec2(expand, expand);
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(color.r, color.g, color.b, color.a));
    dl->AddRect(ImVec2(min.x, min.y), ImVec2(max.x, max.y), col, 0.f, 0, thickness);
  }

  void icon(const fan::graphics::image_t& img,
    const fan::vec2& p_min,
    const fan::vec2& p_max,
    const fan::vec2& padding) {
    texture_id_t tex = static_cast<texture_id_t>(fan::graphics::ctx()->image_get_handle(fan::graphics::ctx(), img));
    fan::vec2 size = p_max - p_min - padding * 2.f;
    fan::vec2 pos = p_min + padding;
    ImGui::GetWindowDrawList()->AddImage(tex,
      ImVec2(pos.x, pos.y),
      ImVec2(pos.x + size.x, pos.y + size.y));
  }

  void stack_count(std::uint32_t count,
    const fan::vec2& p_min,
    const fan::vec2& p_max) {
    if (count <= 1) return;
    std::string s = std::to_string(count);
    fan::vec2 ts = gui::calc_text_size(s);
    gui::set_cursor_screen_pos(fan::vec2(p_max.x - ts.x - 4, p_max.y - ts.y - 4));
    gui::text(s.c_str());
  }

  void tooltip(std::string_view text, bool show) {
    detail::tooltip_impl(text.data(), text.data() + text.size(), show);
  }

} // namespace fan::graphics::gui::slot

#endif

#endif



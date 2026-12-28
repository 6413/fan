// ImGui's dark colours, what every other look starts from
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
#if !defined(FAN_GUI_WGPU)
import fan.graphics.gui.vulkan;
#endif
import fan.graphics.gui.types;
import fan.window.input;
#if defined(FAN_TEST)
import fan.test.mode;
#endif

namespace fan::graphics::gui {
  void set_dark_style() {
    core::style_t& style = core::get_style();

    style.Alpha = 1.0f;
    style.DisabledAlpha = 0.6000000238418579f;
    style.WindowPadding = fan::vec2(8.0f, 8.0f);
    style.WindowRounding = 0.0f;
    style.WindowBorderSize = 1.0f;
    style.WindowMinSize = fan::vec2(32.0f, 32.0f);
    style.WindowTitleAlign = fan::vec2(0.0f, 0.5f);
    style.WindowMenuButtonPosition = core::dir_left;
    style.ChildRounding = 0.0f;
    style.ChildBorderSize = 1.0f;
    style.PopupRounding = 0.0f;
    style.PopupBorderSize = 1.0f;
    style.FramePadding = fan::vec2(4.0f, 3.0f);
    style.FrameRounding = 0.0f;
    style.FrameBorderSize = 0.0f;
    style.ItemSpacing = fan::vec2(8.0f, 4.0f);
    style.ItemInnerSpacing = fan::vec2(4.0f, 4.0f);
    style.CellPadding = fan::vec2(4.0f, 2.0f);
    style.IndentSpacing = 21.0f;
    style.ColumnsMinSpacing = 6.0f;
    style.ScrollbarSize = 14.0f;
    style.ScrollbarRounding = 9.0f;
    style.GrabMinSize = 10.0f;
    style.GrabRounding = 0.0f;
    style.TabRounding = 4.0f;
    style.TabBorderSize = 0.0f;
    style.TabMinWidthForCloseButton = 0.0f;
    style.ColorButtonPosition = core::dir_right;
    style.ButtonTextAlign = fan::vec2(0.5f, 0.5f);
    style.SelectableTextAlign = fan::vec2(0.0f, 0.0f);

    style.Colors[core::col_text] = fan::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    style.Colors[core::col_text_disabled] = fan::vec4(0.4980392158031464f, 0.4980392158031464f, 0.4980392158031464f, 1.0f);
    style.Colors[core::col_window_bg] = fan::vec4(0.15882352963089943f, 0.15882352963089943f, 0.15882352963089943f, 0.9399999976158142f);
    style.Colors[core::col_child_bg] = fan::vec4(0.0f, 0.0f, 0.0f, 0.0f);
    style.Colors[core::col_popup_bg] = fan::vec4(0.0784313753247261f, 0.0784313753247261f, 0.0784313753247261f, 0.9399999976158142f);
    style.Colors[core::col_border] = fan::vec4(0.4274509847164154f, 0.4274509847164154f, 0.4980392158031464f, 0.5f);
    style.Colors[core::col_border_shadow] = fan::vec4(0.0f, 0.0f, 0.0f, 0.0f);
    style.Colors[core::col_frame_bg] = fan::vec4(0.4392156898975372f, 0.4392156898975372f, 0.4392156898975372f, 0.6000000238418579f);
    style.Colors[core::col_frame_bg_hovered] = fan::vec4(0.5686274766921997f, 0.5686274766921997f, 0.5686274766921997f, 0.699999988079071f);
    style.Colors[core::col_frame_bg_active] = fan::vec4(0.7568627595901489f, 0.7568627595901489f, 0.7568627595901489f, 0.800000011920929f);
    style.Colors[core::col_title_bg] = fan::vec4(0.03921568766236305f, 0.03921568766236305f, 0.03921568766236305f, 1.0f);
    style.Colors[core::col_title_bg_active] = fan::vec4(0.1568627506494522f, 0.1568627506494522f, 0.1568627506494522f, 1.0f);
    style.Colors[core::col_title_bg_collapsed] = fan::vec4(0.0f, 0.0f, 0.0f, 0.6000000238418579f);
    style.Colors[core::col_menu_bar_bg] = fan::vec4(0.1372549086809158f, 0.1372549086809158f, 0.1372549086809158f, 1.0f);
    style.Colors[core::col_scrollbar_bg] = fan::vec4(0.01960784383118153f, 0.01960784383118153f, 0.01960784383118153f, 0.5299999713897705f);
    style.Colors[core::col_scrollbar_grab] = fan::vec4(0.3098039329051971f, 0.3098039329051971f, 0.3098039329051971f, 1.0f);
    style.Colors[core::col_scrollbar_grab_hovered] = fan::vec4(0.407843142747879f, 0.407843142747879f, 0.407843142747879f, 1.0f);
    style.Colors[core::col_scrollbar_grab_active] = fan::vec4(0.5098039507865906f, 0.5098039507865906f, 0.5098039507865906f, 1.0f);
    style.Colors[core::col_check_mark] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.5490196347236633f, 0.800000011920929f);
    style.Colors[core::col_slider_grab] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.7490196228027344f, 0.800000011920929f);
    style.Colors[core::col_slider_grab_active] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 1.0f, 0.800000011920929f);
    style.Colors[core::col_button] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.5490196347236633f, 0.4000000059604645f);
    style.Colors[core::col_button_hovered] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.7490196228027344f, 0.6000000238418579f);
    style.Colors[core::col_button_active] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 1.0f, 0.800000011920929f);
    style.Colors[core::col_header] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.5490196347236633f, 0.4000000059604645f);
    style.Colors[core::col_header_hovered] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.7490196228027344f, 0.6000000238418579f);
    style.Colors[core::col_header_active] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 1.0f, 0.800000011920929f);
    style.Colors[core::col_separator] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.5490196347236633f, 0.4000000059604645f);
    style.Colors[core::col_separator_hovered] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.7490196228027344f, 0.6000000238418579f);
    style.Colors[core::col_separator_active] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 1.0f, 0.800000011920929f);
    style.Colors[core::col_resize_grip] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.5490196347236633f, 0.4000000059604645f);
    style.Colors[core::col_resize_grip_hovered] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.7490196228027344f, 0.6000000238418579f);
    style.Colors[core::col_resize_grip_active] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 1.0f, 0.800000011920929f);
    style.Colors[core::col_tab] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.5490196347236633f, 0.800000011920929f);
    style.Colors[core::col_tab_hovered] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 0.7490196228027344f, 0.800000011920929f);
    style.Colors[core::col_tab_selected] = fan::vec4(0.1294117718935013f, 0.7490196228027344f, 1.0f, 0.800000011920929f);
    style.Colors[core::col_tab_dimmed] = fan::vec4(0.1764705926179886f, 0.1764705926179886f, 0.1764705926179886f, 1.0f);
    style.Colors[core::col_tab_dimmed_selected] = fan::vec4(0.3568627536296844f, 0.3568627536296844f, 0.3568627536296844f, 0.5400000214576721f);
    style.Colors[core::col_plot_lines] = fan::vec4(0.925f, 0.42f, 0.f, 1.0f);
    style.Colors[core::col_plot_lines_hovered] = fan::vec4(1.0f, 0.4274509847164154f, 0.3490196168422699f, 1.0f);
    style.Colors[core::col_plot_histogram] = fan::vec4(0.8980392217636108f, 0.6980392336845398f, 0.0f, 1.0f);
    style.Colors[core::col_plot_histogram_hovered] = fan::vec4(1.0f, 0.6000000238418579f, 0.0f, 1.0f);
    style.Colors[core::col_table_header_bg] = fan::vec4(0.1882352977991104f, 0.1882352977991104f, 0.2000000029802322f, 1.0f);
    style.Colors[core::col_table_border_strong] = fan::vec4(0.3098039329051971f, 0.3098039329051971f, 0.3490196168422699f, 1.0f);
    style.Colors[core::col_table_border_light] = fan::vec4(0.2274509817361832f, 0.2274509817361832f, 0.2470588237047195f, 1.0f);
    style.Colors[core::col_table_row_bg] = fan::vec4(0.0f, 0.0f, 0.0f, 0.0f);
    style.Colors[core::col_table_row_bg_alt] = fan::vec4(1.0f, 1.0f, 1.0f, 0.07000000029802322f);
    style.Colors[core::col_text_selected_bg] = fan::vec4(0.2588235437870026f, 0.5882353186607361f, 0.9764705896377563f, 0.3499999940395355f);
    style.Colors[core::col_drag_drop_target] = fan::vec4(1.0f, 1.0f, 0.0f, 0.8999999761581421f);
    style.Colors[core::col_nav_cursor] = fan::vec4(0.2588235437870026f, 0.5882353186607361f, 0.9764705896377563f, 1.0f);
    style.Colors[core::col_nav_windowing_highlight] = fan::vec4(1.0f, 1.0f, 1.0f, 0.699999988079071f);
    style.Colors[core::col_nav_windowing_dim_bg] = fan::vec4(0.800000011920929f, 0.800000011920929f, 0.800000011920929f, 0.2000000029802322f);
    style.Colors[core::col_modal_window_dim_bg] = fan::vec4(0.0f, 0.0f, 0.0f, 0.55f);
  }
}

#endif
#endif

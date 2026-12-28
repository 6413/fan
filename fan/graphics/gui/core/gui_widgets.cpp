// The core's widgets, without colours (gui_color.cpp), text fields, tables and tabs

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
#include <cmath>
#include <type_traits>

module fan.graphics.gui.core;

using namespace ImGui;

//------------------------------------------------------- fan's soft look

bool GSoftWidgets = false;
bool GPopupFade = false;                         // read by Render
static float GAnimationSpeed = 1.0f;

void  ImGui::SetSoftWidgets(bool soft) { GSoftWidgets = soft; }
bool  ImGui::GetSoftWidgets() { return GSoftWidgets; }
void  ImGui::SetAnimationSpeed(float times) { GAnimationSpeed = ImMax(times, 0.0f); GPopupFade = GAnimationSpeed > 0.0f; }
float ImGui::GetAnimationSpeed() { return GAnimationSpeed; }

void ImGui::FadeInWindow(bool with_background)
{
    ImGuiWindow* window = GImGui->CurrentWindow;
    ImGuiStorage& kept = window->StateStorage;
    const ImGuiID background = ImHashStr("##fade_background");
    if (window->Appearing)
        kept.SetBool(background, with_background);
    // where what it draws itself begins, counted from 1: 0 is a window that does not fade
    kept.SetInt(ImHashStr("##fade_from"), kept.GetBool(background, true) ? 1 : window->DrawList->Shapes.Size + 1);
}

// kept in the window's own storage, not GetStateStorage(): a scrollbar is drawn before that is set up
float ImGui::SoftAnimate(ImGuiID id, float target, float speed)
{
    float* v = GImGui->CurrentWindow->StateStorage.GetFloatRef(ImHashStr("##soft_anim", 0, id), target);
    *v += (target - *v) * (GAnimationSpeed > 0.0f ? ImSaturate(GImGui->IO.DeltaTime * speed * GAnimationSpeed) : 1.0f);
    if (ImFabs(target - *v) < 0.002f)
        *v = target;
    return *v;
}

//------------------------------------------------------- shared

static ImU32 StateColor(bool held, bool hovered, ImGuiCol active, ImGuiCol over, ImGuiCol normal)
{
    return GetColorU32(held && hovered ? active : hovered ? over : normal);
}

// a value or label on a solid field needs no outline
static void TextOnField(const ImVec2& min, const ImVec2& max, const char* text, const char* end = NULL, const ImVec2* size = NULL, const ImVec2& align = ImVec2(0, 0), const ImRect* clip = NULL)
{
    PushTextOutlineOff();
    RenderTextClipped(min, max, text, end, size, align, clip);
    PopTextOutlineOff();
}

static float LabelWidth(const ImVec2& label_size) { return label_size.x > 0.0f ? GImGui->Style.ItemInnerSpacing.x + label_size.x : 0.0f; }

static void LabelBeside(const ImRect& frame, const char* label, const ImVec2& label_size)
{
    const ImGuiStyle& style = GImGui->Style;
    if (label_size.x > 0.0f)
        RenderText(ImVec2(frame.Max.x + style.ItemInnerSpacing.x, frame.Min.y + style.FramePadding.y), label);
}

// A thin arrow head. dir: down, up or right
static void Chevron(ImDrawList* list, const ImVec2& c, ImGuiDir dir, ImU32 col)
{
    const float size = GImGui->FontSize, s = size * 0.22f, h = dir == ImGuiDir_Up ? -s * 0.5f : s * 0.5f;
    ImVec2 p[] = { ImVec2(c.x - s, c.y - h), ImVec2(c.x, c.y + h), ImVec2(c.x + s, c.y - h) };
    if (dir == ImGuiDir_Right) {
        p[0] = ImVec2(c.x - h, c.y - s);
        p[1] = ImVec2(c.x + h, c.y);
        p[2] = ImVec2(c.x - h, c.y + s);
    }
    list->AddPolyline(p, 3, col, 0, ImMax(1.5f, size * 0.09f));
}

static ImGuiID KeyOwnerOf(ImGuiKey key) { return GImGui->KeyOwner[key - ImGuiKey_NamedKey_BEGIN]; }

// An arrow that means something to the focused item or menu itself. It owns the key, so that it does not move the focus
static bool ArrowPressed(ImGuiDir dir, ImGuiID owner)
{
    ImGuiContext& g = *GImGui;
    if (g.ActiveId != 0)
        return false;
    static const ImGuiKey keys[2][4] = {
        { ImGuiKey_LeftArrow, ImGuiKey_RightArrow, ImGuiKey_UpArrow, ImGuiKey_DownArrow },
        { ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadDpadDown } };
    static const ImGuiConfigFlags needs[2] = { ImGuiConfigFlags_NavEnableKeyboard, ImGuiConfigFlags_NavEnableGamepad };
    bool pressed = false;
    for (int i = 0; i < 2; i++) {
        const ImGuiKey key = keys[i][dir];
        if (!(g.IO.ConfigFlags & needs[i]) || (owner != g.NavId && g.NavId != 0 && KeyOwnerOf(key) == g.NavId))
            continue;
        if (IsKeyPressed(key, ImGuiInputFlags_Repeat, owner)) {
            pressed = true;
            g.NavInputSource = i ? ImGuiInputSource_Gamepad : ImGuiInputSource_Keyboard;
        }
        SetKeyOwner(key, owner);
    }
    return pressed;
}

//------------------------------------------------------- text

void ImGui::TextEx(const char* text, const char* text_end, bool long_text)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return;
    if (text == text_end)
        text = text_end = "";
    if (!text_end)
        text_end = text + strlen(text);

    const ImVec2 at(window->DC.CursorPos.x, window->DC.CursorPos.y + window->DC.CurrLineTextBaseOffset);
    const bool wraps = window->DC.TextWrapPos >= 0.0f;
    if (text_end - text <= 2000 || wraps) {
        const float wrap = wraps ? CalcWrapWidthForPos(window->DC.CursorPos, window->DC.TextWrapPos) : 0.0f;
        const ImVec2 size = CalcTextSize(text, text_end, false, wrap);
        const ImRect bb(at, at + size);
        ItemSize(size, 0.0f);
        if (ItemAdd(bb, 0))
            RenderTextWrapped(bb.Min, text, text_end, wrap);
        return;
    }

    // much of it: only the lines in view are drawn, and with long_text only those are measured
    const float line_h = GetTextLineHeight();
    ImVec2 pos = at;
    float width = 0.0f;
    int above = (int)((window->ClipRect.Min.y - at.y) / line_h);
    bool below = false;
    for (const char* line = text; line < text_end; pos.y += line_h) {
        const char* end = (const char*)memchr(line, '\n', text_end - line);
        if (!end)
            end = text_end;
        const bool skipped = above-- > 0;
        if (!skipped && !below)
            below = IsClippedEx(ImRect(pos, pos + ImVec2(FLT_MAX, line_h)), 0);
        const bool shown = !skipped && !below;
        if (shown || !long_text)
            width = ImMax(width, CalcTextSize(line, end).x);
        if (shown)
            RenderText(pos, line, end, false);
        line = end + 1;
    }
    const ImVec2 size(width, pos.y - at.y);
    ItemSize(size, 0.0f);
    ItemAdd(ImRect(at, at + size), 0);
}

void ImGui::TextV(const char* fmt, va_list args)
{
    if (GetCurrentWindow()->SkipItems)
        return;
    const char* end;
    const char* text = FormatTemp(&end, fmt, args);
    TextEx(text, end);
}

void ImGui::TextUnformatted(const char* text, const char* text_end) { TextEx(text, text_end); }

void ImGui::Text(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    TextV(fmt, args);
    va_end(args);
}

void ImGui::TextColored(const ImVec4& col, const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    PushStyleColor(ImGuiCol_Text, col);
    TextV(fmt, args);
    PopStyleColor();
    va_end(args);
}

void ImGui::TextDisabled(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    PushStyleColor(ImGuiCol_Text, GImGui->Style.Colors[ImGuiCol_TextDisabled]);
    TextV(fmt, args);
    PopStyleColor();
    va_end(args);
}

//------------------------------------------------------- buttons

bool ImGui::ButtonEx(const char* label, const ImVec2& size_arg, ImGuiButtonFlags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(label);
    const ImVec2 label_size = CalcTextSize(label, NULL, true);
    ImVec2 pos = window->DC.CursorPos;
    if ((flags & ImGuiButtonFlags_AlignTextBaseLine) && style.FramePadding.y < window->DC.CurrLineTextBaseOffset)
        pos.y += window->DC.CurrLineTextBaseOffset - style.FramePadding.y;
    const ImVec2 size = CalcItemSize(size_arg, label_size.x + style.FramePadding.x * 2.0f, label_size.y + style.FramePadding.y * 2.0f);
    const ImRect bb(pos, pos + size);
    ItemSize(size, style.FramePadding.y);
    if (!ItemAdd(bb, id))
        return false;

    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held, flags);
    RenderNavCursor(bb, id);
    if (GSoftWidgets) {
        // a pill whose hover colour fades in and out
        const float hover = SoftAnimate(id, hovered ? 1.0f : 0.0f);
        const ImVec4 col = held && hovered ? GetStyleColorVec4(ImGuiCol_ButtonActive) : ImLerp(GetStyleColorVec4(ImGuiCol_Button), GetStyleColorVec4(ImGuiCol_ButtonHovered), hover);
        RenderFrame(bb.Min, bb.Max, GetColorU32(col), true, ImMax(style.FrameRounding, bb.GetHeight() * 0.5f));
    }
    else
        RenderFrame(bb.Min, bb.Max, StateColor(held, hovered, ImGuiCol_ButtonActive, ImGuiCol_ButtonHovered, ImGuiCol_Button), true, style.FrameRounding);
    TextOnField(bb.Min + style.FramePadding, bb.Max - style.FramePadding, label, NULL, &label_size, style.ButtonTextAlign, &bb);
    GTestInfo(id, label);
    return pressed;
}

bool ImGui::Button(const char* label, const ImVec2& size) { return ButtonEx(label, size); }

bool ImGui::InvisibleButton(const char* str_id, const ImVec2& size_arg, ImGuiButtonFlags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiID id = window->GetID(str_id);
    const ImVec2 size = CalcItemSize(size_arg, 0.0f, 0.0f);
    const ImRect bb(window->DC.CursorPos, window->DC.CursorPos + size);
    ItemSize(size);
    if (!ItemAdd(bb, id, NULL, (flags & ImGuiButtonFlags_EnableNav) ? 0 : ImGuiItemFlags_NoNav))
        return false;
    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held, flags);
    RenderNavCursor(bb, id);
    GTestInfo(id, str_id);
    return pressed;
}

bool ImGui::ArrowButtonEx(const char* str_id, ImGuiDir dir, ImVec2 size, ImGuiButtonFlags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiID id = window->GetID(str_id);
    const ImRect bb(window->DC.CursorPos, window->DC.CursorPos + size);
    ItemSize(size, size.y >= GetFrameHeight() ? g.Style.FramePadding.y : -1.0f);
    if (!ItemAdd(bb, id))
        return false;
    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held, flags);
    RenderNavCursor(bb, id);
    RenderFrame(bb.Min, bb.Max, StateColor(held, hovered, ImGuiCol_ButtonActive, ImGuiCol_ButtonHovered, ImGuiCol_Button), true, g.Style.FrameRounding);
    RenderArrow(window->DrawList, bb.Min + ImMax(ImVec2(0, 0), (size - ImVec2(g.FontSize, g.FontSize)) * 0.5f), GetColorU32(ImGuiCol_Text), dir);
    GTestInfo(id, str_id);
    return pressed;
}

bool ImGui::ArrowButton(const char* str_id, ImGuiDir dir) { const float h = GetFrameHeight(); return ArrowButtonEx(str_id, dir, ImVec2(h, h)); }

bool ImGui::CloseButton(ImGuiID id, const ImVec2& pos)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    const ImRect bb(pos, pos + ImVec2(g.FontSize, g.FontSize));
    ImRect hit = bb;
    if (window->OuterRectClipped.GetArea() / bb.GetArea() < 1.5f)       // a tiny window: some of it can still be grabbed
        hit.Expand(ImTrunc(hit.GetSize() * -0.25f));
    const bool visible = ItemAdd(hit, id);
    bool hovered, held;
    const bool pressed = ButtonBehavior(hit, id, &hovered, &held);
    if (!visible)
        return pressed;
    if (hovered)
        window->DrawList->AddRectFilled(bb.Min, bb.Max, GetColorU32(held ? ImGuiCol_ButtonActive : ImGuiCol_ButtonHovered));
    RenderNavCursor(bb, id, ImGuiNavRenderCursorFlags_Compact);
    const ImU32 col = GetColorU32(ImGuiCol_Text);
    const ImVec2 c = bb.GetCenter() - ImVec2(0.5f, 0.5f);
    const float e = g.FontSize * 0.5f * 0.7071f - 1.0f;
    window->DrawList->AddLine(c + ImVec2(e, e), c - ImVec2(e, e), col);
    window->DrawList->AddLine(c + ImVec2(e, -e), c + ImVec2(-e, e), col);
    return pressed;
}

bool ImGui::CollapseButton(ImGuiID id, const ImVec2& pos, ImGuiDockNode* node)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    ImDrawList* list = window->DrawList;
    const float size = g.FontSize;
    const ImRect bb(pos, pos + ImVec2(size, size));
    const bool visible = ItemAdd(bb, id);
    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held);
    if (!visible)
        return pressed;
    if (hovered || held)
        list->AddRectFilled(bb.Min, bb.Max, StateColor(held, hovered, ImGuiCol_ButtonActive, ImGuiCol_ButtonHovered, ImGuiCol_Button), GSoftWidgets ? size * 0.3f : 0.0f);
    RenderNavCursor(bb, id, ImGuiNavRenderCursorFlags_Compact);
    if (node) {
        // a line over an arrow: this one opens a menu
        const ImU32 col = GetColorU32(ImGuiCol_Text);
        const ImVec2 tip = bb.Min + ImVec2(size * 0.50f, size * 0.85f);
        list->AddRectFilled(bb.Min + ImVec2(size * 0.20f, size * 0.15f), bb.Min + ImVec2(size * 0.80f, size * 0.30f), col);
        list->AddTriangleFilled(tip - ImVec2(size * 0.30f, size * 0.40f), tip + ImVec2(size * 0.30f, -size * 0.40f), tip, col);
    }
    else if (GSoftWidgets) {
        // only seen while the mouse is on the title bar or the window is closed up
        const bool wanted = window->Collapsed || held || (g.HoveredWindow == window && window->TitleBarRect().Contains(g.IO.MousePos));
        Chevron(list, bb.GetCenter(), window->Collapsed ? ImGuiDir_Right : ImGuiDir_Down, GetColorU32(ImGuiCol_Text, SoftAnimate(id, wanted ? 1.0f : 0.0f)));
    }
    else
        RenderArrow(list, bb.Min, GetColorU32(ImGuiCol_Text), window->Collapsed ? ImGuiDir_Right : ImGuiDir_Down);
    if (IsItemActive() && IsMouseDragging(0))
        StartMouseMovingWindowOrNode(window, node, true);
    return pressed;
}

//------------------------------------------------------- scrollbar

ImGuiID ImGui::GetWindowScrollbarID(ImGuiWindow* window, ImGuiAxis axis) { return window->GetID(axis == ImGuiAxis_X ? "#SCROLLX" : "#SCROLLY"); }

void ImGui::Scrollbar(ImGuiAxis axis)
{
    static int page_dir = 0;                     // pressed beside the grab: goes by pages that way. 0: the grab is held
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    if (window->SkipItems)
        return;
    const bool x_axis = axis == ImGuiAxis_X;
    const ImGuiID id = GetWindowScrollbarID(window, axis);
    const ImRect outer = window->Rect(), inner = window->InnerRect;
    const float border = window->WindowBorderSize, thick = window->ScrollbarSizes[axis ^ 1];
    const ImRect frame = x_axis
        ? ImRect(inner.Min.x, ImMax(outer.Min.y, outer.Max.y - border - thick), inner.Max.x - border, outer.Max.y - border)
        : ImRect(ImMax(outer.Min.x, outer.Max.x - border - thick), inner.Min.y, outer.Max.x - border, inner.Max.y - border);
    const float frame_w = frame.GetWidth(), frame_h = frame.GetHeight();
    if (frame_w <= 0.0f || frame_h <= 0.0f)
        return;
    // fades away in a very low window
    float alpha = 1.0f;
    if (!x_axis && frame_h < g.FontSize + g.Style.FramePadding.y * 2.0f)
        alpha = ImSaturate((frame_h - g.FontSize) / (g.Style.FramePadding.y * 2.0f));
    if (alpha <= 0.0f)
        return;

    ImRect bb = frame;
    bb.Expand(ImVec2(-ImClamp(IM_TRUNC((frame_w - 2.0f) * 0.5f), 0.0f, 3.0f), -ImClamp(IM_TRUNC((frame_h - 2.0f) * 0.5f), 0.0f, 3.0f)));
    const float length = bb.Max[axis] - bb.Min[axis];
    const ImS64 visible = (ImS64)(inner.Max[axis] - inner.Min[axis]);
    const ImS64 contents = (ImS64)(window->ContentSize[axis] + window->WindowPadding[axis] * 2.0f);
    const ImS64 whole = ImMax(ImMax(contents, visible), (ImS64)1), scroll_max = ImMax((ImS64)1, contents - visible);
    const float grab = ImClamp(length * ((float)visible / (float)whole), g.Style.GrabMinSize, length), grab_part = grab / length;
    ImS64 scroll = (ImS64)window->Scroll[axis];

    bool held = false, hovered = false;
    ItemAdd(frame, id, NULL, ImGuiItemFlags_NoNav);
    ButtonBehavior(bb, id, &hovered, &held, ImGuiButtonFlags_NoNavFocus);

    auto grab_at = [&] { return ImSaturate((float)scroll / (float)scroll_max) * (length - grab) / length; };
    float at = grab_at();
    if (held && alpha >= 1.0f && grab_part < 1.0f) {
        const float mouse = ImSaturate((g.IO.MousePos[axis] - bb.Min[axis]) / length);
        const int side = mouse < at ? -1 : mouse > at + grab_part ? 1 : 0;
        if (g.ActiveIdIsJustActivated) {
            page_dir = g.IO.KeyShift ? 0 : side;                        // shift: straight to the mouse
            g.ScrollbarClickDeltaToGrabCenter = side == 0 && !g.IO.KeyShift ? mouse - at - grab_part * 0.5f : 0.0f;
        }
        if (page_dir == 0)
            scroll = (ImS64)(ImSaturate((mouse - g.ScrollbarClickDeltaToGrabCenter - grab_part * 0.5f) / (1.0f - grab_part)) * scroll_max);
        else if (side == page_dir && IsMouseClicked(ImGuiMouseButton_Left, true))
            scroll = ImClamp(scroll + page_dir * visible, (ImS64)0, scroll_max);
        at = grab_at();
    }

    ImRect r = bb;
    r.Min[axis] = ImLerp(bb.Min[axis], bb.Max[axis], at);
    r.Max[axis] = r.Min[axis] + grab;
    float rounding = g.Style.ScrollbarRounding;
    if (GSoftWidgets) {
        // no track, and the grab is thin until the mouse is on it
        const int across = axis ^ 1;
        const float full = r.Max[across] - r.Min[across], shown = full * ImLerp(0.4f, 0.8f, SoftAnimate(id, held || hovered ? 1.0f : 0.0f, 16.0f));
        r.Min[across] += (full - shown) * 0.5f;
        r.Max[across] -= (full - shown) * 0.5f;
        rounding = shown * 0.5f;
    }
    else {
        ImDrawFlags corners = ImDrawFlags_RoundCornersNone;
        if (x_axis)
            corners |= ImDrawFlags_RoundCornersBottomLeft | (window->ScrollbarY ? 0 : ImDrawFlags_RoundCornersBottomRight);
        else {
            if ((window->Flags & ImGuiWindowFlags_NoTitleBar) && !(window->Flags & ImGuiWindowFlags_MenuBar))
                corners |= ImDrawFlags_RoundCornersTopRight;
            if (!window->ScrollbarX)
                corners |= ImDrawFlags_RoundCornersBottomRight;
        }
        window->DrawList->AddRectFilled(frame.Min, frame.Max, GetColorU32(ImGuiCol_ScrollbarBg), window->WindowRounding, corners);
    }
    window->DrawList->AddRectFilled(r.Min, r.Max, GetColorU32(held ? ImGuiCol_ScrollbarGrabActive : hovered ? ImGuiCol_ScrollbarGrabHovered : ImGuiCol_ScrollbarGrab, alpha), rounding);
    window->Scroll[axis] = (float)scroll;
}

//------------------------------------------------------- check box, radio button, image

bool ImGui::Checkbox(const char* label, bool* v)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(label);
    const ImVec2 label_size = CalcTextSize(label, NULL, true), pos = window->DC.CursorPos;
    const float box = GetFrameHeight();
    const ImRect bb(pos, pos + ImVec2(box + LabelWidth(label_size), label_size.y + style.FramePadding.y * 2.0f));
    ItemSize(bb, style.FramePadding.y);
    if (!ItemAdd(bb, id)) {
        GTestInfo(id, label);
        return false;
    }
    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held);
    if (pressed) {
        *v = !*v;
        MarkItemEdited(id);
    }

    const ImRect check(pos, pos + ImVec2(box, box));
    const ImU32 col = GetColorU32(ImGuiCol_CheckMark);
    RenderNavCursor(bb, id);
    RenderFrame(check.Min, check.Max, StateColor(held, hovered, ImGuiCol_FrameBgActive, ImGuiCol_FrameBgHovered, ImGuiCol_FrameBg), true, style.FrameRounding);
    if (g.LastItemData.ItemFlags & ImGuiItemFlags_MixedValue) {
        const float pad = ImMax(1.0f, IM_TRUNC(box / 3.6f));
        window->DrawList->AddRectFilled(check.Min + ImVec2(pad, pad), check.Max - ImVec2(pad, pad), col, style.FrameRounding);
    }
    else if (*v) {
        const float pad = ImMax(1.0f, IM_TRUNC(box / 6.0f));
        RenderCheckMark(window->DrawList, check.Min + ImVec2(pad, pad), col, box - pad * 2.0f);
    }
    LabelBeside(check, label, label_size);
    GTestInfo(id, label);
    return pressed;
}

bool ImGui::RadioButton(const char* label, bool active)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(label);
    const ImVec2 label_size = CalcTextSize(label, NULL, true), pos = window->DC.CursorPos;
    const float box = GetFrameHeight();
    const ImRect check(pos, pos + ImVec2(box, box)), bb(pos, pos + ImVec2(box + LabelWidth(label_size), label_size.y + style.FramePadding.y * 2.0f));
    ItemSize(bb, style.FramePadding.y);
    if (!ItemAdd(bb, id))
        return false;
    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held);
    if (pressed)
        MarkItemEdited(id);

    ImDrawList* list = window->DrawList;
    ImVec2 c = check.GetCenter();
    c = ImVec2(IM_ROUND(c.x), IM_ROUND(c.y));
    const float radius = (box - 1.0f) * 0.5f;
    const int segments = list->_CalcCircleAutoSegmentCount(radius);
    RenderNavCursor(bb, id);
    list->AddCircleFilled(c, radius, StateColor(held, hovered, ImGuiCol_FrameBgActive, ImGuiCol_FrameBgHovered, ImGuiCol_FrameBg), segments);
    if (active)
        list->AddCircleFilled(c, radius - ImMax(1.0f, IM_TRUNC(box / 6.0f)), GetColorU32(ImGuiCol_CheckMark));
    if (style.FrameBorderSize > 0.0f) {
        list->AddCircle(c + ImVec2(1, 1), radius, GetColorU32(ImGuiCol_BorderShadow), segments, style.FrameBorderSize);
        list->AddCircle(c, radius, GetColorU32(ImGuiCol_Border), segments, style.FrameBorderSize);
    }
    LabelBeside(check, label, label_size);
    GTestInfo(id, label);
    return pressed;
}

bool ImGui::RadioButton(const char* label, int* v, int v_button)
{
    const bool pressed = RadioButton(label, *v == v_button);
    if (pressed)
        *v = v_button;
    return pressed;
}

void ImGui::Image(ImTextureID texture, const ImVec2& size, const ImVec2& uv0, const ImVec2& uv1, const ImVec4& tint, const ImVec4& border)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return;
    const float b = border.w > 0.0f ? 1.0f : 0.0f;
    const ImVec2 pad(b, b);
    const ImRect bb(window->DC.CursorPos, window->DC.CursorPos + size + pad * 2.0f);
    ItemSize(bb);
    if (!ItemAdd(bb, 0))
        return;
    if (b > 0.0f)
        window->DrawList->AddRect(bb.Min, bb.Max, GetColorU32(border), 0.0f, 0, b);
    window->DrawList->AddImage(texture, bb.Min + pad, bb.Max - pad, uv0, uv1, GetColorU32(tint));
}

bool ImGui::ImageButton(const char* str_id, ImTextureID texture, const ImVec2& size, const ImVec2& uv0, const ImVec2& uv1, const ImVec4& bg, const ImVec4& tint)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiID id = window->GetID(str_id);
    const ImVec2 pad = g.Style.FramePadding;
    const ImRect bb(window->DC.CursorPos, window->DC.CursorPos + size + pad * 2.0f);
    ItemSize(bb);
    if (!ItemAdd(bb, id))
        return false;
    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held);
    RenderNavCursor(bb, id);
    RenderFrame(bb.Min, bb.Max, StateColor(held, hovered, ImGuiCol_ButtonActive, ImGuiCol_ButtonHovered, ImGuiCol_Button), true, ImClamp(ImMin(pad.x, pad.y), 0.0f, g.Style.FrameRounding));
    if (bg.w > 0.0f)
        window->DrawList->AddRectFilled(bb.Min + pad, bb.Max - pad, GetColorU32(bg));
    window->DrawList->AddImage(texture, bb.Min + pad, bb.Max - pad, uv0, uv1, GetColorU32(tint));
    GTestInfo(id, str_id);
    return pressed;
}

//------------------------------------------------------- splitter

bool ImGui::SplitterBehavior(const ImRect& bb, ImGuiID id, ImGuiAxis axis, float* size1, float* size2, float min_size1, float min_size2, float hover_extend, float hover_delay, ImU32 bg_col)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    if (!ItemAdd(bb, id, NULL, ImGuiItemFlags_NoNav))
        return false;
    ImRect hit = bb, shown = bb;
    hit.Expand(axis == ImGuiAxis_Y ? ImVec2(0.0f, hover_extend) : ImVec2(hover_extend, 0.0f));
    bool hovered, held;
    ButtonBehavior(hit, id, &hovered, &held, ImGuiButtonFlags_FlattenChildren | ImGuiButtonFlags_AllowOverlap);
    if (hovered)
        g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_HoveredRect;
    if (held || (hovered && g.HoveredIdPreviousFrame == id && g.HoveredIdTimer >= hover_delay))
        SetMouseCursor(axis == ImGuiAxis_Y ? ImGuiMouseCursor_ResizeNS : ImGuiMouseCursor_ResizeEW);
    if (held) {
        const float moved = (g.IO.MousePos - g.ActiveIdClickOffset - hit.Min)[axis];
        const float d = ImMin(ImMax(moved, -ImMax(0.0f, *size1 - min_size1)), ImMax(0.0f, *size2 - min_size2));
        if (d != 0.0f) {
            *size1 = ImMax(*size1 + d, min_size1);
            *size2 = ImMax(*size2 - d, min_size2);
            shown.Translate(axis == ImGuiAxis_X ? ImVec2(d, 0.0f) : ImVec2(0.0f, d));
            MarkItemEdited(id);
        }
    }
    if (bg_col & IM_COL32_A_MASK)
        window->DrawList->AddRectFilled(shown.Min, shown.Max, bg_col);
    window->DrawList->AddRectFilled(shown.Min, shown.Max, GetColorU32(held ? ImGuiCol_SeparatorActive : hovered && g.HoveredIdTimer >= hover_delay ? ImGuiCol_SeparatorHovered : ImGuiCol_Separator));
    return held;
}

//------------------------------------------------------- numbers of any type

static const ImGuiDataTypeInfo DataTypes[ImGuiDataType_COUNT] = {
    { 1, "S8", "%d", "%d" }, { 1, "U8", "%u", "%u" }, { 2, "S16", "%d", "%d" }, { 2, "U16", "%u", "%u" }, { 4, "S32", "%d", "%d" }, { 4, "U32", "%u", "%u" },
    { 8, "S64", "%lld", "%lld" }, { 8, "U64", "%llu", "%llu" }, { 4, "float", "%.3f", "%f" }, { 8, "double", "%f", "%lf" }, { 1, "bool", "%d", "%d" }, { 0, "char*", "%s", "%s" } };

const ImGuiDataTypeInfo* ImGui::DataTypeGetInfo(ImGuiDataType type) { return &DataTypes[type]; }

// calls f with a null pointer of the type
template <typename F> static auto WithType(ImGuiDataType type, F&& f)
{
    switch (type) {
    case ImGuiDataType_S8:     return f((ImS8*)NULL);
    case ImGuiDataType_U8:     return f((ImU8*)NULL);
    case ImGuiDataType_S16:    return f((ImS16*)NULL);
    case ImGuiDataType_U16:    return f((ImU16*)NULL);
    case ImGuiDataType_U32:    return f((ImU32*)NULL);
    case ImGuiDataType_S64:    return f((ImS64*)NULL);
    case ImGuiDataType_U64:    return f((ImU64*)NULL);
    case ImGuiDataType_Float:  return f((float*)NULL);
    case ImGuiDataType_Double: return f((double*)NULL);
    default:                   return f((int*)NULL);
    }
}
#define TYPE_OF(p) std::remove_pointer_t<decltype(p)>

template <typename T> static T LowestOf()
{
    if constexpr (std::is_same_v<T, float>) return -FLT_MAX;
    else if constexpr (std::is_same_v<T, double>) return -DBL_MAX;
    else if constexpr (std::is_unsigned_v<T>) return 0;
    else return (T)((ImU64)1 << (sizeof(T) * 8 - 1));
}
template <typename T> static T HighestOf()
{
    if constexpr (std::is_same_v<T, float>) return FLT_MAX;
    else if constexpr (std::is_same_v<T, double>) return DBL_MAX;
    else return (T)~LowestOf<T>();
}

int ImGui::DataTypeFormatString(char* buf, int size, ImGuiDataType type, const void* v, const char* format)
{
    return WithType(type, [&](auto* t) { return ImFormatString(buf, size, format, *(const TYPE_OF(t)*)v); });
}

int ImGui::DataTypeCompare(ImGuiDataType type, const void* a, const void* b)
{
    return WithType(type, [&](auto* t) { typedef TYPE_OF(t) T; const T x = *(const T*)a, y = *(const T*)b; return x < y ? -1 : x > y ? 1 : 0; });
}

bool ImGui::DataTypeClamp(ImGuiDataType type, void* v, const void* min, const void* max)
{
    return WithType(type, [&](auto* t) {
        typedef TYPE_OF(t) T;
        T& x = *(T*)v;
        if (min && x < *(const T*)min) { x = *(const T*)min; return true; }
        if (max && x > *(const T*)max) { x = *(const T*)max; return true; }
        return false;
    });
}

// whole numbers stop at their ends
void ImGui::DataTypeApplyOp(ImGuiDataType type, int op, void* out, const void* a, const void* b)
{
    WithType(type, [&](auto* t) {
        typedef TYPE_OF(t) T;
        const T x = *(const T*)a, y = *(const T*)b;
        if constexpr (std::is_floating_point_v<T>)
            *(T*)out = op == '+' ? x + y : x - y;
        else {
            const T low = LowestOf<T>(), high = HighestOf<T>(), zero = 0;
            if (op == '+')
                *(T*)out = y < zero && x < (T)(low - y) ? low : y > zero && x > (T)(high - y) ? high : (T)(x + y);
            else
                *(T*)out = y > zero && x < (T)(low + y) ? low : y < zero && x > (T)(high + y) ? high : (T)(x - y);
        }
        return 0;
    });
}

//--- formats: "%5.2f units"

static const char* FormatStart(const char* f)
{
    for (; *f; f++)
        if (*f == '%') {
            if (f[1] != '%')
                break;
            f++;
        }
    return f;
}

// past its last letter. From FormatStart
static const char* FormatEnd(const char* f)
{
    if (*f != '%')
        return f;
    for (; *f; f++)
        if (((*f >= 'a' && *f <= 'z') || (*f >= 'A' && *f <= 'Z')) && !strchr("ILhjltwz", *f))
            return f + 1;
    return f;
}

// the digits behind the point, -1 when they vary
static int FormatPrecision(const char* f, int normal)
{
    f = FormatStart(f);
    if (*f != '%')
        return normal;
    for (f++; *f >= '0' && *f <= '9'; f++) {}
    int precision = INT_MAX;
    if (*f == '.') {
        f++;
        const bool minus = *f == '-';
        if (minus || *f == '+')
            f++;
        for (precision = 0; *f >= '0' && *f <= '9'; f++)
            precision = ImMin(precision * 10 + (*f - '0'), 1000);
        if (minus || precision > 99)
            precision = normal;
    }
    if (*f == 'e' || *f == 'E' || ((*f == 'g' || *f == 'G') && precision == INT_MAX))
        return -1;
    return precision == INT_MAX ? normal : precision;
}

// only the %.. part. scan: also without width and precision, which sscanf reads differently
static void FormatOnly(const char* f, char* out, int size, bool scan)
{
    const char* end = FormatEnd(f);
    bool letter = false;
    for (int n = 0; f < end && n < size - 1; f++) {
        if (scan && !letter && ((*f >= '0' && *f <= '9') || *f == '.' || *f == '+' || *f == '#'))
            continue;
        letter |= (*f >= 'a' && *f <= 'z') || (*f >= 'A' && *f <= 'Z');
        if (*f != '\'' && *f != '$' && *f != '_') {
            *out++ = *f;
            n++;
        }
    }
    *out = 0;
}

bool ImGui::DataTypeApplyFromText(const char* text, ImGuiDataType type, void* v, const char* format, void* v_when_empty)
{
    const ImGuiDataTypeInfo* info = DataTypeGetInfo(type);
    char before[8], only[32];
    memcpy(before, v, info->Size);
    while (ImCharIsBlankA(*text))
        text++;
    if (!*text) {
        if (!v_when_empty)
            return false;
        memcpy(v, v_when_empty, info->Size);
        return memcmp(before, v, info->Size) != 0;
    }
    if (type == ImGuiDataType_Float || type == ImGuiDataType_Double)
        format = info->ScanFmt;
    else {
        FormatOnly(FormatStart(format), only, IM_ARRAYSIZE(only), true);
        format = only;
    }
    int small = 0;
    if (sscanf(text, format, info->Size >= 4 ? v : &small) < 1)
        return false;
    if (info->Size < 4)
        WithType(type, [&](auto* t) {
            typedef TYPE_OF(t) T;
            if constexpr (sizeof(T) < 4)
                *(T*)v = (T)ImClamp(small, (int)LowestOf<T>(), (int)HighestOf<T>());
            return 0;
        });
    return memcmp(before, v, info->Size) != 0;
}

//------------------------------------------------------- a value and its place between two ends

template <typename T> struct Range
{
    typedef typename std::conditional_t<std::is_floating_point_v<T>, std::type_identity<T>, std::make_signed<T>>::type S;
    typedef std::conditional_t<(sizeof(T) > 4), double, float> F;
    static constexpr bool Whole = !std::is_floating_point_v<T>;
    T     min, max;
    bool  log;
    float eps = 0.0f, dead = 0.0f;               // with log: what counts as 0, and half of its stop, 0..1

    // the ends without 0, which has no logarithm
    void Ends(T low, T high, F& a, F& b) const
    {
        a = ImAbs((F)low) < eps ? (low < 0 ? -eps : eps) : (F)low;
        b = ImAbs((F)high) < eps ? (high < 0 ? -eps : eps) : (F)high;
    }

    float ToRatio(T v) const
    {
        if (min == max)
            return 0.0f;
        const T c = min < max ? ImClamp(v, min, max) : ImClamp(v, max, min);
        if (!log)
            return (float)((F)(S)(c - min) / (F)(S)(max - min));
        const bool flipped = max < min;
        const T low = flipped ? max : min, high = flipped ? min : max;
        F a, b;
        Ends(low, high, a, b);
        if (low == 0 && high < 0)
            a = -eps;
        else if (high == 0 && low < 0)
            b = -eps;
        float r;
        if (c <= a)
            r = 0.0f;
        else if (c >= b)
            r = 1.0f;
        else if (low * high < 0) {
            // through 0: each side has its own curve
            const float zero = -(float)low / ((float)high - (float)low), left = zero - dead, right = zero + dead;
            if (v == 0)
                r = zero;
            else if (v < 0)
                r = (1.0f - (float)(std::log(-(F)c / eps) / std::log(-a / eps))) * left;
            else
                r = right + (float)(std::log((F)c / eps) / std::log(b / eps)) * (1.0f - right);
        }
        else if (low < 0 || high < 0)
            r = 1.0f - (float)(std::log(-(F)c / -b) / std::log(-a / -b));
        else
            r = (float)(std::log((F)c / a) / std::log(b / a));
        return flipped ? 1.0f - r : r;
    }

    T ToValue(float t) const
    {
        if (t <= 0.0f || min == max)
            return min;
        if (t >= 1.0f)
            return max;
        if (!log) {
            if constexpr (Whole)
                return (T)((S)min + (S)((F)(S)(max - min) * t + (F)(min > max ? -0.5 : 0.5)));
            else
                return ImLerp(min, max, t);
        }
        F a, b;
        Ends(min, max, a, b);
        const bool flipped = max < min;
        if (flipped)
            ImSwap(a, b);
        if (max == 0 && min < 0)
            b = -eps;
        if (flipped)
            t = 1.0f - t;
        if (min * max < 0) {
            const float zero = -(float)ImMin(min, max) / ImAbs((float)max - (float)min), left = zero - dead, right = zero + dead;
            if (t >= left && t <= right)
                return 0;
            if (t < zero)
                return (T) - (eps * ImPow((F)(-a / eps), (F)(1.0f - t / left)));
            return (T)(eps * ImPow((F)(b / eps), (F)((t - right) / (1.0f - right))));
        }
        if (min < 0 || max < 0)
            return (T) - (-b * ImPow((F)(-a / -b), (F)(1.0f - t)));
        return (T)(a * ImPow((F)(b / a), (F)t));
    }
};

// as it is shown
template <typename T> static T RoundToFormat(const char* format, ImGuiSliderFlags flags, T v)
{
    if constexpr (std::is_floating_point_v<T>) {
        format = FormatStart(format);
        if (!(flags & ImGuiSliderFlags_NoRoundToFormat) && *format == '%') {
            char only[32], text[64];
            FormatOnly(format, only, IM_ARRAYSIZE(only), false);
            ImFormatString(text, IM_ARRAYSIZE(text), only, v);
            v = (T)atof(text);
        }
    }
    return v;
}

static bool TweakKey(bool slow)
{
    if (GImGui->NavInputSource == ImGuiInputSource_Gamepad)
        return IsKeyDown(slow ? ImGuiKey_GamepadL1 : ImGuiKey_GamepadR1);
    return IsKeyDown(slow ? ImGuiKey_LeftCtrl : ImGuiKey_LeftShift) || IsKeyDown(slow ? ImGuiKey_RightCtrl : ImGuiKey_RightShift);
}

// small whole numbers are worked on as 32 bits
template <typename F> static bool Wide(ImGuiDataType type, void* v, F&& f)
{
    return WithType(type, [&](auto* t) {
        typedef TYPE_OF(t) T;
        typedef std::conditional_t<(sizeof(T) >= 4), T, std::conditional_t<std::is_signed_v<T>, ImS32, ImU32>> W;
        W w = (W) * (T*)v;
        const bool changed = f(&w, (T*)NULL);
        if (changed)
            *(T*)v = (T)w;
        return changed;
    });
}

//------------------------------------------------------- drag

static const float DragThreshold = 0.50f;        // of the normal one

template <typename T> static bool DragValue(T* v, float speed, T min, T max, const char* format, ImGuiSliderFlags flags)
{
    ImGuiContext& g = *GImGui;
    typedef typename Range<T>::S S;
    const bool whole = Range<T>::Whole;
    const ImGuiAxis axis = (flags & ImGuiSliderFlags_Vertical) ? ImGuiAxis_Y : ImGuiAxis_X;
    const bool bounded = min < max || (min == max && (min != 0 || (flags & ImGuiSliderFlags_ClampZeroRange)));
    const bool wraps = bounded && (flags & ImGuiSliderFlags_WrapAround);
    Range<T> range = { min, max, (flags & ImGuiSliderFlags_Logarithmic) != 0 };
    if (speed == 0.0f && bounded && max - min < FLT_MAX)
        speed = (float)((max - min) * g.DragSpeedDefaultRatio);

    float d = 0.0f;
    if (g.ActiveIdSource == ImGuiInputSource_Mouse && IsMousePosValid() && IsMouseDragPastThreshold(0, g.IO.MouseDragThreshold * DragThreshold)) {
        d = g.IO.MouseDelta[axis];
        if (g.IO.KeyAlt && !(flags & ImGuiSliderFlags_NoSpeedTweaks))
            d *= 1.0f / 100.0f;
        if (g.IO.KeyShift && !(flags & ImGuiSliderFlags_NoSpeedTweaks))
            d *= 10.0f;
    }
    else if (g.ActiveIdSource == ImGuiInputSource_Keyboard || g.ActiveIdSource == ImGuiInputSource_Gamepad) {
        const int precision = whole ? 0 : FormatPrecision(format, 3);
        const bool tweaks = !(flags & ImGuiSliderFlags_NoSpeedTweaks);
        d = GetNavTweakPressedAmount(axis) * (tweaks && TweakKey(true) ? 1.0f / 10.0f : tweaks && TweakKey(false) ? 10.0f : 1.0f);
        speed = ImMax(speed, precision < 0 ? FLT_MIN : ImPow(10.0f, (float)-precision));    // a step that shows
    }
    d *= axis == ImGuiAxis_Y ? -speed : speed;
    if (range.log && max - min < FLT_MAX && max - min > 0.000001f)
        d /= (float)(max - min);

    // what is too little to change the value yet is kept
    if (g.ActiveIdIsJustActivated || (bounded && !wraps && ((*v >= max && d > 0.0f) || (*v <= min && d < 0.0f)))) {
        g.DragCurrentAccum = 0.0f;
        g.DragCurrentAccumDirty = false;
    }
    else if (d != 0.0f) {
        g.DragCurrentAccum += d;
        g.DragCurrentAccumDirty = true;
    }
    if (!g.DragCurrentAccumDirty)
        return false;
    g.DragCurrentAccumDirty = false;

    T now = *v;
    if (range.log) {
        range.eps = ImPow(0.1f, (float)(whole ? 1 : FormatPrecision(format, 3)));
        const float before = range.ToRatio(now);
        now = RoundToFormat(format, flags, range.ToValue(before + g.DragCurrentAccum));
        g.DragCurrentAccum -= range.ToRatio(now) - before;
    }
    else {
        now = RoundToFormat(format, flags, (T)(now + (S)g.DragCurrentAccum));
        g.DragCurrentAccum -= (float)((S)now - (S)*v);
    }
    if (now == 0)
        now = 0;                                 // no -0

    if (*v != now && bounded) {
        if (wraps) {
            const T round = max - min + (whole ? 1 : 0);
            if (now < min)
                now += round;
            if (now > max)
                now -= round;
        }
        else {
            // whole numbers can go around their own end
            if (now < min || (now > *v && d < 0.0f && whole))
                now = min;
            if (now > max || (now < *v && d > 0.0f && whole))
                now = max;
        }
    }
    if (*v == now)
        return false;
    *v = now;
    return true;
}

bool ImGui::DragBehavior(ImGuiID id, ImGuiDataType type, void* v, float speed, const void* min, const void* max, const char* format, ImGuiSliderFlags flags)
{
    ImGuiContext& g = *GImGui;
    if (g.ActiveId != id)
        return false;
    const bool keys = g.ActiveIdSource == ImGuiInputSource_Keyboard || g.ActiveIdSource == ImGuiInputSource_Gamepad;
    if ((g.ActiveIdSource == ImGuiInputSource_Mouse && !g.IO.MouseDown[0]) || (keys && g.NavActivatePressedId == id && !g.ActiveIdIsJustActivated)) {
        ClearActiveID();
        return false;
    }
    if ((g.LastItemData.ItemFlags & ImGuiItemFlags_ReadOnly) || (flags & ImGuiSliderFlags_ReadOnly))
        return false;
    return Wide(type, v, [&](auto* w, auto* t) {
        typedef TYPE_OF(w) W;
        typedef TYPE_OF(t) T;
        return DragValue<W>(w, speed, min ? (W) * (const T*)min : (W)LowestOf<T>(), max ? (W) * (const T*)max : (W)HighestOf<T>(), format, flags);
    });
}

//------------------------------------------------------- slider

// fan: values the mouse stops at, set for the next slider and taken over by it
static const float* SliderStops = NULL;
static const float* SliderNextStops = NULL;
static int SliderStopsCount = 0, SliderNextStopsCount = 0;

void ImGui::SetNextSliderStops(const float* stops, int count)
{
    SliderNextStops = stops;
    SliderNextStopsCount = count;
}

template <typename T> static bool SlideValue(const ImRect& bb, ImGuiID id, T* v, T min, T max, const char* format, ImGuiSliderFlags flags, ImRect* out_grab)
{
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const bool whole = Range<T>::Whole;
    const ImGuiAxis axis = (flags & ImGuiSliderFlags_Vertical) ? ImGuiAxis_Y : ImGuiAxis_X;
    const float span = (float)(min < max ? max - min : min - max), pad = 2.0f;
    const float length = bb.Max[axis] - bb.Min[axis] - pad * 2.0f;
    // few whole numbers: the grab is as wide as one
    const float grab = ImMin(whole && span >= 0.0f ? ImMax(length / (span + 1), style.GrabMinSize) : style.GrabMinSize, length);
    const float usable = length - grab, from = bb.Min[axis] + pad + grab * 0.5f, to = bb.Max[axis] - pad - grab * 0.5f;
    Range<T> range = { min, max, (flags & ImGuiSliderFlags_Logarithmic) != 0 };
    if (range.log) {
        range.eps = ImPow(0.1f, (float)(whole ? 1 : FormatPrecision(format, 3)));
        range.dead = style.LogSliderDeadzone * 0.5f / ImMax(usable, 1.0f);
    }
    auto grab_pos = [&] {
        const float t = range.ToRatio(*v);
        return ImLerp(from, to, axis == ImGuiAxis_Y ? 1.0f - t : t);
    };

    bool changed = false;
    if (g.ActiveId == id) {
        bool set = false;
        float t = 0.0f;
        if (g.ActiveIdSource == ImGuiInputSource_Mouse) {
            if (!g.IO.MouseDown[0])
                ClearActiveID();
            else {
                const float mouse = g.IO.MousePos[axis];
                if (g.ActiveIdIsJustActivated) {
                    // taken by its grab it does not jump to the mouse
                    const float off = mouse - grab_pos();
                    g.SliderGrabClickOffset = !whole && off >= -grab * 0.5f - 1.0f && off <= grab * 0.5f + 1.0f ? off : 0.0f;
                }
                if (usable > 0.0f)
                    t = ImSaturate((mouse - g.SliderGrabClickOffset - from) / usable);
                if (axis == ImGuiAxis_Y)
                    t = 1.0f - t;
                set = true;
            }
        }
        else if (g.ActiveIdSource == ImGuiInputSource_Keyboard || g.ActiveIdSource == ImGuiInputSource_Gamepad) {
            if (g.ActiveIdIsJustActivated) {
                g.SliderCurrentAccum = 0.0f;
                g.SliderCurrentAccumDirty = false;
            }
            float d = GetNavTweakPressedAmount(axis) * (axis == ImGuiAxis_X ? 1.0f : -1.0f);
            if (d != 0.0f) {
                const bool slow = TweakKey(true);
                if (!whole && FormatPrecision(format, 3) > 0)
                    d /= slow ? 1000.0f : 100.0f;
                else if ((span <= 100.0f && span != 0.0f) || slow)
                    d = (d < 0.0f ? -1.0f : 1.0f) / span;               // by one
                else
                    d /= 100.0f;
                if (TweakKey(false))
                    d *= 10.0f;
                g.SliderCurrentAccum += d;
                g.SliderCurrentAccumDirty = true;
            }
            d = g.SliderCurrentAccum;
            if (g.NavActivatePressedId == id && !g.ActiveIdIsJustActivated)
                ClearActiveID();
            else if (g.SliderCurrentAccumDirty) {
                t = range.ToRatio(*v);
                if ((t >= 1.0f && d > 0.0f) || (t <= 0.0f && d < 0.0f))
                    g.SliderCurrentAccum = 0.0f;
                else {
                    // what rounding took away is kept for the next press
                    const float before = t;
                    set = true;
                    t = ImSaturate(t + d);
                    const float moved = range.ToRatio(RoundToFormat(format, flags, range.ToValue(t))) - before;
                    g.SliderCurrentAccum -= d > 0 ? ImMin(moved, d) : ImMax(moved, d);
                }
                g.SliderCurrentAccumDirty = false;
            }
        }
        if (set && !(g.LastItemData.ItemFlags & ImGuiItemFlags_ReadOnly) && !(flags & ImGuiSliderFlags_ReadOnly)) {
            T now = RoundToFormat(format, flags, range.ToValue(t));
            // shift passes the stops
            if (g.ActiveIdSource == ImGuiInputSource_Mouse && !g.IO.KeyShift) {
                float nearest = g.FontSize * 0.35f;
                for (int i = 0; i < SliderStopsCount; i++) {
                    const T stop = (T)SliderStops[i];
                    const float away = ImFabs(range.ToRatio(stop) - t) * usable;
                    if (stop >= min && stop <= max && away < nearest) {
                        nearest = away;
                        now = stop;
                    }
                }
            }
            changed = *v != now;
            *v = now;
        }
    }

    *out_grab = ImRect(bb.Min, bb.Min);
    if (length >= 1.0f) {
        *out_grab = ImRect(bb.Min + ImVec2(pad, pad), bb.Max - ImVec2(pad, pad));
        const float at = grab_pos();
        out_grab->Min[axis] = at - grab * 0.5f;
        out_grab->Max[axis] = at + grab * 0.5f;
    }
    return changed;
}

bool ImGui::SliderBehavior(const ImRect& bb, ImGuiID id, ImGuiDataType type, void* v, const void* min, const void* max, const char* format, ImGuiSliderFlags flags, ImRect* out_grab)
{
    return Wide(type, v, [&](auto* w, auto* t) {
        typedef TYPE_OF(w) W;
        typedef TYPE_OF(t) T;
        return SlideValue<W>(bb, id, w, (W) * (const T*)min, (W) * (const T*)max, format, flags, out_grab);
    });
}

//------------------------------------------------------- drag and slider fields

static bool NumberField(const char* label, ImGuiDataType type, void* v, bool slider, float speed, const void* min, const void* max, const char* format, ImGuiSliderFlags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(label);
    const float w = CalcItemWidth();
    const ImVec2 label_size = CalcTextSize(label, NULL, true);
    const ImRect frame(window->DC.CursorPos, window->DC.CursorPos + ImVec2(w, label_size.y + style.FramePadding.y * 2.0f));
    const ImRect bb(frame.Min, frame.Max + ImVec2(LabelWidth(label_size), 0.0f));
    const bool can_type = !(flags & ImGuiSliderFlags_NoInput);
    ItemSize(bb, style.FramePadding.y);
    if (!ItemAdd(bb, id, &frame, can_type ? ImGuiItemFlags_Inputable : 0))
        return false;
    if (!format)
        format = DataTypeGetInfo(type)->PrintFmt;

    const bool hovered = ItemHoverable(frame, id, g.LastItemData.ItemFlags);
    bool typing = can_type && TempInputIsActive(id);
    if (!typing) {
        // Ctrl and a click, Tab or Enter: typed in. A drag also with a double click
        const bool clicked = hovered && IsMouseClicked(0, ImGuiInputFlags_None, id);
        const bool twice = !slider && hovered && IsMouseDoubleClicked(0, id);
        const bool activate = clicked || twice || g.NavActivateId == id;
        if (clicked || twice)
            SetKeyOwner(ImGuiKey_MouseLeft, id);
        if (activate && can_type)
            typing = (clicked && g.IO.KeyCtrl) || twice || (g.NavActivateId == id && g.NavActivateIsTyping);
        if (!slider && g.IO.ConfigDragClickToInputText && can_type && !typing && g.ActiveId == id && hovered && g.IO.MouseReleased[0] && !IsMouseDragPastThreshold(0, g.IO.MouseDragThreshold * DragThreshold)) {
            g.NavActivateId = id;
            g.NavActivateIsTyping = true;
            typing = true;
        }
        if (activate && !typing) {
            SetActiveID(id, window);
            FocusWindow(window);
            if (clicked || twice)
                SetNavID(id, window);
            g.ActiveIdUsesArrows = true;
        }
    }
    if (typing) {
        bool clamps = (flags & ImGuiSliderFlags_ClampOnInput) != 0;
        if (!slider && clamps) {
            // a drag without a range has none here either
            const int order = min && max ? DataTypeCompare(type, min, max) : -1;
            const ImU64 zero = 0;
            clamps = (min || max) && (order < 0 || (order == 0 && (DataTypeCompare(type, min, &zero) != 0 || (flags & ImGuiSliderFlags_ClampZeroRange))));
        }
        return TempInputScalar(frame, id, label, type, v, format, clamps ? min : NULL, clamps ? max : NULL);
    }

    RenderNavCursor(frame, id);
    RenderFrame(frame.Min, frame.Max, GetColorU32(g.ActiveId == id ? ImGuiCol_FrameBgActive : hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg), true, style.FrameRounding);
    bool changed;
    if (slider) {
        ImRect grab;
        changed = SliderBehavior(frame, id, type, v, min, max, format, flags, &grab);
        SliderStopsCount = 0;
        if (grab.Max.x > grab.Min.x)
            window->DrawList->AddRectFilled(grab.Min, grab.Max, GetColorU32(g.ActiveId == id ? ImGuiCol_SliderGrabActive : ImGuiCol_SliderGrab), style.GrabRounding);
    }
    else
        changed = DragBehavior(id, type, v, speed, min, max, format, flags);
    if (changed)
        MarkItemEdited(id);

    char text[64];
    const char* end = text + DataTypeFormatString(text, IM_ARRAYSIZE(text), type, v, format);
    const ImVec2 middle(0.5f, 0.5f);
    // a dark edge keeps the value readable when the grab moves under it. As see-through as the text
    const float text_alpha = GetStyleColorVec4(ImGuiCol_Text).w;
    if (slider && text_alpha > 0.0f) {
        PushStyleColor(ImGuiCol_Text, IM_COL32(0, 0, 0, (int)(text_alpha * 255.0f)));
        for (int i = 0; i < 9; i++)
            if (i != 4) {
                const ImVec2 off((float)(i / 3 - 1), (float)(i % 3 - 1));
                TextOnField(frame.Min + off, frame.Max + off, text, end, NULL, middle);
            }
        PopStyleColor();
    }
    TextOnField(frame.Min, frame.Max, text, end, NULL, middle);
    LabelBeside(frame, label, label_size);
    GTestInfo(id, label);
    return changed;
}

bool ImGui::DragScalar(const char* label, ImGuiDataType type, void* v, float speed, const void* min, const void* max, const char* format, ImGuiSliderFlags flags)
{
    return NumberField(label, type, v, false, speed, min, max, format, flags);
}

bool ImGui::SliderScalar(const char* label, ImGuiDataType type, void* v, const void* min, const void* max, const char* format, ImGuiSliderFlags flags)
{
    SliderStops = SliderNextStops;
    SliderStopsCount = SliderNextStopsCount;
    SetNextSliderStops(NULL, 0);
    return NumberField(label, type, v, true, 0.0f, min, max, format, flags);
}

// several beside each other
template <typename F> static bool NumberFields(const char* label, ImGuiDataType type, void* v, int components, F&& field)
{
    if (GetCurrentWindow()->SkipItems)
        return false;
    const float gap = GImGui->Style.ItemInnerSpacing.x;
    bool changed = false;
    BeginGroup();
    PushID(label);
    PushMultiItemsWidths(components, CalcItemWidth());
    for (int i = 0; i < components; i++) {
        PushID(i);
        if (i > 0)
            SameLine(0, gap);
        changed |= field((char*)v + i * DataTypeGetInfo(type)->Size);
        PopID();
        PopItemWidth();
    }
    PopID();
    const char* label_end = FindRenderedTextEnd(label);
    if (label != label_end) {
        SameLine(0, gap);
        TextEx(label, label_end);
    }
    EndGroup();
    return changed;
}

bool ImGui::DragScalarN(const char* label, ImGuiDataType type, void* v, int components, float speed, const void* min, const void* max, const char* format, ImGuiSliderFlags flags)
{
    return NumberFields(label, type, v, components, [&](void* p) { return DragScalar("", type, p, speed, min, max, format, flags); });
}

bool ImGui::SliderScalarN(const char* label, ImGuiDataType type, void* v, int components, const void* min, const void* max, const char* format, ImGuiSliderFlags flags)
{
    return NumberFields(label, type, v, components, [&](void* p) { return SliderScalar("", type, p, min, max, format, flags); });
}

bool ImGui::DragFloat(const char* label, float* v, float speed, float min, float max, const char* format, ImGuiSliderFlags flags)
{
    return DragScalar(label, ImGuiDataType_Float, v, speed, &min, &max, format, flags);
}

bool ImGui::DragFloat3(const char* label, float v[3], float speed, float min, float max, const char* format, ImGuiSliderFlags flags)
{
    return DragScalarN(label, ImGuiDataType_Float, v, 3, speed, &min, &max, format, flags);
}

bool ImGui::SliderFloat(const char* label, float* v, float min, float max, const char* format, ImGuiSliderFlags flags)
{
    return SliderScalar(label, ImGuiDataType_Float, v, &min, &max, format, flags);
}

//------------------------------------------------------- tree

bool ImGui::TreeNodeBehavior(ImGuiID id, ImGuiTreeNodeFlags flags, const char* label, const char* label_end)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    ImGuiStorage* kept = window->DC.StateStorage;
    const bool framed = (flags & ImGuiTreeNodeFlags_Framed) != 0, leaf = (flags & ImGuiTreeNodeFlags_Leaf) != 0;
    const bool all_columns = (flags & ImGuiTreeNodeFlags_SpanAllColumns) && g.CurrentTable, label_all_columns = (flags & ImGuiTreeNodeFlags_LabelSpanAllColumns) && g.CurrentTable;
    const float size = g.FontSize, base = window->DC.CurrLineTextBaseOffset;
    const ImVec2 pad = framed || (flags & ImGuiTreeNodeFlags_FramePadding) ? style.FramePadding : ImVec2(style.FramePadding.x, ImMin(base, style.FramePadding.y));
    const ImVec2 cursor = window->DC.CursorPos;
    if (!label_end)
        label_end = FindRenderedTextEnd(label);
    const ImVec2 label_size = CalcTextSize(label, label_end, false);
    const float text_x = size + pad.x * (framed ? 3 : 2), text_w = size + label_size.x + pad.x * 2;
    const float height = ImMax(ImMin(window->DC.CurrLineSize.y, size + style.FramePadding.y * 2), label_size.y + pad.y * 2);

    ImRect frame(cursor.x, cursor.y, window->WorkRect.Max.x, cursor.y + height);
    if (all_columns) {
        frame.Min.x = window->ParentWorkRect.Min.x;
        frame.Max.x = window->ParentWorkRect.Max.x;
    }
    else {
        if (flags & ImGuiTreeNodeFlags_SpanFullWidth)
            frame.Min.x = window->WorkRect.Min.x;
        if (flags & ImGuiTreeNodeFlags_SpanLabelWidth)
            frame.Max.x = cursor.x + text_w + pad.x;
    }
    if (framed)
        frame.Expand(ImVec2(IM_TRUNC(window->WindowPadding.x * 0.5f), 0.0f));
    ImVec2 text_pos(cursor.x + text_x, cursor.y + ImMax(pad.y, base));
    ItemSize(ImVec2(text_w, height), pad.y);

    // a plain node is only pressed on its text
    ImRect hit = frame;
    if (!(flags & (ImGuiTreeNodeFlags_Framed | ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_SpanFullWidth | ImGuiTreeNodeFlags_SpanLabelWidth | ImGuiTreeNodeFlags_SpanAllColumns)))
        hit.Max.x = frame.Min.x + text_w + (label_size.x > 0.0f ? style.ItemSpacing.x * 2.0f : 0.0f);

    bool open = true;
    if (!leaf) {
        const int stored = kept->GetInt(id, -1);
        open = stored != -1 ? stored != 0 : (flags & ImGuiTreeNodeFlags_DefaultOpen) != 0;
        if (g.NextItemData.HasOpen && ((g.NextItemData.OpenCond & ImGuiCond_Always) || stored == -1)) {
            open = g.NextItemData.OpenVal;
            kept->SetInt(id, open);
        }
    }
    g.NextItemData.HasOpen = false;

    const ImRect clip = window->ClipRect;
    if (all_columns || label_all_columns) {
        window->ClipRect.Min.x = window->ParentWorkRect.Min.x;
        window->ClipRect.Max.x = window->ParentWorkRect.Max.x;
    }
    const bool visible = ItemAdd(hit, id);
    window->ClipRect = clip;
    g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_HasDisplayRect;
    g.LastItemData.DisplayRect = frame;
    if (!visible) {
        if (open && !(flags & ImGuiTreeNodeFlags_NoTreePushOnOpen))
            TreePushOverrideID(id);
        GTestInfo(id, label);
        return open;
    }
    if (all_columns || label_all_columns)
        TablePushBackgroundChannel();

    const float arrow_x = cursor.x - style.TouchExtraPadding.x;
    const bool on_arrow = g.IO.MousePos.x >= arrow_x && g.IO.MousePos.x < cursor.x + size + pad.x * 2.0f + style.TouchExtraPadding.x;
    ImGuiButtonFlags button = on_arrow ? ImGuiButtonFlags_PressedOnClick : ImGuiButtonFlags_PressedOnClickRelease;
    if (!on_arrow && (flags & ImGuiTreeNodeFlags_OpenOnDoubleClick))
        button |= ImGuiButtonFlags_PressedOnDoubleClick;
    if ((flags & ImGuiTreeNodeFlags_AllowOverlap) || (g.LastItemData.ItemFlags & ImGuiItemFlags_AllowOverlap))
        button |= ImGuiButtonFlags_AllowOverlap;
    if (!leaf)
        button |= ImGuiButtonFlags_PressedOnDragDropHold;
    if (window != g.HoveredWindow || !on_arrow)
        button |= ImGuiButtonFlags_NoKeyModsAllowed;
    bool hovered, held;
    const bool pressed = ButtonBehavior(hit, id, &hovered, &held, button);
    if (!leaf) {
        bool toggled = false;
        if (pressed && g.DragDropHoldJustPressedId == id)
            toggled = !open;                     // something dragged waits over it
        else if (pressed)
            toggled = !(flags & ImGuiTreeNodeFlags_OpenOnMask_) || g.NavActivateId == id
                || ((flags & ImGuiTreeNodeFlags_OpenOnArrow) && on_arrow && !g.NavDisableMouseHover)
                || ((flags & ImGuiTreeNodeFlags_OpenOnDoubleClick) && g.IO.MouseClickedCount[0] == 2);
        if (g.NavId == id && ArrowPressed(open ? ImGuiDir_Left : ImGuiDir_Right, id))
            toggled = true;
        if (toggled) {
            open = !open;
            kept->SetInt(id, open);
            g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_ToggledOpen;
        }
    }

    ImDrawList* list = window->DrawList;
    const ImU32 text_col = GetColorU32(ImGuiCol_Text), bg = StateColor(held, hovered, ImGuiCol_HeaderActive, ImGuiCol_HeaderHovered, ImGuiCol_Header);
    if (framed)
        RenderFrame(frame.Min, frame.Max, bg, true, style.FrameRounding);
    else if (hovered || (flags & ImGuiTreeNodeFlags_Selected))
        RenderFrame(frame.Min, frame.Max, bg, false);
    RenderNavCursor(frame, id, ImGuiNavRenderCursorFlags_Compact);
    if (flags & ImGuiTreeNodeFlags_Bullet)
        RenderBullet(list, ImVec2(text_pos.x - text_x * (framed ? 0.60f : 0.5f), text_pos.y + size * 0.5f), text_col);
    else if (!leaf)
        RenderArrow(list, ImVec2(cursor.x + pad.x, text_pos.y + (framed ? 0.0f : size * 0.15f)), text_col,
            !open ? ImGuiDir_Right : (flags & ImGuiTreeNodeFlags_UpsideDownArrow) ? ImGuiDir_Up : ImGuiDir_Down, framed ? 1.0f : 0.70f);
    else if (framed)
        text_pos.x -= text_x - pad.x;
    if (framed && (flags & ImGuiTreeNodeFlags_ClipLabelForTrailingButton))
        frame.Max.x -= size + style.FramePadding.x;

    if (all_columns && !label_all_columns)
        TablePopBackgroundChannel();
    if (framed)
        TextOnField(text_pos, frame.Max, label, label_end, &label_size);
    else
        RenderText(text_pos, label, label_end, false);
    if (label_all_columns)
        TablePopBackgroundChannel();

    if (open && !(flags & ImGuiTreeNodeFlags_NoTreePushOnOpen))
        TreePushOverrideID(id);
    GTestInfo(id, label);
    return open;
}

void ImGui::TreePushOverrideID(ImGuiID id)
{
    Indent();
    GImGui->CurrentWindow->DC.TreeDepth++;
    PushOverrideID(id);
}

void ImGui::TreePop()
{
    Unindent();
    GImGui->CurrentWindow->DC.TreeDepth--;
    PopID();
}

template <typename ID> static bool TreeNodeV(ID str_id, ImGuiTreeNodeFlags flags, const char* fmt, va_list args)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    const char* end;
    const char* label = FormatTemp(&end, fmt, args);
    return TreeNodeBehavior(window->GetID(str_id), flags, label, end);
}
#define TREE_NODE_V(flags) va_list args; va_start(args, fmt); const bool open = TreeNodeV(id, flags, fmt, args); va_end(args); return open

bool ImGui::TreeNodeEx(const char* label, ImGuiTreeNodeFlags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    return !window->SkipItems && TreeNodeBehavior(window->GetID(label), flags, label);
}
bool ImGui::TreeNode(const char* label) { return TreeNodeEx(label, 0); }
bool ImGui::TreeNode(const char* id, const char* fmt, ...) { TREE_NODE_V(0); }
bool ImGui::TreeNode(const void* id, const char* fmt, ...) { TREE_NODE_V(0); }
bool ImGui::TreeNodeEx(const char* id, ImGuiTreeNodeFlags flags, const char* fmt, ...) { TREE_NODE_V(flags); }
bool ImGui::TreeNodeEx(const void* id, ImGuiTreeNodeFlags flags, const char* fmt, ...) { TREE_NODE_V(flags); }

bool ImGui::CollapsingHeader(const char* label, ImGuiTreeNodeFlags flags) { return TreeNodeEx(label, flags | ImGuiTreeNodeFlags_CollapsingHeader); }

bool ImGui::CollapsingHeader(const char* label, bool* p_visible, ImGuiTreeNodeFlags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems || (p_visible && !*p_visible))
        return false;
    if (!p_visible)
        return CollapsingHeader(label, flags);
    ImGuiContext& g = *GImGui;
    const ImGuiID id = window->GetID(label);
    const bool open = TreeNodeBehavior(id, flags | ImGuiTreeNodeFlags_CollapsingHeader | ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_ClipLabelForTrailingButton, label);
    const ImGuiLastItemData header = g.LastItemData;
    const ImVec2 pad = g.Style.FramePadding;
    if (CloseButton(ImHashStr("#CLOSE", 0, id), ImVec2(ImMax(header.Rect.Min.x, header.Rect.Max.x - pad.x - g.FontSize), header.Rect.Min.y + pad.y)))
        *p_visible = false;
    g.LastItemData = header;
    return open;
}

//------------------------------------------------------- selectable, list box

bool ImGui::Selectable(const char* label, bool selected, ImGuiSelectableFlags flags, const ImVec2& size_arg)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(label);
    const ImVec2 label_size = CalcTextSize(label, NULL, true);
    ImVec2 size(size_arg.x != 0.0f ? size_arg.x : label_size.x, size_arg.y != 0.0f ? size_arg.y : label_size.y);
    const ImVec2 pos(window->DC.CursorPos.x, window->DC.CursorPos.y + window->DC.CurrLineTextBaseOffset);
    ItemSize(size, 0.0f);

    const bool all_columns = (flags & ImGuiSelectableFlags_SpanAllColumns) != 0;
    const float min_x = all_columns ? window->ParentWorkRect.Min.x : pos.x, max_x = all_columns ? window->ParentWorkRect.Max.x : window->WorkRect.Max.x;
    if (size_arg.x == 0.0f || (flags & ImGuiSelectableFlags_SpanAvailWidth))
        size.x = ImMax(label_size.x, max_x - min_x);
    const ImVec2 text_max(min_x + size.x, pos.y + size.y);
    ImRect bb(min_x, pos.y, text_max.x, text_max.y);
    if (!(flags & ImGuiSelectableFlags_NoPadWithHalfSpacing)) {
        // no gap between two of them
        const ImVec2 gap(all_columns ? 0.0f : style.ItemSpacing.x, style.ItemSpacing.y), first = ImTrunc(gap * 0.5f);
        bb.Min -= first;
        bb.Max += gap - first;
    }

    const ImRect clip = window->ClipRect;
    if (all_columns) {
        window->ClipRect.Min.x = window->ParentWorkRect.Min.x;
        window->ClipRect.Max.x = window->ParentWorkRect.Max.x;
    }
    const bool visible = ItemAdd(bb, id, NULL, (flags & ImGuiSelectableFlags_Disabled) ? ImGuiItemFlags_Disabled : 0);
    window->ClipRect = clip;
    if (!visible)
        return false;
    const bool disables = (flags & ImGuiSelectableFlags_Disabled) && !(g.CurrentItemFlags & ImGuiItemFlags_Disabled);
    if (disables)
        BeginDisabled();
    if (all_columns) {
        if (g.CurrentTable)
            TablePushBackgroundChannel();
        else if (window->DC.CurrentColumns)
            PushColumnsBackground();
    }

    ImGuiButtonFlags button = 0;
    if (flags & ImGuiSelectableFlags_NoHoldingActiveID) button |= ImGuiButtonFlags_NoHoldingActiveId;
    if (flags & ImGuiSelectableFlags_NoSetKeyOwner)     button |= ImGuiButtonFlags_NoSetKeyOwner;
    if (flags & ImGuiSelectableFlags_SelectOnClick)     button |= ImGuiButtonFlags_PressedOnClick;
    if (flags & ImGuiSelectableFlags_SelectOnRelease)   button |= ImGuiButtonFlags_PressedOnRelease;
    if (flags & ImGuiSelectableFlags_AllowDoubleClick)  button |= ImGuiButtonFlags_PressedOnClickRelease | ImGuiButtonFlags_PressedOnDoubleClick;
    if ((flags & ImGuiSelectableFlags_AllowOverlap) || (g.LastItemData.ItemFlags & ImGuiItemFlags_AllowOverlap))
        button |= ImGuiButtonFlags_AllowOverlap;
    const bool was_selected = selected;
    bool hovered, held;
    bool pressed = ButtonBehavior(bb, id, &hovered, &held, button);
    if ((flags & ImGuiSelectableFlags_SelectOnNav) && g.NavJustMovedToId == id)
        selected = pressed = true;
    // the keyboard goes on from where the mouse is
    if ((pressed || (hovered && (flags & ImGuiSelectableFlags_SetNavIdOnHover))) && !g.NavDisableMouseHover && g.NavWindow == window && !window->DC.MenuLayer) {
        SetNavID(id, window);
        g.NavCursorVisible = false;
    }
    if (pressed)
        MarkItemEdited(id);
    if (selected != was_selected)
        g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_ToggledSelection;

    const bool lit = hovered || (flags & ImGuiSelectableFlags_Highlight);
    if (lit || selected) {
        const ImU32 col = StateColor(held, lit, ImGuiCol_HeaderActive, ImGuiCol_HeaderHovered, ImGuiCol_Header);
        if (GSoftWidgets) {
            // rounded and a bit inside the row. In a popup as wide as that
            ImVec2 a = bb.Min + ImVec2(1.0f, 1.0f), b = bb.Max - ImVec2(1.0f, 1.0f);
            if (window->Flags & ImGuiWindowFlags_Popup) {
                const float edge = ImMax(4.0f, IM_TRUNC(window->WindowPadding.x * 0.5f));
                a.x = window->InnerRect.Min.x + edge;
                b.x = window->InnerRect.Max.x - edge;
            }
            window->DrawList->AddRectFilled(a, b, col, ImMin(ImMax(style.FrameRounding, 6.0f), (b.y - a.y) * 0.5f));
        }
        else
            RenderFrame(bb.Min, bb.Max, col, false);
    }
    if (g.NavId == id)
        RenderNavCursor(bb, id, ImGuiNavRenderCursorFlags_Compact | ImGuiNavRenderCursorFlags_NoRounding);

    if (all_columns) {
        if (g.CurrentTable)
            TablePopBackgroundChannel();
        else if (window->DC.CurrentColumns)
            PopColumnsBackground();
    }
    RenderTextClipped(pos, text_max, label, NULL, &label_size, style.SelectableTextAlign, &bb);
    if (pressed && (window->Flags & ImGuiWindowFlags_Popup) && !(flags & ImGuiSelectableFlags_NoAutoClosePopups) && (g.LastItemData.ItemFlags & ImGuiItemFlags_AutoClosePopups))
        CloseCurrentPopup();
    if (disables)
        EndDisabled();
    GTestInfo(id, label);
    return pressed;
}

bool ImGui::Selectable(const char* label, bool* p_selected, ImGuiSelectableFlags flags, const ImVec2& size)
{
    const bool pressed = Selectable(label, *p_selected, flags, size);
    if (pressed)
        *p_selected = !*p_selected;
    return pressed;
}

typedef const char* (*ItemName)(void* data, int i);
static const char* NameInArray(void* data, int i) { return ((const char* const*)data)[i]; }

// the rows of a combo or list box. always: also true for the one that was chosen already
static bool ChooseItem(int* current, ItemName name, void* data, int count, float row_h, bool always)
{
    bool changed = false;
    ImGuiListClipper clipper;
    clipper.Begin(count, row_h);
    clipper.IncludeItemByIndex(*current);
    while (clipper.Step())
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; i++) {
            const char* text = name(data, i);
            const bool selected = i == *current;
            PushID(i);
            if (Selectable(text ? text : "*Unknown item*", selected) && (always || *current != i)) {
                *current = i;
                changed = true;
            }
            if (selected)
                SetItemDefaultFocus();
            PopID();
        }
    return changed;
}

bool ImGui::ListBox(const char* label, int* current_item, ItemName getter, void* data, int count, int height_in_items)
{
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const float row_h = GetTextLineHeightWithSpacing();
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    if (height_in_items < 0)
        height_in_items = ImMin(count, 7);
    const ImGuiID id = GetID(label);
    const ImVec2 label_size = CalcTextSize(label, NULL, true), at = window->DC.CursorPos;
    const ImVec2 size = ImTrunc(CalcItemSize(ImVec2(0.0f, ImTrunc(row_h * (height_in_items + 0.25f) + style.FramePadding.y * 2.0f)), CalcItemWidth(), 0.0f));
    const ImRect frame(at, at + ImVec2(size.x, ImMax(size.y, label_size.y))), bb(frame.Min, frame.Max + ImVec2(LabelWidth(label_size), 0.0f));
    g.NextItemData = {};
    if (!window->ClipRect.Overlaps(bb)) {
        ItemSize(bb.GetSize(), style.FramePadding.y);
        ItemAdd(bb, 0, &frame);
        g.NextWindowData = {};
        return false;
    }

    BeginGroup();
    if (label_size.x > 0.0f) {
        LabelBeside(frame, label, label_size);
        window->DC.CursorMaxPos = ImMax(window->DC.CursorMaxPos, ImVec2(frame.Max.x + style.ItemInnerSpacing.x, frame.Min.y + style.FramePadding.y) + label_size);
        AlignTextToFramePadding();
    }
    BeginChild(id, frame.GetSize(), ImGuiChildFlags_FrameStyle);
    const bool changed = ChooseItem(current_item, getter, data, count, row_h, true);
    EndChild();
    EndGroup();
    if (changed)
        MarkItemEdited(g.LastItemData.ID);
    return changed;
}

bool ImGui::ListBox(const char* label, int* current_item, const char* const items[], int count, int height_in_items)
{
    return ListBox(label, current_item, NameInArray, (void*)items, count, height_in_items);
}

//------------------------------------------------------- combo

static int ComboDepth = 0;

static float PopupHeightOf(int items)
{
    const ImGuiContext& g = *GImGui;
    return items <= 0 ? FLT_MAX : (g.FontSize + g.Style.ItemSpacing.y) * items - g.Style.ItemSpacing.y + g.Style.WindowPadding.y * 2;
}

bool ImGui::BeginCombo(const char* label, const char* preview, ImGuiComboFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = GetCurrentWindow();
    const ImGuiContext::NextWindow next = g.NextWindowData;              // for the popup, not for what is here
    g.NextWindowData = {};
    if (window->SkipItems)
        return false;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(label);
    const bool has_arrow = !(flags & ImGuiComboFlags_NoArrowButton), has_preview = !(flags & ImGuiComboFlags_NoPreview), fits = (flags & ImGuiComboFlags_WidthFitPreview) != 0;
    const float arrow = has_arrow ? GetFrameHeight() : 0.0f;
    const ImVec2 label_size = CalcTextSize(label, NULL, true);
    const float w = !has_preview ? arrow : fits ? arrow + (preview ? CalcTextSize(preview, NULL, true).x : 0.0f) + style.FramePadding.x * 2.0f : CalcItemWidth();
    const ImRect frame(window->DC.CursorPos, window->DC.CursorPos + ImVec2(w, label_size.y + style.FramePadding.y * 2.0f));
    const ImRect bb(frame.Min, frame.Max + ImVec2(LabelWidth(label_size), 0.0f));
    ItemSize(bb, style.FramePadding.y);
    if (!ItemAdd(bb, id, &frame))
        return false;

    bool hovered, held;
    const bool pressed = ButtonBehavior(frame, id, &hovered, &held);
    const ImGuiID popup_id = ImHashStr("##ComboPopup", 0, id);
    bool open = IsPopupOpen(popup_id, ImGuiPopupFlags_None);
    if (pressed && !open) {
        OpenPopupEx(popup_id);
        open = true;
    }

    ImDrawList* list = window->DrawList;
    const float value_x2 = ImMax(frame.Min.x, frame.Max.x - arrow);
    const bool arrow_fits = has_arrow && value_x2 + arrow - style.FramePadding.x <= frame.Max.x;
    const ImU32 text_col = GetColorU32(ImGuiCol_Text);
    RenderNavCursor(frame, id);
    if (GSoftWidgets) {
        // one field with a thin arrow, the hover colour fades
        const float hover = SoftAnimate(id, hovered || open ? 1.0f : 0.0f), rounding = ImMax(style.FrameRounding, frame.GetHeight() * 0.35f);
        list->AddRectFilled(frame.Min, frame.Max, GetColorU32(ImLerp(GetStyleColorVec4(ImGuiCol_FrameBg), GetStyleColorVec4(ImGuiCol_FrameBgHovered), hover)), rounding);
        if (arrow_fits)
            Chevron(list, ImVec2(value_x2 + arrow * 0.5f, frame.GetCenter().y), open ? ImGuiDir_Up : ImGuiDir_Down, text_col);
        if (style.FrameBorderSize > 0.0f)
            list->AddRect(frame.Min, frame.Max, GetColorU32(ImGuiCol_Border), rounding, 0, style.FrameBorderSize);
    }
    else {
        if (has_preview)
            list->AddRectFilled(frame.Min, ImVec2(value_x2, frame.Max.y), GetColorU32(hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg), style.FrameRounding, has_arrow ? ImDrawFlags_RoundCornersLeft : ImDrawFlags_RoundCornersAll);
        if (has_arrow)
            list->AddRectFilled(ImVec2(value_x2, frame.Min.y), frame.Max, GetColorU32(open || hovered ? ImGuiCol_ButtonHovered : ImGuiCol_Button), style.FrameRounding, w <= arrow ? ImDrawFlags_RoundCornersAll : ImDrawFlags_RoundCornersRight);
        if (arrow_fits)
            RenderArrow(list, ImVec2(value_x2 + style.FramePadding.y, frame.Min.y + style.FramePadding.y), text_col, ImGuiDir_Down);
        RenderFrameBorder(frame.Min, frame.Max, style.FrameRounding);
    }
    if (flags & ImGuiComboFlags_CustomPreview) {
        g.ComboPreviewRect = ImRect(frame.Min.x, frame.Min.y, value_x2, frame.Max.y);
        preview = NULL;
    }
    if (preview && has_preview)
        TextOnField(frame.Min + style.FramePadding, ImVec2(value_x2, frame.Max.y), preview);
    LabelBeside(frame, label, label_size);
    GTestInfo(id, label);
    if (!open)
        return false;

    // the popup: at least as wide, below, or above when there is no room
    g.NextWindowData = next;
    if (next.HasConstraint)
        g.NextWindowData.MinSize.x = ImMax(next.MinSize.x, w);
    else {
        const int rows = (flags & ImGuiComboFlags_HeightSmall) ? 4 : (flags & ImGuiComboFlags_HeightLarge) ? 20 : (flags & ImGuiComboFlags_HeightLargest) ? -1 : 8;
        SetNextWindowSizeConstraints(ImVec2(next.HasSize && next.Size.x > 0.0f ? 0.0f : w, 0.0f), ImVec2(FLT_MAX, next.HasSize && next.Size.y > 0.0f ? FLT_MAX : PopupHeightOf(rows)));
    }
    char name[16];
    ImFormatString(name, IM_ARRAYSIZE(name), "##Combo_%02d", ComboDepth);
    ImGuiWindow* popup = FindWindowByName(name);
    if (popup && popup->WasActive) {
        const ImVec2 size = CalcWindowNextAutoFitSize(popup);
        popup->AutoPosLastDirection = (flags & ImGuiComboFlags_PopupAlignLeft) ? ImGuiDir_Left : ImGuiDir_Down;
        SetNextWindowPos(FindBestWindowPosForPopupEx(frame.GetBL(), size, &popup->AutoPosLastDirection, GetPopupAllowedExtentRect(popup), frame, ImGuiPopupPositionPolicy_ComboBox));
    }
    PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(style.FramePadding.x, style.WindowPadding.y));
    const bool shown = Begin(name, NULL, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_Popup | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove);
    PopStyleVar();
    if (!shown) {
        EndPopup();
        return false;
    }
    ComboDepth++;
    return true;
}

void ImGui::EndCombo()
{
    EndPopup();
    ComboDepth--;
}

bool ImGui::Combo(const char* label, int* current_item, ItemName getter, void* data, int count, int max_rows)
{
    ImGuiContext& g = *GImGui;
    const char* preview = *current_item >= 0 && *current_item < count ? getter(data, *current_item) : NULL;
    if (max_rows != -1 && !g.NextWindowData.HasConstraint)
        SetNextWindowSizeConstraints(ImVec2(0, 0), ImVec2(FLT_MAX, PopupHeightOf(max_rows)));
    if (!BeginCombo(label, preview))
        return false;
    const bool changed = ChooseItem(current_item, getter, data, count, -1.0f, false);
    EndCombo();
    if (changed)
        MarkItemEdited(g.LastItemData.ID);
    return changed;
}

bool ImGui::Combo(const char* label, int* current_item, const char* const items[], int count, int max_rows)
{
    return Combo(label, current_item, NameInArray, (void*)items, count, max_rows);
}

// "one\0two\0"
bool ImGui::Combo(const char* label, int* current_item, const char* items, int max_rows)
{
    int count = 0;
    for (const char* p = items; *p; p += strlen(p) + 1)
        count++;
    const ItemName name = [](void* data, int i) -> const char* {
        const char* p = (const char*)data;
        for (; *p && i > 0; i--)
            p += strlen(p) + 1;
        return *p ? p : NULL;
    };
    return Combo(label, current_item, name, (void*)items, count, max_rows);
}

//------------------------------------------------------- menus

// icon, label, shortcut and mark: as wide as the widest of the last frame
void ImGuiMenuColumns::Update(float spacing, bool reappearing)
{
    if (reappearing)
        memset(Widths, 0, sizeof(Widths));
    Spacing = (ImU32)spacing;
    Calc(true);
    memset(Widths, 0, sizeof(Widths));
    Total = NextTotal;
    NextTotal = 0;
}

void ImGuiMenuColumns::Calc(bool update_offsets)
{
    ImU32 x = 0;
    bool gap = false;
    for (int i = 0; i < 4; i++) {
        if (gap && Widths[i] > 0)
            x += Spacing;
        gap |= Widths[i] > 0;
        if (update_offsets)
            Offset[i] = (ImU16)(i ? x : 0);
        x += Widths[i];
    }
    NextTotal = x;
}

float ImGuiMenuColumns::Declare(float icon, float label, float shortcut, float mark)
{
    const float w[4] = { icon, label, shortcut, mark };
    for (int i = 0; i < 4; i++)
        Widths[i] = ImMax(Widths[i], (ImU16)w[i]);
    Calc(false);
    return (float)ImMax(Total, NextTotal);
}

// left and right go from one open menu of a bar to the next
static ImVector<ImGuiID> BarMenus;               // of the bar being filled
static ImGuiID BarMenuToOpen = 0;

bool ImGui::BeginMenuBar()
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems || !(window->Flags & ImGuiWindowFlags_MenuBar))
        return false;
    BeginGroup();                                // only to come back to where it was
    PushID("##menubar");
    const ImRect bar = window->MenuBarRect();
    const float border = window->WindowBorderSize;
    ImRect clip(ImFloor(bar.Min.x + border), ImFloor(bar.Min.y + border), ImFloor(ImMax(bar.Min.x, bar.Max.x - ImMax(window->WindowRounding, border))), ImFloor(bar.Max.y));
    clip.ClipWith(window->OuterRectClipped);
    PushClipRect(clip.Min, clip.Max, false);
    window->DC.CursorPos = window->DC.CursorMaxPos = bar.Min + window->DC.MenuBarOffset;
    window->DC.Horizontal = window->DC.MenuLayer = window->DC.MenuBarAppending = true;
    window->DC.IsSameLine = false;
    AlignTextToFramePadding();
    BarMenus.resize(0);
    return true;
}

void ImGui::EndMenuBar()
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return;
    ImGuiContext& g = *GImGui;
    if (g.NavWindow && (g.NavWindow->Flags & ImGuiWindowFlags_ChildMenu) && g.OpenPopupStack.Size > g.BeginPopupStack.Size) {
        ImGuiWindow* top = g.NavWindow;
        while (top->ParentWindow && (top->ParentWindow->Flags & ImGuiWindowFlags_ChildMenu))
            top = top->ParentWindow;
        const int at = BarMenus.find_index(g.OpenPopupStack[g.BeginPopupStack.Size].PopupId);
        if (top->ParentWindow == window && at >= 0) {
            int step = ArrowPressed(ImGuiDir_Right, g.NavWindow->ID) ? 1 : 0;
            if (top == g.NavWindow && ArrowPressed(ImGuiDir_Left, g.NavWindow->ID))      // deeper it closes that menu
                step = -1;
            if (step && BarMenus.Size > 1) {
                BarMenuToOpen = BarMenus[(at + step + BarMenus.Size) % BarMenus.Size];
                ClosePopupToLevel(g.BeginPopupStack.Size, true);
            }
        }
    }

    PopClipRect();
    PopID();
    window->DC.MenuBarOffset.x = window->DC.CursorPos.x - window->Pos.x; // more can be added later
    window->DC.IdealMaxPos.x = ImMax(window->DC.IdealMaxPos.x, window->DC.CursorMaxPos.x - window->Scroll.x);
    const ImGuiContext::GroupData& was = g.GroupStack.back();
    window->DC.CursorPos = was.CursorPos;
    window->DC.CursorPosPrevLine = was.CursorPosPrevLine;
    window->DC.CursorMaxPos = was.CursorMaxPos;
    window->DC.CurrLineSize = was.CurrLineSize;
    window->DC.CurrLineTextBaseOffset = was.CurrLineTextBaseOffset;
    window->DC.Indent = was.Indent;
    window->DC.GroupOffset = was.GroupOffset;
    g.GroupStack.pop_back();
    window->DC.Horizontal = window->DC.MenuLayer = window->DC.MenuBarAppending = window->DC.IsSameLine = false;
}

bool ImGui::BeginMainMenuBar()
{
    ImGuiContext& g = *GImGui;
    const char* name = "##MainMenuBar";
    const ImGuiWindow* bar = FindWindowByName(name);
    if (!bar || bar->BeginCount == 0) {
        const float h = GetFrameHeight();
        SetNextWindowPos(g.MainViewport.Pos + g.WorkInsetMinNext);
        SetNextWindowSize(ImVec2(g.MainViewport.Size.x - g.WorkInsetMinNext.x - g.WorkInsetMaxNext.x, h));
        g.WorkInsetMinNext.y += h;               // the rest of the screen is for the others
    }
    const ImVec2 safe = g.Style.DisplaySafeAreaPadding;
    g.NextWindowData.MenuBarOffset = ImVec2(safe.x, ImMax(safe.y - g.Style.FramePadding.y, 0.0f));
    PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(0, 0));
    const bool open = Begin(name, NULL, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_MenuBar | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoDocking);
    PopStyleVar(2);
    g.NextWindowData.MenuBarOffset = ImVec2();
    if (open)
        BeginMenuBar();
    else
        End();
    return open;
}

void ImGui::EndMainMenuBar()
{
    ImGuiContext& g = *GImGui;
    EndMenuBar();
    // a click on it does not take the focus away for longer than a menu is open
    if (g.CurrentWindow == g.NavWindow && g.OpenPopupStack.Size == 0 && g.ActiveId == 0 && !g.NavCursorVisible && BarMenuToOpen == 0)
        FocusTopMostWindowUnderOne(g.NavWindow, NULL);
    End();
}

// a menu beside this one is open: hovering is enough to open this one
static bool IsRootOfOpenMenuSet()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    if (g.OpenPopupStack.Size <= g.BeginPopupStack.Size || (window->Flags & ImGuiWindowFlags_ChildMenu))
        return false;
    const ImGuiPopupData& upper = g.OpenPopupStack[g.BeginPopupStack.Size];
    // one of the bar and one of the window below it are not beside each other
    const bool from_bar = upper.OpenParentId == ImHashStr("##menubar", 0, window->ID);
    if (upper.OpenParentId != window->IDStack.back() && from_bar != window->DC.MenuLayer)
        return false;
    return upper.Window && (upper.Window->Flags & ImGuiWindowFlags_ChildMenu) && IsWindowChildOf(upper.Window, window, true, false);
}

static bool InTriangle(const ImVec2& a, const ImVec2& b, const ImVec2& c, const ImVec2& p)
{
    auto side = [&p](const ImVec2& from, const ImVec2& to) { return (p.x - to.x) * (from.y - to.y) - (p.y - to.y) * (from.x - to.x) < 0.0f; };
    return side(a, b) == side(b, c) && side(b, c) == side(c, a);
}

// On the way from an item to its open submenu, over other items
static bool MovesTowardMenu(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    if (g.HoveredWindow != window || g.OpenPopupStack.Size <= g.BeginPopupStack.Size)
        return false;
    ImGuiWindow* child = g.OpenPopupStack[g.BeginPopupStack.Size].Window;
    if (!child || child->ParentWindow != window)
        return false;
    const float unit = g.FontSize, dir = window->Pos.x < child->Pos.x ? 1.0f : -1.0f;
    const ImRect r = child->Rect();
    ImVec2 a = g.IO.MousePos - g.IO.MouseDelta, b = dir > 0.0f ? r.GetTL() : r.GetTR(), c = dir > 0.0f ? r.GetBL() : r.GetBR();
    const float pad = ImClamp(ImFabs(a.x - b.x) * 0.30f, unit * 0.5f, unit * 2.5f);
    a.x -= dir * 0.5f;
    b.x += dir * unit;
    c.x += dir * unit;
    b.y = a.y + ImMax(b.y - pad - a.y, -unit * 8.0f);
    c.y = a.y + ImMin(c.y + pad - a.y, unit * 8.0f);
    return InTriangle(a, b, c, g.IO.MousePos);
}

// An entry in a bar: only the text, wider spaced. Returns pressed
static bool BarEntry(const char* label, const ImVec2& label_size, bool selected, ImGuiSelectableFlags flags, float h)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    const ImVec2 gap = g.Style.ItemSpacing;
    window->DC.CursorPos.x += IM_TRUNC(gap.x * 0.5f);
    const ImVec2 text(window->DC.CursorPos.x + window->DC.MenuColumns.Offset[1], window->DC.CursorPos.y + window->DC.CurrLineTextBaseOffset);
    PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(gap.x * 2.0f, gap.y));
    const bool pressed = Selectable("", selected, flags, ImVec2(label_size.x, h));
    PopStyleVar();
    if (g.LastItemData.StatusFlags & ImGuiItemStatusFlags_Visible)
        RenderText(text, label);
    window->DC.CursorPos.x += IM_TRUNC(gap.x * (-1.0f + 0.5f));
    return pressed;
}

bool ImGui::BeginMenu(const char* label, bool enabled)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(label);
    const bool in_bar = window->DC.Horizontal;
    bool open = IsPopupOpen(id, ImGuiPopupFlags_None);
    ImGuiWindowFlags window_flags = ImGuiWindowFlags_ChildMenu | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNavFocus;
    if (window->Flags & ImGuiWindowFlags_ChildMenu)
        window_flags |= ImGuiWindowFlags_ChildWindow;

    // a second time in this frame: more goes into the same menu
    if (g.MenusIdSubmittedThisFrame.contains((int)id)) {
        if (open)
            return BeginPopupMenuEx(id, label, window_flags);
        g.NextWindowData = {};
        return false;
    }
    g.MenusIdSubmittedThisFrame.push_back((int)id);
    if (in_bar && enabled)
        BarMenus.push_back(id);

    const ImVec2 label_size = CalcTextSize(label, NULL, true), pos = window->DC.CursorPos;
    const bool set_open = IsRootOfOpenMenuSet();
    if (set_open)
        PushItemFlag(ImGuiItemFlags_NoWindowHoverableCheck, true);
    PushID(label);
    if (!enabled)
        BeginDisabled();
    const ImGuiSelectableFlags flags = ImGuiSelectableFlags_NoHoldingActiveID | ImGuiSelectableFlags_NoSetKeyOwner | ImGuiSelectableFlags_SelectOnClick | ImGuiSelectableFlags_NoAutoClosePopups;
    ImVec2 popup_pos;
    bool pressed;
    if (in_bar) {
        popup_pos = ImVec2(pos.x - 1.0f - IM_TRUNC(style.ItemSpacing.x * 0.5f), pos.y - style.FramePadding.y + window->MenuBarHeight);
        pressed = BarEntry(label, label_size, open, flags, label_size.y);
    }
    else {
        popup_pos = ImVec2(pos.x, pos.y - style.WindowPadding.y);
        ImGuiMenuColumns& columns = window->DC.MenuColumns;
        const float min_w = columns.Declare(0.0f, label_size.x, 0.0f, IM_TRUNC(g.FontSize * 1.20f));
        const float extra_w = ImMax(0.0f, GetContentRegionAvail().x - min_w);
        const ImVec2 text(pos.x + columns.Offset[1], pos.y + window->DC.CurrLineTextBaseOffset);
        pressed = Selectable("", open, flags | ImGuiSelectableFlags_SpanAvailWidth, ImVec2(min_w, label_size.y));
        RenderText(text, label);
        RenderArrow(window->DrawList, pos + ImVec2(columns.Offset[3] + extra_w + g.FontSize * 0.30f, 0.0f), GetColorU32(ImGuiCol_Text), ImGuiDir_Right);
    }
    if (!enabled)
        EndDisabled();
    const bool hovered = g.HoveredId == id && enabled && !g.NavDisableMouseHover;
    if (set_open)
        PopItemFlag();

    bool want_open = false, want_close = false, by_key = false;
    if (!in_bar) {
        // it stays open while the mouse goes to it across the items between
        const bool toward = MovesTowardMenu(window);
        want_close = open && !hovered && g.HoveredWindow == window && !toward && !g.NavDisableMouseHover && g.ActiveId == 0;
        want_open = !open && (pressed || (hovered && (!toward || (g.HoveredIdTimer >= 0.30f && g.MouseStationaryTimer >= 0.30f))));
        by_key = enabled && g.NavId == id && ArrowPressed(ImGuiDir_Right, id);
    }
    else if (open && pressed && set_open) {
        want_close = true;                       // pressed again: only closes
        open = false;
    }
    else {
        want_open = pressed || (hovered && set_open && !open);
        by_key = enabled && ((g.NavId == id && ArrowPressed(ImGuiDir_Down, id)) || BarMenuToOpen == id);
    }
    if (BarMenuToOpen == id)
        BarMenuToOpen = 0;
    want_open |= by_key;
    if (by_key)
        SetNavCursorVisibleAfterMove();
    if (!enabled)                                // was open when it became disabled
        want_close = true;
    if (want_close && IsPopupOpen(id, ImGuiPopupFlags_None))
        ClosePopupToLevel(g.BeginPopupStack.Size, true);
    PopID();
    GTestInfo(id, label);

    if (want_open && !open && g.OpenPopupStack.Size > g.BeginPopupStack.Size)
        OpenPopup(label);                        // another is still open there: shown from the next frame
    else if (want_open) {
        open = true;
        OpenPopup(label, ImGuiPopupFlags_NoReopen);
    }
    if (!open) {
        g.NextWindowData = {};
        return false;
    }
    const ImGuiLastItemData item = g.LastItemData;
    SetNextWindowPos(popup_pos, ImGuiCond_Always);
    PushStyleVar(ImGuiStyleVar_ChildRounding, style.PopupRounding);     // the first is a popup, the next ones are child windows
    open = BeginPopupMenuEx(id, label, window_flags);
    PopStyleVar();
    if (open) {
        if (by_key) {
            FocusWindow(g.CurrentWindow, ImGuiFocusRequestFlags_UnlessBelowModal);
            g.NavInitRequest = true;             // onto its first item
        }
        g.LastItemData = item;                   // IsItemHovered() is about the entry
        if (g.HoveredWindow == window)
            g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_HoveredWindow;
    }
    return open;
}

void ImGui::EndMenu()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    if (g.NavWindow == window && window->ParentWindow && !window->ParentWindow->DC.Horizontal && ArrowPressed(ImGuiDir_Left, window->ID))
        ClosePopupToLevel(g.BeginPopupStack.Size - 1, true);
    EndPopup();
}

bool ImGui::MenuItemEx(const char* label, const char* icon, const char* shortcut, bool selected, bool enabled)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImVec2 pos = window->DC.CursorPos, label_size = CalcTextSize(label, NULL, true);
    const bool set_open = IsRootOfOpenMenuSet();
    if (set_open)
        PushItemFlag(ImGuiItemFlags_NoWindowHoverableCheck, true);
    PushID(label);
    if (!enabled)
        BeginDisabled();
    const ImGuiSelectableFlags flags = ImGuiSelectableFlags_SelectOnRelease | ImGuiSelectableFlags_NoSetKeyOwner | ImGuiSelectableFlags_SetNavIdOnHover;
    bool pressed;
    if (window->DC.Horizontal)
        pressed = BarEntry(label, label_size, selected, flags, 0.0f);
    else {
        ImGuiMenuColumns& columns = window->DC.MenuColumns;
        const float icon_w = icon && icon[0] ? CalcTextSize(icon).x : 0.0f, shortcut_w = shortcut && shortcut[0] ? CalcTextSize(shortcut).x : 0.0f;
        const float min_w = columns.Declare(icon_w, label_size.x, shortcut_w, IM_TRUNC(g.FontSize * 1.20f));
        const float stretch = ImMax(0.0f, GetContentRegionAvail().x - min_w);
        pressed = Selectable("", false, flags | ImGuiSelectableFlags_SpanAvailWidth, ImVec2(min_w, label_size.y));
        if (g.LastItemData.StatusFlags & ImGuiItemStatusFlags_Visible) {
            RenderText(pos + ImVec2(columns.Offset[1], 0.0f), label);
            if (icon_w > 0.0f)
                RenderText(pos, icon);
            if (shortcut_w > 0.0f) {
                PushStyleColor(ImGuiCol_Text, g.Style.Colors[ImGuiCol_TextDisabled]);
                RenderText(pos + ImVec2(columns.Offset[2] + stretch, 0.0f), shortcut, NULL, false);
                PopStyleColor();
            }
            if (selected)
                RenderCheckMark(window->DrawList, pos + ImVec2(columns.Offset[3] + stretch + g.FontSize * 0.40f, g.FontSize * 0.134f * 0.5f), GetColorU32(ImGuiCol_Text), g.FontSize * 0.866f);
        }
    }
    GTestInfo(g.LastItemData.ID, label);
    if (!enabled)
        EndDisabled();
    PopID();
    if (set_open)
        PopItemFlag();
    return pressed;
}

bool ImGui::MenuItem(const char* label, const char* shortcut, bool selected, bool enabled) { return MenuItemEx(label, NULL, shortcut, selected, enabled); }

bool ImGui::MenuItem(const char* label, const char* shortcut, bool* p_selected, bool enabled)
{
    const bool pressed = MenuItemEx(label, NULL, shortcut, p_selected && *p_selected, enabled);
    if (pressed && p_selected)
        *p_selected = !*p_selected;
    return pressed;
}

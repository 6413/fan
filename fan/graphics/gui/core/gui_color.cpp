// The core's colour field, picker and conversions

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

module fan.graphics.gui.core;

using namespace ImGui;

typedef ImGuiColorEditFlags Flags;
static const Flags AlphaFlags = ImGuiColorEditFlags_AlphaPreview | ImGuiColorEditFlags_AlphaPreviewHalf;

//------------------------------------------------------- conversions

ImVec4 ImGui::ColorConvertU32ToFloat4(ImU32 in)
{
    const float s = 1.0f / 255.0f;
    return ImVec4((in & 0xFF) * s, ((in >> 8) & 0xFF) * s, ((in >> 16) & 0xFF) * s, (in >> 24) * s);
}

ImU32 ImGui::ColorConvertFloat4ToU32(const ImVec4& in)
{
    return IM_COL32(IM_F32_TO_INT8_SAT(in.x), IM_F32_TO_INT8_SAT(in.y), IM_F32_TO_INT8_SAT(in.z), IM_F32_TO_INT8_SAT(in.w));
}

void ImGui::ColorConvertRGBtoHSV(float r, float g, float b, float& h, float& s, float& v)
{
    float turn = 0.0f;
    if (g < b) {
        ImSwap(g, b);
        turn = -1.0f;
    }
    if (r < g) {
        ImSwap(r, g);
        turn = -2.0f / 6.0f - turn;
    }
    const float chroma = r - ImMin(g, b);
    h = ImFabs(turn + (g - b) / (6.0f * chroma + 1e-20f));
    s = chroma / (r + 1e-20f);
    v = r;
}

void ImGui::ColorConvertHSVtoRGB(float h, float s, float v, float& r, float& g, float& b)
{
    if (s == 0.0f) {
        r = g = b = v;
        return;
    }
    h = ImFmod(h, 1.0f) / (60.0f / 360.0f);
    const int part = (int)h;
    const float f = h - (float)part, p = v * (1.0f - s), q = v * (1.0f - s * f), t = v * (1.0f - s * (1.0f - f));
    switch (part) {
    case 0:  r = v; g = t; b = p; break;
    case 1:  r = q; g = v; b = p; break;
    case 2:  r = p; g = v; b = t; break;
    case 3:  r = p; g = q; b = v; break;
    case 4:  r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break;
    }
}

// Grey has no hue and black no saturation: those of the last edit are shown while the colour is still that one
static bool IsSavedColor(const float* col)
{
    ImGuiContext& g = *GImGui;
    return g.ColorEditSavedID == g.ColorEditCurrentID && g.ColorEditSavedColor == ColorConvertFloat4ToU32(ImVec4(col[0], col[1], col[2], 0));
}
static void RestoreHS(const float* col, float* h, float* s, float v)
{
    ImGuiContext& g = *GImGui;
    if (!IsSavedColor(col))
        return;
    if (*s == 0.0f || (*h == 0.0f && g.ColorEditSavedHue == 1))
        *h = g.ColorEditSavedHue;
    if (v == 0.0f)
        *s = g.ColorEditSavedSat;
}
static void SaveHS(float h, float s, const float* rgb)
{
    ImGuiContext& g = *GImGui;
    g.ColorEditSavedHue = h;
    g.ColorEditSavedSat = s;
    g.ColorEditSavedID = g.ColorEditCurrentID;
    g.ColorEditSavedColor = ColorConvertFloat4ToU32(ImVec4(rgb[0], rgb[1], rgb[2], 0));
}

//------------------------------------------------------- the small field of a colour

static bool ColorButton(const char* id, const ImVec4& col, Flags flags = 0, const ImVec2& size = ImVec2(0, 0));
static bool ColorPicker(const char* label, float col[4], Flags flags, const float* original = NULL);

static void ColorTooltip(const char* text, const float* col, Flags flags)
{
    if (!BeginTooltip())
        return;
    ImGuiContext& g = *GImGui;
    const char* text_end = FindRenderedTextEnd(text);
    if (text_end > text) {
        TextEx(text, text_end);
        Separator();
    }
    const bool no_alpha = (flags & ImGuiColorEditFlags_NoAlpha) != 0;
    const float side = g.FontSize * 3 + g.Style.FramePadding.y * 2, a = no_alpha ? 1.0f : col[3];
    const int r8 = IM_F32_TO_INT8_SAT(col[0]), g8 = IM_F32_TO_INT8_SAT(col[1]), b8 = IM_F32_TO_INT8_SAT(col[2]), a8 = IM_F32_TO_INT8_SAT(a);
    ColorButton("##preview", ImVec4(col[0], col[1], col[2], a), (flags & (ImGuiColorEditFlags_InputMask_ | ImGuiColorEditFlags_NoAlpha | AlphaFlags)) | ImGuiColorEditFlags_NoTooltip, ImVec2(side, side));
    SameLine();
    if ((flags & ImGuiColorEditFlags_InputRGB) || !(flags & ImGuiColorEditFlags_InputMask_)) {
        if (no_alpha)
            Text("#%02X%02X%02X\nR: %d, G: %d, B: %d\n(%.3f, %.3f, %.3f)", r8, g8, b8, r8, g8, b8, col[0], col[1], col[2]);
        else
            Text("#%02X%02X%02X%02X\nR:%d, G:%d, B:%d, A:%d\n(%.3f, %.3f, %.3f, %.3f)", r8, g8, b8, a8, r8, g8, b8, a8, col[0], col[1], col[2], col[3]);
    }
    else if (no_alpha)
        Text("H: %.3f, S: %.3f, V: %.3f", col[0], col[1], col[2]);
    else
        Text("H: %.3f, S: %.3f, V: %.3f, A: %.3f", col[0], col[1], col[2], col[3]);
    EndTooltip();
}

static bool ColorButton(const char* str_id, const ImVec4& col, Flags flags, const ImVec2& size_arg)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    ImDrawList* list = window->DrawList;
    const ImGuiID id = window->GetID(str_id);
    const float normal = GetFrameHeight();
    const ImVec2 size(size_arg.x == 0.0f ? normal : size_arg.x, size_arg.y == 0.0f ? normal : size_arg.y);
    const ImRect bb(window->DC.CursorPos, window->DC.CursorPos + size);
    ItemSize(bb, size.y >= normal ? g.Style.FramePadding.y : 0.0f);
    if (!ItemAdd(bb, id))
        return false;
    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held), border = !(flags & ImGuiColorEditFlags_NoBorder);

    if (flags & ImGuiColorEditFlags_NoAlpha)
        flags &= ~AlphaFlags;
    ImVec4 rgb = col;
    if (flags & ImGuiColorEditFlags_InputHSV)
        ColorConvertHSVtoRGB(rgb.x, rgb.y, rgb.z, rgb.x, rgb.y, rgb.z);
    const ImU32 solid = GetColorU32(ImVec4(rgb.x, rgb.y, rgb.z, 1.0f));
    const float grid = ImMin(size.x, size.y) / 2.99f, rounding = ImMin(g.Style.FrameRounding, grid * 0.5f);
    const float off = border ? -0.75f : 0.0f;    // under the border, so that no colour looks out beside it
    ImRect in = bb;
    in.Expand(off);
    if ((flags & ImGuiColorEditFlags_AlphaPreviewHalf) && rgb.w < 1.0f) {
        const float middle = IM_ROUND((in.Min.x + in.Max.x) * 0.5f);
        RenderColorRectWithAlphaCheckerboard(list, ImVec2(in.Min.x + grid, in.Min.y), in.Max, GetColorU32(rgb), grid, ImVec2(-grid + off, off), rounding, ImDrawFlags_RoundCornersRight);
        list->AddRectFilled(in.Min, ImVec2(middle, in.Max.y), solid, rounding, ImDrawFlags_RoundCornersLeft);
    }
    else if ((flags & ImGuiColorEditFlags_AlphaPreview) && rgb.w < 1.0f)
        RenderColorRectWithAlphaCheckerboard(list, in.Min, in.Max, GetColorU32(rgb), grid, ImVec2(off, off), rounding);
    else
        list->AddRectFilled(in.Min, in.Max, solid, rounding);
    RenderNavCursor(bb, id);
    if (border) {
        if (g.Style.FrameBorderSize > 0.0f)
            RenderFrameBorder(bb.Min, bb.Max, rounding);
        else
            list->AddRect(bb.Min, bb.Max, GetColorU32(ImGuiCol_FrameBg), rounding);
    }

    // dragged onto another colour. Those of the tooltip and of the drag itself come back here with other flags
    if (g.ActiveId == id && !(flags & ImGuiColorEditFlags_NoDragDrop) && BeginDragDropSource()) {
        if (flags & ImGuiColorEditFlags_NoAlpha)
            SetDragDropPayload("_COL3F", &rgb, sizeof(float) * 3, ImGuiCond_Once);
        else
            SetDragDropPayload("_COL4F", &rgb, sizeof(float) * 4, ImGuiCond_Once);
        ColorButton(str_id, col, flags);
        SameLine();
        TextEx("Color");
        EndDragDropSource();
    }
    if (!(flags & ImGuiColorEditFlags_NoTooltip) && hovered && IsItemHovered(ImGuiHoveredFlags_ForTooltip))
        ColorTooltip(str_id, &col.x, flags & (ImGuiColorEditFlags_InputMask_ | ImGuiColorEditFlags_NoAlpha | AlphaFlags));
    return pressed;
}

//------------------------------------------------------- what a right click offers

static void OptionsOnRightClick(Flags flags)
{
    ImGuiContext& g = *GImGui;
    if (!(flags & ImGuiColorEditFlags_NoOptions) && IsMouseReleased(ImGuiMouseButton_Right) && IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByPopup))
        OpenPopupEx(g.CurrentWindow->GetID("context"), ImGuiPopupFlags_MouseButtonRight);
}

static void OptionButton(const char* label, Flags mask, Flags value)
{
    Flags& now = GImGui->ColorEditOptions;
    if (RadioButton(label, (now & value) != 0))
        now = (now & ~mask) | value;
}

static void EditOptions(const float* col, Flags flags)
{
    const bool display = !(flags & ImGuiColorEditFlags_DisplayMask_), type = !(flags & ImGuiColorEditFlags_DataTypeMask_);
    if ((!display && !type) || !BeginPopup("context"))
        return;
    PushItemFlag(ImGuiItemFlags_NoMarkEdited, true);
    if (display) {
        OptionButton("RGB", ImGuiColorEditFlags_DisplayMask_, ImGuiColorEditFlags_DisplayRGB);
        OptionButton("HSV", ImGuiColorEditFlags_DisplayMask_, ImGuiColorEditFlags_DisplayHSV);
        OptionButton("Hex", ImGuiColorEditFlags_DisplayMask_, ImGuiColorEditFlags_DisplayHex);
    }
    if (type) {
        if (display)
            Separator();
        OptionButton("0..255", ImGuiColorEditFlags_DataTypeMask_, ImGuiColorEditFlags_Uint8);
        OptionButton("0.00..1.00", ImGuiColorEditFlags_DataTypeMask_, ImGuiColorEditFlags_Float);
    }
    Separator();
    if (Button("Copy as..", ImVec2(-1, 0)))
        OpenPopup("Copy");
    if (BeginPopup("Copy")) {
        const bool no_alpha = (flags & ImGuiColorEditFlags_NoAlpha) != 0;
        const float a = no_alpha ? 1.0f : col[3];
        const int r8 = IM_F32_TO_INT8_SAT(col[0]), g8 = IM_F32_TO_INT8_SAT(col[1]), b8 = IM_F32_TO_INT8_SAT(col[2]), a8 = IM_F32_TO_INT8_SAT(a);
        char text[4][64];
        ImFormatString(text[0], 64, "(%.3ff, %.3ff, %.3ff, %.3ff)", col[0], col[1], col[2], a);
        ImFormatString(text[1], 64, "(%d,%d,%d,%d)", r8, g8, b8, a8);
        ImFormatString(text[2], 64, "#%02X%02X%02X", r8, g8, b8);
        ImFormatString(text[3], 64, "#%02X%02X%02X%02X", r8, g8, b8, a8);
        for (int i = 0; i < (no_alpha ? 3 : 4); i++)
            if (Selectable(text[i]))
                SetClipboardText(text[i]);
        EndPopup();
    }
    PopItemFlag();
    EndPopup();
}

static void PickerOptions(const float* col, Flags flags)
{
    ImGuiContext& g = *GImGui;
    const bool picker = !(flags & ImGuiColorEditFlags_PickerMask_), bar = !(flags & (ImGuiColorEditFlags_NoAlpha | ImGuiColorEditFlags_AlphaBar));
    if ((!picker && !bar) || !BeginPopup("context"))
        return;
    PushItemFlag(ImGuiItemFlags_NoMarkEdited, true);
    if (picker) {
        // both kinds, small
        const ImVec2 size(g.FontSize * 8, ImMax(g.FontSize * 8 - (GetFrameHeight() + g.Style.ItemInnerSpacing.x), 1.0f));
        PushItemWidth(size.x);
        for (int i = 0; i < 2; i++) {
            const Flags kind = i ? ImGuiColorEditFlags_PickerHueWheel : ImGuiColorEditFlags_PickerHueBar;
            if (i)
                Separator();
            PushID(i);
            const ImVec2 at = GetCursorScreenPos();
            if (Selectable("##selectable", false, 0, size))
                g.ColorEditOptions = (g.ColorEditOptions & ~ImGuiColorEditFlags_PickerMask_) | kind;
            SetCursorScreenPos(at);
            float shown[4] = { col[0], col[1], col[2], (flags & ImGuiColorEditFlags_NoAlpha) ? 1.0f : col[3] };
            ColorPicker("##previewing_picker", shown, kind | ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoOptions | ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_NoSidePreview | (flags & ImGuiColorEditFlags_NoAlpha));
            PopID();
        }
        PopItemWidth();
    }
    if (bar) {
        if (picker)
            Separator();
        bool on = (g.ColorEditOptions & ImGuiColorEditFlags_AlphaBar) != 0;
        if (Checkbox("Alpha Bar", &on))
            g.ColorEditOptions ^= ImGuiColorEditFlags_AlphaBar;
    }
    PopItemFlag();
    EndPopup();
}

//------------------------------------------------------- the field

#define TO_INT8(v) ((int)((v) * 255.0f + ((v) >= 0 ? 0.5f : -0.5f)))     // over 255 too

bool ImGui::ColorEdit3(const char* label, float col[3], Flags flags) { return ColorEdit4(label, col, flags | ImGuiColorEditFlags_NoAlpha); }

bool ImGui::ColorEdit4(const char* label, float col[4], Flags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const float side = GetFrameHeight(), gap = style.ItemInnerSpacing.x, w_wanted = CalcItemWidth();
    const char* label_end = FindRenderedTextEnd(label);
    g.NextItemData = {};
    BeginGroup();
    PushID(label);
    const bool outermost = g.ColorEditCurrentID == 0;                    // not the fields of a picker
    if (outermost)
        g.ColorEditCurrentID = window->IDStack.back();

    const Flags given = flags;
    if (flags & ImGuiColorEditFlags_NoInputs)
        flags = (flags & ~ImGuiColorEditFlags_DisplayMask_) | ImGuiColorEditFlags_DisplayRGB | ImGuiColorEditFlags_NoOptions;
    if (!(flags & ImGuiColorEditFlags_NoOptions))
        EditOptions(col, flags);
    // what was not said comes from the options
    const Flags masks[] = { ImGuiColorEditFlags_DisplayMask_, ImGuiColorEditFlags_DataTypeMask_, ImGuiColorEditFlags_PickerMask_, ImGuiColorEditFlags_InputMask_ };
    Flags take = ~(masks[0] | masks[1] | masks[2] | masks[3]);
    for (Flags mask : masks)
        if (!(flags & mask))
            take |= mask;
    flags |= g.ColorEditOptions & take;
    const bool alpha = !(flags & ImGuiColorEditFlags_NoAlpha), hdr = (flags & ImGuiColorEditFlags_HDR) != 0, inputs = !(flags & ImGuiColorEditFlags_NoInputs);
    const bool show_hsv = (flags & ImGuiColorEditFlags_DisplayHSV) != 0, in_hsv = (flags & ImGuiColorEditFlags_InputHSV) != 0, as_float = (flags & ImGuiColorEditFlags_Float) != 0;
    const int components = alpha ? 4 : 3;
    const float w_button = (flags & ImGuiColorEditFlags_NoSmallPreview) ? 0.0f : side + gap, w_inputs = ImMax(w_wanted - w_button, 1.0f), w_full = w_inputs + w_button;

    // as it is shown
    float f[4] = { col[0], col[1], col[2], alpha ? col[3] : 1.0f };
    if (in_hsv && (flags & ImGuiColorEditFlags_DisplayRGB))
        ColorConvertHSVtoRGB(f[0], f[1], f[2], f[0], f[1], f[2]);
    else if ((flags & ImGuiColorEditFlags_InputRGB) && show_hsv) {
        ColorConvertRGBtoHSV(f[0], f[1], f[2], f[0], f[1], f[2]);
        RestoreHS(col, &f[0], &f[1], f[2]);
    }
    int i8[4];
    for (int n = 0; n < 4; n++)
        i8[n] = TO_INT8(f[n]);

    bool changed = false, changed_float = false;
    const ImVec2 pos = window->DC.CursorPos;
    window->DC.CursorPos.x = pos.x + (style.ColorButtonPosition == ImGuiDir_Left ? w_button : 0.0f);
    if (inputs && (flags & (ImGuiColorEditFlags_DisplayRGB | ImGuiColorEditFlags_DisplayHSV))) {
        static const char* ids[4] = { "##X", "##Y", "##Z", "##W" };
        const float w_items = w_inputs - gap * (components - 1);
        const bool prefix = IM_TRUNC(w_items / components) > CalcTextSize(as_float ? "M:0.000" : "M:000").x;
        float x = 0.0f;
        for (int n = 0; n < components; n++) {
            if (n > 0)
                SameLine(0, gap);
            const float next = IM_TRUNC(w_items * (n + 1) / components);
            SetNextItemWidth(ImMax(next - x, 1.0f));
            x = next;
            char format[12];
            ImFormatString(format, IM_ARRAYSIZE(format), "%.*s%s", prefix ? 2 : 0, (show_hsv ? "H:S:V:A:" : "R:G:B:A:") + n * 2, as_float ? "%0.3f" : "%3d");
            if (as_float) {
                changed |= DragFloat(ids[n], &f[n], 1.0f / 255.0f, 0.0f, hdr ? 0.0f : 1.0f, format);
                changed_float |= changed;
            }
            else {
                const int low = 0, high = hdr ? 0 : 255;
                changed |= DragScalar(ids[n], ImGuiDataType_S32, &i8[n], 1.0f, &low, &high, format);
            }
            OptionsOnRightClick(flags);
        }
    }
    else if (inputs && (flags & ImGuiColorEditFlags_DisplayHex)) {
        char text[64];
        unsigned int c[4];
        for (int n = 0; n < 4; n++)
            c[n] = (unsigned int)ImClamp(i8[n], 0, 255);
        ImFormatString(text, IM_ARRAYSIZE(text), alpha ? "#%02X%02X%02X%02X" : "#%02X%02X%02X", c[0], c[1], c[2], c[3]);
        SetNextItemWidth(w_inputs);
        if (InputText("##Text", text, IM_ARRAYSIZE(text), ImGuiInputTextFlags_CharsUppercase)) {
            changed = true;
            const char* p = text;
            while (*p == '#' || ImCharIsBlankA(*p))
                p++;
            c[0] = c[1] = c[2] = 0;
            c[3] = 0xFF;                         // when only six are typed
            (void)!sscanf(p, alpha ? "%02X%02X%02X%02X" : "%02X%02X%02X", &c[0], &c[1], &c[2], &c[3]);
            for (int n = 0; n < 4; n++)
                i8[n] = (int)c[n];
        }
        OptionsOnRightClick(flags);
    }

    ImGuiWindow* picker = NULL;
    if (!(flags & ImGuiColorEditFlags_NoSmallPreview)) {
        window->DC.CursorPos = ImVec2(pos.x + (!inputs || style.ColorButtonPosition == ImGuiDir_Left ? 0.0f : w_inputs + gap), pos.y);
        const ImVec4 now(col[0], col[1], col[2], alpha ? col[3] : 1.0f);
        if (ColorButton("##ColorButton", now, flags) && !(flags & ImGuiColorEditFlags_NoPicker)) {
            g.ColorPickerRef = now;              // to go back to
            OpenPopup("picker");
            SetNextWindowPos(g.LastItemData.Rect.GetBL() + ImVec2(0.0f, style.ItemSpacing.y));
        }
        OptionsOnRightClick(flags);
        if (BeginPopup("picker")) {
            if (g.CurrentWindow->BeginCount == 1) {
                picker = g.CurrentWindow;
                if (label != label_end) {
                    TextEx(label, label_end);
                    Spacing();
                }
                const Flags pass = ImGuiColorEditFlags_DataTypeMask_ | ImGuiColorEditFlags_PickerMask_ | ImGuiColorEditFlags_InputMask_ | ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_NoAlpha | ImGuiColorEditFlags_AlphaBar;
                SetNextItemWidth(side * 12.0f);
                changed |= ColorPicker("##picker", col, (given & pass) | ImGuiColorEditFlags_DisplayMask_ | ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_AlphaPreviewHalf, &g.ColorPickerRef.x);
            }
            EndPopup();
        }
    }
    if (label != label_end && !(flags & ImGuiColorEditFlags_NoLabel)) {
        SameLine(0.0f, gap);
        window->DC.CursorPos.x = pos.x + (inputs ? w_full + gap : w_button);
        TextEx(label, label_end);
    }

    // back from what is shown. The picker wrote it itself
    if (changed && !picker) {
        if (!changed_float)
            for (int n = 0; n < 4; n++)
                f[n] = i8[n] / 255.0f;
        if (show_hsv && (flags & ImGuiColorEditFlags_InputRGB)) {
            const float h = f[0], s = f[1];
            ColorConvertHSVtoRGB(h, s, f[2], f[0], f[1], f[2]);
            SaveHS(h, s, f);
        }
        if ((flags & ImGuiColorEditFlags_DisplayRGB) && in_hsv)
            ColorConvertRGBtoHSV(f[0], f[1], f[2], f[0], f[1], f[2]);
        memcpy(col, f, sizeof(float) * components);
    }
    if (outermost)
        g.ColorEditCurrentID = 0;
    PopID();
    EndGroup();

    if ((g.LastItemData.StatusFlags & ImGuiItemStatusFlags_HoveredRect) && !(g.LastItemData.ItemFlags & ImGuiItemFlags_ReadOnly) && !(flags & ImGuiColorEditFlags_NoDragDrop) && BeginDragDropTarget()) {
        bool dropped = false;
        if (const ImGuiPayload* payload = AcceptDragDropPayload("_COL3F")) {
            memcpy(col, payload->Data, sizeof(float) * 3);
            dropped = true;
        }
        if (const ImGuiPayload* payload = AcceptDragDropPayload("_COL4F")) {
            memcpy(col, payload->Data, sizeof(float) * components);
            dropped = true;
        }
        if (dropped && in_hsv)
            ColorConvertRGBtoHSV(col[0], col[1], col[2], col[0], col[1], col[2]);
        changed |= dropped;
        EndDragDropTarget();
    }
    // while the picker is used the field counts as active
    if (picker && g.ActiveId != 0 && g.ActiveIdWindow == picker)
        g.LastItemData.ID = g.ActiveId;
    if (changed && g.LastItemData.ID != 0)
        MarkItemEdited(g.LastItemData.ID);
    return changed;
}

//------------------------------------------------------- the picker

static ImVec2 Turn(const ImVec2& p, float c, float s) { return ImVec2(p.x * c - p.y * s, p.x * s + p.y * c); }

// the parts of the corners b and c in p, the rest is a's
static void InCorners(const ImVec2& a, const ImVec2& b, const ImVec2& c, const ImVec2& p, float& part_b, float& part_c)
{
    const ImVec2 ab = b - a, ac = c - a, ap = p - a;
    const float area = ab.x * ac.y - ac.x * ab.y;
    part_b = (ap.x * ac.y - ac.x * ap.y) / area;
    part_c = (ab.x * ap.y - ap.x * ab.y) / area;
}

static ImVec2 NearestOnLine(const ImVec2& a, const ImVec2& b, const ImVec2& p)
{
    const ImVec2 ab = b - a;
    return a + ab * ImSaturate(ImDot(p - a, ab) / ImLengthSqr(ab));
}

// white ones with a dark edge at both sides of a bar
static void BarArrows(ImDrawList* list, float x, float y, float half, float bar_w, float alpha)
{
    const ImU32 a = (ImU32)IM_F32_TO_INT8_SAT(alpha);
    const ImVec2 size(half + 1, half);
    auto arrow = [&](float tip_x, float dir, const ImVec2& h, ImU32 col) {
        const float back = tip_x - h.x * dir;
        list->AddTriangleFilled(ImVec2(back, y + h.y * dir), ImVec2(back, y - h.y * dir), ImVec2(tip_x, y), col);
    };
    const ImVec2 edge = size + ImVec2(2, 1);
    x -= 1;
    bar_w += 2.0f;
    arrow(x + size.x + 1, 1.0f, edge, IM_COL32(0, 0, 0, a));
    arrow(x + size.x, 1.0f, size, IM_COL32(255, 255, 255, a));
    arrow(x + bar_w - size.x - 1, -1.0f, edge, IM_COL32(0, 0, 0, a));
    arrow(x + bar_w - size.x, -1.0f, size, IM_COL32(255, 255, 255, a));
}

static bool ColorPicker(const char* label, float col[4], Flags flags, const float* original)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImDrawList* list = window->DrawList;
    const ImGuiStyle& style = g.Style;
    const ImVec2 mouse = g.IO.MousePos;
    const float width = CalcItemWidth(), gap = style.ItemInnerSpacing.x, side = GetFrameHeight();
    const bool read_only = (g.CurrentItemFlags & ImGuiItemFlags_ReadOnly) != 0;
    g.NextItemData = {};
    PushID(label);
    const bool outermost = g.ColorEditCurrentID == 0;
    if (outermost)
        g.ColorEditCurrentID = window->IDStack.back();
    BeginGroup();

    if (!(flags & ImGuiColorEditFlags_NoSidePreview))
        flags |= ImGuiColorEditFlags_NoSmallPreview;
    if (!(flags & ImGuiColorEditFlags_NoOptions))
        PickerOptions(col, flags);
    const Flags masks[] = { ImGuiColorEditFlags_PickerMask_, ImGuiColorEditFlags_InputMask_ };
    for (Flags mask : masks)
        if (!(flags & mask))
            flags |= ((g.ColorEditOptions & mask) ? g.ColorEditOptions : (Flags)ImGuiColorEditFlags_DefaultOptions_) & mask;
    if (!(flags & ImGuiColorEditFlags_NoOptions))
        flags |= g.ColorEditOptions & ImGuiColorEditFlags_AlphaBar;
    const bool no_alpha = (flags & ImGuiColorEditFlags_NoAlpha) != 0, alpha_bar = (flags & ImGuiColorEditFlags_AlphaBar) && !no_alpha;
    const bool in_rgb = (flags & ImGuiColorEditFlags_InputRGB) != 0, wheel = (flags & ImGuiColorEditFlags_PickerHueWheel) != 0;
    const int components = no_alpha ? 3 : 4;
    float before[4];
    memcpy(before, col, components * sizeof(float));

    const ImVec2 at = window->DC.CursorPos;
    const float size = ImMax(side, width - (alpha_bar ? 2 : 1) * (side + gap));
    const float hue_x = at.x + size + gap, alpha_x = hue_x + side + gap, arrow = IM_TRUNC(side * 0.20f);
    // the wheel, and in it a triangle: the hue, black and white
    const float thick = size * 0.08f, r_outer = size * 0.50f, r_inner = r_outer - thick, r_mid = (r_inner + r_outer) * 0.5f, r_tri = r_inner - (int)(size * 0.027f);
    const ImVec2 center(at.x + (size + side) * 0.5f, at.y + size * 0.5f);
    const ImVec2 ta(r_tri, 0.0f), tb(r_tri * -0.5f, r_tri * -0.866025f), tc(r_tri * -0.5f, r_tri * 0.866025f);

    float h, s, v, rgb[3];
    auto read = [&] {
        if (in_rgb) {
            memcpy(rgb, col, sizeof(rgb));
            ColorConvertRGBtoHSV(rgb[0], rgb[1], rgb[2], h, s, v);
            RestoreHS(col, &h, &s, v);
        }
        else {
            h = col[0]; s = col[1]; v = col[2];
            ColorConvertHSVtoRGB(h, s, v, rgb[0], rgb[1], rgb[2]);
        }
    };
    read();

    bool changed = false, changed_h = false, changed_sv = false;
    PushItemFlag(ImGuiItemFlags_NoNav, true);
    if (wheel) {
        InvisibleButton("hsv", ImVec2(size + gap + side, size));
        if (IsItemActive() && !read_only) {
            // where it was pressed says what is moved
            const ImVec2 from = g.IO.MouseClickedPos[0] - center, now = mouse - center;
            const float d2 = ImLengthSqr(from);
            if (d2 >= (r_inner - 1) * (r_inner - 1) && d2 <= (r_outer + 1) * (r_outer + 1)) {
                h = ImAtan2(now.y, now.x) / IM_PI * 0.5f;
                if (h < 0.0f)
                    h += 1.0f;
                changed = changed_h = true;
            }
            const float c = ImCos(-h * 2.0f * IM_PI), sn = ImSin(-h * 2.0f * IM_PI);
            auto inside = [&](const ImVec2& p) { float b, w; InCorners(ta, tb, tc, p, b, w); return b >= 0.0f && w >= 0.0f && b + w <= 1.0f; };
            if (inside(Turn(from, c, sn))) {
                ImVec2 p = Turn(now, c, sn);
                if (!inside(p)) {
                    const ImVec2 near_by[3] = { NearestOnLine(ta, tb, p), NearestOnLine(tb, tc, p), NearestOnLine(tc, ta, p) };
                    int best = 0;
                    for (int i = 1; i < 3; i++)
                        if (ImLengthSqr(p - near_by[i]) < ImLengthSqr(p - near_by[best]))
                            best = i;
                    p = near_by[best];
                }
                float black, white;
                InCorners(ta, tb, tc, p, black, white);
                v = ImClamp(1.0f - black, 0.0001f, 1.0f);
                s = ImClamp((1.0f - black - white) / v, 0.0001f, 1.0f);
                changed = changed_sv = true;
            }
        }
        OptionsOnRightClick(flags);
    }
    else {
        InvisibleButton("sv", ImVec2(size, size));
        if (IsItemActive() && !read_only) {
            s = ImSaturate((mouse.x - at.x) / (size - 1));
            v = 1.0f - ImSaturate((mouse.y - at.y) / (size - 1));
            if (IsSavedColor(col))
                h = g.ColorEditSavedHue;
            changed = changed_sv = true;
        }
        OptionsOnRightClick(flags);
        SetCursorScreenPos(ImVec2(hue_x, at.y));
        InvisibleButton("hue", ImVec2(side, size));
        if (IsItemActive() && !read_only) {
            h = ImSaturate((mouse.y - at.y) / (size - 1));
            changed = changed_h = true;
        }
    }
    if (alpha_bar) {
        SetCursorScreenPos(ImVec2(alpha_x, at.y));
        InvisibleButton("alpha", ImVec2(side, size));
        if (IsItemActive() && !read_only) {
            col[3] = 1.0f - ImSaturate((mouse.y - at.y) / (size - 1));
            changed = true;
        }
    }
    PopItemFlag();

    // beside it: the name, the colour and the one before
    const bool beside = !(flags & ImGuiColorEditFlags_NoSidePreview);
    if (beside) {
        SameLine(0, gap);
        BeginGroup();
    }
    const char* label_end = FindRenderedTextEnd(label);
    if (!(flags & ImGuiColorEditFlags_NoLabel) && label != label_end) {
        if (!beside)
            SameLine(0, gap);
        TextEx(label, label_end);
    }
    if (beside) {
        PushItemFlag(ImGuiItemFlags_NoNavDefaultFocus, true);
        const Flags pass = flags & (ImGuiColorEditFlags_InputMask_ | ImGuiColorEditFlags_HDR | AlphaFlags | ImGuiColorEditFlags_NoTooltip);
        const ImVec2 field(side * 3, side * 2);
        if (flags & ImGuiColorEditFlags_NoLabel)
            Text("Current");
        ColorButton("##current", ImVec4(col[0], col[1], col[2], no_alpha ? 1.0f : col[3]), pass, field);
        if (original) {
            Text("Original");
            if (ColorButton("##original", ImVec4(original[0], original[1], original[2], no_alpha ? 1.0f : original[3]), pass, field)) {
                memcpy(col, original, components * sizeof(float));
                changed = true;
            }
        }
        PopItemFlag();
        EndGroup();
    }

    if (changed_h || changed_sv) {
        if (in_rgb) {
            ColorConvertHSVtoRGB(h, s, v, col[0], col[1], col[2]);
            SaveHS(h, s, col);
        }
        else {
            col[0] = h; col[1] = s; col[2] = v;
        }
    }

    // below it: the numbers
    bool keep_hue = false;
    if (!(flags & ImGuiColorEditFlags_NoInputs)) {
        PushItemWidth((alpha_bar ? alpha_x : hue_x) + side - at.x);
        const Flags pass = (flags & (ImGuiColorEditFlags_DataTypeMask_ | ImGuiColorEditFlags_InputMask_ | ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_NoAlpha | ImGuiColorEditFlags_NoOptions
            | ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoSmallPreview | AlphaFlags)) | ImGuiColorEditFlags_NoPicker;
        const Flags shown = (flags & ImGuiColorEditFlags_DisplayMask_) ? flags : (Flags)ImGuiColorEditFlags_DisplayMask_;
        if ((shown & ImGuiColorEditFlags_DisplayRGB) && ColorEdit4("##rgb", col, pass | ImGuiColorEditFlags_DisplayRGB)) {
            keep_hue = g.ActiveId != 0 && !g.ActiveIdAllowOverlap;
            changed = true;
        }
        if (shown & ImGuiColorEditFlags_DisplayHSV)
            changed |= ColorEdit4("##hsv", col, pass | ImGuiColorEditFlags_DisplayHSV);
        if (shown & ImGuiColorEditFlags_DisplayHex)
            changed |= ColorEdit4("##hex", col, pass | ImGuiColorEditFlags_DisplayHex);
        PopItemWidth();
    }
    // red, green or blue dragged to where the hue would be lost
    if (keep_hue && in_rgb) {
        float h2, s2, v2;
        ColorConvertRGBtoHSV(col[0], col[1], col[2], h2, s2, v2);
        if (h2 <= 0 && h > 0) {
            if (v2 <= 0 && v != v2)
                ColorConvertHSVtoRGB(h, s, v * 0.5f, col[0], col[1], col[2]);
            else if (s2 <= 0)
                ColorConvertHSVtoRGB(h, s * 0.5f, v2, col[0], col[1], col[2]);
        }
    }
    if (changed)
        read();

    const int a8 = IM_F32_TO_INT8_SAT(style.Alpha);
    const ImU32 black = IM_COL32(0, 0, 0, a8), white = IM_COL32(255, 255, 255, a8), grey = IM_COL32(128, 128, 128, a8);
    const ImU32 hues[7] = { IM_COL32(255, 0, 0, a8), IM_COL32(255, 255, 0, a8), IM_COL32(0, 255, 0, a8), IM_COL32(0, 255, 255, a8), IM_COL32(0, 0, 255, a8), IM_COL32(255, 0, 255, a8), IM_COL32(255, 0, 0, a8) };
    ImVec4 pure(1, 1, 1, style.Alpha);
    ColorConvertHSVtoRGB(h, 1, 1, pure.x, pure.y, pure.z);
    const ImU32 hue = ColorConvertFloat4ToU32(pure), solid = ColorConvertFloat4ToU32(ImVec4(rgb[0], rgb[1], rgb[2], style.Alpha));
    auto cursor = [&](const ImVec2& p, float r, ImU32 fill) {
        const int segments = list->_CalcCircleAutoSegmentCount(r);
        list->AddCircleFilled(p, r, fill, segments);
        list->AddCircle(p, r + 1, grey, segments);
        list->AddCircle(p, r, white, segments);
    };
    ImVec2 sv_at;
    if (wheel) {
        const float overlap = 0.5f / r_outer;    // no seams between the six
        for (int n = 0; n < 6; n++) {
            const int first = list->Shapes.Size;
            list->PathArcTo(center, r_mid, n / 6.0f * 2.0f * IM_PI - overlap, (n + 1.0f) / 6.0f * 2.0f * IM_PI + overlap, ImMax(4, (int)r_outer / 12));
            list->PathStroke(white, 0, thick);
            const int count = list->Shapes.Size - first;
            const ImVec4 from = ColorConvertU32ToFloat4(hues[n]), to = ColorConvertU32ToFloat4(hues[n + 1]);
            for (int i = 0; i < count; i++) {
                list->Shapes[first + i].col = ColorConvertFloat4ToU32(ImLerp(from, to, (float)i / count));
                list->Shapes[first + i].col2 = ColorConvertFloat4ToU32(ImLerp(from, to, (float)(i + 1) / count));
            }
        }
        const float c = ImCos(h * 2.0f * IM_PI), sn = ImSin(h * 2.0f * IM_PI);
        cursor(center + ImVec2(c, sn) * r_mid, thick * (changed_h ? 0.65f : 0.55f), hue);
        const ImVec2 a = center + Turn(ta, c, sn), b = center + Turn(tb, c, sn), w = center + Turn(tc, c, sn);
        list->AddTriangleFilledMultiColor(a, b, w, hue, black, white);
        list->AddTriangle(a, b, w, grey, 1.5f);
        sv_at = ImLerp(ImLerp(w, a, ImSaturate(s)), b, ImSaturate(1 - v));
    }
    else {
        const ImVec2 end = at + ImVec2(size, size);
        list->AddRectFilledMultiColor(at, end, white, hue, hue, white);
        list->AddRectFilledMultiColor(at, end, 0, 0, black, black);
        RenderFrameBorder(at, end);
        sv_at.x = ImClamp(IM_ROUND(at.x + ImSaturate(s) * size), at.x + 2, end.x - 2);
        sv_at.y = ImClamp(IM_ROUND(at.y + ImSaturate(1 - v) * size), at.y + 2, end.y - 2);
        for (int i = 0; i < 6; i++)
            list->AddRectFilledMultiColor(ImVec2(hue_x, at.y + i * (size / 6)), ImVec2(hue_x + side, at.y + (i + 1) * (size / 6)), hues[i], hues[i], hues[i + 1], hues[i + 1]);
        RenderFrameBorder(ImVec2(hue_x, at.y), ImVec2(hue_x + side, end.y));
        BarArrows(list, hue_x, IM_ROUND(at.y + h * size), arrow, side, style.Alpha);
    }
    cursor(sv_at, thick * (changed_sv ? 0.55f : 0.40f), solid);
    if (alpha_bar) {
        const ImVec2 min(alpha_x, at.y), max(alpha_x + side, at.y + size);
        const ImU32 clear = solid & ~IM_COL32_A_MASK;
        RenderColorRectWithAlphaCheckerboard(list, min, max, 0, side / 2.0f, ImVec2(0, 0));
        list->AddRectFilledMultiColor(min, max, solid, solid, clear, clear);
        RenderFrameBorder(min, max);
        BarArrows(list, alpha_x, IM_ROUND(at.y + (1.0f - ImSaturate(col[3])) * size), arrow, side, style.Alpha);
    }

    EndGroup();
    if (changed && memcmp(before, col, components * sizeof(float)) == 0)
        changed = false;
    if (changed && g.LastItemData.ID != 0)
        MarkItemEdited(g.LastItemData.ID);
    if (outermost)
        g.ColorEditCurrentID = 0;
    PopID();
    return changed;
}

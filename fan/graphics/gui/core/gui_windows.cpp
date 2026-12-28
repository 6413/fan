// Windows: which is hovered, moved and in front, Begin and End, popups, scrolling, the keyboard's way from item to item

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

extern bool GPopupFade;     // gui_widgets.cpp

namespace ImGui
{
    void WindowsNewFrame();
    void WindowsEndFrame();
    void WindowsRender();
    void NavNewFrame();
    void WindowSettingsStartup();
    void WindowSettingsShutdown();
}

static const ImGuiWindowFlags AsChild = ImGuiWindowFlags_ChildWindow;

//------------------------------------------------------- a window

ImGuiWindow::ImGuiWindow(ImGuiContext* ctx, const char* name)
{
    Ctx = ctx;
    const size_t n = strlen(name) + 1;
    Name = (char*)IM_ALLOC(n);
    memcpy(Name, name, n);
    ID = ImHashStr(name);
    IDStack.push_back(ID);
    MoveId = GetID("#MOVE");
    TabId = GetID("#TAB");
    Viewport = &ctx->MainViewport;
    PosConds = SizeConds = CollapsedConds = ImGuiCond_Always | ImGuiCond_Once | ImGuiCond_FirstUseEver | ImGuiCond_Appearing;
    memset((void*)&DC, 0, sizeof(DC));
    DC.StateStorage = &StateStorage;
    DrawList = OwnDrawList = IM_NEW<ImDrawList>(&ctx->DrawListSharedData);
    DrawList->_OwnerName = Name;
    RootWindow = RootWindowPopupTree = RootWindowDockTree = RootWindowForTitleBarHighlight = this;
}
ImGuiWindow::~ImGuiWindow()
{
    IM_DELETE(OwnDrawList);
    IM_FREE(Name);
}
float ImGuiWindow::CalcFontSize() const { return Ctx->FontBaseSize * FontWindowScale * (ParentWindow ? ParentWindow->FontWindowScale : 1.0f); }

ImGuiWindow* ImGui::FindWindowByID(ImGuiID id) { return (ImGuiWindow*)GImGui->WindowsById.GetVoidPtr(id); }
ImGuiWindow* ImGui::FindWindowByName(const char* name) { return FindWindowByID(ImHashStr(name)); }

void ImGui::SetCurrentWindow(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    g.CurrentWindow = window;
    g.CurrentTable = NULL;
    if (!window)
        return;
    g.CurrentTable = TableOfWindow(window);
    g.FontSize = g.DrawListSharedData.FontSize = window->CalcFontSize();
    g.FontScale = g.DrawListSharedData.FontScale = g.FontSize / g.Font->FontSize;
}

static bool is_shown(ImGuiWindow* w) { return w->Active && !w->Hidden; }
static bool is_plain_child(ImGuiWindowFlags flags) { return (flags & AsChild) && !(flags & ImGuiWindowFlags_Popup); }

bool ImGui::IsWindowChildOf(ImGuiWindow* window, ImGuiWindow* parent, bool popups, bool docks)
{
    auto root = [&](ImGuiWindow* w) {
        for (ImGuiWindow* last = NULL; last != w;)
        {
            last = w;
            w = w->RootWindow;
            if (popups) w = w->RootWindowPopupTree;
            if (docks) w = w->RootWindowDockTree;
        }
        return w;
    };
    if (root(window) == parent)
        return true;
    for (; window; window = window->ParentWindow)
    {
        if (window == parent)
            return true;
        if (window == root(window))
            return false;
    }
    return false;
}
bool ImGui::IsWindowWithinBeginStackOf(ImGuiWindow* window, ImGuiWindow* parent)
{
    if (window->RootWindow == parent)
        return true;
    for (; window; window = window->ParentWindowInBeginStack)
        if (window == parent)
            return true;
    return false;
}
bool ImGui::IsWindowAbove(ImGuiWindow* above, ImGuiWindow* below)
{
    ImGuiContext& g = *GImGui;
    const int layer = ((above->Flags & ImGuiWindowFlags_Tooltip) != 0) - ((below->Flags & ImGuiWindowFlags_Tooltip) != 0);
    if (layer != 0)
        return layer > 0;
    for (int i = g.Windows.Size - 1; i >= 0; i--)
        if (g.Windows[i] == above || g.Windows[i] == below)
            return g.Windows[i] == above;
    return false;
}

static ImGuiWindow* root_for(ImGuiWindow* w, bool popups, bool docks)
{
    for (ImGuiWindow* last = NULL; last != w;)
    {
        last = w;
        w = w->RootWindow;
        if (popups) w = w->RootWindowPopupTree;
        if (docks) w = w->RootWindowDockTree;
    }
    return w;
}

void ImGui::BringWindowToFocusFront(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    if (window->FocusOrder < 0 || g.WindowsFocusOrder.back() == window)
        return;
    for (int i = window->FocusOrder; i < g.WindowsFocusOrder.Size - 1; i++)
    {
        g.WindowsFocusOrder[i] = g.WindowsFocusOrder[i + 1];
        g.WindowsFocusOrder[i]->FocusOrder = i;
    }
    g.WindowsFocusOrder.back() = window;
    window->FocusOrder = g.WindowsFocusOrder.Size - 1;
}
void ImGui::BringWindowToDisplayFront(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* front = g.Windows.back();
    if (front == window || front->RootWindowDockTree == window)     // its children are after it
        return;
    if (g.Windows.find_erase(window))
        g.Windows.push_back(window);
}
void ImGui::BringWindowToDisplayBack(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    if (g.Windows[0] != window && g.Windows.find_erase(window))
        g.Windows.push_front(window);
}

ImGuiWindow* ImGui::GetTopMostPopupModal()
{
    ImGuiContext& g = *GImGui;
    for (int i = g.OpenPopupStack.Size - 1; i >= 0; i--)
        if (ImGuiWindow* w = g.OpenPopupStack[i].Window)
            if (w->Flags & ImGuiWindowFlags_Modal)
                return w;
    return NULL;
}
static ImGuiWindow* blocking_modal(ImGuiWindow* window)
{
    for (ImGuiPopupData& popup : GImGui->OpenPopupStack)
    {
        ImGuiWindow* w = popup.Window;
        if (w && (w->Flags & ImGuiWindowFlags_Modal) && (w->Active || w->WasActive) && (window == NULL || !ImGui::IsWindowWithinBeginStackOf(window, w)))
            return w;
    }
    return NULL;
}

static void set_nav_window(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    if (g.NavWindow == window)
        return;
    g.NavWindow = window;
    g.NavInitRequest = false;
    g.NavInMenu = false;
    for (ImGuiWindow* w = window; w; w = w->ParentWindow)
    {
        w->NavLastChild = window;
        if (!is_plain_child(w->Flags))
            break;
    }
}

void ImGui::FocusWindow(ImGuiWindow* window, ImGuiFocusRequestFlags flags)
{
    ImGuiContext& g = *GImGui;
    if ((flags & ImGuiFocusRequestFlags_UnlessBelowModal) && g.NavWindow != window)
        if (ImGuiWindow* modal = blocking_modal(window))
        {
            if (window && window == window->RootWindow && !(window->Flags & ImGuiWindowFlags_NoBringToFrontOnFocus))
            {
                g.Windows.find_erase(window);       // right behind the dialog
                g.Windows.insert(g.Windows.Data + ImMax(g.Windows.find_index(modal), 0), window);
            }
            ClosePopupsOverWindow(GetTopMostPopupModal(), false);
            return;
        }
    if ((flags & ImGuiFocusRequestFlags_RestoreFocusedChild) && window && window->NavLastChild && window->NavLastChild->WasActive)
        window = window->NavLastChild;
    if (g.NavWindow != window)
    {
        set_nav_window(window);
        g.NavId = window ? window->NavLastId : 0;
        ClosePopupsOverWindow(window, false);
    }
    if (window && window->DockNode && window->DockNode->TabBar)
        window->DockNode->TabBar->SelectedTabId = window->DockNode->TabBar->NextSelectedTabId = window->TabId;
    ImGuiWindow* root = window ? window->RootWindow : NULL;
    ImGuiWindow* shown = window ? window->RootWindowDockTree : NULL;
    if (g.ActiveId != 0 && g.ActiveIdWindow && g.ActiveIdWindow->RootWindow != root && !g.ActiveIdNoClearOnFocusLoss)
        if (!(window && window->DockNode && window->DockNode->HostWindow == g.ActiveIdWindow))
            ClearActiveID();
    if (!window)
        return;
    window->LastFrameJustFocused = g.FrameCount;
    BringWindowToFocusFront(root);
    if (!((window->Flags | root->Flags | shown->Flags) & ImGuiWindowFlags_NoBringToFrontOnFocus))
        BringWindowToDisplayFront(shown);
}

void ImGui::FocusTopMostWindowUnderOne(ImGuiWindow* under, ImGuiWindow* ignore)
{
    ImGuiContext& g = *GImGui;
    int i = g.WindowsFocusOrder.Size - 1;
    if (under)
    {
        while (under->ParentWindow && (under->Flags & AsChild))
            under = under->ParentWindow;
        i = under->FocusOrder - 1;
    }
    const ImGuiWindowFlags no_input = ImGuiWindowFlags_NoMouseInputs | ImGuiWindowFlags_NoNavInputs;
    for (; i >= 0; i--)
    {
        ImGuiWindow* w = g.WindowsFocusOrder[i];
        if (w != ignore && w->WasActive && (w->Flags & no_input) != no_input)
        {
            FocusWindow(w, ImGuiFocusRequestFlags_RestoreFocusedChild);
            return;
        }
    }
    FocusWindow(NULL, ImGuiFocusRequestFlags_RestoreFocusedChild);
}
void ImGui::SetWindowFocus() { FocusWindow(GImGui->CurrentWindow); }
void ImGui::SetWindowFocus(const char* name)
{
    ImGuiWindow* w = name ? FindWindowByName(name) : NULL;
    if (w || !name)
        FocusWindow(w);
}

static void window_conds(ImGuiWindow* w, int cond, bool on)
{
    int* all[3] = { &w->PosConds, &w->SizeConds, &w->CollapsedConds };
    for (int* c : all)
        *c = on ? *c | cond : *c & ~cond;
}
static const int cond_once = ImGuiCond_Once | ImGuiCond_FirstUseEver | ImGuiCond_Appearing;

void ImGui::SetWindowPos(ImGuiWindow* w, const ImVec2& pos, ImGuiCond cond)
{
    if (cond && !(w->PosConds & cond))
        return;
    w->PosConds &= ~cond_once;
    w->PivotPos = ImVec2(FLT_MAX, FLT_MAX);
    const ImVec2 by = ImTrunc(pos) - w->Pos;
    if (by == ImVec2(0, 0))
        return;
    w->Pos = ImTrunc(pos);
    MarkIniSettingsDirty();
    w->DC.CursorPos += by;
    w->DC.CursorMaxPos += by;
    w->DC.IdealMaxPos += by;
    w->DC.CursorStartPos += by;
}
void ImGui::SetWindowSize(ImGuiWindow* w, const ImVec2& size, ImGuiCond cond)
{
    if (cond && !(w->SizeConds & cond))
        return;
    w->SizeConds &= ~cond_once;
    if (!(w->Flags & AsChild) || w->Appearing || (w->ChildFlags & ImGuiChildFlags_AlwaysAutoResize))
    {
        w->AutoFitFramesX = size.x <= 0.0f ? 2 : 0;
        w->AutoFitFramesY = size.y <= 0.0f ? 2 : 0;
    }
    const ImVec2 was = w->SizeFull;
    if (size.x <= 0.0f || size.y <= 0.0f)
        w->AutoFitOnlyGrows = false;
    if (size.x > 0.0f)
        w->SizeFull.x = IM_TRUNC(size.x);
    if (size.y > 0.0f)
        w->SizeFull.y = IM_TRUNC(size.y);
    if (was != w->SizeFull)
        MarkIniSettingsDirty();
}

//------------------------------------------------------- set for the next window

void ImGui::SetNextWindowPos(const ImVec2& pos, ImGuiCond cond, const ImVec2& pivot)
{
    auto& n = GImGui->NextWindowData;
    n.HasPos = true;
    n.Pos = pos;
    n.Pivot = pivot;
    n.PosCond = cond ? cond : ImGuiCond_Always;
}
void ImGui::SetNextWindowSize(const ImVec2& size, ImGuiCond cond) { auto& n = GImGui->NextWindowData; n.HasSize = true; n.Size = size; n.SizeCond = cond ? cond : ImGuiCond_Always; }
void ImGui::SetNextWindowSizeConstraints(const ImVec2& min, const ImVec2& max) { auto& n = GImGui->NextWindowData; n.HasConstraint = true; n.MinSize = min; n.MaxSize = max; }
void ImGui::SetNextWindowContentSize(const ImVec2& size) { auto& n = GImGui->NextWindowData; n.HasContentSize = true; n.ContentSize = ImTrunc(size); }
void ImGui::SetNextWindowCollapsed(bool collapsed, ImGuiCond cond) { auto& n = GImGui->NextWindowData; n.HasCollapsed = true; n.Collapsed = collapsed; n.CollapsedCond = cond ? cond : ImGuiCond_Always; }
void ImGui::SetNextWindowFocus() { GImGui->NextWindowData.HasFocus = true; }
void ImGui::SetNextWindowScroll(const ImVec2& scroll) { auto& n = GImGui->NextWindowData; n.HasScroll = true; n.Scroll = scroll; }
void ImGui::SetNextWindowBgAlpha(float alpha) { auto& n = GImGui->NextWindowData; n.HasBgAlpha = true; n.BgAlpha = alpha; }
void ImGui::SetNextWindowDockID(ImGuiID id, ImGuiCond cond) { auto& n = GImGui->NextWindowData; n.HasDock = true; n.DockId = id; n.DockCond = cond ? cond : ImGuiCond_Always; }
void ImGui::SetNextWindowClass(const ImGuiWindowClass* c) { auto& n = GImGui->NextWindowData; n.HasClass = true; n.Class = *c; }
static void clear_next_window() { GImGui->NextWindowData = ImGuiContext::NextWindow(); }

//------------------------------------------------------- how large

static ImVec2 min_size(ImGuiWindow* w)
{
    const ImGuiStyle& style = GImGui->Style;
    const bool child = is_plain_child(w->Flags), fits = (w->Flags & ImGuiWindowFlags_AlwaysAutoResize) != 0;
    ImVec2 size((child ? (w->ChildFlags & ImGuiChildFlags_ResizeX) != 0 : !fits) ? style.WindowMinSize.x : 4.0f,
                (child ? (w->ChildFlags & ImGuiChildFlags_ResizeY) != 0 : !fits) ? style.WindowMinSize.y : 4.0f);
    ImGuiWindow* bars = w->DockNodeAsHost && w->DockNodeAsHost->VisibleWindow ? w->DockNodeAsHost->VisibleWindow : w;
    size.y = ImMax(size.y, bars->TitleBarHeight + bars->MenuBarHeight + ImMax(0.0f, style.WindowRounding - 1.0f));
    return size;
}
static ImVec2 constrained(ImGuiWindow* w, ImVec2 size)
{
    const auto& n = GImGui->NextWindowData;
    if (n.HasConstraint)
    {
        size.x = n.MinSize.x >= 0 && n.MaxSize.x >= 0 ? ImClamp(size.x, n.MinSize.x, n.MaxSize.x) : w->SizeFull.x;
        size.y = n.MinSize.y >= 0 && n.MaxSize.y >= 0 ? ImClamp(size.y, n.MinSize.y, n.MaxSize.y) : w->SizeFull.y;
        size = ImTrunc(size);
    }
    return ImMax(size, min_size(w));
}
static ImVec2 fit_size(ImGuiWindow* w, const ImVec2& content)
{
    const ImGuiStyle& style = GImGui->Style;
    const ImGuiWindowFlags flags = w->Flags;
    const ImVec2 deco(w->DecoRight - w->ScrollbarSizes.x, w->DecoTop + w->DecoBottom - w->ScrollbarSizes.y), pad = w->WindowPadding * 2.0f;
    const ImVec2 want = content + pad + deco;
    if (flags & ImGuiWindowFlags_Tooltip)
        return want;
    const ImVec2 least = min_size(w);
    const ImVec2 most = !is_plain_child(flags) ? GImGui->MainViewport.WorkSize - style.DisplaySafeAreaPadding * 2.0f : ImVec2(FLT_MAX, FLT_MAX);
    ImVec2 fit = ImClamp(want, least, ImMax(least, most));
    const bool x = (w->ChildFlags & ImGuiChildFlags_ResizeX) != 0, y = (w->ChildFlags & ImGuiChildFlags_ResizeY) != 0;
    if (x && !y) fit.y = w->SizeFull.y;
    if (y && !x) fit.x = w->SizeFull.x;
    const ImVec2 c = constrained(w, fit);
    const bool bar_x = (c.x - pad.x - deco.x < content.x && !(flags & ImGuiWindowFlags_NoScrollbar) && (flags & ImGuiWindowFlags_HorizontalScrollbar)) || (flags & ImGuiWindowFlags_AlwaysHorizontalScrollbar);
    const bool bar_y = (c.y - pad.y - deco.y < content.y && !(flags & ImGuiWindowFlags_NoScrollbar)) || (flags & ImGuiWindowFlags_AlwaysVerticalScrollbar);
    if (bar_x) fit.y += style.ScrollbarSize;
    if (bar_y) fit.x += style.ScrollbarSize;
    return fit;
}
static void measure_content(ImGuiWindow* w)
{
    if ((w->Collapsed && w->AutoFitFramesX <= 0 && w->AutoFitFramesY <= 0) || (w->Hidden && w->HiddenFramesCannotSkipItems == 0 && w->HiddenFramesCanSkipItems > 0))
        return;     // nothing was drawn, the old size stays
    const ImVec2 used = ImTrunc(w->DC.CursorMaxPos - w->DC.CursorStartPos), ideal = ImTrunc(ImMax(w->DC.CursorMaxPos, w->DC.IdealMaxPos) - w->DC.CursorStartPos), given = w->ContentSizeExplicit;
    w->ContentSize = ImVec2(given.x != 0.0f ? given.x : used.x, given.y != 0.0f ? given.y : used.y);
    w->ContentSizeIdeal = ImVec2(given.x != 0.0f ? given.x : ideal.x, given.y != 0.0f ? given.y : ideal.y);
}
ImVec2 ImGui::CalcWindowNextAutoFitSize(ImGuiWindow* w)
{
    const ImVec2 a = w->ContentSize, b = w->ContentSizeIdeal;
    measure_content(w);
    const ImVec2 fit = constrained(w, fit_size(w, w->ContentSizeIdeal));
    w->ContentSize = a;
    w->ContentSizeIdeal = b;
    return fit;
}

// left, right, up, down as in ImGuiDir_
static ImRect border_rect(ImGuiWindow* w, int side, float pad, float thick)
{
    ImRect r = w->Rect();
    if (thick == 0.0f)
        r.Max -= ImVec2(1, 1);
    const float x = side == ImGuiDir_Left ? r.Min.x : r.Max.x, y = side == ImGuiDir_Up ? r.Min.y : r.Max.y;
    if (side == ImGuiDir_Left || side == ImGuiDir_Right)
        return ImRect(x - thick, r.Min.y + pad, x + thick, r.Max.y - pad);
    return ImRect(r.Min.x + pad, y - thick, r.Max.x - pad, y + thick);
}

// Drags the window's edges and corners. Gives which axes were fitted to the content (a double click)
static int resize_by_hand(ImGuiWindow* w, const ImVec2& fit, int grips, ImU32 grip_colors[2], const ImRect& visible)
{
    ImGuiContext& g = *GImGui;
    const ImGuiWindowFlags flags = w->Flags;
    w->ResizeBorderHovered = w->ResizeBorderHeld = -1;
    if ((flags & (ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize)) || w->AutoFitFramesX > 0 || w->AutoFitFramesY > 0 || !w->WasActive)
        return 0;
    const float corner_size = IM_TRUNC(ImMax(g.FontSize * 1.35f, w->WindowRounding + 1.0f + g.FontSize * 0.2f));
    const float inside = grips > 0 ? IM_TRUNC(corner_size * 0.75f) : 0.0f, outside = g.IO.ConfigWindowsResizeFromEdges ? WindowsHoverPadding : 0.0f;
    const bool by_title = g.IO.ConfigWindowsMoveFromTitleBarOnly && !(flags & ImGuiWindowFlags_NoTitleBar);
    ImRect limit = visible;
    if (by_title)
        limit.Min.y -= w->TitleBarHeight;
    int fitted = 0;
    ImVec2 pos(FLT_MAX, FLT_MAX), size(FLT_MAX, FLT_MAX);
    // part: 0 or 1 for the side that moves
    auto drag_to = [&](const ImVec2& to, const ImVec2& part) {
        const ImVec2 a = ImLerp(to, w->Pos, part), b = ImLerp(w->Pos + w->Size, to, part), want = b - a;
        size = constrained(w, want);
        pos = a;
        if (part.x == 0.0f) pos.x -= size.x - want.x;
        if (part.y == 0.0f) pos.y -= size.y - want.y;
    };
    w->ClipRect = g.MainViewport.GetMainRect();
    ImGui::PushID("#RESIZE");
    for (int i = 0; i < grips; i++)     // bottom right, bottom left
    {
        const ImVec2 part(i == 0 ? 1.0f : 0.0f, 1.0f), in(i == 0 ? -1.0f : 1.0f, -1.0f), corner = ImLerp(w->Pos, w->Pos + w->Size, part);
        ImRect r(corner - in * outside, corner + in * inside);
        if (r.Min.x > r.Max.x) ImSwap(r.Min.x, r.Max.x);
        if (r.Min.y > r.Max.y) ImSwap(r.Min.y, r.Max.y);
        const ImGuiID id = w->GetID(i);
        bool hovered, held;
        ImGui::ItemAdd(r, id, NULL, ImGuiItemFlags_NoNav);
        ImGui::ButtonBehavior(r, id, &hovered, &held, ImGuiButtonFlags_FlattenChildren | ImGuiButtonFlags_NoNavFocus);
        if (hovered || held)
            ImGui::SetMouseCursor(i ? ImGuiMouseCursor_ResizeNESW : ImGuiMouseCursor_ResizeNWSE);
        if (held && g.IO.MouseDoubleClicked[0])
        {
            size = constrained(w, fit);
            fitted = 3;
            ImGui::ClearActiveID();
        }
        else if (held)
        {
            const ImVec2 to = g.IO.MousePos - g.ActiveIdClickOffset + ImLerp(in * outside, in * -inside, part);
            drag_to(ImClamp(to, ImVec2(part.x == 1.0f ? limit.Min.x : -FLT_MAX, limit.Min.y), ImVec2(part.x == 0.0f ? limit.Max.x : FLT_MAX, FLT_MAX)), part);
        }
        if (i == 0 || held || hovered)
            grip_colors[i] = ImGui::GetColorU32(held ? ImGuiCol_ResizeGripActive : hovered ? ImGuiCol_ResizeGripHovered : ImGuiCol_ResizeGrip);
    }
    const int sides = flags & AsChild ? (w->ChildFlags & ImGuiChildFlags_ResizeX ? 2 : 0) | (w->ChildFlags & ImGuiChildFlags_ResizeY ? 8 : 0) : g.IO.ConfigWindowsResizeFromEdges ? 15 : 0;
    for (int side = 0; side < 4; side++)
    {
        if (!(sides & (1 << side)))
            continue;
        const int axis = side == ImGuiDir_Left || side == ImGuiDir_Right ? 0 : 1;
        const bool far_side = side == ImGuiDir_Right || side == ImGuiDir_Down;
        const ImRect r = border_rect(w, side, inside, WindowsHoverPadding);
        const ImGuiID id = w->GetID(side + 4);
        bool hovered, held;
        ImGui::ItemAdd(r, id, NULL, ImGuiItemFlags_NoNav);
        ImGui::ButtonBehavior(r, id, &hovered, &held, ImGuiButtonFlags_FlattenChildren | ImGuiButtonFlags_NoNavFocus);
        if (hovered && g.HoveredIdTimer <= 0.04f)       // the mouse only passed by
            hovered = false;
        if (hovered || held)
            ImGui::SetMouseCursor(axis == 0 ? ImGuiMouseCursor_ResizeEW : ImGuiMouseCursor_ResizeNS);
        if (held && g.IO.MouseDoubleClicked[0])
        {
            if (far_side)
            {
                size[axis] = constrained(w, fit)[axis];
                fitted |= 1 << axis;
                hovered = held = false;
            }
            ImGui::ClearActiveID();
        }
        else if (held)
        {
            ImVec2 to = w->Pos;
            to[axis] = g.IO.MousePos[axis] - g.ActiveIdClickOffset[axis] + WindowsHoverPadding;
            to = ImClamp(to, ImVec2(side == ImGuiDir_Right ? limit.Min.x : -FLT_MAX, side == ImGuiDir_Down || (side == ImGuiDir_Up && by_title) ? limit.Min.y : -FLT_MAX),
                             ImVec2(side == ImGuiDir_Left ? limit.Max.x : FLT_MAX, side == ImGuiDir_Up ? limit.Max.y : FLT_MAX));
            if (flags & AsChild)        // stays in a parent that cannot scroll there
            {
                ImGuiWindow* p = w->ParentWindow;
                ImRect in = p->InnerRect;
                in.Expand(ImVec2(-ImMax(p->WindowPadding.x, p->WindowBorderSize), -ImMax(p->WindowPadding.y, p->WindowBorderSize)));
                const bool scrolls = !(p->Flags & ImGuiWindowFlags_NoScrollbar) && (axis == 1 || (p->Flags & (ImGuiWindowFlags_HorizontalScrollbar | ImGuiWindowFlags_AlwaysHorizontalScrollbar)));
                if (!scrolls)
                    to[axis] = ImClamp(to[axis], in.Min[axis], in.Max[axis]);
            }
            ImVec2 part(0, 0);
            part[axis] = far_side ? 1.0f : 0.0f;
            drag_to(to, part);
            if (axis == 0) size.y = pos.y = FLT_MAX; else size.x = pos.x = FLT_MAX;
        }
        if (hovered) w->ResizeBorderHovered = (signed char)side;
        if (held) w->ResizeBorderHeld = (signed char)side;
    }
    ImGui::PopID();
    const ImVec2 pos_was = w->Pos, size_was = w->SizeFull;
    for (int a = 0; a < 2; a++)
    {
        if (size[a] != FLT_MAX) w->Size[a] = w->SizeFull[a] = size[a];
        if (pos[a] != FLT_MAX) w->Pos[a] = ImTrunc(pos[a]);
    }
    if (pos_was != w->Pos || size_was != w->SizeFull)
        ImGui::MarkIniSettingsDirty();
    return fitted;
}

//------------------------------------------------------- how it looks

ImU32 ImGui::GetWindowBgColor(ImGuiWindow* w)
{
    return GetColorU32(w->Flags & (ImGuiWindowFlags_Tooltip | ImGuiWindowFlags_Popup) ? ImGuiCol_PopupBg : (w->Flags & AsChild) && !w->DockIsActive ? ImGuiCol_ChildBg : ImGuiCol_WindowBg);
}

static void draw_side(ImGuiWindow* w, int side, ImU32 col, float thick)
{
    const float round = w->WindowRounding;
    const ImRect r = border_rect(w, side, round, 0.0f);
    const ImVec2 in = side == ImGuiDir_Left ? ImVec2(1, 0) : side == ImGuiDir_Right ? ImVec2(-1, 0) : side == ImGuiDir_Up ? ImVec2(0, 1) : ImVec2(0, -1);
    const ImVec2 a = side == ImGuiDir_Left ? r.GetBL() : side == ImGuiDir_Right ? r.GetTL() : side == ImGuiDir_Up ? r.GetTL() : r.GetBR();
    const ImVec2 b = side == ImGuiDir_Left ? r.GetTL() : side == ImGuiDir_Right ? r.GetBR() : side == ImGuiDir_Up ? r.GetTR() : r.GetBL();
    const float angle = side == ImGuiDir_Left ? IM_PI : side == ImGuiDir_Right ? 0.0f : side == ImGuiDir_Up ? IM_PI * 1.5f : IM_PI * 0.5f;
    const ImVec2 half(0.5f, 0.5f);
    w->DrawList->PathArcTo(a + half + in * round, round, angle - IM_PI * 0.25f, angle);
    w->DrawList->PathArcTo(b + half + in * round, round, angle, angle + IM_PI * 0.25f);
    w->DrawList->PathStroke(col, 0, thick);
}

void ImGui::RenderWindowOuterBorders(ImGuiWindow* w)
{
    const ImGuiStyle& style = GImGui->Style;
    const ImGuiWindowFlags flags = w->Flags;
    ImDrawList* list = w->DrawList;
    const float round = w->WindowRounding, border = w->WindowBorderSize;
    const ImU32 col = ImGui::GetColorU32(ImGuiCol_Border);
    if (border > 0.0f && !(flags & ImGuiWindowFlags_NoBackground))
        list->AddRect(w->Pos, w->Pos + w->Size, col, round, 0, border);
    else if (border > 0.0f)
    {
        if (w->ChildFlags & ImGuiChildFlags_ResizeX) draw_side(w, ImGuiDir_Right, col, border);
        if (w->ChildFlags & ImGuiChildFlags_ResizeY) draw_side(w, ImGuiDir_Down, col, border);
    }
    if (w->ResizeBorderHovered != -1 || w->ResizeBorderHeld != -1)
    {
        const bool held = w->ResizeBorderHeld != -1;
        draw_side(w, held ? w->ResizeBorderHeld : w->ResizeBorderHovered, ImGui::GetColorU32(held ? ImGuiCol_SeparatorActive : ImGuiCol_SeparatorHovered), ImMax(2.0f, border));
    }
    if (style.FrameBorderSize > 0 && !(flags & ImGuiWindowFlags_NoTitleBar) && !w->DockIsActive)
    {
        const float y = w->Pos.y + w->TitleBarHeight - 1;
        list->AddLine(ImVec2(w->Pos.x + border, y), ImVec2(w->Pos.x + w->Size.x - border, y), col, style.FrameBorderSize);
    }
}

static void draw_frame(ImGuiWindow* w, bool highlight, bool borders, int grips, const ImU32 grip_colors[2])
{
    ImGuiContext& g = *GImGui;
    ImGuiStyle& style = g.Style;
    const ImGuiWindowFlags flags = w->Flags;
    ImDrawList* list = w->DrawList;
    const ImRect title = w->TitleBarRect();
    const float round = w->WindowRounding, border = w->WindowBorderSize;
    w->SkipItems = false;
    if (w->Collapsed)
    {
        const float was = style.FrameBorderSize;
        style.FrameBorderSize = border;
        ImGui::RenderFrame(title.Min, title.Max, ImGui::GetColorU32(highlight && g.NavCursorVisible ? ImGuiCol_TitleBgActive : ImGuiCol_TitleBgCollapsed), true, round);
        style.FrameBorderSize = was;
        return;
    }
    if (!(flags & ImGuiWindowFlags_NoBackground))
    {
        ImU32 col = ImGui::GetWindowBgColor(w);
        if (g.NextWindowData.HasBgAlpha)
            col = (col & ~IM_COL32_A_MASK) | ((ImU32)IM_F32_TO_INT8_SAT(g.NextWindowData.BgAlpha) << IM_COL32_A_SHIFT);
        // a dock's windows are drawn in its host, under all of them
        ImDrawList* bg = w->DockIsActive ? w->DockNode->HostWindow->DrawList : list;
        const bool in_host = w->DockIsActive || (flags & ImGuiWindowFlags_DockNodeHost);
        if (in_host)
            bg->ChannelsSetCurrent(0);
        bg->AddRectFilled(w->Pos + ImVec2(0, w->TitleBarHeight), w->Pos + w->Size, col, round, flags & ImGuiWindowFlags_NoTitleBar ? 0 : ImDrawFlags_RoundCornersBottom);
        if (in_host)
            bg->ChannelsSetCurrent(1);
    }
    if (!(flags & ImGuiWindowFlags_NoTitleBar) && !w->DockIsActive)
        list->AddRectFilled(title.Min, title.Max, ImGui::GetColorU32(highlight ? ImGuiCol_TitleBgActive : ImGuiCol_TitleBg), round, ImDrawFlags_RoundCornersTop);
    if (flags & ImGuiWindowFlags_MenuBar)
    {
        ImRect bar = w->MenuBarRect();
        bar.ClipWith(w->Rect());
        list->AddRectFilled(bar.Min + ImVec2(border, 0), bar.Max - ImVec2(border, 0), ImGui::GetColorU32(ImGuiCol_MenuBarBg), flags & ImGuiWindowFlags_NoTitleBar ? round : 0.0f, ImDrawFlags_RoundCornersTop);
        if (style.FrameBorderSize > 0.0f && bar.Max.y < w->Pos.y + w->Size.y)
            list->AddLine(bar.GetBL(), bar.GetBR(), ImGui::GetColorU32(ImGuiCol_Border), style.FrameBorderSize);
    }
    if (w->DockIsActive && w->DockNode->IsHiddenTabBar() && !w->DockNode->IsNoTabBar())     // the corner that brings the tabs back
    {
        const float draw = ImTrunc(g.FontSize * 0.70f), hit = ImTrunc(g.FontSize * 0.55f);
        const ImVec2 p = w->DockNode->Pos;
        const ImGuiID id = w->GetID("#UNHIDE");
        bool hovered, held;
        ImGui::KeepAliveID(id);
        if (ImGui::ButtonBehavior(ImRect(p, p + ImVec2(hit, hit)), id, &hovered, &held, ImGuiButtonFlags_FlattenChildren))
            w->DockNode->WantHiddenTabBarToggle = true;
        else if (held && ImGui::IsMouseDragging(0))
            ImGui::StartMouseMovingWindowOrNode(w, w->DockNode, true);
        const ImU32 col = ImGui::GetColorU32((held && hovered) || (w->DockNode->IsFocused && !hovered) ? ImGuiCol_ButtonActive : hovered ? ImGuiCol_ButtonHovered : ImGuiCol_Button);
        list->AddTriangleFilled(p, p + ImVec2(draw, 0.0f), p + ImVec2(0.0f, draw), col);
    }
    if (w->ScrollbarX) ImGui::Scrollbar(ImGuiAxis_X);
    if (w->ScrollbarY) ImGui::Scrollbar(ImGuiAxis_Y);
    if (!borders)
        return;
    if (!(flags & ImGuiWindowFlags_NoResize))
    {
        const float size = IM_TRUNC(ImMax(g.FontSize * 1.10f, round + 1.0f + g.FontSize * 0.2f));
        for (int i = 0; i < grips; i++)
        {
            if (!(grip_colors[i] & IM_COL32_A_MASK))
                continue;
            const ImVec2 corner = w->Pos + ImVec2(i == 0 ? w->Size.x : 0.0f, w->Size.y), in(i == 0 ? -1.0f : 1.0f, -1.0f);
            list->PathLineTo(corner + in * (i ? ImVec2(border, size) : ImVec2(size, border)));
            list->PathLineTo(corner + in * (i ? ImVec2(size, border) : ImVec2(border, size)));
            list->PathArcToFast(corner + in * (round + border), round, i ? 3 : 0, i ? 6 : 3);
            list->PathFillConvex(grip_colors[i]);
        }
    }
    if (!w->DockNodeAsHost)      // a host draws it over its windows, at the end
        ImGui::RenderWindowOuterBorders(w);
}

void ImGui::RenderWindowTitleBar(ImGuiWindow* w, const ImRect& bar, const char* name, bool* p_open)
{
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiWindowFlags flags = w->Flags;
    const ImGuiItemFlags item_flags = g.CurrentItemFlags;
    g.CurrentItemFlags |= ImGuiItemFlags_NoNavDefaultFocus;
    w->DC.MenuLayer = true;
    float left = style.FramePadding.x, right = left;
    const float size = g.FontSize, step = size + style.ItemInnerSpacing.x, y = bar.Min.y + style.FramePadding.y;
    ImVec2 close, collapse;
    const ImGuiDir at = flags & ImGuiWindowFlags_NoCollapse ? ImGuiDir_None : style.WindowMenuButtonPosition;
    if (p_open)
    {
        close = ImVec2(bar.Max.x - right - size, y);
        right += step;
    }
    if (at == ImGuiDir_Right)
    {
        collapse = ImVec2(bar.Max.x - right - size, y);
        right += step;
    }
    if (at == ImGuiDir_Left)
    {
        collapse = ImVec2(bar.Min.x + left, y);
        left += step;
    }
    if (at != ImGuiDir_None && CollapseButton(w->GetID("#COLLAPSE"), collapse, NULL))
        w->WantCollapseToggle = true;
    if (p_open && CloseButton(w->GetID("#CLOSE"), close))
        *p_open = false;
    w->DC.MenuLayer = false;
    g.CurrentItemFlags = item_flags;

    const float mark = flags & ImGuiWindowFlags_UnsavedDocument ? size * 0.80f : 0.0f;
    const ImVec2 text = CalcTextSize(name, NULL, true) + ImVec2(mark, 0.0f);
    if (left > style.FramePadding.x) left += style.ItemInnerSpacing.x;
    if (right > style.FramePadding.x) right += style.ItemInnerSpacing.x;
    if (style.WindowTitleAlign.x > 0.0f && style.WindowTitleAlign.x < 1.0f)     // in the middle of the whole bar while there is room
    {
        const float centered = ImSaturate(1.0f - ImFabs(style.WindowTitleAlign.x - 0.5f) * 2.0f);
        const float pad = ImMin(ImMax(left, right), bar.GetWidth() - left - right - text.x) * centered;
        left = ImMax(left, pad);
        right = ImMax(right, pad);
    }
    const ImRect in(bar.Min.x + left, bar.Min.y, bar.Max.x - right, bar.Max.y);
    ImRect clip(in.Min.x, in.Min.y, ImMin(in.Max.x + style.ItemInnerSpacing.x, bar.Max.x), in.Max.y);
    if (mark > 0.0f)
    {
        const ImVec2 p(ImClamp(in.Min.x + (in.GetWidth() - text.x) * style.WindowTitleAlign.x + text.x, in.Min.x, in.Max.x), (in.Min.y + in.Max.y) * 0.5f);
        if (p.x > in.Min.x)
        {
            RenderBullet(w->DrawList, p, GetColorU32(ImGuiCol_Text));
            clip.Max.x = ImMin(clip.Max.x, p.x - (int)(mark * 0.5f));
        }
    }
    RenderTextClipped(in.Min, in.Max, name, NULL, &text, style.WindowTitleAlign, &clip);
}

//------------------------------------------------------- kept in the settings file

struct WindowSettings
{
    ImGuiID ID, DockId = 0, ClassId = 0;
    char*   Name;
    ImVec2  Pos, Size;
    int     DockOrder = -1;
    bool    Collapsed = false, IsChild = false;
};
static ImVector<WindowSettings*> saved_windows;

static WindowSettings* find_saved(ImGuiID id)
{
    for (WindowSettings* s : saved_windows)
        if (s->ID == id)
            return s;
    return NULL;
}
static WindowSettings* make_saved(const char* name)
{
    if (const char* id = strstr(name, "###"))       // what is before it may change
        name = id;
    const ImGuiID id = ImHashStr(name);
    WindowSettings* s = find_saved(id);
    if (s)
        return s;
    s = IM_NEW<WindowSettings>();
    s->ID = id;
    s->Name = (char*)IM_ALLOC(strlen(name) + 1);
    strcpy(s->Name, name);
    saved_windows.push_back(s);
    return s;
}
static void use_saved(ImGuiWindow* w, WindowSettings* s)
{
    w->Pos = ImTrunc(s->Pos + GImGui->MainViewport.Pos);
    if (s->Size.x > 0 && s->Size.y > 0)
        w->Size = w->SizeFull = ImTrunc(s->Size);
    w->Collapsed = s->Collapsed;
    w->DockId = s->DockId;
    w->DockOrder = (short)s->DockOrder;
}
static void read_line(void* entry, const char* line)
{
    WindowSettings* s = (WindowSettings*)entry;
    int x, y;
    unsigned int u;
    if (sscanf(line, "Pos=%i,%i", &x, &y) == 2) s->Pos = ImVec2((float)x, (float)y);
    else if (sscanf(line, "Size=%i,%i", &x, &y) == 2) s->Size = ImVec2((float)x, (float)y);
    else if (sscanf(line, "Collapsed=%d", &x) == 1) s->Collapsed = x != 0;
    else if (sscanf(line, "IsChild=%d", &x) == 1) s->IsChild = x != 0;
    else if (sscanf(line, "DockId=0x%X,%d", &u, &x) == 2) { s->DockId = u; s->DockOrder = x; }
    else if (sscanf(line, "DockId=0x%X", &u) == 1) { s->DockId = u; s->DockOrder = -1; }
    else if (sscanf(line, "ClassId=0x%X", &u) == 1) s->ClassId = u;
}
static void write_windows(ImVector<char>* out)
{
    ImGuiContext& g = *GImGui;
    for (ImGuiWindow* w : g.Windows)
    {
        if (w->Flags & ImGuiWindowFlags_NoSavedSettings)
            continue;
        WindowSettings* s = make_saved(w->Name);
        s->Pos = w->Pos - g.MainViewport.Pos;
        s->Size = w->SizeFull;
        s->DockId = w->DockId;
        s->ClassId = w->WindowClass.ClassId;
        s->DockOrder = w->DockOrder;
        s->Collapsed = w->Collapsed;
        s->IsChild = w->RootWindow != w;
    }
    for (WindowSettings* s : saved_windows)
    {
        ImGui::AppendF(out, "[Window][%s]\n", s->Name);
        if (s->IsChild)
            ImGui::AppendF(out, "IsChild=1\nSize=%d,%d\n", (int)s->Size.x, (int)s->Size.y);
        else
        {
            ImGui::AppendF(out, "Pos=%d,%d\n", (int)s->Pos.x, (int)s->Pos.y);
            if (s->Size.x != 0 || s->Size.y != 0)
                ImGui::AppendF(out, "Size=%d,%d\n", (int)s->Size.x, (int)s->Size.y);
            ImGui::AppendF(out, "Collapsed=%d\n", s->Collapsed);
            if (s->DockId != 0 && s->DockOrder == -1)
                ImGui::AppendF(out, "DockId=0x%08X\n", s->DockId);
            else if (s->DockId != 0)
                ImGui::AppendF(out, "DockId=0x%08X,%d\n", s->DockId, s->DockOrder);
            if (s->DockId != 0 && s->ClassId != 0)
                ImGui::AppendF(out, "ClassId=0x%08X\n", s->ClassId);
        }
        ImGui::AppendF(out, "\n");
    }
}
static void apply_windows()
{
    for (WindowSettings* s : saved_windows)
        if (ImGuiWindow* w = ImGui::FindWindowByID(s->ID))
            use_saved(w, s);
}
void ImGui::WindowSettingsStartup()
{
    SettingsPart part;
    part.Type = "Window";
    part.Clear = NULL;
    part.Open = [](const char* name) -> void* { return make_saved(name); };
    part.Line = read_line;
    part.Write = write_windows;
    part.Apply = apply_windows;
    AddSettingsPart(part);
    DockRenameSaved = [](ImGuiID from, ImGuiID to) {
        for (WindowSettings* s : saved_windows)
            if (s->DockId == from)
                s->DockId = to;
    };
    DockCountSaved = [](ImGuiID id) {
        int n = 0;
        for (WindowSettings* s : saved_windows)
            n += s->DockId == id;
        return n;
    };
}
void ImGui::WindowSettingsShutdown()
{
    for (WindowSettings* s : saved_windows)
        IM_FREE(s->Name);
    saved_windows.clear_delete();
}

//------------------------------------------------------- Begin

static ImGuiWindow* make_window(const char* name, ImGuiWindowFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = IM_NEW<ImGuiWindow>(&g, name);
    w->Flags = flags;
    g.WindowsById.SetVoidPtr(w->ID, w);
    w->Pos = g.MainViewport.Pos + ImVec2(60, 60);
    WindowSettings* saved = flags & ImGuiWindowFlags_NoSavedSettings ? NULL : find_saved(w->ID);
    if (saved)
    {
        window_conds(w, ImGuiCond_FirstUseEver, false);
        use_saved(w, saved);
    }
    w->DC.CursorStartPos = w->DC.CursorMaxPos = w->DC.IdealMaxPos = w->Pos;
    const bool fits = (flags & ImGuiWindowFlags_AlwaysAutoResize) != 0;
    if (fits || w->Size.x <= 0.0f) w->AutoFitFramesX = 2;
    if (fits || w->Size.y <= 0.0f) w->AutoFitFramesY = 2;
    w->AutoFitOnlyGrows = !fits && (w->AutoFitFramesX > 0 || w->AutoFitFramesY > 0);
    if (flags & ImGuiWindowFlags_NoBringToFrontOnFocus)
        g.Windows.push_front(w);
    else
        g.Windows.push_back(w);
    return w;
}

// only what is no plain child can have the focus of its own
static void update_focus_order(ImGuiWindow* w, ImGuiWindowFlags flags)
{
    ImGuiContext& g = *GImGui;
    const bool child = (flags & AsChild) && (!(flags & ImGuiWindowFlags_Popup) || (flags & ImGuiWindowFlags_ChildMenu));
    if (!child && w->FocusOrder == -1)
    {
        g.WindowsFocusOrder.push_back(w);
        w->FocusOrder = g.WindowsFocusOrder.Size - 1;
    }
    else if (child && w->FocusOrder != -1)
    {
        for (int i = w->FocusOrder + 1; i < g.WindowsFocusOrder.Size; i++)
            g.WindowsFocusOrder[i]->FocusOrder--;
        g.WindowsFocusOrder.erase(g.WindowsFocusOrder.Data + w->FocusOrder);
        w->FocusOrder = -1;
    }
}

static ImVec2 popup_ref_pos();
static ImVec2 place_popup(ImGuiWindow* w)
{
    ImGuiContext& g = *GImGui;
    const ImRect outer = ImGui::GetPopupAllowedExtentRect(w);
    ImRect avoid(w->Pos, w->Pos);
    if (w->Flags & ImGuiWindowFlags_ChildMenu)      // beside its menu, or under its menu bar
    {
        ImGuiWindow* p = w->ParentWindow;
        const float over = g.Style.ItemInnerSpacing.x;
        avoid = p->DC.MenuBarAppending ? ImRect(-FLT_MAX, p->ClipRect.Min.y, FLT_MAX, p->ClipRect.Max.y) : ImRect(p->Pos.x + over, -FLT_MAX, p->Pos.x + p->Size.x - over - p->ScrollbarSizes.x, FLT_MAX);
    }
    else if (w->Flags & ImGuiWindowFlags_Tooltip)
    {
        const float scale = g.Style.MouseCursorScale;
        const ImVec2 ref = popup_ref_pos();
        const bool by_keys = g.NavCursorVisible && g.NavDisableMouseHover;
        if (g.IO.MouseSource == ImGuiMouseSource_TouchScreen && !by_keys)       // over the finger
        {
            const ImVec2 pos = ref + ImVec2(0, -20) * scale - ImVec2(0.5f, 1.0f) * w->Size;
            if (outer.Contains(ImRect(pos, pos + w->Size)))
                return pos;
        }
        avoid = ImRect(ref.x - 16, ref.y - 8, ref.x + (by_keys ? 16 : 24 * scale), ref.y + (by_keys ? 8 : 24 * scale));
        return ImGui::FindBestWindowPosForPopupEx(ref + ImVec2(16, 10) * scale, w->Size, &w->AutoPosLastDirection, outer, avoid, ImGuiPopupPositionPolicy_Tooltip);
    }
    return ImGui::FindBestWindowPosForPopupEx(w->Pos, w->Size, &w->AutoPosLastDirection, outer, avoid, ImGuiPopupPositionPolicy_Default);
}

static void set_links(ImGuiWindow* w, ImGuiWindowFlags flags, ImGuiWindow* parent)
{
    w->ParentWindow = parent;
    w->RootWindow = w->RootWindowPopupTree = w->RootWindowDockTree = w->RootWindowForTitleBarHighlight = w;
    if (!parent)
        return;
    if ((flags & AsChild) && !(flags & ImGuiWindowFlags_Tooltip))
    {
        w->RootWindowDockTree = parent->RootWindowDockTree;
        if (!w->DockIsActive && !(parent->Flags & ImGuiWindowFlags_DockNodeHost))
            w->RootWindow = parent->RootWindow;
    }
    if (flags & ImGuiWindowFlags_Popup)
        w->RootWindowPopupTree = parent->RootWindowPopupTree;
    if (!(flags & ImGuiWindowFlags_Modal) && (flags & (AsChild | ImGuiWindowFlags_Popup)))
        w->RootWindowForTitleBarHighlight = parent->RootWindowForTitleBarHighlight;
}

static void take_next_window_data(ImGuiWindow* w, bool first, bool* pos_set, bool* size_x_set, bool* size_y_set)
{
    ImGuiContext& g = *GImGui;
    auto& n = g.NextWindowData;
    if (n.HasPos)
    {
        *pos_set = (w->PosConds & n.PosCond) != 0;
        if (*pos_set && ImLengthSqr(n.Pivot) > 0.00001f)       // when its size is known
        {
            w->PivotPos = n.Pos;
            w->Pivot = n.Pivot;
            w->PosConds &= ~cond_once;
        }
        else
            ImGui::SetWindowPos(w, n.Pos, n.PosCond);
    }
    if (n.HasSize)
    {
        const bool may = (w->SizeConds & n.SizeCond) != 0;
        *size_x_set = may && n.Size.x > 0.0f;
        *size_y_set = may && n.Size.y > 0.0f;
        if (!(w->SizeConds & ImGuiCond_FirstUseEver))       // a child whose size is dragged keeps it
        {
            if (w->ChildFlags & ImGuiChildFlags_ResizeX) n.Size.x = w->SizeFull.x;
            if (w->ChildFlags & ImGuiChildFlags_ResizeY) n.Size.y = w->SizeFull.y;
        }
        ImGui::SetWindowSize(w, n.Size, n.SizeCond);
    }
    if (n.HasScroll)
        for (int a = 0; a < 2; a++)
            if (n.Scroll[a] >= 0.0f)
            {
                w->ScrollTarget[a] = n.Scroll[a];
                w->ScrollTargetCenterRatio[a] = 0.0f;
            }
    if (n.HasContentSize)
        w->ContentSizeExplicit = n.ContentSize;
    else if (first)
        w->ContentSizeExplicit = ImVec2(0, 0);
    if (n.HasClass)
        w->WindowClass = n.Class;
    if (n.HasCollapsed && (w->CollapsedConds & n.CollapsedCond))
    {
        w->CollapsedConds &= ~cond_once;
        w->Collapsed = n.Collapsed;
    }
    if (n.HasFocus)
        ImGui::FocusWindow(w);
}

static void nav_begin(ImGuiWindow* w)
{
    ImGuiContext& g = *GImGui;
    if (w->Flags & ImGuiWindowFlags_NoNavInputs)
        g.NavId = 0;
    else if (w == w->RootWindow || (w->Flags & ImGuiWindowFlags_Popup) || w->NavLastId == 0)
    {
        g.NavId = 0;
        g.NavInitRequest = true;        // the first item, or the one with SetItemDefaultFocus
        g.NavInitFromMove = false;
        g.NavInitResultId = 0;
    }
    else
        g.NavId = w->NavLastId;
}

static ImRect scrollbars_and_rects(ImGuiWindow* w, const ImRect& host, bool now_x, bool now_y, bool made, const ImVec2& bars_were)
{
    const ImGuiStyle& style = GImGui->Style;
    const ImGuiWindowFlags flags = w->Flags;
    if (!w->Collapsed)
    {
        const ImVec2 now(w->SizeFull.x, w->SizeFull.y - w->DecoTop - w->DecoBottom), before = w->InnerRect.GetSize() + bars_were;
        const ImVec2 needs = made ? ImVec2(0, 0) : w->ContentSize + w->WindowPadding * 2.0f;
        const float x = now_x ? now.x : before.x, y = now_y ? now.y : before.y;
        const bool may = !(flags & ImGuiWindowFlags_NoScrollbar);
        w->ScrollbarY = (flags & ImGuiWindowFlags_AlwaysVerticalScrollbar) || (may && needs.y > y);
        w->ScrollbarX = (flags & ImGuiWindowFlags_AlwaysHorizontalScrollbar) || (may && (flags & ImGuiWindowFlags_HorizontalScrollbar) && needs.x > x - (w->ScrollbarY ? style.ScrollbarSize : 0.0f));
        if (w->ScrollbarX && !w->ScrollbarY)
            w->ScrollbarY = may && needs.y > y - style.ScrollbarSize;
        w->ScrollbarSizes = ImVec2(w->ScrollbarY ? style.ScrollbarSize : 0.0f, w->ScrollbarX ? style.ScrollbarSize : 0.0f);
        w->DecoRight += w->ScrollbarSizes.x;
        w->DecoBottom += w->ScrollbarSizes.y;
    }
    w->OuterRectClipped = w->Rect();
    if (w->DockIsActive)
        w->OuterRectClipped.Min.y += w->TitleBarHeight;
    w->OuterRectClipped.ClipWith(host);
    w->InnerRect = ImRect(w->Pos + ImVec2(0.0f, w->DecoTop), w->Pos + w->Size - ImVec2(w->DecoRight, w->DecoBottom));
    const float top = (flags & ImGuiWindowFlags_MenuBar) || !(flags & ImGuiWindowFlags_NoTitleBar) ? style.FrameBorderSize : w->WindowBorderSize, half = w->WindowBorderSize * 0.5f;
    w->InnerClipRect = ImRect(ImFloor(0.5f + w->InnerRect.Min.x + half), ImFloor(0.5f + w->InnerRect.Min.y + top * 0.5f), ImFloor(w->InnerRect.Max.x - half), ImFloor(w->InnerRect.Max.y - half));
    w->InnerClipRect.ClipWithFull(host);
    return w->OuterRectClipped;
}

static void begin_layout(ImGuiWindow* w, bool activated)
{
    ImGuiContext& g = *GImGui;
    const ImGuiWindowFlags flags = w->Flags;
    const ImVec2 pad = w->WindowPadding, given = w->ContentSizeExplicit, deco(w->DecoRight, w->DecoTop + w->DecoBottom);
    const bool bar_y = !(flags & ImGuiWindowFlags_NoScrollbar), bar_x = bar_y && (flags & ImGuiWindowFlags_HorizontalScrollbar);
    const ImVec2 room = w->Size - pad * 2.0f - deco;
    const ImVec2 size(given.x != 0.0f ? given.x : ImMax(bar_x ? w->ContentSize.x : 0.0f, room.x), given.y != 0.0f ? given.y : ImMax(bar_y ? w->ContentSize.y : 0.0f, room.y));
    w->WorkRect.Min = ImTrunc(w->InnerRect.Min - w->Scroll + ImMax(pad, ImVec2(w->WindowBorderSize, w->WindowBorderSize)));
    w->WorkRect.Max = w->WorkRect.Min + size;
    w->ParentWorkRect = w->WorkRect;
    w->ContentRegionRect.Min = w->Pos - w->Scroll + pad + ImVec2(0.0f, w->DecoTop);
    w->ContentRegionRect.Max = w->ContentRegionRect.Min + ImVec2(given.x != 0.0f ? given.x : room.x, given.y != 0.0f ? given.y : room.y);

    ImGuiWindowTempData& dc = w->DC;
    dc.Indent = pad.x - w->Scroll.x;
    dc.GroupOffset = dc.ColumnsOffset = 0.0f;
    dc.CursorStartPos = w->Pos + pad - w->Scroll + ImVec2(0.0f, w->DecoTop);
    dc.CursorPos = dc.CursorPosPrevLine = dc.CursorMaxPos = dc.IdealMaxPos = dc.CursorStartPos;
    dc.CurrLineSize = dc.PrevLineSize = ImVec2(0, 0);
    dc.CurrLineTextBaseOffset = dc.PrevLineTextBaseOffset = 0.0f;
    dc.IsSameLine = dc.IsSetPos = dc.MenuLayer = dc.MenuBarAppending = dc.Horizontal = dc.HasNavItems = false;
    dc.MenuColumns.Update(g.Style.ItemSpacing.x, activated);
    dc.TreeDepth = 0;
    dc.ChildWindows.resize(0);
    dc.StateStorage = &w->StateStorage;
    dc.CurrentColumns = NULL;
    dc.ItemWidth = w->ItemWidthDefault;
    dc.TextWrapPos = -1.0f;
    dc.ItemWidthStack.resize(0);
    dc.TextWrapPosStack.resize(0);
}

static void set_last_item_to_title(ImGuiWindow* w)
{
    ImGuiContext& g = *GImGui;
    const ImRect r = w->DockIsActive ? w->DockTabItemRect : w->TitleBarRect();
    ImGui::SetLastItemData(w->DockIsActive ? w->TabId : w->MoveId, g.CurrentItemFlags, ImGui::IsMouseHoveringRect(r.Min, r.Max, false) ? ImGuiItemStatusFlags_HoveredRect : 0, r);
}

bool ImGui::Begin(const char* name, bool* p_open, ImGuiWindowFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiStyle& style = g.Style;
    auto& next = g.NextWindowData;
    ImGuiWindow* w = FindWindowByName(name);
    const bool made = w == NULL;
    if (made)
        w = make_window(name, flags);
    if ((flags & ImGuiWindowFlags_NoInputs) == ImGuiWindowFlags_NoInputs)
        flags |= ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize;
    const bool first = w->LastFrameActive != g.FrameCount;
    bool activated = w->LastFrameActive < g.FrameCount - 1;
    if (flags & ImGuiWindowFlags_Popup)
    {
        const ImGuiPopupData& popup = g.OpenPopupStack[g.BeginPopupStack.Size];
        activated |= w->PopupId != popup.PopupId || w != popup.Window;
    }
    const bool was_appearing = w->Appearing;
    if (first)
    {
        update_focus_order(w, flags);
        w->Appearing = activated;
        if (activated)
            window_conds(w, ImGuiCond_Appearing, true);
        w->Flags = flags;
        w->ChildFlags = next.ChildFlags;
        w->BeginOrder = g.WindowsBegun++;
    }
    else
        flags = w->Flags;

    if (next.HasDock)
        DockSetWindow(w, next.DockId, next.DockCond);
    if (first)
    {
        const bool node_was = w->DockNodeIsVisible, tab_was = w->DockTabIsVisible;
        if (!(flags & (AsChild | ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip)))
        {
            DockBeginWindow(w, p_open);
            flags = w->Flags;
            if (w->DockIsActive)
                next.HasConstraint = false;
            if (w->DockTabIsVisible && !tab_was && node_was && !w->Appearing && !was_appearing)     // its tab was clicked
            {
                w->Appearing = true;
                window_conds(w, ImGuiCond_Appearing, true);
            }
        }
        else
            w->DockIsActive = w->DockNodeIsVisible = w->DockTabIsVisible = false;
        w->LastFrameActive = g.FrameCount;
    }

    ImGuiWindow* in_stack = w->DockIsActive && w->DockNode->HostWindow ? w->DockNode->HostWindow : g.CurrentWindowStack.empty() ? NULL : g.CurrentWindowStack.back().Window;
    ImGuiWindow* parent = !first ? w->ParentWindow : flags & (AsChild | ImGuiWindowFlags_Popup) ? in_stack : NULL;
    ImGuiContext::StackItem item;
    item.Window = w;
    item.ParentItem = g.LastItemData;
    item.Reenabled = (flags & ImGuiWindowFlags_Tooltip) && (g.CurrentItemFlags & ImGuiItemFlags_Disabled);      // a tooltip of something disabled is not
    item.DisabledAlpha = style.Alpha;
    g.CurrentWindow = w;
    if (flags & ImGuiWindowFlags_ChildMenu)
        g.BeginMenuDepth++;
    if (first)
    {
        set_links(w, flags, parent);
        w->ParentWindowInBeginStack = in_stack;
    }
    if (flags & ImGuiWindowFlags_Popup)
    {
        ImGuiPopupData& popup = g.OpenPopupStack[g.BeginPopupStack.Size];
        popup.Window = w;
        g.BeginPopupStack.push_back(popup);
        w->PopupId = popup.PopupId;
    }

    bool pos_set = false, size_x_set = false, size_y_set = false;
    take_next_window_data(w, first, &pos_set, &size_x_set, &size_y_set);
    if (w->Appearing)
        window_conds(w, ImGuiCond_Appearing, false);
    if (item.Reenabled)
    {
        style.Alpha = g.DisabledAlphaBackup;
        PushItemFlag(ImGuiItemFlags_Disabled, false);
        g.DisabledStackSize++;
    }
    g.CurrentWindowStack.push_back(item);

    if (first)
    {
        const bool child_tooltip = (flags & AsChild) && (flags & ImGuiWindowFlags_Tooltip), was_measured = w->HiddenFramesCannotSkipItems > 0;
        w->Active = true;
        w->HasCloseButton = p_open != NULL;
        w->ClipRect = ImRect(-FLT_MAX, -FLT_MAX, FLT_MAX, FLT_MAX);
        w->IDStack.resize(1);
        w->DrawList = w->OwnDrawList;
        w->DrawList->_ResetForNewFrame();
        if (flags & ImGuiWindowFlags_DockNodeHost)      // 0: backgrounds, 1: the rest
        {
            w->DrawList->ChannelsSplit(2);
            w->DrawList->ChannelsSetCurrent(1);
        }
        if (!made && strcmp(name, w->Name) != 0)        // the same ###id with another title
        {
            const size_t n = strlen(name) + 1;
            IM_FREE(w->Name);
            w->Name = (char*)IM_ALLOC(n);
            memcpy(w->Name, name, n);
            w->OwnDrawList->_OwnerName = w->Name;
        }

        measure_content(w);
        if (w->HiddenFramesCanSkipItems > 0) w->HiddenFramesCanSkipItems--;
        if (w->HiddenFramesCannotSkipItems > 0) w->HiddenFramesCannotSkipItems--;
        if (made && (!size_x_set || !size_y_set))       // a frame unseen to find its size
            w->HiddenFramesCannotSkipItems = 1;
        if (activated && (flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip)))
        {
            w->HiddenFramesCannotSkipItems = 1;
            if (flags & ImGuiWindowFlags_AlwaysAutoResize)
            {
                if (!size_x_set) w->Size.x = w->SizeFull.x = 0.0f;
                if (!size_y_set) w->Size.y = w->SizeFull.y = 0.0f;
                w->ContentSize = w->ContentSizeIdeal = ImVec2(0, 0);
            }
        }
        SetCurrentWindow(w);

        const bool plain_child = !w->DockIsActive && (flags & AsChild), small_popup = (flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip)) && !(flags & ImGuiWindowFlags_Modal);
        w->WindowBorderSize = plain_child ? style.ChildBorderSize : small_popup ? style.PopupBorderSize : style.WindowBorderSize;
        w->WindowPadding = style.WindowPadding;
        if (plain_child && !(flags & ImGuiWindowFlags_Popup) && !(w->ChildFlags & ImGuiChildFlags_AlwaysUseWindowPadding) && w->WindowBorderSize == 0.0f)
            w->WindowPadding = ImVec2(0.0f, flags & ImGuiWindowFlags_MenuBar ? style.WindowPadding.y : 0.0f);
        w->DC.MenuBarOffset = ImVec2(ImMax(ImMax(w->WindowPadding.x, style.ItemSpacing.x), next.MenuBarOffset.x), next.MenuBarOffset.y);
        const float bar_height = g.FontSize + style.FramePadding.y * 2.0f;
        w->TitleBarHeight = flags & ImGuiWindowFlags_NoTitleBar ? 0.0f : bar_height;
        w->MenuBarHeight = flags & ImGuiWindowFlags_MenuBar ? w->DC.MenuBarOffset.y + bar_height : 0.0f;
        bool now_x = made || (size_x_set && w->ContentSizeExplicit.x != 0.0f), now_y = made || (size_y_set && w->ContentSizeExplicit.y != 0.0f);    // scrollbars by this frame's size

        if (!(flags & (ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse)) && !w->DockIsActive)
        {
            const ImRect title = w->TitleBarRect();
            if (g.HoveredWindow == w && g.HoveredId == 0 && g.HoveredIdPreviousFrame == 0 && g.ActiveId == 0 && IsMouseHoveringRect(title.Min, title.Max) && IsMouseDoubleClicked(0, ImGuiKeyOwner_NoOwner))
                w->WantCollapseToggle = true;
            if (w->WantCollapseToggle)
            {
                w->Collapsed = !w->Collapsed;
                now_y |= !w->Collapsed;
                MarkIniSettingsDirty();
            }
        }
        else
            w->Collapsed = false;
        w->WantCollapseToggle = false;

        const ImVec2 bars_were = w->ScrollbarSizes;
        w->DecoRight = w->DecoBottom = 0.0f;
        w->DecoTop = w->TitleBarHeight + w->MenuBarHeight;
        w->ScrollbarSizes = ImVec2(0, 0);
        const ImVec2 fit = fit_size(w, w->ContentSizeIdeal);
        const bool always = (flags & ImGuiWindowFlags_AlwaysAutoResize) && !w->Collapsed;
        if (always || w->AutoFitFramesX > 0 || w->AutoFitFramesY > 0)
        {
            const bool grows = !always && w->AutoFitOnlyGrows;
            if (!size_x_set && (always || w->AutoFitFramesX > 0))
            {
                w->SizeFull.x = grows ? ImMax(w->SizeFull.x, fit.x) : fit.x;
                now_x = true;
            }
            if (!size_y_set && (always || w->AutoFitFramesY > 0))
            {
                w->SizeFull.y = grows ? ImMax(w->SizeFull.y, fit.y) : fit.y;
                now_y = true;
            }
            if (!always && !w->Collapsed)
                MarkIniSettingsDirty();
        }
        w->SizeFull = constrained(w, w->SizeFull);
        w->Size = w->Collapsed && !(flags & AsChild) ? w->TitleBarRect().GetSize() : w->SizeFull;

        // where
        if (activated)
        {
            w->AutoPosLastDirection = ImGuiDir_None;
            if ((flags & ImGuiWindowFlags_Popup) && !(flags & ImGuiWindowFlags_Modal) && !pos_set)
                w->Pos = g.BeginPopupStack.back().OpenPopupPos;
        }
        if (flags & AsChild)
        {
            parent->DC.ChildWindows.push_back(w);
            if (!(flags & ImGuiWindowFlags_Popup) && !pos_set && !child_tooltip)
                w->Pos = parent->DC.CursorPos;
        }
        if (w->PivotPos.x != FLT_MAX && w->HiddenFramesCannotSkipItems == 0)
            SetWindowPos(w, w->PivotPos - w->Size * w->Pivot);
        else if ((flags & ImGuiWindowFlags_ChildMenu) || ((flags & ImGuiWindowFlags_Popup) && !pos_set && was_measured) || ((flags & ImGuiWindowFlags_Tooltip) && !pos_set && !child_tooltip))
            w->Pos = place_popup(w);
        const ImRect screen = g.MainViewport.GetMainRect(), work = g.MainViewport.GetWorkRect();
        const ImVec2 edge = ImMax(style.DisplayWindowPadding, style.DisplaySafeAreaPadding);
        const ImRect visible(work.Min + edge, work.Max - edge);
        if (!pos_set && !(flags & AsChild) && screen.GetWidth() > 0.0f && screen.GetHeight() > 0.0f)       // a part of it stays on the screen
        {
            ImVec2 size = w->Size;
            if (g.IO.ConfigWindowsMoveFromTitleBarOnly && (w->DockNodeAsHost || !(flags & ImGuiWindowFlags_NoTitleBar)))
                size.y = bar_height;
            w->Pos = ImClamp(w->Pos, visible.Min - size, visible.Max);
        }
        w->Pos = ImTrunc(w->Pos);
        w->WindowRounding = flags & AsChild ? style.ChildRounding : (flags & ImGuiWindowFlags_Popup) && !(flags & ImGuiWindowFlags_Modal) ? style.PopupRounding : style.WindowRounding;

        const bool want_focus = activated && !(flags & ImGuiWindowFlags_NoFocusOnAppearing) && ((flags & ImGuiWindowFlags_Popup) || ((w->DockIsActive || !(flags & AsChild)) && !(flags & ImGuiWindowFlags_Tooltip)));
        const bool borders = w->DockNodeAsHost || !w->DockIsActive;
        const int grips = is_plain_child(flags) ? 0 : g.IO.ConfigWindowsResizeFromEdges ? 2 : 1;
        ImU32 grip_colors[2] = {};
        if (borders && !w->Collapsed)
        {
            const int fitted = resize_by_hand(w, fit, grips, grip_colors, visible);
            now_x |= (fitted & 1) != 0;
            now_y |= (fitted & 2) != 0;
        }

        const ImRect host = is_plain_child(flags) && !child_tooltip ? parent->ClipRect : screen;
        scrollbars_and_rects(w, host, now_x, now_y, made, bars_were);
        w->ItemWidthDefault = ImTrunc(w->Size.x > 0.0f && !(flags & (ImGuiWindowFlags_Tooltip | ImGuiWindowFlags_AlwaysAutoResize)) ? w->Size.x * 0.65f : g.FontSize * 16.0f);
        w->ScrollMax = ImMax(ImVec2(0, 0), w->ContentSize + w->WindowPadding * 2.0f - w->InnerRect.GetSize());
        w->Scroll = CalcNextScroll(w);
        w->ScrollTarget = ImVec2(FLT_MAX, FLT_MAX);
        w->FrozenX = w->FrozenY = 0.0f;

        w->DrawList->PushTextureID(g.Font->ContainerAtlas->TexID);
        PushClipRect(host.Min, host.Max, false);
        if (!w->DockIsActive || w->DockTabIsVisible)
        {
            // a child's frame goes in its parent's list when nothing is under it: fewer lists to change between
            const ImVector<ImGuiWindow*>* others = is_plain_child(flags) && !child_tooltip ? &parent->DC.ChildWindows : NULL;
            ImGuiWindow* before = others && others->Size >= 2 ? (*others)[others->Size - 2] : NULL;
            if (others && w->DrawList->CmdBuffer.back().ElemCount == 0 && parent->DrawList->Shapes.Size > 0 && !(before && before->Rect().Overlaps(w->Rect())))
                w->DrawList = parent->DrawList;
            ImGuiWindow* nav = g.NavWindow;
            draw_frame(w, want_focus || (nav && (w->RootWindowForTitleBarHighlight == nav->RootWindowForTitleBarHighlight || (w->DockNode && w->DockNode == nav->DockNode))), borders, grips, grip_colors);
            w->DrawList = w->OwnDrawList;
        }

        begin_layout(w, activated);
        if (flags & ImGuiWindowFlags_Modal)
            w->ModalDimColor = ColorConvertFloat4ToU32(style.Colors[ImGuiCol_ModalWindowDimBg]);
        if (w->AutoFitFramesX > 0) w->AutoFitFramesX--;
        if (w->AutoFitFramesY > 0) w->AutoFitFramesY--;
        clear_next_window();
        if (want_focus)
        {
            FocusWindow(w, ImGuiFocusRequestFlags_UnlessBelowModal);
            if (w == g.NavWindow)
                nav_begin(w);
        }
        const ImRect title = w->TitleBarRect();
        if (!(flags & ImGuiWindowFlags_NoTitleBar) && !w->DockIsActive)
            RenderWindowTitleBar(w, ImRect(title.Min.x + w->WindowBorderSize, title.Min.y, title.Max.x - w->WindowBorderSize, title.Max.y), name, p_open);
        if (flags & ImGuiWindowFlags_Tooltip)
            g.TooltipPreviousWindow = w;
        if (g.IO.ConfigFlags & ImGuiConfigFlags_DockingEnable)
        {
            if (g.MovingWindow == w && !(w->RootWindowDockTree->Flags & ImGuiWindowFlags_NoDocking))
                DockDragWindow(w);
            if (g.DragDropActive && !(flags & ImGuiWindowFlags_NoDocking) && (!g.MovingWindow || g.MovingWindow->RootWindowDockTree != w) && w == w->RootWindowDockTree && !(w->Flags & ImGuiWindowFlags_DockNodeHost))
                DockDropTarget(w);
        }
        set_last_item_to_title(w);
        if (g.TestEngineHookItems && !(w->Flags & ImGuiWindowFlags_NoTitleBar))
        {
            if (GTestItemAdd) GTestItemAdd(g.LastItemData.ID, g.LastItemData.Rect);
            GTestInfo(g.LastItemData.ID, w->Name);
        }
    }
    else
    {
        SetCurrentWindow(w);
        clear_next_window();
        set_last_item_to_title(w);
    }

    if (!(flags & ImGuiWindowFlags_DockNodeHost))
        PushClipRect(w->InnerClipRect.Min, w->InnerClipRect.Max, true);
    w->WriteAccessed = false;
    w->BeginCount++;
    if (first)
    {
        if (w->DockIsActive && !w->DockTabIsVisible)
        {
            if (w->LastFrameJustFocused == g.FrameCount)
                w->HiddenFramesCannotSkipItems = 1;
            else
                w->HiddenFramesCanSkipItems = 1;
        }
        if ((flags & AsChild) && !(flags & ImGuiWindowFlags_ChildMenu))
        {
            const ImRect& r = w->OuterRectClipped;
            if (r.Min.x >= r.Max.x || r.Min.y >= r.Max.y)       // out of sight
            {
                if (w->AutoFitFramesX > 0 || w->AutoFitFramesY > 0)
                    w->HiddenFramesCannotSkipItems = 1;
                else
                    w->HiddenFramesCanSkipItems = 1;
            }
            if (parent && (parent->Collapsed || parent->HiddenFramesCanSkipItems > 0)) w->HiddenFramesCanSkipItems = 1;
            if (parent && (parent->Collapsed || parent->HiddenFramesCannotSkipItems > 0)) w->HiddenFramesCannotSkipItems = 1;
        }
        if (style.Alpha <= 0.0f)
            w->HiddenFramesCanSkipItems = 1;
        w->Hidden = w->HiddenFramesCanSkipItems > 0 || w->HiddenFramesCannotSkipItems > 0;
        w->SkipItems = (w->Collapsed || w->Hidden) && w->AutoFitFramesX <= 0 && w->AutoFitFramesY <= 0 && w->HiddenFramesCannotSkipItems <= 0;
    }
    return !w->SkipItems;
}

void ImGui::End()
{
    ImGuiContext& g = *GImGui;
    if (g.CurrentWindowStack.Size == 0)
        return;
    ImGuiWindow* w = g.CurrentWindow;
    if (w->DC.CurrentColumns)
        Columns(1);
    if (!(w->Flags & ImGuiWindowFlags_DockNodeHost))
        PopClipRect();
    const ImGuiContext::StackItem item = g.CurrentWindowStack.back();
    if (item.Reenabled)
    {
        g.DisabledStackSize--;
        PopItemFlag();
        g.Style.Alpha = item.DisabledAlpha;
    }
    if (w->DockNode && w->DockTabIsVisible)
        if (ImGuiWindow* host = w->DockNode->HostWindow)        // the host fits its size to it
            host->DC.CursorMaxPos = w->DC.CursorMaxPos + w->WindowPadding - host->WindowPadding;
    g.LastItemData = item.ParentItem;
    if (w->Flags & ImGuiWindowFlags_ChildMenu)
        g.BeginMenuDepth--;
    if (w->Flags & ImGuiWindowFlags_Popup)
        g.BeginPopupStack.pop_back();
    g.CurrentWindowStack.pop_back();
    SetCurrentWindow(g.CurrentWindowStack.Size ? g.CurrentWindowStack.back().Window : NULL);
}

bool ImGui::BeginChildEx(const char* name, ImGuiID id, const ImVec2& size_arg, ImGuiChildFlags child, ImGuiWindowFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* parent = g.CurrentWindow;
    if (child & ImGuiChildFlags_AutoResizeX) child &= ~ImGuiChildFlags_ResizeX;
    if (child & ImGuiChildFlags_AutoResizeY) child &= ~ImGuiChildFlags_ResizeY;
    flags |= AsChild | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoDocking | (parent->Flags & ImGuiWindowFlags_NoMove);
    if (child & (ImGuiChildFlags_AutoResizeX | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysAutoResize))
        flags |= ImGuiWindowFlags_AlwaysAutoResize;
    if (!(child & (ImGuiChildFlags_ResizeX | ImGuiChildFlags_ResizeY)))
        flags |= ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;
    const bool as_frame = (child & ImGuiChildFlags_FrameStyle) != 0;
    if (as_frame)       // looks like a text field
    {
        PushStyleColor(ImGuiCol_ChildBg, g.Style.Colors[ImGuiCol_FrameBg]);
        PushStyleVar(ImGuiStyleVar_ChildRounding, g.Style.FrameRounding);
        PushStyleVar(ImGuiStyleVar_ChildBorderSize, g.Style.FrameBorderSize);
        PushStyleVar(ImGuiStyleVar_WindowPadding, g.Style.FramePadding);
        child |= ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding;
        flags |= ImGuiWindowFlags_NoMove;
    }
    const ImVec2 room = GetContentRegionAvail();
    ImVec2 size = CalcItemSize(size_arg, child & ImGuiChildFlags_AutoResizeX ? 0.0f : room.x, child & ImGuiChildFlags_AutoResizeY ? 0.0f : room.y);
    auto& next = g.NextWindowData;
    if (next.HasSize && (next.SizeCond & ImGuiCond_Always))
    {
        if (next.Size.x > 0.0f) { size.x = next.Size.x; child &= ~ImGuiChildFlags_ResizeX; }
        if (next.Size.y > 0.0f) { size.y = next.Size.y; child &= ~ImGuiChildFlags_ResizeY; }
    }
    SetNextWindowSize(size);
    next.ChildFlags |= child;

    const float border = g.Style.ChildBorderSize;
    if (!(child & ImGuiChildFlags_Borders))
        g.Style.ChildBorderSize = 0.0f;
    ImVector<char> full;
    if (name)
        AppendF(&full, "%s/%s_%08X", parent->Name, name, id);
    else
        AppendF(&full, "%s/%08X", parent->Name, id);
    const bool open = Begin(full.Data, NULL, flags);
    g.Style.ChildBorderSize = border;
    if (as_frame)
    {
        PopStyleVar(3);
        PopStyleColor();
    }
    ImGuiWindow* w = g.CurrentWindow;
    w->ChildId = id;
    if (w->BeginCount == 1)
        parent->DC.CursorPos = w->Pos;
    return open;
}
bool ImGui::BeginChild(const char* id, const ImVec2& size, ImGuiChildFlags child, ImGuiWindowFlags flags) { return BeginChildEx(id, GetCurrentWindow()->GetID(id), size, child, flags); }
bool ImGui::BeginChild(ImGuiID id, const ImVec2& size, ImGuiChildFlags child, ImGuiWindowFlags flags) { return BeginChildEx(NULL, id, size, child, flags); }
void ImGui::EndChild()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = g.CurrentWindow;
    const ImVec2 size = w->Size;
    End();
    if (w->BeginCount != 1)
        return;
    ImGuiWindow* parent = g.CurrentWindow;
    const ImRect bb(parent->DC.CursorPos, parent->DC.CursorPos + size);
    ItemSize(size);
    ItemAdd(bb, w->ChildId, NULL, ImGuiItemFlags_NoNav);
    if (g.HoveredWindow == w)
        g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_HoveredWindow;
}

//------------------------------------------------------- asked about the current window

bool        ImGui::IsWindowAppearing() { return GImGui->CurrentWindow->Appearing; }
ImDrawList* ImGui::GetWindowDrawList() { return GetCurrentWindow()->DrawList; }
ImVec2      ImGui::GetWindowPos() { return GImGui->CurrentWindow->Pos; }
ImVec2      ImGui::GetWindowSize() { return GImGui->CurrentWindow->Size; }
float       ImGui::GetWindowWidth() { return GImGui->CurrentWindow->Size.x; }
float       ImGui::GetWindowHeight() { return GImGui->CurrentWindow->Size.y; }
ImGuiStorage* ImGui::GetStateStorage() { return GImGui->CurrentWindow->DC.StateStorage; }
void        ImGui::SetWindowFontScale(float scale)
{
    ImGuiWindow* w = GetCurrentWindow();
    w->FontWindowScale = scale;
    SetCurrentWindow(w);
}

bool ImGui::IsWindowFocused(ImGuiFocusedFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow *nav = g.NavWindow, *w = g.CurrentWindow;
    if (!nav || (flags & ImGuiFocusedFlags_AnyWindow))
        return nav != NULL;
    const bool popups = !(flags & ImGuiFocusedFlags_NoPopupHierarchy), docks = (flags & ImGuiFocusedFlags_DockHierarchy) != 0;
    if (flags & ImGuiFocusedFlags_RootWindow)
        w = root_for(w, popups, docks);
    return flags & ImGuiFocusedFlags_ChildWindows ? IsWindowChildOf(nav, w, popups, docks) : nav == w;
}

bool ImGui::IsWindowContentHoverable(ImGuiWindow* w, ImGuiHoveredFlags flags)
{
    ImGuiWindow* nav = GImGui->NavWindow ? GImGui->NavWindow->RootWindowDockTree : NULL;       // an open popup or dialog blocks what is under it
    if (!nav || !nav->WasActive || nav == w->RootWindowDockTree)
        return true;
    if ((nav->Flags & ImGuiWindowFlags_Modal) || ((nav->Flags & ImGuiWindowFlags_Popup) && !(flags & ImGuiHoveredFlags_AllowWhenBlockedByPopup)))
        return IsWindowWithinBeginStackOf(w->RootWindow, nav);
    return true;
}

bool ImGui::IsWindowHovered(ImGuiHoveredFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow *hovered = g.HoveredWindow, *w = g.CurrentWindow;
    if (!hovered)
        return false;
    if (!(flags & ImGuiHoveredFlags_AnyWindow))
    {
        const bool popups = !(flags & ImGuiHoveredFlags_NoPopupHierarchy), docks = (flags & ImGuiHoveredFlags_DockHierarchy) != 0;
        if (flags & ImGuiHoveredFlags_RootWindow)
            w = root_for(w, popups, docks);
        if (!(flags & ImGuiHoveredFlags_ChildWindows ? IsWindowChildOf(hovered, w, popups, docks) : hovered == w))
            return false;
    }
    if (!IsWindowContentHoverable(hovered, flags))
        return false;
    if (!(flags & ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) && g.ActiveId != 0 && !g.ActiveIdAllowOverlap && g.ActiveId != hovered->MoveId)
        return false;
    if (flags & ImGuiHoveredFlags_ForTooltip)
        flags |= g.Style.HoverFlagsForTooltipMouse;
    return !(flags & ImGuiHoveredFlags_Stationary) || g.HoverWindowUnlockedStationaryId == hovered->ID;
}

//------------------------------------------------------- scrolling

ImVec2 ImGui::CalcNextScroll(ImGuiWindow* w)
{
    ImVec2 scroll = w->Scroll;
    const ImVec2 deco(w->FrozenX + w->DecoRight, w->DecoTop + w->FrozenY + w->DecoBottom);
    for (int a = 0; a < 2; a++)
    {
        if (w->ScrollTarget[a] < FLT_MAX)
        {
            const float center = w->ScrollTargetCenterRatio[a], view = w->SizeFull[a] - deco[a], snap = w->ScrollTargetSnap[a];
            float target = w->ScrollTarget[a];
            if (snap > 0.0f)        // near an end it goes all the way
            {
                if (target <= snap)
                    target = ImLerp(0.0f, target, center);
                else if (target >= w->ScrollMax[a] + view - snap)
                    target = ImLerp(target, w->ScrollMax[a] + view, center);
            }
            scroll[a] = target - center * view;
        }
        scroll[a] = IM_ROUND(ImMax(scroll[a], 0.0f));
        if (!w->Collapsed && !w->SkipItems)
            scroll[a] = ImMin(scroll[a], w->ScrollMax[a]);
    }
    return scroll;
}
static void scroll_target(ImGuiWindow* w, int a, float target, float center, float snap = 0.0f) { w->ScrollTarget[a] = target; w->ScrollTargetCenterRatio[a] = center; w->ScrollTargetSnap[a] = snap; }
void  ImGui::SetScrollX(ImGuiWindow* w, float x) { scroll_target(w, 0, x, 0.0f); }
void  ImGui::SetScrollY(ImGuiWindow* w, float y) { scroll_target(w, 1, y, 0.0f); }
void  ImGui::SetScrollX(float x) { SetScrollX(GImGui->CurrentWindow, x); }
void  ImGui::SetScrollY(float y) { SetScrollY(GImGui->CurrentWindow, y); }
float ImGui::GetScrollX() { return GImGui->CurrentWindow->Scroll.x; }
float ImGui::GetScrollY() { return GImGui->CurrentWindow->Scroll.y; }
float ImGui::GetScrollMaxY() { return GImGui->CurrentWindow->ScrollMax.y; }
void  ImGui::SetScrollFromPosX(ImGuiWindow* w, float x, float center) { scroll_target(w, 0, IM_TRUNC(x - w->FrozenX + w->Scroll.x), center); }
void  ImGui::SetScrollFromPosY(ImGuiWindow* w, float y, float center) { scroll_target(w, 1, IM_TRUNC(y - w->DecoTop - w->FrozenY + w->Scroll.y), center); }
void  ImGui::SetScrollHereY(float center)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = g.CurrentWindow;
    const float space = ImMax(w->WindowPadding.y, g.Style.ItemSpacing.y), y = w->DC.CursorPosPrevLine.y;
    SetScrollFromPosY(w, ImLerp(y - space, y + w->DC.PrevLineSize.y + space, center) - w->Pos.y, center);
    w->ScrollTargetSnap.y = ImMax(0.0f, w->WindowPadding.y - space);
}

static ImVec2 scroll_to(ImGuiWindow* w, const ImRect& item, ImGuiScrollFlags flags)
{
    const ImGuiStyle& style = GImGui->Style;
    ImRect view(w->InnerRect.Min - ImVec2(1, 1), w->InnerRect.Max + ImVec2(1, 1));
    view.Min.x = ImMin(view.Min.x + w->FrozenX, view.Max.x);
    view.Min.y = ImMin(view.Min.y + w->FrozenY, view.Max.y);
    const ImGuiScrollFlags given = flags;
    if (!(flags & ImGuiScrollFlags_MaskX_) && w->ScrollbarX)
        flags |= ImGuiScrollFlags_KeepVisibleEdgeX;
    if (!(flags & ImGuiScrollFlags_MaskY_))
        flags |= w->Appearing ? ImGuiScrollFlags_AlwaysCenterY : ImGuiScrollFlags_KeepVisibleEdgeY;
    const bool fits = (w->Flags & ImGuiWindowFlags_AlwaysAutoResize) != 0;
    for (int a = 0; a < 2; a++)
    {
        auto to = [&](float at, float center) { a == 0 ? ImGui::SetScrollFromPosX(w, at - w->Pos.x, center) : ImGui::SetScrollFromPosY(w, at - w->Pos.y, center); };
        const int edge = a == 0 ? ImGuiScrollFlags_KeepVisibleEdgeX : ImGuiScrollFlags_KeepVisibleEdgeY, middle = a == 0 ? ImGuiScrollFlags_KeepVisibleCenterX : ImGuiScrollFlags_KeepVisibleCenterY, always = a == 0 ? ImGuiScrollFlags_AlwaysCenterX : ImGuiScrollFlags_AlwaysCenterY;
        const bool seen = item.Min[a] >= view.Min[a] && item.Max[a] <= view.Max[a];
        const bool has_room = item.Max[a] - item.Min[a] + style.ItemSpacing[a] * 2.0f <= view.Max[a] - view.Min[a] || (a == 0 ? w->AutoFitFramesX : w->AutoFitFramesY) > 0 || fits;
        if ((flags & edge) && !seen)
        {
            if (item.Min[a] < view.Min[a] || !has_room)
                to(item.Min[a] - style.ItemSpacing[a], 0.0f);
            else if (item.Max[a] >= view.Max[a])
                to(item.Max[a] + style.ItemSpacing[a], 1.0f);
        }
        else if (((flags & middle) && !seen) || (flags & always))
        {
            if (has_room)
                to(ImTrunc((item.Min[a] + item.Max[a]) * 0.5f), 0.5f);
            else
                to(item.Min[a], 0.0f);
        }
    }
    ImVec2 by = ImGui::CalcNextScroll(w) - w->Scroll;
    if (!(flags & ImGuiScrollFlags_NoScrollParent) && (w->Flags & AsChild))
        by += scroll_to(w->ParentWindow, ImRect(item.Min - by, item.Max - by), given);
    return by;
}
void ImGui::ScrollToRect(ImGuiWindow* w, const ImRect& rect, ImGuiScrollFlags flags) { scroll_to(w, rect, flags); }

static void lock_wheel(ImGuiWindow* w, float amount)       // stays with the window it began in for a moment
{
    ImGuiContext& g = *GImGui;
    const float most = 0.70f;
    g.WheelingWindowReleaseTimer = w ? ImMin(g.WheelingWindowReleaseTimer + ImAbs(amount) * most, most) : 0.0f;
    if (g.WheelingWindow != w)
    {
        g.WheelingWindow = w;
        g.WheelingWindowRefMousePos = g.IO.MousePos;
    }
}
static void update_wheel()
{
    ImGuiContext& g = *GImGui;
    ImGuiIO& io = g.IO;
    if (g.WheelingWindow)
    {
        g.WheelingWindowReleaseTimer -= io.DeltaTime;
        const bool moved = ImGui::IsMousePosValid() && ImLengthSqr(io.MousePos - g.WheelingWindowRefMousePos) > io.MouseDragThreshold * io.MouseDragThreshold;
        if (moved || g.WheelingWindowReleaseTimer <= 0.0f)
            lock_wheel(NULL, 0.0f);
    }
    auto free_axis = [&](ImGuiKey key) { return g.KeyOwner[key - ImGuiKey_NamedKey_BEGIN] == ImGuiKeyOwner_NoOwner; };
    ImVec2 wheel(free_axis(ImGuiKey_MouseWheelX) ? io.MouseWheelH : 0.0f, free_axis(ImGuiKey_MouseWheelY) ? io.MouseWheel : 0.0f);
    ImGuiWindow* over = g.WheelingWindow ? g.WheelingWindow : g.HoveredWindow;
    if (!over || over->Collapsed || io.KeyCtrl)
        return;
    if (io.KeyShift && !io.ConfigMacOSXBehaviors)
        wheel = ImVec2(wheel.y, 0.0f);
    const int a = ImAbs(wheel.x) > ImAbs(wheel.y) ? 0 : 1;      // one way at a time
    if (wheel[a] == 0.0f)
        return;
    ImGuiWindow* w = over;
    if (!g.WheelingWindow)      // the first one around it that scrolls
        while ((w->Flags & AsChild) && !(w->ScrollMax[a] != 0.0f && !((w->Flags & ImGuiWindowFlags_NoScrollWithMouse) && !(w->Flags & ImGuiWindowFlags_NoMouseInputs))))
            w = w->ParentWindow;
    if ((w->Flags & (ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoMouseInputs)) || w->ScrollMax[a] == 0.0f)
        return;
    lock_wheel(w, wheel[a]);
    const float step = ImTrunc(ImMin((a == 0 ? 2 : 5) * w->CalcFontSize(), (w->InnerRect.Max[a] - w->InnerRect.Min[a]) * 0.67f));
    scroll_target(w, a, w->Scroll[a] - wheel[a] * step, 0.0f);
}

//------------------------------------------------------- the mouse on windows

static void find_hovered()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow *hovered = NULL, *under = NULL;
    if (g.MovingWindow && !(g.MovingWindow->Flags & ImGuiWindowFlags_NoMouseInputs))
        hovered = g.MovingWindow;
    const ImVec2 pad = g.Style.TouchExtraPadding, edge = g.IO.ConfigWindowsResizeFromEdges ? ImMax(pad, ImVec2(WindowsHoverPadding, WindowsHoverPadding)) : pad;
    for (int i = g.Windows.Size - 1; i >= 0 && !(hovered && under); i--)
    {
        ImGuiWindow* w = g.Windows[i];
        if (!w->WasActive || w->Hidden || (w->Flags & ImGuiWindowFlags_NoMouseInputs))
            continue;
        const ImVec2 p = w->Flags & (ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize) ? pad : edge;
        const ImRect& r = w->OuterRectClipped;
        if (!ImRect(r.Min - p, r.Max + p).Contains(g.IO.MousePos))
            continue;
        if (ImGui::DockWindowHole(w, g.IO.MousePos))
            continue;
        if (!hovered)
            hovered = w;
        if (!g.MovingWindow || w->RootWindowDockTree != g.MovingWindow->RootWindowDockTree)
            under = w;
    }
    g.HoveredWindow = hovered;
    g.HoveredWindowUnderMovingWindow = under;
}

static void update_hovered_window()
{
    ImGuiContext& g = *GImGui;
    ImGuiIO& io = g.IO;
    find_hovered();
    ImGuiWindow* modal = ImGui::GetTopMostPopupModal();
    bool clear = (io.ConfigFlags & ImGuiConfigFlags_NoMouse) || (modal && g.HoveredWindow && !ImGui::IsWindowWithinBeginStackOf(g.HoveredWindow->RootWindow, modal));
    const bool popup = g.OpenPopupStack.Size > 0;
    // a press that began outside the gui stays outside until it ends
    int earliest = -1;
    bool down = false;
    for (int i = 0; i < 5; i++)
    {
        if (io.MouseClicked[i])
        {
            io.MouseDownOwned[i] = g.HoveredWindow != NULL || popup;
            io.MouseDownOwnedUnlessPopupClose[i] = g.HoveredWindow != NULL || modal != NULL;
        }
        down |= io.MouseDown[i];
        if ((io.MouseDown[i] || io.MouseReleased[i]) && (earliest == -1 || io.MouseClickedTime[i] < io.MouseClickedTime[earliest]))
            earliest = i;
    }
    const bool ours = earliest == -1 || io.MouseDownOwned[earliest];
    clear |= !ours && !(g.DragDropActive && (g.DragDropSourceFlags & ImGuiDragDropFlags_SourceExtern));
    if (clear)
        g.HoveredWindow = g.HoveredWindowUnderMovingWindow = NULL;
    io.WantCaptureMouse = g.WantCaptureMouseNextFrame != -1 ? g.WantCaptureMouseNextFrame != 0 : (ours && (g.HoveredWindow != NULL || down)) || popup;
    io.WantCaptureKeyboard = !(io.ConfigFlags & ImGuiConfigFlags_NoKeyboard) && (g.ActiveId != 0 || modal || (io.NavActive && (io.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard)));
    if (g.WantCaptureKeyboardNextFrame != -1)
        io.WantCaptureKeyboard = g.WantCaptureKeyboardNextFrame != 0;
    io.WantTextInput = g.WantTextInputNextFrame == 1;
}

void ImGui::StartMouseMovingWindow(ImGuiWindow* w)
{
    ImGuiContext& g = *GImGui;
    FocusWindow(w);
    SetActiveID(w->MoveId, w);
    g.NavCursorVisible = false;
    g.ActiveIdClickOffset = g.IO.MouseClickedPos[0] - w->RootWindowDockTree->Pos;
    g.ActiveIdNoClearOnFocusLoss = g.ActiveIdUsesArrows = true;
    ImGuiWindow* shown = w->DockNodeAsHost ? w->DockNodeAsHost->VisibleWindow : NULL;
    if (!((w->Flags | w->RootWindowDockTree->Flags | (shown ? shown->Flags : 0)) & ImGuiWindowFlags_NoMove))
        g.MovingWindow = w;
}

static void move_window()
{
    ImGuiContext& g = *GImGui;
    if (g.MovingWindow)
    {
        ImGui::KeepAliveID(g.ActiveId);
        ImGuiWindow* w = g.MovingWindow->RootWindowDockTree;
        if (g.IO.MouseDown[0] && ImGui::IsMousePosValid() && (w->WasActive || w->Active))
        {
            ImGui::SetWindowPos(w, g.IO.MousePos - g.ActiveIdClickOffset, ImGuiCond_Always);
            ImGui::FocusWindow(g.MovingWindow);
        }
        else
        {
            g.MovingWindow = NULL;
            ImGui::ClearActiveID();
        }
    }
    else if (g.ActiveIdWindow && g.ActiveIdWindow->MoveId == g.ActiveId)       // held, but it cannot move
    {
        ImGui::KeepAliveID(g.ActiveId);
        if (!g.IO.MouseDown[0])
            ImGui::ClearActiveID();
    }
}

void ImGui::WindowsNewFrame()
{
    ImGuiContext& g = *GImGui;
    DockUndockRequested();
    update_hovered_window();
    move_window();
    g.DimBgRatio = GetTopMostPopupModal() ? ImMin(g.DimBgRatio + g.IO.DeltaTime * 6.0f, 1.0f) : ImMax(g.DimBgRatio - g.IO.DeltaTime * 10.0f, 0.0f);
    update_wheel();
    if (g.NavWindow && !g.NavWindow->WasActive)
        FocusTopMostWindowUnderOne(NULL, NULL);
}

// a click that nothing took: on a window's empty part it moves the window
static void click_nothing()
{
    ImGuiContext& g = *GImGui;
    if (g.ActiveId != 0 || (g.HoveredId != 0 && !g.HoveredIdIsDisabled) || (g.NavWindow && g.NavWindow->Appearing))
        return;
    if (g.IO.MouseClicked[0])
    {
        ImGuiWindow* root = g.HoveredWindow ? g.HoveredWindow->RootWindow : NULL;
        const bool closed = root && (root->Flags & ImGuiWindowFlags_Popup) && !ImGui::IsPopupOpen(root->PopupId, ImGuiPopupFlags_AnyPopupLevel);
        if (root && !closed)
        {
            ImGui::StartMouseMovingWindow(g.HoveredWindow);
            const bool on_title = root->TitleBarRect().Contains(g.IO.MouseClickedPos[0]);
            if (g.HoveredIdIsDisabled || (g.IO.ConfigWindowsMoveFromTitleBarOnly && (!(root->Flags & ImGuiWindowFlags_NoTitleBar) || root->DockIsActive) && !on_title))
                g.MovingWindow = NULL;
        }
        else if (!root && g.NavWindow)
            ImGui::FocusWindow(NULL, ImGuiFocusRequestFlags_UnlessBelowModal);
    }
    if (g.IO.MouseClicked[1] && g.HoveredId == 0)
    {
        ImGuiWindow* modal = ImGui::GetTopMostPopupModal();
        const bool above = g.HoveredWindow && (!modal || ImGui::IsWindowAbove(g.HoveredWindow, modal));
        ImGui::ClosePopupsOverWindow(above ? g.HoveredWindow : modal, true);
    }
}

static void add_sorted(ImVector<ImGuiWindow*>* out, ImGuiWindow* w)
{
    out->push_back(w);
    if (!w->Active)
        return;
    ImVector<ImGuiWindow*>& c = w->DC.ChildWindows;
    auto weight = [](ImGuiWindow* c) { return (c->Flags & ImGuiWindowFlags_Popup ? 2 : 0) + (c->Flags & ImGuiWindowFlags_Tooltip ? 1 : 0); };
    for (int i = 1; i < c.Size; i++)        // popups over the others, else in the order they came
        for (int k = i; k > 0 && weight(c[k - 1]) > weight(c[k]); k--)
            ImSwap(c[k - 1], c[k]);
    for (ImGuiWindow* child : c)
        if (child->Active)
            add_sorted(out, child);
}
void ImGui::WindowsEndFrame()
{
    ImGuiContext& g = *GImGui;
    click_nothing();
    static ImVector<ImGuiWindow*> sorted;
    sorted.resize(0);
    sorted.reserve(g.Windows.Size);
    for (ImGuiWindow* w : g.Windows)
        if (!(w->Active && (w->Flags & AsChild)))
            add_sorted(&sorted, w);
    if (sorted.Size == g.Windows.Size)
        g.Windows.swap(sorted);
}

//------------------------------------------------------- drawing them

static void add_window(ImGuiWindow* w)
{
    ImGuiContext& g = *GImGui;
    if (w->DrawList->_Splitter._Count > 1)
        w->DrawList->ChannelsMerge();
    ImGui::AddDrawListToDrawDataEx(&g.DrawData, &g.DrawData.CmdLists, w->DrawList);
    for (ImGuiWindow* child : w->DC.ChildWindows)
        if (is_shown(child))
            add_window(child);
}

// popups, and windows that ask for it (FadeInWindow), come in over 0.12 s. Done on what they drew: whatever is in them
static void fade_in()
{
    ImGuiContext& g = *GImGui;
    static const ImGuiID from_id = ImHashStr("##fade_from"), shown_id = ImHashStr("##fade_in");
    for (ImGuiWindow* w : g.Windows)
    {
        if (!w->Active)
            continue;
        const int from = w->StateStorage.GetInt(from_id, 0);
        if (from == 0 && !(GPopupFade && (w->Flags & ImGuiWindowFlags_Popup)))
            continue;
        float* shown = w->StateStorage.GetFloatRef(shown_id, 0.0f);
        if (w->Appearing)
            *shown = 0.0f;
        if (w->Hidden || *shown >= 1.0f)
            continue;
        const float speed = ImGui::GetAnimationSpeed();
        *shown = speed <= 0.0f ? 1.0f : ImMin(*shown + ImMin(g.IO.DeltaTime, 0.05f) * speed / 0.12f, 1.0f);
        const float alpha = 1.0f - (1.0f - *shown) * (1.0f - *shown);
        for (ImGuiWindow* c : g.Windows)
            if (is_shown(c) && c->RootWindow == w)
                c->DrawList->FadeShapes(c == w && from > 0 ? from - 1 : 0, alpha);
    }
}

// behind a dialog. A layer of its own in the first window over it
static void dim_behind(ImGuiWindow* modal)
{
    ImGuiContext& g = *GImGui;
    const ImU32 col = ImGui::GetColorU32(modal->ModalDimColor, g.DimBgRatio);
    if (!(col & IM_COL32_A_MASK))
        return;
    ImGuiWindow* lowest = modal;
    for (int i = g.Windows.find_index(modal); i >= 0; i--)
    {
        ImGuiWindow* w = g.Windows[i];
        if (w->Flags & AsChild)
            continue;
        if (!ImGui::IsWindowWithinBeginStackOf(w, modal))
            break;
        if (is_shown(w) && !(w->Flags & ImGuiWindowFlags_Tooltip))
            lowest = w;
    }
    const ImRect screen = g.MainViewport.GetMainRect();
    ImDrawList* list = lowest->RootWindowDockTree->DrawList;
    list->ChannelsMerge();
    if (list->CmdBuffer.Size == 0)
        list->AddDrawCmd();
    list->PushClipRect(screen.Min - ImVec2(1, 1), screen.Max + ImVec2(1, 1), false);
    list->AddRectFilled(screen.Min, screen.Max, col);
    const ImDrawCmd cmd = list->CmdBuffer.back();
    list->CmdBuffer.pop_back();
    list->CmdBuffer.push_front(cmd);
    list->AddDrawCmd();
    list->PopClipRect();
}

void ImGui::WindowsRender()
{
    ImGuiContext& g = *GImGui;
    fade_in();
    ImGuiWindow* modal = NULL;
    for (int i = g.OpenPopupStack.Size - 1; i >= 0 && !modal; i--)
        if (ImGuiWindow* w = g.OpenPopupStack[i].Window)
            if ((w->Flags & ImGuiWindowFlags_Modal) && is_shown(w))
                modal = w;
    if (modal && g.DimBgRatio > 0.0f)
        dim_behind(modal);
    for (int layer = 0; layer < 2; layer++)     // tooltips over all others
        for (ImGuiWindow* w : g.Windows)
            if (is_shown(w) && !(w->Flags & AsChild) && ((w->Flags & ImGuiWindowFlags_Tooltip) != 0) == (layer == 1))
                add_window(w);
}

//------------------------------------------------------- popups

static ImVec2 popup_ref_pos()       // at the mouse, or at the item the keyboard is on
{
    ImGuiContext& g = *GImGui;
    if (!g.NavCursorVisible || !g.NavDisableMouseHover || !g.NavWindow || g.NavId == 0)
    {
        const ImVec2 p = ImGui::IsMousePosValid(&g.IO.MousePos) ? g.IO.MousePos : g.MouseLastValidPos;
        return ImVec2(p.x + 1.0f, p.y);
    }
    ImRect r = g.NavRect;
    r.Translate(g.NavWindow->Pos - g.NavWindow->Scroll);
    const ImVec2 pad = g.Style.FramePadding, p(r.Min.x + ImMin(pad.x * 4, r.GetWidth()), r.Max.y - ImMin(pad.y, r.GetHeight()));
    return ImTrunc(ImClamp(p, g.MainViewport.Pos, g.MainViewport.Pos + g.MainViewport.Size));
}

ImRect ImGui::GetPopupAllowedExtentRect(ImGuiWindow*)
{
    ImGuiContext& g = *GImGui;
    ImRect r = g.MainViewport.GetMainRect();
    const ImVec2 pad = g.Style.DisplaySafeAreaPadding;
    r.Expand(ImVec2(r.GetWidth() > pad.x * 2 ? -pad.x : 0.0f, r.GetHeight() > pad.y * 2 ? -pad.y : 0.0f));
    return r;
}

// next to 'avoid', on the first side with room: the last one, then in the policy's order
ImVec2 ImGui::FindBestWindowPosForPopupEx(const ImVec2& ref, const ImVec2& size, ImGuiDir* last, const ImRect& outer, const ImRect& avoid, ImGuiPopupPositionPolicy policy)
{
    const bool combo = policy == ImGuiPopupPositionPolicy_ComboBox;
    static const ImGuiDir orders[2][4] = { { ImGuiDir_Right, ImGuiDir_Down, ImGuiDir_Up, ImGuiDir_Left }, { ImGuiDir_Down, ImGuiDir_Right, ImGuiDir_Left, ImGuiDir_Up } };
    const ImVec2 near_ref = ImClamp(ref, outer.Min, outer.Max - size);
    for (int n = *last != ImGuiDir_None ? -1 : 0; n < 4; n++)
    {
        const ImGuiDir dir = n == -1 ? *last : orders[combo][n];
        if (n != -1 && dir == *last)
            continue;
        ImVec2 pos;
        if (combo)      // under or over it, by its left or right side
        {
            pos.x = dir == ImGuiDir_Down || dir == ImGuiDir_Right ? avoid.Min.x : avoid.Max.x - size.x;
            pos.y = dir == ImGuiDir_Down || dir == ImGuiDir_Left ? avoid.Max.y : avoid.Min.y - size.y;
            if (!outer.Contains(ImRect(pos, pos + size)))
                continue;
        }
        else
        {
            const float w = (dir == ImGuiDir_Left ? avoid.Min.x : outer.Max.x) - (dir == ImGuiDir_Right ? avoid.Max.x : outer.Min.x);
            const float h = (dir == ImGuiDir_Up ? avoid.Min.y : outer.Max.y) - (dir == ImGuiDir_Down ? avoid.Max.y : outer.Min.y);
            const bool aside = dir == ImGuiDir_Left || dir == ImGuiDir_Right;
            if (aside ? w < size.x : h < size.y)
                continue;
            pos.x = ImMax(dir == ImGuiDir_Left ? avoid.Min.x - size.x : dir == ImGuiDir_Right ? avoid.Max.x : near_ref.x, outer.Min.x);
            pos.y = ImMax(dir == ImGuiDir_Up ? avoid.Min.y - size.y : dir == ImGuiDir_Down ? avoid.Max.y : near_ref.y, outer.Min.y);
        }
        *last = dir;
        return pos;
    }
    *last = ImGuiDir_None;
    if (policy == ImGuiPopupPositionPolicy_Tooltip)
        return ref + ImVec2(2, 2);
    return ImMax(ImMin(ref + size, outer.Max) - size, outer.Min);
}

bool ImGui::IsPopupOpen(ImGuiID id, ImGuiPopupFlags flags)
{
    ImGuiContext& g = *GImGui;
    const int level = g.BeginPopupStack.Size;
    if (flags & ImGuiPopupFlags_AnyPopupId)
        return g.OpenPopupStack.Size > (flags & ImGuiPopupFlags_AnyPopupLevel ? 0 : level);
    if (!(flags & ImGuiPopupFlags_AnyPopupLevel))
        return g.OpenPopupStack.Size > level && g.OpenPopupStack[level].PopupId == id;
    for (ImGuiPopupData& popup : g.OpenPopupStack)
        if (popup.PopupId == id)
            return true;
    return false;
}
bool ImGui::IsPopupOpen(const char* id, ImGuiPopupFlags flags) { return IsPopupOpen(flags & ImGuiPopupFlags_AnyPopupId ? 0 : GImGui->CurrentWindow->GetID(id), flags); }
void ImGui::OpenPopup(const char* id, ImGuiPopupFlags flags) { OpenPopupEx(GImGui->CurrentWindow->GetID(id), flags); }
void ImGui::OpenPopup(ImGuiID id, ImGuiPopupFlags flags) { OpenPopupEx(id, flags); }

void ImGui::OpenPopupEx(ImGuiID id, ImGuiPopupFlags flags)
{
    ImGuiContext& g = *GImGui;
    const int level = g.BeginPopupStack.Size;
    if ((flags & ImGuiPopupFlags_NoOpenOverExistingPopup) && IsPopupOpen((ImGuiID)0, ImGuiPopupFlags_AnyPopupId))
        return;
    ImGuiPopupData popup;
    popup.PopupId = id;
    popup.RestoreNavWindow = g.NavWindow;
    popup.OpenFrameCount = g.FrameCount;
    popup.OpenParentId = g.CurrentWindow->IDStack.back();
    popup.OpenPopupPos = popup_ref_pos();
    popup.OpenMousePos = IsMousePosValid(&g.IO.MousePos) ? g.IO.MousePos : popup.OpenPopupPos;
    if (g.OpenPopupStack.Size > level)
    {
        ImGuiPopupData& open = g.OpenPopupStack[level];
        if (open.PopupId == id && (open.OpenFrameCount == g.FrameCount - 1 || (flags & ImGuiPopupFlags_NoReopen)))      // told each frame
        {
            open.OpenFrameCount = g.FrameCount;
            return;
        }
        ClosePopupToLevel(level, true);
    }
    g.OpenPopupStack.push_back(popup);
}
void ImGui::ClosePopupToLevel(int remaining, bool restore_focus)
{
    ImGuiContext& g = *GImGui;
    const ImGuiPopupData popup = g.OpenPopupStack[remaining];
    g.OpenPopupStack.resize(remaining);
    if (!restore_focus || !popup.Window)
        return;
    ImGuiWindow* to = popup.Window->Flags & ImGuiWindowFlags_ChildMenu ? popup.Window->ParentWindow : popup.RestoreNavWindow;
    if (to && !to->WasActive)
        FocusTopMostWindowUnderOne(popup.Window, NULL);
    else
        FocusWindow(to, ImGuiFocusRequestFlags_RestoreFocusedChild);
}
void ImGui::ClosePopupsOverWindow(ImGuiWindow* w, bool restore_focus)
{
    ImGuiContext& g = *GImGui;
    int keep = 0;
    for (; w && keep < g.OpenPopupStack.Size; keep++)
    {
        if (!g.OpenPopupStack[keep].Window)
            continue;
        bool in = false;        // in this popup or in one it opened
        for (int i = keep; i < g.OpenPopupStack.Size && !in; i++)
            in = g.OpenPopupStack[i].Window && IsWindowWithinBeginStackOf(w, g.OpenPopupStack[i].Window);
        if (!in)
            break;
    }
    if (keep < g.OpenPopupStack.Size)
        ClosePopupToLevel(keep, restore_focus);
}
void ImGui::CloseCurrentPopup()
{
    ImGuiContext& g = *GImGui;
    int i = g.BeginPopupStack.Size - 1;
    if (i < 0 || i >= g.OpenPopupStack.Size || g.BeginPopupStack[i].PopupId != g.OpenPopupStack[i].PopupId)
        return;
    for (; i > 0; i--)      // a chosen menu item closes the menus around it too
    {
        ImGuiWindow *w = g.OpenPopupStack[i].Window, *p = g.OpenPopupStack[i - 1].Window;
        if (!(w && (w->Flags & ImGuiWindowFlags_ChildMenu) && p && !(p->Flags & ImGuiWindowFlags_MenuBar)))
            break;
    }
    ClosePopupToLevel(i, true);
}

static bool begin_popup(ImGuiID id, const char* name, ImGuiWindowFlags flags)
{
    if (!ImGui::IsPopupOpen(id, 0))
    {
        clear_next_window();
        return false;
    }
    const bool open = ImGui::Begin(name, NULL, flags | ImGuiWindowFlags_Popup | ImGuiWindowFlags_NoDocking);
    if (!open)
        ImGui::EndPopup();
    return open;
}
bool ImGui::BeginPopupEx(ImGuiID id, ImGuiWindowFlags flags)
{
    char name[20];
    ImFormatString(name, IM_ARRAYSIZE(name), "##Popup_%08x", id);
    return begin_popup(id, name, flags);
}
bool ImGui::BeginPopupMenuEx(ImGuiID id, const char* label, ImGuiWindowFlags flags)
{
    (void)label;
    char name[20];
    ImFormatString(name, IM_ARRAYSIZE(name), "##Menu_%02d", GImGui->BeginMenuDepth);
    return begin_popup(id, name, flags);
}
bool ImGui::BeginPopup(const char* id, ImGuiWindowFlags flags)
{
    ImGuiContext& g = *GImGui;
    if (g.OpenPopupStack.Size <= g.BeginPopupStack.Size)
    {
        clear_next_window();
        return false;
    }
    return BeginPopupEx(g.CurrentWindow->GetID(id), flags | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoSavedSettings);
}
bool ImGui::BeginPopupModal(const char* name, bool* p_open, ImGuiWindowFlags flags)
{
    ImGuiContext& g = *GImGui;
    if (!IsPopupOpen(g.CurrentWindow->GetID(name), 0))
    {
        clear_next_window();
        if (p_open && *p_open)
            *p_open = false;
        return false;
    }
    if (!g.NextWindowData.HasPos)
        SetNextWindowPos(g.MainViewport.GetCenter(), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    const bool open = Begin(name, p_open, flags | ImGuiWindowFlags_Popup | ImGuiWindowFlags_Modal | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking);
    if (!open || (p_open && !*p_open))
    {
        EndPopup();
        if (open)
            ClosePopupToLevel(g.BeginPopupStack.Size, true);
        return false;
    }
    return true;
}
void ImGui::EndPopup() { End(); }

bool ImGui::BeginTooltip()
{
    ImGuiContext& g = *GImGui;
    const bool carried = g.DragDropWithinSource || g.DragDropWithinTarget;
    if (carried)        // beside the mouse, not where there is room
    {
        const bool touch = g.IO.MouseSource == ImGuiMouseSource_TouchScreen;
        if (!g.NextWindowData.HasPos)
            SetNextWindowPos(g.IO.MousePos + (touch ? ImVec2(0, -20) : ImVec2(16, 10)) * g.Style.MouseCursorScale, 0, touch ? ImVec2(0.5f, 1.0f) : ImVec2(0, 0));
        SetNextWindowBgAlpha(g.Style.Colors[ImGuiCol_PopupBg].w * 0.60f);
        if (g.TooltipPreviousWindow && g.TooltipPreviousWindow->Active)     // it takes the place of the one before
        {
            ImGuiWindow* w = g.TooltipPreviousWindow;
            w->Hidden = w->SkipItems = true;
            w->HiddenFramesCanSkipItems = 1;
            g.TooltipCount++;
        }
    }
    char name[32];
    ImFormatString(name, IM_ARRAYSIZE(name), carried ? "##Tooltip_DragDrop_%02d" : "##Tooltip_%02d", g.TooltipCount);
    Begin(name, NULL, ImGuiWindowFlags_Tooltip | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoDocking);
    return true;
}
void ImGui::EndTooltip() { End(); }
void ImGui::SetTooltip(const char* fmt, ...)
{
    ImGuiContext& g = *GImGui;
    if (g.TooltipPreviousWindow && g.TooltipPreviousWindow->Active && !(g.DragDropWithinSource || g.DragDropWithinTarget))
    {
        ImGuiWindow* w = g.TooltipPreviousWindow;
        w->Hidden = w->SkipItems = true;
        w->HiddenFramesCanSkipItems = 1;
        g.TooltipCount++;
    }
    va_list args;
    va_start(args, fmt);
    BeginTooltip();
    TextV(fmt, args);
    EndTooltip();
    va_end(args);
}

//------------------------------------------------------- the keyboard's way from item to item
// Every item of the focused window and its children is written down as it is made. At the next frame's beginning the keys
// pick one of them: there is no searching while the items are made

static ImGuiWindow* nav_root(ImGuiWindow* w)
{
    while (is_plain_child(w->Flags) && w->ParentWindow)
        w = w->ParentWindow;
    return w;
}
static ImRect relative(ImGuiWindow* w, const ImRect& r) { const ImVec2 by = w->Pos - w->Scroll; return ImRect(r.Min - by, r.Max - by); }

void NavAddItem(ImGuiWindow* window, ImGuiID id, const ImRect& rect, ImGuiItemFlags flags)
{
    ImGuiContext& g = *GImGui;
    if (g.FocusNextWindow == window && g.FocusNextItem >= 0 && (flags & ImGuiItemFlags_Inputable) && g.FocusNextItem-- == 0)       // SetKeyboardFocusHere
    {
        g.FocusNextWindow = NULL;
        g.NavNextActivateId = id;
        g.NavNextActivateIsTyping = true;
        ImGui::SetNavID(id, window);
    }
    if (g.NavId == id && g.NavWindow == window)
        g.NavRect = relative(window, rect);
    if (!g.NavWindow || (flags & ImGuiItemFlags_Disabled) || (window != g.NavWindow && nav_root(window) != nav_root(g.NavWindow)))
        return;
    ImGuiContext::NavItem item;
    item.ID = id;
    item.Rect = rect;
    item.Window = window;
    item.Flags = flags;
    item.Menu = window->DC.MenuLayer;
    g.NavItems.push_back(item);
}

void ImGui::SetNavID(ImGuiID id, ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    set_nav_window(window);
    g.NavId = id;
    g.NavInMenu = window->DC.MenuLayer;
    if (!g.NavInMenu)
        window->NavLastId = id;
    if (g.LastItemData.ID == id)
        g.NavRect = relative(window, g.LastItemData.NavRect);
    if (g.ActiveIdSource == ImGuiInputSource_Keyboard)
        g.NavDisableMouseHover = true;
    else
        g.NavCursorVisible = false;
}
void ImGui::SetNavCursorVisible(bool visible) { GImGui->NavCursorVisible = visible; }
void ImGui::SetNavCursorVisibleAfterMove() { GImGui->NavCursorVisible = GImGui->NavDisableMouseHover = true; }

void ImGui::SetItemDefaultFocus()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = g.CurrentWindow;
    if (!w->Appearing || !g.NavWindow || nav_root(g.NavWindow) != nav_root(w) || !g.NavInitRequest)
        return;
    g.NavInitResultId = g.LastItemData.ID;
    if (!w->ClipRect.Contains(g.LastItemData.Rect))
        ScrollToRect(w, g.LastItemData.Rect);
}
void ImGui::SetKeyboardFocusHere(int offset)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = g.CurrentWindow;
    if (g.DragDropActive || g.MovingWindow)
        return;
    set_nav_window(w);
    if (offset < 0)     // the item before
    {
        g.NavNextActivateId = g.LastItemData.ID;
        g.NavNextActivateIsTyping = true;
        SetNavID(g.LastItemData.ID, w);
    }
    else
    {
        g.FocusNextWindow = w;
        g.FocusNextItem = offset;
    }
}

void ImGui::RenderNavCursor(const ImRect& bb, ImGuiID id, ImGuiNavRenderCursorFlags flags)
{
    ImGuiContext& g = *GImGui;
    if (id != g.NavId || (!g.NavCursorVisible && !(flags & ImGuiNavRenderCursorFlags_AlwaysDraw)) || (id == g.LastItemData.ID && (g.LastItemData.ItemFlags & ImGuiItemFlags_NoNav)))
        return;
    ImGuiWindow* w = g.CurrentWindow;
    const float round = flags & ImGuiNavRenderCursorFlags_NoRounding ? 0.0f : g.Style.FrameRounding, thick = 2.0f;
    ImRect r = bb;
    r.ClipWith(w->ClipRect);
    const bool compact = (flags & ImGuiNavRenderCursorFlags_Compact) != 0;
    if (!compact)
        r.Expand(3.0f + thick * 0.5f);
    const bool outside = !compact && !w->ClipRect.Contains(r);
    if (outside)
        w->DrawList->PushClipRect(r.Min, r.Max);
    w->DrawList->AddRect(r.Min, r.Max, GetColorU32(ImGuiCol_NavCursor), round, 0, thick);
    if (outside)
        w->DrawList->PopClipRect();
}

// how far one is in that direction, FLT_MAX: not there
static float nav_distance(ImRect from, ImRect to, ImGuiDir dir, float* tie)
{
    auto gap = [](float a0, float a1, float b0, float b1) { return a1 < b0 ? a1 - b0 : b1 < a0 ? a0 - b1 : 0.0f; };
    float dx = gap(to.Min.x, to.Max.x, from.Min.x, from.Max.x);
    if (to.Max.x < from.Min.x) dx = to.Max.x - from.Min.x; else if (from.Max.x < to.Min.x) dx = to.Min.x - from.Max.x; else dx = 0.0f;
    // by the middle part: rows that only touch are not beside each other
    const float t0 = ImLerp(to.Min.y, to.Max.y, 0.2f), t1 = ImLerp(to.Min.y, to.Max.y, 0.8f), f0 = ImLerp(from.Min.y, from.Max.y, 0.2f), f1 = ImLerp(from.Min.y, from.Max.y, 0.8f);
    float dy = t1 < f0 ? t1 - f0 : f1 < t0 ? t0 - f1 : 0.0f;
    if (dy != 0.0f && dx != 0.0f)       // up and down first
        dx = dx / 1000.0f + (dx > 0.0f ? 1.0f : -1.0f);
    const ImVec2 c = (to.Min + to.Max) - (from.Min + from.Max);
    const ImVec2 d = dx != 0.0f || dy != 0.0f ? ImVec2(dx, dy) : c;
    if (d.x == 0.0f && d.y == 0.0f)
        return FLT_MAX;
    const ImGuiDir is = ImFabs(d.x) > ImFabs(d.y) ? (d.x > 0.0f ? ImGuiDir_Right : ImGuiDir_Left) : d.y > 0.0f ? ImGuiDir_Down : ImGuiDir_Up;
    *tie = ImFabs(c.x) + ImFabs(c.y);
    return is == dir ? ImFabs(dx) + ImFabs(dy) : FLT_MAX;
}

static void nav_go(const ImGuiContext::NavItem& item, bool activate)
{
    ImGuiContext& g = *GImGui;
    if (g.ActiveId != 0 && g.ActiveId != item.ID)
        ImGui::ClearActiveID();
    set_nav_window(item.Window);
    g.NavId = item.ID;
    g.NavInMenu = item.Menu;
    if (!item.Menu)
        item.Window->NavLastId = item.ID;
    g.NavRect = relative(item.Window, item.Rect);
    g.NavJustMovedToId = item.ID;
    if (!item.Menu)
        ImGui::ScrollToRect(item.Window, item.Rect, ImGuiScrollFlags_KeepVisibleEdgeX | ImGuiScrollFlags_KeepVisibleEdgeY);
    if (activate && (item.Flags & ImGuiItemFlags_Inputable))
    {
        g.NavNextActivateId = item.ID;
        g.NavNextActivateIsTyping = true;
    }
}

static int nav_find(ImGuiID id)
{
    ImVector<ImGuiContext::NavItem>& items = GImGui->NavItems;
    for (int i = 0; i < items.Size; i++)
        if (items[i].ID == id)
            return i;
    return -1;
}

static void nav_tab(bool keys)
{
    ImGuiContext& g = *GImGui;
    const int now = nav_find(g.NavId), n = g.NavItems.Size;
    if (n == 0)
        return;
    const bool back = g.IO.KeyShift;
    // the first press shows where it is
    const bool stay = now != -1 && !back && ((keys && !g.NavCursorVisible && g.ActiveId == 0) || (!keys && g.ActiveId == 0));
    for (int k = stay ? 0 : 1; k <= n; k++)
    {
        const int from = now == -1 ? (back ? n : -1) : now;
        const ImGuiContext::NavItem item = g.NavItems[((from + (back ? -k : k)) % n + n) % n];
        if (item.Menu || (item.Flags & ImGuiItemFlags_NoTabStop) || (!keys && !(item.Flags & ImGuiItemFlags_Inputable)))
            continue;
        nav_go(item, true);
        if (keys)
            ImGui::SetNavCursorVisibleAfterMove();
        return;
    }
}

static void nav_scroll(ImGuiWindow* w, ImGuiDir dir, bool page_up, bool page_down, bool home, bool end)
{
    if (dir != ImGuiDir_None)
    {
        const int a = dir == ImGuiDir_Left || dir == ImGuiDir_Right ? 0 : 1;
        const float step = IM_ROUND(w->CalcFontSize() * 100 * GImGui->IO.DeltaTime);
        if (w->ScrollMax[a] > 0.0f)
            scroll_target(w, a, w->Scroll[a] + (dir == ImGuiDir_Right || dir == ImGuiDir_Down ? step : -step), 0.0f);
    }
    if (page_up || page_down) ImGui::SetScrollY(w, w->Scroll.y + (page_down ? 1 : -1) * w->InnerRect.GetHeight());
    if (home) ImGui::SetScrollY(w, 0.0f);
    if (end) ImGui::SetScrollY(w, w->ScrollMax.y);
}

static void nav_move(ImGuiDir dir, bool page_up, bool page_down, bool home, bool end)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = g.NavWindow;
    int now = nav_find(g.NavId);
    if (now == -1)      // on nothing yet
    {
        g.NavInitRequest = g.NavInitFromMove = true;
        g.NavInitResultId = 0;
        return;
    }
    const ImRect from = g.NavItems[now].Rect;
    const bool in_menu = g.NavItems[now].Menu;
    int best = -1;
    float best_far = FLT_MAX, best_tie = FLT_MAX;
    const float page = ImMax(0.0f, w->InnerRect.GetHeight() - g.FontSize);
    for (int i = 0; i < g.NavItems.Size; i++)
    {
        const ImGuiContext::NavItem& item = g.NavItems[i];
        if (item.Menu != in_menu || item.ID == g.NavId)
            continue;
        float far_away = FLT_MAX, tie = 0.0f;
        if (home || end)        // the first or the last
            far_away = home ? item.Rect.Min.y : -item.Rect.Min.y, tie = item.Rect.Min.x;
        else if (page_up || page_down)
        {
            const float down = (item.Rect.Min.y - from.Min.y) * (page_down ? 1.0f : -1.0f);
            if (down > 0.0f)
                far_away = down <= page ? page - down : page + down, tie = ImFabs(item.Rect.Min.x - from.Min.x);
        }
        else
            far_away = nav_distance(from, item.Rect, dir, &tie);
        if (far_away < best_far || (far_away == best_far && far_away != FLT_MAX && tie < best_tie))
        {
            best = i;
            best_far = far_away;
            best_tie = tie;
        }
    }
    if (best == -1 && (w->Flags & ImGuiWindowFlags_Popup) && (dir == ImGuiDir_Up || dir == ImGuiDir_Down))      // around in a menu
        for (int i = 0; i < g.NavItems.Size; i++)
        {
            const float y = g.NavItems[i].Rect.Min.y * (dir == ImGuiDir_Up ? -1.0f : 1.0f);
            if (g.NavItems[i].ID != g.NavId && g.NavItems[i].Menu == in_menu && y < best_far)
            {
                best = i;
                best_far = y;
            }
        }
    if (best != -1)
        nav_go(g.NavItems[best], false);
    ImGui::SetNavCursorVisibleAfterMove();
}

static void nav_escape()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = g.NavWindow;
    if (g.ActiveId != 0)
        ImGui::ClearActiveID();
    else if (g.NavInMenu && w)
    {
        g.NavInMenu = false;
        g.NavId = w->NavLastId;
    }
    else if (g.OpenPopupStack.Size > 0 && g.OpenPopupStack.back().Window && !(g.OpenPopupStack.back().Window->Flags & ImGuiWindowFlags_Modal))
        ImGui::ClosePopupToLevel(g.OpenPopupStack.Size - 1, true);
    else
    {
        if (w)
            w->NavLastId = 0;
        g.NavId = 0;
        g.NavCursorVisible = false;
    }
}

static void nav_menu_key()      // Alt alone: to the menu bar and back
{
    ImGuiContext& g = *GImGui;
    static bool alone = false;
    if (ImGui::IsKeyPressed(ImGuiMod_Alt, 0, ImGuiKeyOwner_NoOwner))
        alone = g.KeyMods == ImGuiMod_Alt;
    if (g.IO.InputQueueCharacters.Size > 0 || g.KeyMods & ~ImGuiMod_Alt || g.IO.MouseDown[0] || g.ActiveId != 0)
        alone = false;
    for (int i = ImGuiKey_LeftArrow; i <= ImGuiKey_F24 && alone; i++)
        if (i != ImGuiKey_LeftAlt && i != ImGuiKey_RightAlt && ImGui::IsKeyDown((ImGuiKey)i))
            alone = false;
    if (!alone || !ImGui::IsKeyReleased(ImGuiMod_Alt))
        return;
    alone = false;
    if (g.NavInMenu)
    {
        nav_escape();
        return;
    }
    for (const ImGuiContext::NavItem& item : g.NavItems)
        if (item.Menu && !(item.Flags & ImGuiItemFlags_NoNavDefaultFocus))
        {
            const ImGuiContext::NavItem to = item;
            nav_go(to, false);
            ImGui::SetNavCursorVisibleAfterMove();
            return;
        }
}

void ImGui::NavNewFrame()
{
    ImGuiContext& g = *GImGui;
    ImGuiIO& io = g.IO;
    const ImGuiID NoOwner = ImGuiKeyOwner_NoOwner;
    ImGuiWindow* w = g.NavWindow;
    const bool keys = (io.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) != 0, ours = w && !(w->Flags & ImGuiWindowFlags_NoNavInputs);
    g.NavJustMovedToId = 0;

    // another window may have got the focus after its first items
    int kept = 0;
    for (int i = 0; w && i < g.NavItems.Size; i++)
        if (g.NavItems[i].Window == w || nav_root(g.NavItems[i].Window) == nav_root(w))
            g.NavItems[kept++] = g.NavItems[i];
    g.NavItems.resize(kept);

    // a window that has just come
    if (g.NavInitRequest && w && g.NavItems.Size > 0)
    {
        int to = g.NavInitResultId ? nav_find(g.NavInitResultId) : -1;
        for (int pass = 0; pass < 2 && to == -1; pass++)
            for (int i = 0; i < g.NavItems.Size && to == -1; i++)
                if (!g.NavItems[i].Menu && (pass == 1 || !(g.NavItems[i].Flags & ImGuiItemFlags_NoNavDefaultFocus)))
                    to = i;
        if (to != -1)
        {
            const ImGuiContext::NavItem item = g.NavItems[to];
            g.NavId = item.ID;
            g.NavWindow = item.Window;
            item.Window->NavLastId = item.ID;
            g.NavRect = relative(item.Window, item.Rect);
            g.NavJustMovedToId = item.ID;
            if (g.NavInitFromMove)
            {
                ScrollToRect(item.Window, item.Rect);
                SetNavCursorVisibleAfterMove();
            }
        }
        g.NavInitRequest = false;
    }

    if (keys && (g.NavId != 0 || w) && IsKeyPressed(ImGuiKey_Escape, 0, NoOwner))
        nav_escape();
    if (keys && ours)
        nav_menu_key();
    w = g.NavWindow;

    if (ours && w)
    {
        if (!io.KeyCtrl && !io.KeyAlt && IsKeyPressed(ImGuiKey_Tab, ImGuiInputFlags_Repeat, NoOwner))
            nav_tab(keys);
        else if (keys && !g.ActiveIdUsesArrows && !g.MovingWindow)
        {
            ImGuiDir dir = ImGuiDir_None;
            const ImGuiKey arrows[4] = { ImGuiKey_LeftArrow, ImGuiKey_RightArrow, ImGuiKey_UpArrow, ImGuiKey_DownArrow };
            for (int i = 0; i < 4; i++)
                if (IsKeyPressed(arrows[i], ImGuiInputFlags_Repeat, NoOwner))
                    dir = (ImGuiDir)i;
            const bool free_keys = g.ActiveId == 0;
            const bool page_up = free_keys && IsKeyPressed(ImGuiKey_PageUp, ImGuiInputFlags_Repeat, NoOwner), page_down = free_keys && IsKeyPressed(ImGuiKey_PageDown, ImGuiInputFlags_Repeat, NoOwner);
            const bool home = free_keys && IsKeyPressed(ImGuiKey_Home, ImGuiInputFlags_Repeat, NoOwner), end = free_keys && IsKeyPressed(ImGuiKey_End, ImGuiInputFlags_Repeat, NoOwner);
            if (g.NavItems.Size == 0)
            {
                for (int i = 0; i < 4; i++)
                    if (IsKeyDown(arrows[i], NoOwner))
                        dir = (ImGuiDir)i;
                nav_scroll(w, dir, page_up, page_down, home, end);
            }
            else if (dir != ImGuiDir_None || page_up || page_down || home || end)
                nav_move(dir, page_up, page_down, home, end);
        }
    }

    // pressing it
    g.NavActivateId = g.NavActivateDownId = g.NavActivatePressedId = 0;
    g.NavActivateIsTyping = false;
    if (keys && ours && g.NavId != 0 && g.NavCursorVisible)
    {
        const bool space_down = IsKeyDown(ImGuiKey_Space, NoOwner), space = IsKeyPressed(ImGuiKey_Space, 0, NoOwner);
        const bool enter_down = IsKeyDown(ImGuiKey_Enter, NoOwner) || IsKeyDown(ImGuiKey_KeypadEnter, NoOwner), enter = IsKeyPressed(ImGuiKey_Enter, 0, NoOwner) || IsKeyPressed(ImGuiKey_KeypadEnter, 0, NoOwner);
        const bool free_or_same = g.ActiveId == 0 || g.ActiveId == g.NavId;
        if (g.ActiveId == 0 && space)
            g.NavActivateId = g.NavId;
        if (free_or_same && enter)
        {
            g.NavActivateId = g.NavId;
            g.NavActivateIsTyping = true;
        }
        if (free_or_same && (space_down || enter_down))
            g.NavActivateDownId = g.NavId;
        if (free_or_same && (space || enter))
            g.NavActivatePressedId = g.NavId;
    }
    if (g.NavNextActivateId != 0)
    {
        g.NavActivateId = g.NavActivateDownId = g.NavActivatePressedId = g.NavNextActivateId;
        g.NavActivateIsTyping = g.NavNextActivateIsTyping;
        g.NavNextActivateId = 0;
        g.NavNextActivateIsTyping = false;
    }
    g.NavItems.resize(0);
    io.NavActive = keys && g.NavWindow && !(g.NavWindow->Flags & ImGuiWindowFlags_NoNavInputs);
    io.NavVisible = (io.NavActive && g.NavId != 0 && g.NavCursorVisible);
}
